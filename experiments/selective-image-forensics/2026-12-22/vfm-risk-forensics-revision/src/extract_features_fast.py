"""
High-throughput GPU+8-thread CPU-prefetched FP16 frozen feature extraction
for PE-Core-L-14-336 and DINOv3-ViT-L/16 on RTX 5060.
Skips any .npz already cached in D:\research\vfm-risk-forensics\features.
"""

from __future__ import annotations
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")

import numpy as np
import pyarrow.parquet as pq
import torch
import timm
import open_clip
from PIL import Image

from saysee_prompts import build_say_direction
from degradations import (
    FORMAT_CONDITIONS,
    apply_format_condition,
    apply_compound_chain,
    apply_non_edited_rescale,
    apply_triple_repost,
    reencode,
    five_native_crops,
)

DATA_DIR = Path(r"D:\research\vfm-risk-forensics\data")
FEAT_DIR = Path(r"D:\research\vfm-risk-forensics\features")
FEAT_DIR.mkdir(parents=True, exist_ok=True)


def _l2_norm_np(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def _load_parquet_meta_and_bytes(name: str):
    tbl = pq.read_table(DATA_DIR / f"{name}.parquet")
    sids = np.array(tbl["sample_id"].to_pylist())
    labels = tbl["label"].to_numpy().astype(np.int8)
    sources = np.array(tbl["source"].to_pylist())
    raws = tbl["raw_bytes"].to_pylist()
    return sids, labels, sources, raws


def _transform_pil(raw: bytes, mode: str, idx: int) -> Image.Image:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if mode == "clean":
        return im
    if mode == "chain":
        return apply_compound_chain(im, seed=100000 + idx)
    if mode == "rescale":
        return apply_non_edited_rescale(im)
    if mode == "triple":
        return apply_triple_repost(im)
    if mode == "webp50":
        return reencode(im, "webp", 50)
    if mode == "probe_webp70":
        return reencode(im, "webp", 70)
    if mode == "probe_jpeg60":
        return reencode(im, "jpeg", 60)
    if mode == "rescale_probe_webp70":
        return reencode(apply_non_edited_rescale(im), "webp", 70)
    if mode == "rescale_probe_jpeg60":
        return reencode(apply_non_edited_rescale(im), "jpeg", 60)
    if mode == "rand_fmt":
        rng = np.random.default_rng(777000 + idx)
        _, sz, codec, q = FORMAT_CONDITIONS[int(rng.integers(0, len(FORMAT_CONDITIONS)))]
        return apply_format_condition(im, sz, codec, q)
    raise ValueError(f"Unknown transform mode: {mode}")


def _prep_one_img(args) -> tuple[np.ndarray, float]:
    raw, mode, idx, crop_size, want_hf = args
    im = _transform_pil(raw, mode, idx)
    crops = five_native_crops(im, crop_size)
    arr = np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)  # [5, H, W, 3] uint8
    hf = 0.0
    if want_hf:
        g = np.asarray(crops[0].convert("L"), dtype=np.float32)
        lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        hf = float(np.var(lap))
    return arr, hf


@torch.no_grad()
def encode_images_fast(
    encode_fn,
    raws: list[bytes],
    mode: str,
    crop_size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    batch_imgs: int = 12,
    w_say: np.ndarray | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> dict[str, np.ndarray]:
    n = len(raws)
    want_hf = w_say is not None
    mean_t = torch.tensor(mean, device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda", dtype=torch.float16).view(1, 3, 1, 1)

    z5_list, zc_list, cs_list, hf_list = [], [], [], []

    def prep_chunk(start: int, end: int):
        tasks = [(raws[i], mode, i, crop_size, want_hf) for i in range(start, end)]
        res = list(executor.map(_prep_one_img, tasks))
        arr = np.concatenate([r[0] for r in res], axis=0)  # [B*5, H, W, 3] uint8
        hfs = [r[1] for r in res]
        return arr, hfs, end - start

    chunks = [(s, min(n, s + batch_imgs)) for s in range(0, n, batch_imgs)]
    # Submit with bounded prefetch queue (4 chunks ahead)
    with ThreadPoolExecutor(max_workers=2) as pre_ex:
        futs = [pre_ex.submit(prep_chunk, s, e) for s, e in chunks[:4]]
        next_c = 4
        for ci in range(len(chunks)):
            arr, hfs, bsz = futs.pop(0).result()
            if next_c < len(chunks):
                s, e = chunks[next_c]
                futs.append(pre_ex.submit(prep_chunk, s, e))
                next_c += 1
            x = torch.from_numpy(arr).to("cuda", non_blocking=True)  # uint8 [B*5, H, W, 3]
            x = x.permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
            x.sub_(mean_t).div_(std_t)
            feats = encode_fn(x).float().cpu().numpy().reshape(bsz, 5, -1)
            zc_list.append(feats[:, 0, :])
            z5_list.append(_l2_norm_np(feats.mean(axis=1)))
            if want_hf:
                cs_list.append(feats @ w_say)
                hf_list.extend(hfs)

    out = {
        "z_5crop": np.concatenate(z5_list, axis=0).astype(np.float16),
        "z_center": np.concatenate(zc_list, axis=0).astype(np.float16),
    }
    if want_hf:
        out["crop_say"] = np.concatenate(cs_list, axis=0).astype(np.float32)
        out["hf_lap_var"] = np.array(hf_list, dtype=np.float32)
    return out


@torch.no_grad()
def encode_proto_grid_fast(
    encode_fn,
    raws: list[bytes],
    n_photos: int,
    crop_size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    batch_imgs: int = 12,
    executor: ThreadPoolExecutor | None = None,
) -> np.ndarray:
    n_cond = len(FORMAT_CONDITIONS)
    pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in raws[:n_photos]]
    mean_t = torch.tensor(mean, device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    out_arr = None

    def _prep_cond_img(args):
        im, sz, codec, q = args
        proc = apply_format_condition(im, sz, codec, q)
        crops = five_native_crops(proc, crop_size)
        return np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)

    for ci, (cname, sz, codec, q) in enumerate(FORMAT_CONDITIONS):
        arr_all = list(executor.map(_prep_cond_img, [(pils[i], sz, codec, q) for i in range(n_photos)]))
        z5_list = []
        for start in range(0, n_photos, batch_imgs):
            end = min(n_photos, start + batch_imgs)
            arr = np.concatenate(arr_all[start:end], axis=0)
            x = torch.from_numpy(arr).to("cuda", non_blocking=True)
            x = x.permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
            x.sub_(mean_t).div_(std_t)
            feats = encode_fn(x).float().cpu().numpy().reshape(end - start, 5, -1)
            z5_list.append(_l2_norm_np(feats.mean(axis=1)))
        cond_z = np.concatenate(z5_list, axis=0)
        if out_arr is None:
            out_arr = np.zeros((n_photos, n_cond, cond_z.shape[1]), dtype=np.float16)
        out_arr[:, ci, :] = cond_z.astype(np.float16)
        if (ci + 1) % 7 == 0 or ci == n_cond - 1:
            print(f"    proto grid {ci+1:2d}/{n_cond} ({cname})", flush=True)
    return out_arr


def run_pe_core(executor: ThreadPoolExecutor):
    print("\n================ EXTRACTING PE-Core-L-14-336 (FAST) ================", flush=True)
    t0 = time.time()
    model, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
    tokenizer = open_clip.get_tokenizer("hf-hub:timm/PE-Core-L-14-336")
    model = model.to("cuda", dtype=torch.float16).eval()

    say_path = FEAT_DIR / "pe_say_directions.npz"
    if not say_path.exists():
        def enc_txt(texts: list[str]) -> np.ndarray:
            outs = []
            with torch.no_grad():
                for i in range(0, len(texts), 128):
                    tok = tokenizer(texts[i:i+128]).to("cuda")
                    z = model.encode_text(tok, normalize=True).float().cpu().numpy()
                    outs.append(z)
            return np.concatenate(outs, axis=0)
        dirs = build_say_direction(enc_txt)
        np.savez(say_path, **dirs)
    else:
        dirs = dict(np.load(say_path))
    w_say = dirs["w_say"].astype(np.float32)

    # Free text tower VRAM if needed — keep vision tower fast
    def enc_img(x: torch.Tensor) -> torch.Tensor:
        return model.encode_image(x, normalize=True)

    mean, std, sz = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 336

    proto_path = FEAT_DIR / "pe_proto_fmt.npz"
    if not proto_path.exists():
        print("  Extracting PE-Core-L format prototype grid (80 x 35)...", flush=True)
        _, _, _, raws = _load_parquet_meta_and_bytes("real_proto")
        grid = encode_proto_grid_fast(enc_img, raws, n_photos=80, crop_size=sz, mean=mean, std=std, batch_imgs=10, executor=executor)
        np.savez(proto_path, z_grid=grid, cond_names=np.array([c[0] for c in FORMAT_CONDITIONS]))
        print(f"  Saved {proto_path.name} shape={grid.shape} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"  [SKIP] {proto_path.name}", flush=True)

    jobs = [
        ("cal_real", "cal_real", "clean"),
        ("cal_real_proc", "cal_real", "rand_fmt"),
        ("dino_train", "dino_train", "clean"),
        ("wildfake_clean", "wildfake", "clean"),
        ("wildfake_chain", "wildfake", "chain"),
        ("ai_vs_real", "ai_vs_real", "clean"),
        ("openfake_core", "openfake_core", "clean"),
        ("openfake_reddit", "openfake_reddit", "clean"),
        ("mllmgenset_clean", "mllmgenset", "clean"),
        ("mllmgenset_chain", "mllmgenset", "chain"),
        ("cf_orig", "cf_reals", "clean"),
        ("cf_rescale_bicubic", "cf_reals", "rescale"),
        ("cf_triple_repost", "cf_reals", "triple"),
        ("cf_webp50", "cf_reals", "webp50"),
        ("openfake_reddit_probe_webp70", "openfake_reddit", "probe_webp70"),
        ("openfake_reddit_probe_jpeg60", "openfake_reddit", "probe_jpeg60"),
        ("mllmgenset_probe_webp70", "mllmgenset", "probe_webp70"),
        ("mllmgenset_probe_jpeg60", "mllmgenset", "probe_jpeg60"),
        ("cf_rescale_probe_webp70", "cf_reals", "rescale_probe_webp70"),
        ("cf_rescale_probe_jpeg60", "cf_reals", "rescale_probe_jpeg60"),
    ]
    for tag, ds_name, mode in jobs:
        out_p = FEAT_DIR / f"pe_{tag}.npz"
        if out_p.exists():
            print(f"  [SKIP] {out_p.name}", flush=True)
            continue
        ts = time.time()
        sids, labels, sources, raws = _load_parquet_meta_and_bytes(ds_name)
        res = encode_images_fast(enc_img, raws, mode, sz, mean, std, batch_imgs=10, w_say=w_say, executor=executor)
        np.savez(out_p, sample_id=sids, label=labels, source=sources, **res)
        print(f"  [DONE] {out_p.name:38s} n={len(raws):4d} ({time.time()-ts:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()
    print(f"PE-Core-L extraction finished in {time.time()-t0:.1f}s.", flush=True)


def run_dinov3(executor: ThreadPoolExecutor):
    print("\n================ EXTRACTING DINOv3-ViT-L/16 (FAST) ================", flush=True)
    t0 = time.time()
    dino = timm.create_model("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0)
    dino = dino.to("cuda", dtype=torch.float16).eval()

    def enc_img(x: torch.Tensor) -> torch.Tensor:
        z = dino(x)
        return torch.nn.functional.normalize(z.float(), dim=-1)

    mean, std, sz = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 256

    proto_path = FEAT_DIR / "dino_proto_fmt.npz"
    if not proto_path.exists():
        print("  Extracting DINOv3-L format prototype grid (80 x 35)...", flush=True)
        _, _, _, raws = _load_parquet_meta_and_bytes("real_proto")
        grid = encode_proto_grid_fast(enc_img, raws, n_photos=80, crop_size=sz, mean=mean, std=std, batch_imgs=20, executor=executor)
        np.savez(proto_path, z_grid=grid, cond_names=np.array([c[0] for c in FORMAT_CONDITIONS]))
        print(f"  Saved {proto_path.name} shape={grid.shape} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"  [SKIP] {proto_path.name}", flush=True)

    jobs = [
        ("cal_real", "cal_real", "clean"),
        ("cal_real_proc", "cal_real", "rand_fmt"),
        ("dino_train", "dino_train", "clean"),
        ("wildfake_clean", "wildfake", "clean"),
        ("wildfake_chain", "wildfake", "chain"),
        ("ai_vs_real", "ai_vs_real", "clean"),
        ("openfake_core", "openfake_core", "clean"),
        ("openfake_reddit", "openfake_reddit", "clean"),
        ("mllmgenset_clean", "mllmgenset", "clean"),
        ("mllmgenset_chain", "mllmgenset", "chain"),
        ("cf_orig", "cf_reals", "clean"),
        ("cf_rescale_bicubic", "cf_reals", "rescale"),
        ("cf_triple_repost", "cf_reals", "triple"),
        ("cf_webp50", "cf_reals", "webp50"),
    ]
    for tag, ds_name, mode in jobs:
        out_p = FEAT_DIR / f"dino_{tag}.npz"
        if out_p.exists():
            print(f"  [SKIP] {out_p.name}", flush=True)
            continue
        ts = time.time()
        sids, labels, sources, raws = _load_parquet_meta_and_bytes(ds_name)
        res = encode_images_fast(enc_img, raws, mode, sz, mean, std, batch_imgs=20, w_say=None, executor=executor)
        np.savez(out_p, sample_id=sids, label=labels, source=sources, **res)
        print(f"  [DONE] {out_p.name:38s} n={len(raws):4d} ({time.time()-ts:.1f}s)", flush=True)

    del dino
    torch.cuda.empty_cache()
    print(f"DINOv3-L extraction finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=8) as ex:
        run_pe_core(ex)
        run_dinov3(ex)
    print("\nALL FAST FEATURE EXTRACTIONS COMPLETE.", flush=True)
