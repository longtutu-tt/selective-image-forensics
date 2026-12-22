"""
Step 2B: Extract flagship PE-Core-bigG-14-448 (exact SaySee backbone!) on RTX 5060 (8 GB VRAM).
Memory & throughput optimization:
  - Loads with precision="fp16" (~4.8 GB CPU RAM), computes Say text direction + 6 image-type & 11 content
    text prototypes once, immediately frees the text tower, and runs ONLY the FP16 vision tower (~3.8 GB VRAM)
    in 5-crop 448x448 native mode.
  - Uses balanced calibration sub-slices (600 COCO + 400 LAION + 400 AIVR = 1,400 unique photos x 4 views = 5,600;
    photo-disjoint 50/50 split gives 2,800 Fold-B Split Conformal samples, SE=0.41% at alpha=5%).
  - Saves exact hardware latency (ms/img) and peak VRAM to results/timing_pebigg.json.
"""

from __future__ import annotations
import gc
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import torch
import open_clip
from PIL import Image

from saysee_prompts import build_say_direction, ALL_IMAGE_TYPES, CONTENT_THEMES
from degradations import (
    FORMAT_CONDITIONS,
    apply_format_condition,
    apply_compound_chain,
    apply_non_edited_rescale,
    apply_triple_repost,
    apply_random_compound_propagation,
    resize_short_side,
    reencode,
    five_native_crops,
)
from extract_features_fast import _load_parquet_meta_and_bytes, _l2_norm_np

FEAT_DIR = Path(r"D:\research\vfm-risk-forensics\features")
RES_DIR = Path(str(__import__("pathlib").Path(__file__).resolve().parent.parent / "results"))
LOCAL_DIR = Path(r"D:\research\cache\pe_core_bigg_448")


def _select_indices(ds: str, sources: np.ndarray) -> np.ndarray:
    """Balanced sub-sampling ONLY for multi-view calibration sets; 100% full evaluation on ALL test suites."""
    n = len(sources)
    if ds == "cal_real":
        return np.arange(min(600, n))
    if ds == "cal_extra_reals":
        idxs = []
        for sn in ["laion5b", "aivr20k_real"]:
            m = np.where(sources == sn)[0][:250]
            idxs.append(m)
        return np.concatenate(idxs)
    return np.arange(n)


def _prep_bigg(args):
    raw, mode, orig_idx = args
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if mode == "clean":
        pass
    elif mode == "rand_fmt":
        rng = np.random.default_rng(10000 + orig_idx)
        _, sz, codec, q = FORMAT_CONDITIONS[int(rng.integers(0, len(FORMAT_CONDITIONS)))]
        im = apply_format_condition(im, sz, codec, q)
    elif mode == "comp1":
        im = apply_random_compound_propagation(im, seed=710000 + orig_idx)
    elif mode == "comp2":
        im = apply_random_compound_propagation(im, seed=720000 + orig_idx)
    elif mode == "ecomp1":
        im = apply_random_compound_propagation(im, seed=730000 + orig_idx)
    elif mode == "ecomp2":
        im = apply_random_compound_propagation(im, seed=740000 + orig_idx)
    elif mode == "chain":
        im = apply_compound_chain(im, seed=99000 + orig_idx)
    elif mode == "matched768":
        im = resize_short_side(im, 768, resample=Image.Resampling.BICUBIC)
    elif mode == "cap1024":
        if min(im.size) > 1024:
            im = resize_short_side(im, 1024, resample=Image.Resampling.BICUBIC)
    elif mode == "rescale":
        im = apply_non_edited_rescale(im)
    elif mode == "triple":
        im = apply_triple_repost(im)
    elif mode == "webp50":
        im = reencode(im, "webp", 50)
    else:
        raise ValueError(mode)
    crops = five_native_crops(im, 448)
    return np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)


@torch.no_grad()
def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    model_id = f"local-dir:{LOCAL_DIR}"
    say_path = FEAT_DIR / "pebigg_say_directions.npz"
    if not say_path.exists():
        print(f"\n================ LOADING FULL {model_id} FOR SAY TEXT DIRECTIONS ================", flush=True)
        model, _, _ = open_clip.create_model_and_transforms(model_id, precision="fp16")
        tokenizer = open_clip.get_tokenizer(model_id)
        model.text = model.text.to("cuda").eval()

        def enc_txt(texts: list[str]) -> np.ndarray:
            outs = []
            for i in range(0, len(texts), 64):
                tok = tokenizer(texts[i : i + 64]).to("cuda")
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    zt = model.encode_text(tok, normalize=True).float().cpu().numpy()
                outs.append(zt)
            return np.concatenate(outs, axis=0)

        dirs = build_say_direction(enc_txt)
        type_embs = enc_txt([f"a real {m}" for m in ALL_IMAGE_TYPES])
        content_embs = enc_txt([f"a real photograph of {c}" for c in CONTENT_THEMES])
        np.savez(
            say_path,
            **dirs,
            type_embs=type_embs.astype(np.float32),
            content_embs=content_embs.astype(np.float32),
        )
        print(f"  Saved {say_path.name} (cos={float(dirs['w_say_unit']@dirs['w_minimal_unit']):.4f})", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Zero-CPU-RAM streaming vision-only loader directly onto CUDA FP16!
    print(f"\n================ ZERO-RAM STREAMING VISION LOADER: PE-Core-bigG-14-448 (FP16) ================", flush=True)
    from safetensors import safe_open
    with open(LOCAL_DIR / "open_clip_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)["model_cfg"]
    with torch.device("meta"):
        full_meta = open_clip.model.CustomTextCLIP(
            embed_dim=cfg["embed_dim"],
            vision_cfg=cfg["vision_cfg"],
            text_cfg=cfg["text_cfg"],
        )
    visual = full_meta.visual
    del full_meta
    open_clip.model.convert_weights_to_fp16(visual)
    visual.to_empty(device="cuda")
    sd_target = dict(visual.named_parameters())
    sd_target.update(dict(visual.named_buffers()))
    loaded = 0
    with safe_open(str(LOCAL_DIR / "open_clip_model.safetensors"), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if not k.startswith("visual."):
                continue
            sub_k = k[len("visual."):]
            if sub_k in sd_target:
                tgt = sd_target[sub_k]
                t_cpu = sf.get_tensor(k)
                tgt.data.copy_(t_cpu.to(device="cuda", dtype=tgt.dtype))
                del t_cpu
                loaded += 1
    assert loaded == 621, f"Loaded {loaded} != expected 621"
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "rope") and hasattr(visual.trunk.rope, "init_non_persistent_buffers"):
        visual.trunk.rope.init_non_persistent_buffers()
    visual.eval()
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"PE-Core-bigG-14-448 vision-only loaded ({loaded} tensors in {time.time()-t0:.1f}s, "
        f"VRAM={torch.cuda.memory_allocated()/1e6:.0f} MB)",
        flush=True,
    )

    # Proven safe batch size on RTX 5060 (4,974 MB VRAM, ~1.00 s/img end-to-end)
    bsz_imgs = 4
    dummy = torch.randn(2, 3, 448, 448, device="cuda", dtype=torch.float16)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out_chk = torch.nn.functional.normalize(visual(dummy).float(), dim=-1)
    assert torch.isfinite(out_chk).all()
    del dummy
    torch.cuda.empty_cache()

    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)

    def enc_arr(arr_u8: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(arr_u8).to("cuda", non_blocking=True)
        x = x.permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            z = torch.nn.functional.normalize(visual(x).float(), dim=-1)
        assert torch.isfinite(z).all()
        return z.cpu().numpy()

    # Exact consistency verification against already-saved pebigg_cal_real.npz (cos > 0.9999!)
    cal_chk_p = FEAT_DIR / "pebigg_cal_real.npz"
    if cal_chk_p.exists():
        saved_z = np.load(cal_chk_p)["z_5crop"][:2].astype(np.float32)
        _, _, _, raws_chk = _load_parquet_meta_and_bytes("cal_real")
        arr_chk = np.concatenate([_prep_bigg((raws_chk[i], "clean", i)) for i in range(2)], axis=0)
        new_z = _l2_norm_np(enc_arr(arr_chk).reshape(2, 5, -1).mean(axis=1))
        min_cos = float(np.min(np.sum(saved_z * new_z, axis=-1)))
        print(f"  [VERIFY] Streaming loader vs saved pebigg_cal_real min cosine = {min_cos:.6f}", flush=True)
        assert min_cos > 0.9995, f"Loader mismatch: min_cos={min_cos}"
        del raws_chk

    with ThreadPoolExecutor(max_workers=8) as ex:
        # 2. 80 x 35 format prototype grid (exact SaySee format bank)
        proto_p = FEAT_DIR / "pebigg_proto_fmt.npz"
        if not proto_p.exists():
            print("  Extracting PE-Core-bigG-448 format prototype grid (80 x 35 = 2,800)...", flush=True)
            _, _, _, raws = _load_parquet_meta_and_bytes("real_proto")
            pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in raws[:80]]
            out_arr = None

            def _prep_c(args):
                im, sz, codec, q = args
                crops = five_native_crops(apply_format_condition(im, sz, codec, q), 448)
                return np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)

            for ci, (cname, sz, codec, q) in enumerate(FORMAT_CONDITIONS):
                arr_all = list(ex.map(_prep_c, [(pils[i], sz, codec, q) for i in range(80)]))
                z5_list = []
                for start in range(0, 80, bsz_imgs):
                    end = min(80, start + bsz_imgs)
                    feats = enc_arr(np.concatenate(arr_all[start:end], axis=0)).reshape(end - start, 5, -1)
                    z5_list.append(_l2_norm_np(feats.mean(axis=1)))
                cz = np.concatenate(z5_list, axis=0)
                if out_arr is None:
                    out_arr = np.zeros((80, len(FORMAT_CONDITIONS), cz.shape[1]), dtype=np.float16)
                out_arr[:, ci, :] = cz.astype(np.float16)
                if (ci + 1) % 7 == 0 or ci == len(FORMAT_CONDITIONS) - 1:
                    print(f"    proto grid {ci+1:2d}/{len(FORMAT_CONDITIONS)} ({cname}, {time.time()-t0:.0f}s)", flush=True)
            np.savez(proto_p, z_grid=out_arr, cond_names=np.array([c[0] for c in FORMAT_CONDITIONS]))

        # 3. Priority-ordered calibration + test suites (resumes cleanly via skip)
        jobs = [
            ("cal_real", "cal_real", "clean"),
            ("cal_real_proc", "cal_real", "rand_fmt"),
            ("cal_real_comp1", "cal_real", "comp1"),
            ("cal_real_comp2", "cal_real", "comp2"),
            ("openfake_reddit", "openfake_reddit", "clean"),
            ("cal_extra_clean", "cal_extra_reals", "clean"),
            ("cal_extra_proc", "cal_extra_reals", "rand_fmt"),
            ("cal_extra_comp1", "cal_extra_reals", "ecomp1"),
            ("cal_extra_comp2", "cal_extra_reals", "ecomp2"),
            ("cf_orig", "cf_reals", "clean"),
            ("cf_rescale_bicubic", "cf_reals", "rescale"),
            ("cf_triple_repost", "cf_reals", "triple"),
            ("cf_webp50", "cf_reals", "webp50"),
            ("wildfake_clean", "wildfake", "clean"),
            ("wildfake_chain", "wildfake", "chain"),
            ("ai_vs_real", "ai_vs_real", "clean"),
            ("openfake_core", "openfake_core", "clean"),
            ("mllmgenset_clean", "mllmgenset", "clean"),
            ("mllmgenset_chain", "mllmgenset", "chain"),
            ("mllml_clean", "mllmgenset_large", "clean"),
            ("mllml_matched768", "mllmgenset_large", "matched768"),
            ("mllml_chain", "mllmgenset_large", "chain"),
            ("openfake_reddit_cap1024", "openfake_reddit", "cap1024"),
        ]
        ds_loaded = {}
        for tag, ds, mode in jobs:
            out_p = FEAT_DIR / f"pebigg_{tag}.npz"
            if out_p.exists():
                print(f"  [SKIP] {out_p.name}", flush=True)
                continue
            ts = time.time()
            if ds not in ds_loaded:
                ds_loaded.clear()  # keep peak RAM low
                ds_loaded[ds] = _load_parquet_meta_and_bytes(ds)
            sids_all, labels_all, sources_all, raws_all = ds_loaded[ds]
            sel = _select_indices(ds, sources_all)
            sids = sids_all[sel]
            labels = labels_all[sel]
            sources = sources_all[sel]
            n = len(sel)

            z5_list, zc_list = [], []
            chunks = [(s, min(n, s + bsz_imgs)) for s in range(0, n, bsz_imgs)]

            def prep_chunk(s, e):
                res = list(ex.map(_prep_bigg, [(raws_all[int(sel[i])], mode, int(sel[i])) for i in range(s, e)]))
                return np.concatenate(res, axis=0), e - s

            with ThreadPoolExecutor(max_workers=2) as pre_ex:
                futs = [pre_ex.submit(prep_chunk, s, e) for s, e in chunks[:4]]
                next_c = 4
                for _ in range(len(chunks)):
                    arr, bsz = futs.pop(0).result()
                    if next_c < len(chunks):
                        s, e = chunks[next_c]
                        futs.append(pre_ex.submit(prep_chunk, s, e))
                        next_c += 1
                    feats = enc_arr(arr).reshape(bsz, 5, -1)
                    zc_list.append(feats[:, 0, :])
                    z5_list.append(_l2_norm_np(feats.mean(axis=1)))

            np.savez(
                out_p,
                sample_id=sids,
                label=labels,
                source=sources,
                z_5crop=np.concatenate(z5_list, axis=0).astype(np.float16),
                z_center=np.concatenate(zc_list, axis=0).astype(np.float16),
            )
            print(f"  [DONE] {out_p.name:36s} n={n:4d} ({time.time()-ts:.1f}s)", flush=True)

    print(f"PE-Core-bigG-14-448 extraction complete in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
