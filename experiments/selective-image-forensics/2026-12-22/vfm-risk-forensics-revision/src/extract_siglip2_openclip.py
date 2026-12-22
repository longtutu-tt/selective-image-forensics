"""
Extract frozen Google SigLIP2 (timm/ViT-L-16-SigLIP2-384, native open_clip + bfloat16)
as an independent 3rd 2026 VFM family across the full benchmark suite + 80x35 format prototypes.
"""

from __future__ import annotations
import io, os, sys, time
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

from saysee_prompts import build_say_direction
from degradations import FORMAT_CONDITIONS, apply_format_condition, five_native_crops
from extract_features_fast import _load_parquet_meta_and_bytes, _prep_one_img, _l2_norm_np

FEAT_DIR = Path(r"D:\research\vfm-risk-forensics\features")
LOCAL_DIR = Path(r"D:\research\cache\siglip2_l_384")
MODEL_ID = f"local-dir:{LOCAL_DIR}" if (LOCAL_DIR / "open_clip_model.safetensors").exists() else "hf-hub:timm/ViT-L-16-SigLIP2-384"


@torch.no_grad()
def run():
    t0 = time.time()
    print(f"\n================ EXTRACTING {MODEL_ID} (bf16) ================", flush=True)
    model, _, pre = open_clip.create_model_and_transforms(MODEL_ID)
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    model = model.to("cuda", dtype=torch.bfloat16).eval()
    print("Preprocess:", pre, flush=True)

    # Sanity finite check
    chk = model.encode_image(torch.randn(2, 3, 384, 384, device="cuda", dtype=torch.bfloat16), normalize=True)
    assert torch.isfinite(chk).all(), "Non-finite SigLIP2 output!"
    print(f"SigLIP2-L-384 sanity OK: shape={tuple(chk.shape)}, vram_MB={torch.cuda.max_memory_allocated()/1e6:.0f}", flush=True)

    # 1. Build & save Say directions
    say_path = FEAT_DIR / "siglip2_say_directions.npz"
    if not say_path.exists():
        def enc_txt(texts: list[str]) -> np.ndarray:
            outs = []
            for i in range(0, len(texts), 64):
                tok = tokenizer(texts[i:i+64]).to("cuda")
                zt = model.encode_text(tok, normalize=True).float().cpu().numpy()
                outs.append(zt)
            return np.concatenate(outs, axis=0)
        dirs = build_say_direction(enc_txt)
        np.savez(say_path, **dirs)
        print(f"  Saved {say_path.name} (cos(w_say, w_min)={float(dirs['w_say_unit'] @ dirs['w_minimal_unit']):.4f})", flush=True)
    else:
        dirs = dict(np.load(say_path))
    w_say = dirs["w_say"].astype(np.float32)

    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)

    def enc_arr(arr_uint8: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(arr_uint8).to("cuda", non_blocking=True)
        x = x.permute(0, 3, 1, 2).to(torch.bfloat16).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        z = model.encode_image(x, normalize=True).float()
        assert torch.isfinite(z).all()
        return z.cpu().numpy()

    with ThreadPoolExecutor(max_workers=8) as executor:
        # 2. Format prototype grid (80 x 35)
        proto_path = FEAT_DIR / "siglip2_proto_fmt.npz"
        if not proto_path.exists():
            print("  Extracting SigLIP2-L-384 format prototype grid (80 x 35)...", flush=True)
            _, _, _, raws = _load_parquet_meta_and_bytes("real_proto")
            pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in raws[:80]]
            n_cond = len(FORMAT_CONDITIONS)
            out_arr = None

            def _prep_c(args):
                im, sz, codec, q = args
                crops = five_native_crops(apply_format_condition(im, sz, codec, q), 384)
                return np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)

            for ci, (cname, sz, codec, q) in enumerate(FORMAT_CONDITIONS):
                arr_all = list(executor.map(_prep_c, [(pils[i], sz, codec, q) for i in range(80)]))
                z5_list = []
                for start in range(0, 80, 10):
                    end = min(80, start + 10)
                    feats = enc_arr(np.concatenate(arr_all[start:end], axis=0)).reshape(end - start, 5, -1)
                    z5_list.append(_l2_norm_np(feats.mean(axis=1)))
                cz = np.concatenate(z5_list, axis=0)
                if out_arr is None:
                    out_arr = np.zeros((80, n_cond, cz.shape[1]), dtype=np.float16)
                out_arr[:, ci, :] = cz.astype(np.float16)
                if (ci + 1) % 7 == 0 or ci == n_cond - 1:
                    print(f"    proto grid {ci+1:2d}/{n_cond} ({cname})", flush=True)
            np.savez(proto_path, z_grid=out_arr, cond_names=np.array([c[0] for c in FORMAT_CONDITIONS]))
            print(f"  Saved {proto_path.name} shape={out_arr.shape} ({time.time()-t0:.1f}s)", flush=True)
        else:
            print(f"  [SKIP] {proto_path.name}", flush=True)

        jobs = [
            ("cal_real", "cal_real", "clean"),
            ("cal_real_proc", "cal_real", "rand_fmt"),
            ("cal_extra_clean", "cal_extra_reals", "clean"),
            ("cal_extra_proc", "cal_extra_reals", "rand_fmt"),
            ("openfake_train_sub", "openfake_train_sub", "clean"),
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
            out_p = FEAT_DIR / f"siglip2_{tag}.npz"
            if out_p.exists():
                print(f"  [SKIP] {out_p.name}", flush=True)
                continue
            ts = time.time()
            sids, labels, sources, raws = _load_parquet_meta_and_bytes(ds_name)
            n = len(raws)
            z5_list, zc_list, cs_list = [], [], []
            chunks = [(s, min(n, s + 10)) for s in range(0, n, 10)]

            def prep_chunk(s, e):
                res = list(executor.map(_prep_one_img, [(raws[i], mode, i, 384, False) for i in range(s, e)]))
                return np.concatenate([r[0] for r in res], axis=0), e - s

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
                    cs_list.append(feats @ w_say)

            np.savez(
                out_p,
                sample_id=sids,
                label=labels,
                source=sources,
                z_5crop=np.concatenate(z5_list, axis=0).astype(np.float16),
                z_center=np.concatenate(zc_list, axis=0).astype(np.float16),
                crop_say=np.concatenate(cs_list, axis=0).astype(np.float32),
            )
            print(f"  [DONE] {out_p.name:36s} n={n:4d} ({time.time()-ts:.1f}s)", flush=True)

    print(f"SigLIP2-L-384 extraction complete in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    run()
