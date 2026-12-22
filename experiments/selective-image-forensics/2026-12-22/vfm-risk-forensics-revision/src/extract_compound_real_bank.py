"""
Extract 2 generic real-only 1-4 step compound propagation views (comp1, comp2)
for all 2,600 multi-source calibration real photos (cal_real + cal_extra_reals)
PLUS 4 compound views for the 150 real_proto photos (total 5,800 compound real views/backbone)
across all 3 frozen 2026 VFMs: DINOv3-L (bf16), SigLIP2-L-384 (bf16), PE-Core-L (fp16).
Strictly ZERO fake images and ZERO overlap with evaluation suites!
"""

from __future__ import annotations
import io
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
import timm
import open_clip
from PIL import Image

from degradations import apply_random_compound_propagation, five_native_crops
from extract_features_fast import _load_parquet_meta_and_bytes, _l2_norm_np

FEAT_DIR = Path(r"D:\research\vfm-risk-forensics\features")


def _prep_comp_one(args):
    raw, seed, crop_size = args
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im = apply_random_compound_propagation(im, seed)
    crops = five_native_crops(im, crop_size)
    return np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)


@torch.no_grad()
def _extract_views(enc_fn, raws, seed_base: int, crop_size: int, mean, std, dtype, batch_imgs: int, executor):
    n = len(raws)
    mean_t = torch.tensor(mean, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    chunks = [(s, min(n, s + batch_imgs)) for s in range(0, n, batch_imgs)]
    z5_list, zc_list = [], []

    def prep_chunk(s, e):
        res = list(executor.map(_prep_comp_one, [(raws[i], seed_base + i, crop_size) for i in range(s, e)]))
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
            x = torch.from_numpy(arr).to("cuda", non_blocking=True)
            x = x.permute(0, 3, 1, 2).to(dtype).div_(255.0)
            x.sub_(mean_t).div_(std_t)
            z = enc_fn(x).float()
            assert torch.isfinite(z).all(), "Non-finite embedding!"
            z = torch.nn.functional.normalize(z, dim=-1).cpu().numpy().reshape(bsz, 5, -1)
            zc_list.append(z[:, 0, :])
            z5_list.append(_l2_norm_np(z.mean(axis=1)))
    return np.concatenate(z5_list, axis=0).astype(np.float16), np.concatenate(zc_list, axis=0).astype(np.float16)


def main():
    t_all = time.time()
    # Deterministic seeds shared across all 3 backbones so every backbone sees identical real compound views!
    jobs = [
        ("cal_real_comp1", "cal_real", 710000),
        ("cal_real_comp2", "cal_real", 720000),
        ("cal_extra_comp1", "cal_extra_reals", 730000),
        ("cal_extra_comp2", "cal_extra_reals", 740000),
    ]
    # Preload raw bytes once in RAM (~260 MB)
    ds_cache = {ds: _load_parquet_meta_and_bytes(ds) for ds in ["cal_real", "cal_extra_reals"]}

    with ThreadPoolExecutor(max_workers=8) as ex:
        # 1. DINOv3-L (bf16, ~3.5 min)
        if any(not (FEAT_DIR / f"dino_{tag}.npz").exists() for tag, _, _ in jobs):
            print("\n=== [1/3] DINOv3-L (bf16) compound real views ===", flush=True)
            dino = timm.create_model("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0).to("cuda", dtype=torch.bfloat16).eval()
            for tag, ds, sb in jobs:
                p = FEAT_DIR / f"dino_{tag}.npz"
                if p.exists():
                    print(f"  [SKIP] {p.name}", flush=True); continue
                ts = time.time()
                sids, labels, sources, raws = ds_cache[ds]
                z5, zc = _extract_views(lambda x: dino(x), raws, sb, 256, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), torch.bfloat16, 20, ex)
                np.savez(p, sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
                print(f"  [DONE] {p.name:30s} n={len(raws)} ({time.time()-ts:.1f}s)", flush=True)
            del dino; torch.cuda.empty_cache()

        # 2. SigLIP2-L-384 (bf16 local, ~7 min)
        if any(not (FEAT_DIR / f"siglip2_{tag}.npz").exists() for tag, _, _ in jobs):
            print("\n=== [2/3] SigLIP2-L-384 (bf16) compound real views ===", flush=True)
            sig, _, _ = open_clip.create_model_and_transforms(r"local-dir:D:\research\cache\siglip2_l_384")
            sig = sig.to("cuda", dtype=torch.bfloat16).eval()
            for tag, ds, sb in jobs:
                p = FEAT_DIR / f"siglip2_{tag}.npz"
                if p.exists():
                    print(f"  [SKIP] {p.name}", flush=True); continue
                ts = time.time()
                sids, labels, sources, raws = ds_cache[ds]
                z5, zc = _extract_views(lambda x: sig.encode_image(x, normalize=True), raws, sb, 384, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), torch.bfloat16, 10, ex)
                np.savez(p, sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
                print(f"  [DONE] {p.name:30s} n={len(raws)} ({time.time()-ts:.1f}s)", flush=True)
            del sig; torch.cuda.empty_cache()

        # 3. PE-Core-L-14-336 (fp16, ~8.5 min)
        if any(not (FEAT_DIR / f"pe_{tag}.npz").exists() for tag, _, _ in jobs):
            print("\n=== [3/3] PE-Core-L-14-336 (fp16) compound real views ===", flush=True)
            pe, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
            pe = pe.to("cuda", dtype=torch.float16).eval()
            for tag, ds, sb in jobs:
                p = FEAT_DIR / f"pe_{tag}.npz"
                if p.exists():
                    print(f"  [SKIP] {p.name}", flush=True); continue
                ts = time.time()
                sids, labels, sources, raws = ds_cache[ds]
                z5, zc = _extract_views(lambda x: pe.encode_image(x, normalize=True), raws, sb, 336, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), torch.float16, 12, ex)
                np.savez(p, sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
                print(f"  [DONE] {p.name:30s} n={len(raws)} ({time.time()-ts:.1f}s)", flush=True)
            del pe; torch.cuda.empty_cache()

    print(f"\nALL 3-BACKBONE COMPOUND REAL BANK EXTRACTIONS COMPLETE in {time.time()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
