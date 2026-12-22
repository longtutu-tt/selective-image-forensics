"""
Step 2A: Extract expanded 2,000-image MLLMGenSet-Large (clean, 6-step chain, and 100% matched-768 lossless)
plus scale-capped OpenFake-Reddit (max short side 1024) across PE-Core-L, SigLIP2-L-384, and DINOv3-L.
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

from degradations import apply_compound_chain, resize_short_side, five_native_crops
from extract_features_fast import _load_parquet_meta_and_bytes, _l2_norm_np

FEAT_DIR = Path(r"D:\research\vfm-risk-forensics\features")


def _prep_special(args):
    raw, mode, idx, crop_size = args
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if mode == "clean":
        pass
    elif mode == "chain":
        im = apply_compound_chain(im, seed=99000 + idx)
    elif mode == "matched768":
        im = resize_short_side(im, 768, resample=Image.Resampling.BICUBIC)
    elif mode == "cap1024":
        if min(im.size) > 1024:
            im = resize_short_side(im, 1024, resample=Image.Resampling.BICUBIC)
    else:
        raise ValueError(mode)
    crops = five_native_crops(im, crop_size)
    return np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)


@torch.no_grad()
def _extract(enc_fn, raws, mode, crop_size, mean, std, dtype, batch_imgs, executor):
    n = len(raws)
    mean_t = torch.tensor(mean, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    chunks = [(s, min(n, s + batch_imgs)) for s in range(0, n, batch_imgs)]
    z5_list, zc_list = [], []

    def prep_chunk(s, e):
        res = list(executor.map(_prep_special, [(raws[i], mode, i, crop_size) for i in range(s, e)]))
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
            assert torch.isfinite(z).all()
            z = torch.nn.functional.normalize(z, dim=-1).cpu().numpy().reshape(bsz, 5, -1)
            zc_list.append(z[:, 0, :])
            z5_list.append(_l2_norm_np(z.mean(axis=1)))
    return np.concatenate(z5_list, axis=0).astype(np.float16), np.concatenate(zc_list, axis=0).astype(np.float16)


def main():
    jobs = [
        ("mllml_clean", "mllmgenset_large", "clean"),
        ("mllml_chain", "mllmgenset_large", "chain"),
        ("mllml_matched768", "mllmgenset_large", "matched768"),
        ("openfake_reddit_cap1024", "openfake_reddit", "cap1024"),
    ]
    ds_cache = {ds: _load_parquet_meta_and_bytes(ds) for ds in ["mllmgenset_large", "openfake_reddit"]}

    with ThreadPoolExecutor(max_workers=8) as ex:
        # 1. DINOv3-L (bf16)
        if any(not (FEAT_DIR / f"dino_{t}.npz").exists() for t, _, _ in jobs):
            print("\n=== DINOv3-L (bf16): MLLMGenSet-Large + Reddit-Cap1024 ===", flush=True)
            dino = timm.create_model("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0).to("cuda", dtype=torch.bfloat16).eval()
            for tag, ds, mode in jobs:
                p = FEAT_DIR / f"dino_{tag}.npz"
                if p.exists(): continue
                ts = time.time()
                sids, labels, sources, raws = ds_cache[ds]
                z5, zc = _extract(lambda x: dino(x), raws, mode, 256, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), torch.bfloat16, 20, ex)
                np.savez(p, sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
                print(f"  [DONE] {p.name:36s} n={len(raws)} ({time.time()-ts:.1f}s)", flush=True)
            del dino; torch.cuda.empty_cache()

        # 2. SigLIP2-L-384 (bf16)
        if any(not (FEAT_DIR / f"siglip2_{t}.npz").exists() for t, _, _ in jobs):
            print("\n=== SigLIP2-L-384 (bf16): MLLMGenSet-Large + Reddit-Cap1024 ===", flush=True)
            sig, _, _ = open_clip.create_model_and_transforms(r"local-dir:D:\research\cache\siglip2_l_384")
            sig = sig.to("cuda", dtype=torch.bfloat16).eval()
            for tag, ds, mode in jobs:
                p = FEAT_DIR / f"siglip2_{tag}.npz"
                if p.exists(): continue
                ts = time.time()
                sids, labels, sources, raws = ds_cache[ds]
                z5, zc = _extract(lambda x: sig.encode_image(x, normalize=True), raws, mode, 384, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), torch.bfloat16, 10, ex)
                np.savez(p, sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
                print(f"  [DONE] {p.name:36s} n={len(raws)} ({time.time()-ts:.1f}s)", flush=True)
            del sig; torch.cuda.empty_cache()

        # 3. PE-Core-L (fp16)
        if any(not (FEAT_DIR / f"pe_{t}.npz").exists() for t, _, _ in jobs):
            print("\n=== PE-Core-L (fp16): MLLMGenSet-Large + Reddit-Cap1024 ===", flush=True)
            pe, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
            pe = pe.to("cuda", dtype=torch.float16).eval()
            for tag, ds, mode in jobs:
                p = FEAT_DIR / f"pe_{tag}.npz"
                if p.exists(): continue
                ts = time.time()
                sids, labels, sources, raws = ds_cache[ds]
                z5, zc = _extract(lambda x: pe.encode_image(x, normalize=True), raws, mode, 336, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), torch.float16, 12, ex)
                np.savez(p, sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
                print(f"  [DONE] {p.name:36s} n={len(raws)} ({time.time()-ts:.1f}s)", flush=True)
            del pe; torch.cuda.empty_cache()

    print("STEP 2A EXTRACTION COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
