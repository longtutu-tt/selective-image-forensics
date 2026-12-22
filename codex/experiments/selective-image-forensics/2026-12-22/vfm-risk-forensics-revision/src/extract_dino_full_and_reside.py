"""
Extract:
1. Full-strength DINOv3-ViT-L/16 (bf16) 5-crop features on OpenFake-Train (clean + format-augmented)
   for true 2026 SimplicityPrevails-Full baseline.
2. 4-layer intermediate embeddings (blocks [5, 11, 17, 23]) for BOTH DINOv3-L and PE-Core-L
   across train/cal/eval/CF suites for faithful ReSIDe (arXiv:2605.08574) comparison.
"""

from __future__ import annotations
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
import torch
import timm
import open_clip

from extract_features_fast import _load_parquet_meta_and_bytes, _prep_one_img, _l2_norm_np
from degradations import five_native_crops

FEAT_DIR = Path(r"D:\research\vfm-risk-forensics\features")
LAYERS = [5, 11, 17, 23]


def _prep_center_only(args):
    raw, mode, idx, crop_size = args
    arr5, _ = _prep_one_img((raw, mode, idx, crop_size, False))
    return arr5[0]  # [H, W, 3] uint8 center crop


@torch.no_grad()
def _extract_5crop(enc_fn, raws, mode, crop_size, mean, std, dtype, batch_imgs, executor):
    n = len(raws)
    mean_t = torch.tensor(mean, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    chunks = [(s, min(n, s + batch_imgs)) for s in range(0, n, batch_imgs)]
    z5_list, zc_list = [], []

    def prep_chunk(s, e):
        res = list(executor.map(_prep_one_img, [(raws[i], mode, i, crop_size, False) for i in range(s, e)]))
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
            x = torch.from_numpy(arr).to("cuda", non_blocking=True)
            x = x.permute(0, 3, 1, 2).to(dtype).div_(255.0)
            x.sub_(mean_t).div_(std_t)
            z = enc_fn(x).float()
            assert torch.isfinite(z).all()
            z = torch.nn.functional.normalize(z, dim=-1).cpu().numpy().reshape(bsz, 5, -1)
            zc_list.append(z[:, 0, :])
            z5_list.append(_l2_norm_np(z.mean(axis=1)))
    return np.concatenate(z5_list, axis=0).astype(np.float16), np.concatenate(zc_list, axis=0).astype(np.float16)


@torch.no_grad()
def _extract_layers_center(trunk_fn, raws, mode, crop_size, mean, std, dtype, batch_imgs, executor):
    """Returns [N, 4, D] float16 L2-normalized intermediate layer pooled embeddings."""
    n = len(raws)
    mean_t = torch.tensor(mean, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    chunks = [(s, min(n, s + batch_imgs)) for s in range(0, n, batch_imgs)]
    out_list = []

    def prep_chunk(s, e):
        arrs = list(executor.map(_prep_center_only, [(raws[i], mode, i, crop_size) for i in range(s, e)]))
        return np.stack(arrs, axis=0)  # [B, H, W, 3]

    with ThreadPoolExecutor(max_workers=2) as pre_ex:
        futs = [pre_ex.submit(prep_chunk, s, e) for s, e in chunks[:4]]
        next_c = 4
        for _ in range(len(chunks)):
            arr = futs.pop(0).result()
            if next_c < len(chunks):
                s, e = chunks[next_c]
                futs.append(pre_ex.submit(prep_chunk, s, e))
                next_c += 1
            x = torch.from_numpy(arr).to("cuda", non_blocking=True)
            x = x.permute(0, 3, 1, 2).to(dtype).div_(255.0)
            x.sub_(mean_t).div_(std_t)
            layer_feats = trunk_fn(x)  # [B, L, D] float32 normalized
            assert torch.isfinite(layer_feats).all()
            out_list.append(layer_feats.cpu().numpy())
    return np.concatenate(out_list, axis=0).astype(np.float16)


def main():
    reside_jobs = [
        ("openfake_train_sub", "openfake_train_sub", "clean"),
        ("cal_real", "cal_real", "clean"),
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

    with ThreadPoolExecutor(max_workers=8) as ex:
        # 1. DINOv3-ViT-L/16 (bf16)
        print("\n=== DINOv3-L (bf16): OpenFake-Train 5-crop + 4-Layer ReSIDe Intermediates ===", flush=True)
        dino = timm.create_model("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0).to("cuda", dtype=torch.bfloat16).eval()

        for fn, mode in [("dino_openfake_train_clean.npz", "clean"), ("dino_openfake_train_aug.npz", "rand_fmt")]:
            p = FEAT_DIR / fn
            if p.exists():
                print(f"  [SKIP] {fn}", flush=True)
                continue
            ts = time.time()
            sids, labels, sources, raws = _load_parquet_meta_and_bytes("openfake_train_sub")
            z5, zc = _extract_5crop(lambda x: dino(x), raws, mode, 256, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), torch.bfloat16, 20, ex)
            np.savez(p, sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
            print(f"  [DONE] {fn} n={len(raws)} ({time.time()-ts:.1f}s)", flush=True)

        def dino_layers(x: torch.Tensor) -> torch.Tensor:
            _, ints = dino.forward_intermediates(x, indices=LAYERS, return_prefix_tokens=True)
            vecs = []
            for feat_map, prefix in ints:
                # Combine spatial GAP + CLS token
                gap = feat_map.float().mean(dim=(-2, -1))
                cls = prefix[:, 0].float() if prefix.shape[1] > 0 else gap
                v = torch.nn.functional.normalize(0.5 * (gap + cls), dim=-1)
                vecs.append(v)
            return torch.stack(vecs, dim=1)  # [B, 4, D]

        for tag, ds, mode in reside_jobs:
            p = FEAT_DIR / f"dino_layers_{tag}.npz"
            if p.exists():
                continue
            ts = time.time()
            sids, labels, sources, raws = _load_parquet_meta_and_bytes(ds)
            lf = _extract_layers_center(dino_layers, raws, mode, 256, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), torch.bfloat16, 64, ex)
            np.savez(p, sample_id=sids, label=labels, source=sources, layers=lf)
            print(f"  [DONE] {p.name:36s} shape={lf.shape} ({time.time()-ts:.1f}s)", flush=True)

        del dino
        torch.cuda.empty_cache()

        # 2. PE-Core-L-14-336 (fp16) 4-Layer ReSIDe Intermediates
        print("\n=== PE-Core-L (fp16): 4-Layer ReSIDe Intermediates ===", flush=True)
        pe, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
        pe = pe.to("cuda", dtype=torch.float16).eval()

        def pe_layers(x: torch.Tensor) -> torch.Tensor:
            _, ints = pe.visual.trunk.forward_intermediates(x, indices=LAYERS, return_prefix_tokens=True)
            vecs = []
            for feat_map, prefix in ints:
                gap = feat_map.float().mean(dim=(-2, -1))
                cls = prefix[:, 0].float() if prefix.shape[1] > 0 else gap
                v = torch.nn.functional.normalize(0.5 * (gap + cls), dim=-1)
                vecs.append(v)
            return torch.stack(vecs, dim=1)

        for tag, ds, mode in reside_jobs:
            p = FEAT_DIR / f"pe_layers_{tag}.npz"
            if p.exists():
                continue
            ts = time.time()
            sids, labels, sources, raws = _load_parquet_meta_and_bytes(ds)
            lf = _extract_layers_center(pe_layers, raws, mode, 336, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), torch.float16, 32, ex)
            np.savez(p, sample_id=sids, label=labels, source=sources, layers=lf)
            print(f"  [DONE] {p.name:36s} shape={lf.shape} ({time.time()-ts:.1f}s)", flush=True)

        del pe
        torch.cuda.empty_cache()

    print("ALL FULL-DINO & RESIDE LAYER EXTRACTIONS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
