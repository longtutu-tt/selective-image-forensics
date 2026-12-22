"""Re-extract DINOv3-ViT-L/16 in bfloat16 (fixes FP16 overflow in DINOv3 RoPE/LayerNorm)."""

from __future__ import annotations
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")

import numpy as np
import torch
import timm
from PIL import Image
import io

from extract_features_fast import _load_parquet_meta_and_bytes, _prep_one_img, _l2_norm_np
from degradations import FORMAT_CONDITIONS, apply_format_condition, five_native_crops

FEAT_DIR = Path(r"D:\research\vfm-risk-forensics\features")


@torch.no_grad()
def run():
    t0 = time.time()
    dino = timm.create_model("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0)
    dino = dino.to("cuda", dtype=torch.bfloat16).eval()

    # Immediate NaN guard check
    chk = dino(torch.randn(2, 3, 256, 256, device="cuda", dtype=torch.bfloat16))
    assert torch.isfinite(chk).all(), "DINOv3 bf16 still has non-finite values!"
    print(f"DINOv3-L bf16 sanity OK: norm={chk.float().norm(dim=-1).tolist()}", flush=True)

    mean_t = torch.tensor((0.485, 0.456, 0.406), device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.229, 0.224, 0.225), device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)

    def enc_tensor(arr_uint8: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(arr_uint8).to("cuda", non_blocking=True)
        x = x.permute(0, 3, 1, 2).to(torch.bfloat16).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        z = dino(x).float()
        assert torch.isfinite(z).all(), "Non-finite DINOv3 output!"
        z = torch.nn.functional.normalize(z, dim=-1)
        return z.cpu().numpy()

    with ThreadPoolExecutor(max_workers=8) as executor:
        # 1. Proto grid
        _, _, _, raws = _load_parquet_meta_and_bytes("real_proto")
        pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in raws[:80]]
        n_cond = len(FORMAT_CONDITIONS)
        out_arr = np.zeros((80, n_cond, 1024), dtype=np.float32)

        def _prep_c(args):
            im, sz, codec, q = args
            crops = five_native_crops(apply_format_condition(im, sz, codec, q), 256)
            return np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)

        for ci, (cname, sz, codec, q) in enumerate(FORMAT_CONDITIONS):
            arr_all = list(executor.map(_prep_c, [(pils[i], sz, codec, q) for i in range(80)]))
            z5_list = []
            for start in range(0, 80, 20):
                end = min(80, start + 20)
                feats = enc_tensor(np.concatenate(arr_all[start:end], axis=0)).reshape(end - start, 5, -1)
                z5_list.append(_l2_norm_np(feats.mean(axis=1)))
            out_arr[:, ci, :] = np.concatenate(z5_list, axis=0)
            if (ci + 1) % 7 == 0 or ci == n_cond - 1:
                print(f"  proto grid {ci+1:2d}/{n_cond} ({cname})", flush=True)
        np.savez(FEAT_DIR / "dino_proto_fmt.npz", z_grid=out_arr.astype(np.float16), cond_names=np.array([c[0] for c in FORMAT_CONDITIONS]))
        print(f"Saved dino_proto_fmt.npz ({time.time()-t0:.1f}s)", flush=True)

        # 2. All suites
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
            ts = time.time()
            sids, labels, sources, raws = _load_parquet_meta_and_bytes(ds_name)
            n = len(raws)
            z5_list, zc_list = [], []
            chunks = [(s, min(n, s + 20)) for s in range(0, n, 20)]

            def prep_chunk(s, e):
                res = list(executor.map(_prep_one_img, [(raws[i], mode, i, 256, False) for i in range(s, e)]))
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
                    feats = enc_tensor(arr).reshape(bsz, 5, -1)
                    zc_list.append(feats[:, 0, :])
                    z5_list.append(_l2_norm_np(feats.mean(axis=1)))

            z5 = np.concatenate(z5_list, axis=0).astype(np.float16)
            zc = np.concatenate(zc_list, axis=0).astype(np.float16)
            assert np.isfinite(z5).all() and np.isfinite(zc).all()
            np.savez(FEAT_DIR / f"dino_{tag}.npz", sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
            print(f"  [DONE] dino_{tag}.npz n={n:4d} ({time.time()-ts:.1f}s)", flush=True)

    print(f"ALL DINOv3-L bf16 extraction finished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    run()
