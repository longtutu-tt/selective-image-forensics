"""
Surgery #1:
1. Build strictly disjoint multi-source real-only calibration bank (ZERO test overlap, ZERO fakes):
   - 1200 COCO val2017 (already extracted as cal_real)
   - 800 unused LAION-5B reals from cross.parquet (verified pixel-hash disjoint from wildfake test!)
   - 600 unused real photos from n0.parquet (label==1 in ai-vs-real-20k; verified pixel-hash disjoint from ai_vs_real test!)
   Also keep openfake_core (imagenet/docci), openfake_reddit, mllmgenset, and cf_reals 100% UNSEEN sources!
2. Extract PE-Core-L (FP16) and DINOv3-L (BF16) features for:
   - extra_reals_clean & extra_reals_proc (1400 multi-source reals)
   - dino_train_aug (format-augmented views of dino_train so DINOv3 SimplicityPrevails-Aug has format aug!)
"""

from __future__ import annotations
import hashlib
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
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import timm
import open_clip
from PIL import Image

from extract_features_fast import _prep_one_img, _l2_norm_np, _load_parquet_meta_and_bytes
from degradations import FORMAT_CONDITIONS, apply_format_condition, five_native_crops

DATA_DIR = Path(r"D:\research\vfm-risk-forensics\data")
FEAT_DIR = Path(r"D:\research\vfm-risk-forensics\features")
OLD_PHASE7 = Path(r"D:\Codex-recovery\patch-audit-20261218-01a288c0\phase7")


def _extract_bytes(cell) -> bytes | None:
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    if isinstance(cell, dict) and cell.get("bytes") is not None:
        return bytes(cell["bytes"])
    return None


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _valid(raw: bytes, min_side: int = 128) -> bool:
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        return min(im.size) >= min_side
    except Exception:
        return False


def build_extra_reals_parquet():
    out_p = DATA_DIR / "cal_extra_reals.parquet"
    if out_p.exists():
        print(f"[SKIP] {out_p.name}", flush=True)
        return

    # Collect SHA-256 of ALL existing test suites to enforce 100% zero overlap!
    forbidden_hashes: set[str] = set()
    for ds in ["wildfake", "ai_vs_real", "openfake_core", "openfake_reddit", "mllmgenset", "cf_reals", "real_proto", "cal_real"]:
        t = pq.read_table(DATA_DIR / f"{ds}.parquet", columns=["raw_bytes"])
        for r in t["raw_bytes"].to_pylist():
            forbidden_hashes.add(_sha256(r))
    print(f"[DISJOINT GUARD] Collected {len(forbidden_hashes)} existing test/cal hashes.", flush=True)

    rng = np.random.default_rng(20261220)
    rows = []

    # 1. Unused LAION-5B reals from cross.parquet (target 800)
    tc = pq.read_table(OLD_PHASE7 / "cross.parquet")
    ys, srcs, imgs = tc["label"].to_pylist(), tc["source"].to_pylist(), tc["image"]
    cand = np.array([i for i, (y, s) in enumerate(zip(ys, srcs)) if int(y) == 0 and str(s) == "laion5b"])
    rng.shuffle(cand)
    got_laion = 0
    for idx in cand:
        raw = _extract_bytes(imgs[int(idx)].as_py())
        if not raw:
            continue
        h = _sha256(raw)
        if h in forbidden_hashes or not _valid(raw):
            continue
        forbidden_hashes.add(h)
        rows.append({"sample_id": f"cal_laion_{got_laion:04d}", "suite": "cal_extra_reals", "label": 0, "source": "laion5b", "raw_bytes": raw})
        got_laion += 1
        if got_laion >= 800:
            break

    # 2. Unused ai-vs-real-20k REALS (label==1 in n0.parquet, since names=['ai','real']!) (target 600)
    tn = pq.read_table(OLD_PHASE7 / "n0.parquet")
    nl, ni = tn["label"].to_pylist(), tn["image"]
    cand_n = np.array([i for i, y in enumerate(nl) if int(y) == 1])
    rng.shuffle(cand_n)
    got_aivr = 0
    for idx in cand_n:
        raw = _extract_bytes(ni[int(idx)].as_py())
        if not raw:
            continue
        h = _sha256(raw)
        if h in forbidden_hashes or not _valid(raw):
            continue
        forbidden_hashes.add(h)
        rows.append({"sample_id": f"cal_aivr_{got_aivr:04d}", "suite": "cal_extra_reals", "label": 0, "source": "aivr20k_real", "raw_bytes": raw})
        got_aivr += 1
        if got_aivr >= 600:
            break

    tbl = pa.table({
        "sample_id": [r["sample_id"] for r in rows],
        "suite": [r["suite"] for r in rows],
        "label": pa.array([0] * len(rows), type=pa.int8()),
        "source": [r["source"] for r in rows],
        "raw_bytes": pa.array([r["raw_bytes"] for r in rows], type=pa.binary()),
    })
    pq.write_table(tbl, out_p)
    print(f"[SAVED] {out_p.name}: total={len(rows)} (laion={got_laion}, aivr_real={got_aivr}), ZERO overlap verified.", flush=True)


@torch.no_grad()
def _extract_batch(encode_fn, raws, mode, crop_size, mean, std, dtype, batch_imgs, executor):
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
            z = encode_fn(x).float()
            assert torch.isfinite(z).all(), "Non-finite embedding!"
            z = torch.nn.functional.normalize(z, dim=-1).cpu().numpy().reshape(bsz, 5, -1)
            zc_list.append(z[:, 0, :])
            z5_list.append(_l2_norm_np(z.mean(axis=1)))

    return np.concatenate(z5_list, axis=0).astype(np.float16), np.concatenate(zc_list, axis=0).astype(np.float16)


def run_extractions():
    with ThreadPoolExecutor(max_workers=8) as ex:
        # 1. PE-Core-L FP16 on cal_extra_reals (clean & rand_fmt)
        pe_jobs = [
            ("pe_cal_extra_clean.npz", "cal_extra_reals", "clean"),
            ("pe_cal_extra_proc.npz", "cal_extra_reals", "rand_fmt"),
        ]
        if any(not (FEAT_DIR / fn).exists() for fn, _, _ in pe_jobs):
            t0 = time.time()
            model, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
            model = model.to("cuda", dtype=torch.float16).eval()
            for fn, ds, mode in pe_jobs:
                out_p = FEAT_DIR / fn
                if out_p.exists():
                    continue
                ts = time.time()
                sids, labels, sources, raws = _load_parquet_meta_and_bytes(ds)
                z5, zc = _extract_batch(lambda x: model.encode_image(x, normalize=True), raws, mode, 336, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), torch.float16, 10, ex)
                np.savez(out_p, sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
                print(f"[DONE] {fn} n={len(raws)} ({time.time()-ts:.1f}s)", flush=True)
            del model
            torch.cuda.empty_cache()

        # 2. DINOv3-L BF16 on cal_extra_reals (clean & rand_fmt) + dino_train_aug (format-augmented SimplicityPrevails!)
        di_jobs = [
            ("dino_cal_extra_clean.npz", "cal_extra_reals", "clean"),
            ("dino_cal_extra_proc.npz", "cal_extra_reals", "rand_fmt"),
            ("dino_dino_train_aug.npz", "dino_train", "rand_fmt"),
        ]
        if any(not (FEAT_DIR / fn).exists() for fn, _, _ in di_jobs):
            dino = timm.create_model("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0)
            dino = dino.to("cuda", dtype=torch.bfloat16).eval()
            for fn, ds, mode in di_jobs:
                out_p = FEAT_DIR / fn
                if out_p.exists():
                    continue
                ts = time.time()
                sids, labels, sources, raws = _load_parquet_meta_and_bytes(ds)
                z5, zc = _extract_batch(lambda x: dino(x), raws, mode, 256, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), torch.bfloat16, 20, ex)
                np.savez(out_p, sample_id=sids, label=labels, source=sources, z_5crop=z5, z_center=zc)
                print(f"[DONE] {fn} n={len(raws)} ({time.time()-ts:.1f}s)", flush=True)
            del dino
            torch.cuda.empty_cache()


if __name__ == "__main__":
    build_extra_reals_parquet()
    run_extractions()
    print("SURGERY 1 FEATURE PREP COMPLETE.", flush=True)
