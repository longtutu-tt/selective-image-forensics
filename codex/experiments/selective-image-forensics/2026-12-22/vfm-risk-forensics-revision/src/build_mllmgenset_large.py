"""
Step 2 Dataset Builder: Expanded 2026 MLLM Evaluation Suite (mllmgenset_large.parquet).
Collects 1,000 Real photos (oversampling Real PNGs to >= 400 so codec-matched PNG-ONLY has >= 400 reals!)
and 1,000 Fake images (exact 250 each from FLUX.2, GPT Image 2, Nano Banana 2, Qwen Image 2.1).
Uses direct HTTPS resolve URLs (bypassing slow Xet), verifies exact raw bytes, preserves original codec,
and enforces strict SHA-256 disjointness from all calibration and training splits.
"""

from __future__ import annotations
import hashlib
import io
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import HfApi

DATA_DIR = Path(r"D:\research\vfm-risk-forensics\data")
OUT_P = DATA_DIR / "mllmgenset_large.parquet"
REPO = "zr-zhang/MLLM-Generated-Image-Detection-Dataset"
BASE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/main"


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _inspect_valid(raw: bytes, min_side: int = 128):
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        w, h = im.size
        if min(w, h) < min_side:
            return None
        return w, h, str(im.format)
    except Exception:
        return None


def main():
    if OUT_P.exists():
        print(f"[SKIP] {OUT_P} already exists.")
        return

    t0 = time.time()
    # Collect forbidden hashes from ALL calibration & train sets
    forbidden: set[str] = set()
    for ds in ["real_proto", "cal_real", "cal_extra_reals", "dino_train", "openfake_train_sub", "cf_reals"]:
        p = DATA_DIR / f"{ds}.parquet"
        if p.exists():
            tb = pq.read_table(p, columns=["raw_bytes"])
            for r in tb["raw_bytes"].to_pylist():
                forbidden.add(_sha256(r))
    print(f"[DISJOINT GUARD] Loaded {len(forbidden)} forbidden cal/train hashes.", flush=True)

    api = HfApi()
    info = api.dataset_info(REPO)
    all_files = [
        s.rfilename for s in info.siblings
        if s.rfilename.startswith("images/") and s.rfilename.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
    ]

    rng = np.random.default_rng(20261220)
    real_pngs = [f for f in all_files if f.startswith("images/Real/") and f.lower().endswith(".png")]
    real_jpgs = [f for f in all_files if f.startswith("images/Real/") and f.lower().endswith((".jpg", ".jpeg"))]
    rng.shuffle(real_pngs)
    rng.shuffle(real_jpgs)

    fake_models = ["FLUX.2", "GPT Image 2", "Nano Banana 2", "Qwen Image 2.1"]
    fake_pools = {}
    for fm in fake_models:
        pool = [f for f in all_files if f.startswith(f"images/{fm}/") and f.lower().endswith(".png")]
        rng.shuffle(pool)
        fake_pools[fm] = pool

    # Candidates with ~15% buffer for rare failed fetches / tiny images
    # Target: 450 real PNGs + 550 real JPGs = 1,000 reals; 250 x 4 = 1,000 fakes
    def dl_batch(items: list[tuple[str, int, str]], target_n: int, tag: str) -> list[dict]:
        rows = []
        seen_h = set(forbidden)

        def fetch_one(it):
            rf, y, src = it
            url = f"{BASE_URL}/{urllib.parse.quote(rf, safe='/')}"
            for _ in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=25) as r:
                        raw = r.read()
                    meta = _inspect_valid(raw, min_side=128)
                    if meta is not None:
                        return (rf, y, src, raw, meta)
                    return None
                except Exception:
                    time.sleep(0.5)
            return None

        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(fetch_one, it) for it in items]
            for fut in as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                rf, y, src, raw, (w, h, fmt) = res
                hh = _sha256(raw)
                if hh in seen_h:
                    continue
                seen_h.add(hh)
                rows.append({
                    "sample_id": f"mllml_{tag}_{len(rows):04d}",
                    "suite": "mllmgenset_large",
                    "label": y,
                    "source": src,
                    "width": w,
                    "height": h,
                    "codec": fmt,
                    "raw_bytes": raw,
                })
                if len(rows) >= target_n:
                    break
        print(f"  [{tag:16s}] collected {len(rows):4d}/{target_n} ({time.time()-t0:.1f}s)", flush=True)
        return rows

    all_rows = []
    # 1. 450 Real PNGs
    cand_rpng = [(f, 0, f"Real/{f.split('/')[2]}") for f in real_pngs[:540]]
    all_rows.extend(dl_batch(cand_rpng, 450, "real_png"))
    # 2. 550 Real JPGs
    cand_rjpg = [(f, 0, f"Real/{f.split('/')[2]}") for f in real_jpgs[:650]]
    all_rows.extend(dl_batch(cand_rjpg, 550, "real_jpg"))
    # 3. 250 each of 4 frontier 2026 MLLM generators
    for fm in fake_models:
        short = fm.lower().replace(" ", "_").replace(".", "")
        cand_f = [(f, 1, f"{fm}/{f.split('/')[2]}") for f in fake_pools[fm][:310]]
        all_rows.extend(dl_batch(cand_f, 250, short))

    # Print resolution & codec breakdown
    n_r = sum(1 for r in all_rows if r["label"] == 0)
    n_f = sum(1 for r in all_rows if r["label"] == 1)
    r_png = sum(1 for r in all_rows if r["label"] == 0 and r["codec"] == "PNG")
    r_hi = sum(1 for r in all_rows if r["label"] == 0 and min(r["width"], r["height"]) >= 700)
    f_hi = sum(1 for r in all_rows if r["label"] == 1 and min(r["width"], r["height"]) >= 700)
    print(f"\n[SUMMARY] total={len(all_rows)} (real={n_r}, fake={n_f}) | Real PNG={r_png} | min_side>=700: real={r_hi}, fake={f_hi}", flush=True)

    tbl = pa.table({
        "sample_id": [r["sample_id"] for r in all_rows],
        "suite": [r["suite"] for r in all_rows],
        "label": pa.array([r["label"] for r in all_rows], type=pa.int8()),
        "source": [r["source"] for r in all_rows],
        "raw_bytes": pa.array([r["raw_bytes"] for r in all_rows], type=pa.binary()),
    })
    pq.write_table(tbl, OUT_P)
    print(f"[SAVED] {OUT_P} ({OUT_P.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
