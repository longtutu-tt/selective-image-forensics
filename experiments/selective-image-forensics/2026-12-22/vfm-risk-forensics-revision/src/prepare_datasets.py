r"""
Assemble zero-leakage 2026 diagnostic dataset suites on D:\research\vfm-risk-forensics\data.
Stores raw image bytes (exact original encoding preserved, ZERO accidental re-compression).
"""

from __future__ import annotations
import io
import os
import json
import urllib.request
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download

os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

OUT_DIR = Path(r"D:\research\vfm-risk-forensics\data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OLD_PHASE7 = Path(r"D:\Codex-recovery\patch-audit-20261218-01a288c0\phase7")
OLD_PHASE8 = Path(r"D:\Codex-recovery\patch-audit-20261218-01a288c0\phase8")

SEED = 20261219


def _valid_image_bytes(raw: bytes, min_side: int = 128) -> bool:
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        w, h = im.size
        return min(w, h) >= min_side
    except Exception:
        return False


def _extract_bytes(cell) -> bytes | None:
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    if isinstance(cell, dict) and cell.get("bytes") is not None:
        return bytes(cell["bytes"])
    return None


def _save_records(name: str, rows: list[dict]) -> Path:
    path = OUT_DIR / f"{name}.parquet"
    tbl = pa.table({
        "sample_id": [r["sample_id"] for r in rows],
        "suite": [r["suite"] for r in rows],
        "label": pa.array([int(r["label"]) for r in rows], type=pa.int8()),
        "source": [str(r["source"]) for r in rows],
        "raw_bytes": pa.array([r["raw_bytes"] for r in rows], type=pa.binary()),
    })
    pq.write_table(tbl, path)
    n0 = sum(1 for r in rows if r["label"] == 0)
    n1 = sum(1 for r in rows if r["label"] == 1)
    mb = path.stat().st_size / 1e6
    print(f"[SAVED] {path.name:28s} total={len(rows):4d} (real={n0:4d}, fake={n1:4d}) {mb:6.1f} MB", flush=True)
    return path


def build_coco_splits():
    """
    Strictly disjoint COCO val2017 splits:
      - real_proto (150 real): for See format prototypes
      - cal_real (1200 real): for real-only calibration (ZERO fakes)
      - dino_train (1000 real + 1000 DDA-COCO SD2.1/SD-VAE-ft-mse fakes from disjoint scenes)
      - cf_reals (400 real): for non-edited counterfactual stress tests
    """
    rng = np.random.default_rng(SEED)
    zf_real = zipfile.ZipFile(OLD_PHASE8 / "val2017.zip")
    zf_dda = zipfile.ZipFile(OLD_PHASE8 / "DDA-COCO.zip")
    dda_set = set(zf_dda.namelist())

    jpgs = sorted(p for p in zf_real.namelist() if p.endswith(".jpg"))
    rng.shuffle(jpgs)

    # Filter valid images with short side >= 256
    valid = []
    for p in jpgs:
        raw = zf_real.read(p)
        if _valid_image_bytes(raw, min_side=256):
            valid.append((p, raw))
        if len(valid) >= 3200:
            break
    print(f"[COCO] Collected {len(valid)} valid val2017 images (short_side>=256)", flush=True)

    # Split disjointly
    proto_items = valid[:150]
    cal_items = valid[150:1350]       # 1200 real calibration
    cf_items = valid[1350:1750]       # 400 real counterfactual test
    train_pool = valid[1750:]         # remaining >= 1450 for DINOv3 linear head training

    _save_records("real_proto", [
        {"sample_id": f"coco_proto_{i:04d}", "suite": "real_proto", "label": 0, "source": Path(p).stem, "raw_bytes": raw}
        for i, (p, raw) in enumerate(proto_items)
    ])
    _save_records("cal_real", [
        {"sample_id": f"coco_cal_{i:04d}", "suite": "cal_real", "label": 0, "source": Path(p).stem, "raw_bytes": raw}
        for i, (p, raw) in enumerate(cal_items)
    ])
    _save_records("cf_reals", [
        {"sample_id": f"coco_cf_{i:04d}", "suite": "cf_reals", "label": 0, "source": Path(p).stem, "raw_bytes": raw}
        for i, (p, raw) in enumerate(cf_items)
    ])

    # Build DINOv3 SimplicityPrevails linear-probe training set (standard SD2.1 + SD-VAE, strictly disjoint from all test suites)
    train_rows = []
    real_count = 0
    fake_count = 0
    for i, (p, raw) in enumerate(train_pool):
        if real_count < 1000:
            train_rows.append({
                "sample_id": f"dtrain_r_{real_count:04d}", "suite": "dino_train", "label": 0,
                "source": "coco_val2017", "raw_bytes": raw,
            })
            real_count += 1
        if fake_count < 1000:
            gen = "stable-diffusion-2-1" if (fake_count % 2 == 0) else "sd-vae-ft-mse"
            fp = f"DDA-COCO/{gen}/{p}"
            if fp in dda_set:
                fraw = zf_dda.read(fp)
                if _valid_image_bytes(fraw, min_side=256):
                    train_rows.append({
                        "sample_id": f"dtrain_f_{fake_count:04d}", "suite": "dino_train", "label": 1,
                        "source": gen, "raw_bytes": fraw,
                    })
                    fake_count += 1
        if real_count >= 1000 and fake_count >= 1000:
            break
    _save_records("dino_train", train_rows)


def build_local_wildfake_and_aivr():
    rng = np.random.default_rng(SEED + 1)

    # 1. WildFake from local cross.parquet (500 real laion5b + 500 fakes across 4 generators)
    t = pq.read_table(OLD_PHASE7 / "cross.parquet")
    labels = t["label"].to_pylist()
    sources = t["source"].to_pylist()
    imgs = t["image"]

    by_key: dict[tuple[int, str], list[int]] = {}
    for idx, (y, s) in enumerate(zip(labels, sources)):
        by_key.setdefault((int(y), str(s)), []).append(idx)

    wf_rows = []
    # 500 reals
    r_idxs = np.array(by_key[(0, "laion5b")])
    rng.shuffle(r_idxs)
    for idx in r_idxs:
        raw = _extract_bytes(imgs[int(idx)].as_py())
        if raw and _valid_image_bytes(raw, min_side=128):
            wf_rows.append({"sample_id": f"wf_r_{len(wf_rows):04d}", "suite": "wildfake", "label": 0, "source": "laion5b", "raw_bytes": raw})
        if len(wf_rows) >= 500:
            break

    # 125 per generator x 4 = 500 fakes
    for gen in ["sdxl", "dalle3", "midjourney_v5", "gigagan"]:
        f_idxs = np.array(by_key[(1, gen)])
        rng.shuffle(f_idxs)
        cnt = 0
        for idx in f_idxs:
            raw = _extract_bytes(imgs[int(idx)].as_py())
            if raw and _valid_image_bytes(raw, min_side=128):
                wf_rows.append({"sample_id": f"wf_{gen}_{cnt:04d}", "suite": "wildfake", "label": 1, "source": gen, "raw_bytes": raw})
                cnt += 1
            if cnt >= 125:
                break
    _save_records("wildfake", wf_rows)

    # 2. External ai-vs-real-20k from local n0.parquet (400 real + 400 fake)
    tn = pq.read_table(OLD_PHASE7 / "n0.parquet")
    nl = tn["label"].to_pylist()
    ni = tn["image"]
    aivr_rows = []
    for y_target in [0, 1]:
        idxs = np.array([i for i, y in enumerate(nl) if int(y) == y_target])
        rng.shuffle(idxs)
        cnt = 0
        for idx in idxs:
            raw = _extract_bytes(ni[int(idx)].as_py())
            if raw and _valid_image_bytes(raw, min_side=128):
                aivr_rows.append({
                    "sample_id": f"aivr_{y_target}_{cnt:04d}", "suite": "ai_vs_real",
                    "label": y_target, "source": "real" if y_target == 0 else "fake", "raw_bytes": raw,
                })
                cnt += 1
            if cnt >= 400:
                break
    _save_records("ai_vs_real", aivr_rows)


def _fetch_openfake_via_api(config: str, suite_name: str, n_per_class: int, seed_off: int):
    """Fetch balanced full-res OpenFake samples via HuggingFace datasets-server rows API (avoids 5GB parquet shards)."""
    out_p = OUT_DIR / f"{suite_name}.parquet"
    if out_p.exists():
        print(f"[SKIP] {out_p.name}", flush=True)
        return
    rng = np.random.default_rng(SEED + seed_off)
    hdr = {"User-Agent": "antigravity"}

    def get_page(offset: int, length: int = 100) -> dict:
        url = f"https://datasets-server.huggingface.co/rows?dataset=ComplexDataLab/OpenFake&config={config}&split=test&offset={offset}&length={length}"
        req = urllib.request.Request(url, headers=hdr)
        with urllib.request.urlopen(req, timeout=25) as r:
            return json.loads(r.read().decode("utf-8"))

    first = get_page(0, 5)
    total = int(first["num_rows_total"])
    print(f"[OpenFake/{config}] total_rows={total}, scanning spaced pages...", flush=True)

    # Probe 36 evenly spaced pages of 100 rows each across the full split to guarantee both classes
    offsets = np.linspace(0, max(0, total - 101), 36, dtype=int)
    rng.shuffle(offsets)

    cand_real: list[tuple[str, str]] = []
    cand_fake: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    for off in offsets:
        if len(cand_real) >= int(n_per_class * 1.25) and len(cand_fake) >= int(n_per_class * 1.25):
            break
        try:
            page = get_page(int(off), 100)
        except Exception as e:
            print(f"  page off={off} err: {e}", flush=True)
            continue
        for item in page.get("rows", []):
            row = item["row"]
            lbl = str(row.get("label", "")).lower().strip()
            src = str(row.get("model", "unknown"))
            im_meta = row.get("image") or {}
            src_url = im_meta.get("src")
            if not src_url or src_url in seen_urls:
                continue
            seen_urls.add(src_url)
            if lbl in ("0", "real"):
                cand_real.append((src_url, src))
            else:
                cand_fake.append((src_url, src))

    rng.shuffle(cand_real)
    rng.shuffle(cand_fake)
    print(f"[OpenFake/{config}] candidates real={len(cand_real)}, fake={len(cand_fake)}; downloading full-res images...", flush=True)

    def dl_one(args):
        url, y, src = args
        try:
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read()
            if _valid_image_bytes(raw, min_side=128):
                return (y, src, raw)
        except Exception:
            return None
        return None

    rows = []
    for y_val, cands in [(0, cand_real[:int(n_per_class * 1.25)]), (1, cand_fake[:int(n_per_class * 1.25)])]:
        got = 0
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(dl_one, (u, y_val, s)) for u, s in cands]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None and got < n_per_class:
                    yy, ss, raw = res
                    rows.append({
                        "sample_id": f"{suite_name}_{yy}_{got:04d}",
                        "suite": suite_name,
                        "label": yy,
                        "source": ss,
                        "raw_bytes": raw,
                    })
                    got += 1
        print(f"  [OpenFake/{config}] y={y_val} collected={got}", flush=True)
    _save_records(suite_name, rows)


def build_mllmgenset(n_real: int = 360, n_fake: int = 360):
    """
    Sample MLLMGenSet (GPT Image 2, Nano Banana 2, FLUX.2, Qwen Image 2.1 vs Real)
    balanced across Hybrid/Structure/Texture categories.
    """
    rng = np.random.default_rng(SEED + 77)
    api = HfApi()
    info = api.dataset_info("zr-zhang/MLLM-Generated-Image-Detection-Dataset")
    all_files = [
        s.rfilename for s in info.siblings
        if s.rfilename.startswith("images/") and s.rfilename.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
    ]

    # Group by (model_folder, category_folder)
    groups: dict[tuple[str, str], list[str]] = {}
    for f in all_files:
        parts = f.split("/")
        if len(parts) >= 4:
            groups.setdefault((parts[1], parts[2]), []).append(f)

    models_avail = sorted(set(k[0] for k in groups))
    cats_avail = sorted(set(k[1] for k in groups))
    print(f"[MLLMGenSet] models={models_avail}, cats={cats_avail}", flush=True)

    real_models = [m for m in models_avail if m.lower() == "real"]
    fake_models = [m for m in models_avail if m.lower() != "real"]
    assert real_models, f"No Real folder found in {models_avail}"
    real_m = real_models[0]

    selected: list[tuple[str, int, str]] = []
    # Reals: balanced across categories
    per_real_cat = max(1, n_real // len(cats_avail))
    for cat in cats_avail:
        pool = list(groups.get((real_m, cat), []))
        rng.shuffle(pool)
        for f in pool[:per_real_cat]:
            selected.append((f, 0, f"Real/{cat}"))

    # Fakes: balanced across fake models & categories
    per_cell = max(1, n_fake // (len(fake_models) * len(cats_avail)))
    for fm in fake_models:
        for cat in cats_avail:
            pool = list(groups.get((fm, cat), []))
            rng.shuffle(pool)
            for f in pool[:per_cell]:
                selected.append((f, 1, f"{fm}/{cat}"))

    print(f"[MLLMGenSet] Downloading {len(selected)} sampled images via 10 threads...", flush=True)

    def _fetch(item):
        rf, y, src = item
        try:
            lp = hf_hub_download("zr-zhang/MLLM-Generated-Image-Detection-Dataset", rf, repo_type="dataset")
            raw = Path(lp).read_bytes()
            if _valid_image_bytes(raw, min_side=128):
                return (rf, y, src, raw)
        except Exception as e:
            return None
        return None

    rows = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch, it) for it in selected]
        for idx, fut in enumerate(as_completed(futs)):
            res = fut.result()
            if res is not None:
                rf, y, src, raw = res
                rows.append({
                    "sample_id": f"mllm_{y}_{len(rows):04d}",
                    "suite": "mllmgenset",
                    "label": y,
                    "source": src,
                    "raw_bytes": raw,
                })
    # Sort deterministically
    rows.sort(key=lambda r: (r["label"], r["source"], r["sample_id"]))
    _save_records("mllmgenset", rows)


if __name__ == "__main__":
    build_coco_splits()
    if not (OUT_DIR / "wildfake.parquet").exists() or not (OUT_DIR / "ai_vs_real.parquet").exists():
        build_local_wildfake_and_aivr()
    _fetch_openfake_via_api("core", "openfake_core", n_per_class=400, seed_off=10)
    _fetch_openfake_via_api("reddit", "openfake_reddit", n_per_class=400, seed_off=20)
    if not (OUT_DIR / "mllmgenset.parquet").exists():
        build_mllmgenset(n_real=360, n_fake=360)
    print("\nALL DATASET SUITES READY.", flush=True)
