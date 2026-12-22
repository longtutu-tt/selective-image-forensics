"""Fetch 1200 real + 1200 diverse multi-generator fake images from OpenFake/core train split (SHA-256 disjoint from all eval/cal sets)."""

from __future__ import annotations
import hashlib, io, json, os, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

DATA_DIR = Path(r"D:\research\vfm-risk-forensics\data")
OUT_P = DATA_DIR / "openfake_train_sub.parquet"


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _valid(b: bytes) -> bool:
    try:
        im = Image.open(io.BytesIO(b))
        im.load()
        return min(im.size) >= 128
    except Exception:
        return False


def main(n_per_class: int = 1000):
    if OUT_P.exists():
        print(f"[SKIP] {OUT_P.name}", flush=True)
        return

    forbidden: set[str] = set()
    for p in DATA_DIR.glob("*.parquet"):
        t = pq.read_table(p, columns=["raw_bytes"])
        for r in t["raw_bytes"].to_pylist():
            forbidden.add(_sha256(r))
    print(f"[DISJOINT GUARD] Loaded {len(forbidden)} hashes across all existing suites.", flush=True)

    rng = np.random.default_rng(20261221)
    hdr = {"User-Agent": "antigravity"}

    def get_page(offset: int, length: int = 100):
        url = f"https://datasets-server.huggingface.co/rows?dataset=ComplexDataLab/OpenFake&config=core&split=train&offset={offset}&length={length}"
        req = urllib.request.Request(url, headers=hdr)
        with urllib.request.urlopen(req, timeout=25) as r:
            return json.loads(r.read().decode("utf-8"))

    first = get_page(0, 5)
    total = int(first["num_rows_total"])
    offsets = np.linspace(0, total - 101, 60, dtype=int)
    rng.shuffle(offsets)

    cand_r, cand_f = [], []
    seen_u = set()
    for off in offsets:
        if len(cand_r) >= int(n_per_class * 1.25) and len(cand_f) >= int(n_per_class * 1.25):
            break
        try:
            page = get_page(int(off), 100)
        except Exception as e:
            print(f"  page {off} err: {e}", flush=True)
            continue
        for item in page.get("rows", []):
            row = item["row"]
            lbl = str(row.get("label", "")).lower().strip()
            src = str(row.get("model", "unknown"))
            u = (row.get("image") or {}).get("src")
            if not u or u in seen_u:
                continue
            seen_u.add(u)
            if lbl in ("0", "real"):
                cand_r.append((u, src))
            else:
                cand_f.append((u, src))

    rng.shuffle(cand_r)
    rng.shuffle(cand_f)
    print(f"[OpenFake/train] candidates real={len(cand_r)}, fake={len(cand_f)}; downloading...", flush=True)

    def dl(args):
        u, y, src = args
        try:
            raw = urllib.request.urlopen(urllib.request.Request(u, headers=hdr), timeout=20).read()
            if _valid(raw):
                return (y, src, raw, _sha256(raw))
        except Exception:
            return None
        return None

    rows = []
    for y_val, cands in [(0, cand_r[:int(n_per_class * 1.25)]), (1, cand_f[:int(n_per_class * 1.25)])]:
        got = 0
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(dl, (u, y_val, s)) for u, s in cands]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None and got < n_per_class:
                    yy, ss, raw, h = res
                    if h in forbidden:
                        continue
                    forbidden.add(h)
                    rows.append({
                        "sample_id": f"oftr_{yy}_{got:04d}",
                        "suite": "openfake_train_sub",
                        "label": yy,
                        "source": ss,
                        "raw_bytes": raw,
                    })
                    got += 1
        print(f"  y={y_val} collected={got}", flush=True)

    tbl = pa.table({
        "sample_id": [r["sample_id"] for r in rows],
        "suite": [r["suite"] for r in rows],
        "label": pa.array([int(r["label"]) for r in rows], type=pa.int8()),
        "source": [r["source"] for r in rows],
        "raw_bytes": pa.array([r["raw_bytes"] for r in rows], type=pa.binary()),
    })
    pq.write_table(tbl, OUT_P)
    print(f"[SAVED] {OUT_P.name} total={len(rows)} ({OUT_P.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main(n_per_class=1000)
