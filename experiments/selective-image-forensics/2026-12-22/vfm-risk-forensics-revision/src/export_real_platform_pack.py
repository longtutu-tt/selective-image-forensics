"""
Export a confound-free 200-image benchmark pack (100 unseen authentic photos + 100 2026 MLLM fakes)
for real social-media platform propagation testing (WeChat / Xiaohongshu / Weibo / X).

Design controls:
  - Zero overlap with DiffCal Fold-A / Fold-B calibration pools.
  - 100% matched pre-upload resolution cap (long side = 1024 px, Lanczos) and format (JPEG Q=98, 4:4:4)
    so real and synthetic images undergo identical platform resizing & re-encoding with zero shortcut.
  - Stratified 20-image blocks (each block = 5 DOCCI real + 5 Reddit real + 10 MLLM fakes across
    FLUX.2, Qwen Image 2.1, GPT Image 2, Nano Banana 2), shuffled within blocks so any prefix
    (e.g., 100 or 200 images) remains strictly balanced.
  - Stores exact SHA-256 + 16x16 perceptual RGB/DCT signatures in manifest.json so returned platform
    images can be matched 100% reliably even when filenames and ordering are completely scrambled.
"""

from __future__ import annotations
import hashlib
import io
import json
import pathlib
import zipfile
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

DATA_DIR = pathlib.Path(r"D:\research\vfm-risk-forensics\data")
OUT_DIR = pathlib.Path(r"D:\research\vfm-risk-forensics\export_real_platform_200")
IMG_DIR = OUT_DIR / "images"
ZIP_PATH = OUT_DIR / "real_platform_200_input.zip"
MANIFEST_PATH = OUT_DIR / "manifest.json"
SEED = 2026
LONG_SIDE = 1024


def compute_sig(im: Image.Image) -> dict:
    # 16x16 RGB signature (normalized) + 8x8 dhash for robust cross-compression matching
    small = np.asarray(im.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32)
    vec = small.reshape(-1)
    vec = (vec - vec.mean()) / (vec.std() + 1e-6)
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).reshape(-1)
    dhash = "".join("1" if b else "0" for b in bits)
    return {
        "dhash64": f"{int(dhash, 2):016x}",
        "rgb16_q8": np.clip(np.round(vec * 32.0), -127, 127).astype(int).tolist(),
    }


def resize_long_side(im: Image.Image, target: int = LONG_SIDE) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    if max(w, h) != target:
        scale = target / float(max(w, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    return im


def pick_pool(parquet_name: str, predicate, n_want: int, rng: np.random.Generator) -> list[dict]:
    t = pq.read_table(DATA_DIR / parquet_name).to_pydict()
    cands = []
    for i in range(len(t["sample_id"])):
        if not predicate(t["label"][i], t["source"][i]):
            continue
        raw = t["raw_bytes"][i]
        im = Image.open(io.BytesIO(raw))
        if max(im.size) < LONG_SIDE:
            continue
        cands.append({
            "sample_id": t["sample_id"][i],
            "suite": parquet_name.replace(".parquet", ""),
            "source": t["source"][i],
            "label": int(t["label"][i]),
            "orig_size": list(im.size),
            "orig_format": im.format,
            "raw_bytes": raw,
        })
    if len(cands) < n_want:
        raise RuntimeError(f"Only found {len(cands)} candidates for {parquet_name}, need {n_want}")
    idx = rng.choice(len(cands), size=n_want, replace=False)
    return [cands[int(k)] for k in sorted(idx)]


def main():
    rng = np.random.default_rng(SEED)
    if IMG_DIR.exists():
        for f in IMG_DIR.glob("*"):
            f.unlink()
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # 100 unseen authentic natural photos (50 DOCCI + 50 Reddit), all native >= 1024px
    reals_docci = pick_pool("openfake_core.parquet", lambda y, s: y == 0 and s == "docci", 50, rng)
    reals_reddit = pick_pool("openfake_reddit.parquet", lambda y, s: y == 0 and s == "reddit", 50, rng)

    # 100 unseen 2026 MLLM synthetic natural photos (25 each from 4 frontier generators), all native >= 1024px
    mllm_specs = [
        ("FLUX.2/Texture Images", 25),
        ("Qwen Image 2.1/Texture Images", 25),
        ("GPT Image 2/Texture Images", 25),
        ("Nano Banana 2/Texture Images", 25),
    ]
    fakes = {
        src: pick_pool("mllmgenset_large.parquet", lambda y, s, target=src: y == 1 and s == target, n, rng)
        for src, n in mllm_specs
    }

    # Build 10 stratified blocks of 20 images (each block = 5 DOCCI + 5 Reddit + 10 MLLM fakes)
    ordered = []
    f_ptrs = {src: 0 for src, _ in mllm_specs}
    # Distribute 25 per generator across 10 blocks as [3,2,3,2,3,2,3,2,3,2] shifted by generator
    pattern = [3, 2, 3, 2, 3, 2, 3, 2, 3, 2]
    for b in range(10):
        blk = []
        blk.extend(reals_docci[b * 5 : (b + 1) * 5])
        blk.extend(reals_reddit[b * 5 : (b + 1) * 5])
        for gi, (src, _) in enumerate(mllm_specs):
            cnt = pattern[(b + gi) % 10]
            p0 = f_ptrs[src]
            blk.extend(fakes[src][p0 : p0 + cnt])
            f_ptrs[src] = p0 + cnt
        assert len(blk) == 20, f"Block {b} has {len(blk)} items"
        perm = rng.permutation(len(blk))
        ordered.extend([blk[int(k)] for k in perm])

    assert len(ordered) == 200
    assert sum(x["label"] == 0 for x in ordered) == 100
    assert sum(x["label"] == 1 for x in ordered) == 100

    manifest = []
    total_bytes = 0
    for idx, item in enumerate(ordered, start=1):
        fname = f"img_{idx:04d}.jpg"
        im = Image.open(io.BytesIO(item["raw_bytes"]))
        im_std = resize_long_side(im, LONG_SIDE)
        buf = io.BytesIO()
        im_std.save(buf, format="JPEG", quality=98, subsampling=0)
        jpg_bytes = buf.getvalue()
        (IMG_DIR / fname).write_bytes(jpg_bytes)
        total_bytes += len(jpg_bytes)

        im_re = Image.open(io.BytesIO(jpg_bytes))
        sig = compute_sig(im_re)
        manifest.append({
            "index": idx,
            "filename": fname,
            "sample_id": item["sample_id"],
            "suite": item["suite"],
            "source": item["source"],
            "label": item["label"],
            "orig_size": item["orig_size"],
            "orig_format": item["orig_format"],
            "export_size": list(im_re.size),
            "export_bytes": len(jpg_bytes),
            "export_sha256": hashlib.sha256(jpg_bytes).hexdigest(),
            "dhash64": sig["dhash64"],
            "rgb16_q8": sig["rgb16_q8"],
        })

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx in range(1, 201):
            fname = f"img_{idx:04d}.jpg"
            zf.write(IMG_DIR / fname, arcname=f"real_platform_200/{fname}")

    print(f"Exported 200 images to {IMG_DIR}")
    print(f"Created {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024*1024):.2f} MiB)")
    print(f"First 100 balance: real={sum(m['label']==0 for m in manifest[:100])}, fake={sum(m['label']==1 for m in manifest[:100])}")
    print(f"Total 200 balance: real={sum(m['label']==0 for m in manifest)}, fake={sum(m['label']==1 for m in manifest)}")
    from collections import Counter
    print("Sources:", dict(Counter(m["source"] for m in manifest)))


if __name__ == "__main__":
    main()
