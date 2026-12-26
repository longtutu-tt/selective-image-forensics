"""
Strictly read-only 1-to-1 matcher and codec/watermark forensic auditor for Real Xiaohongshu Platform images.
Matches files in:
  D:/research/vfm-risk-forensics/export_real_platform_200/xiaohongshu/
against the exact 200-image pre-platform pack:
  D:/research/vfm-risk-forensics/export_real_platform_200/images/img_0001.jpg .. img_0200.jpg
  D:/research/vfm-risk-forensics/export_real_platform_200/manifest.json

Writes ALL derived manifests/audits strictly inside this antigravity experiment folder.
NEVER modifies anything inside D:/research/vfm-risk-forensics/.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

EXPORT_ROOT = Path(r"D:\research\vfm-risk-forensics\export_real_platform_200")
PRE_DIR = EXPORT_ROOT / "images"
MANIFEST_IN = EXPORT_ROOT / "manifest.json"
XHS_DIR = EXPORT_ROOT / "xiaohongshu"
WX_MANIFEST = Path(r"D:\research\vfm-risk-forensics\data\real_wechat_200\matched_manifest.json")

OUT_DIR = Path(__file__).resolve().parent
OUT_MANIFEST = OUT_DIR / "xhs_matched_manifest.json"
OUT_AUDIT = OUT_DIR / "xhs_matching_and_forensics_audit.json"
OUT_TXT = OUT_DIR / "xhs_matching_and_forensics_audit.txt"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dhash64(im: Image.Image) -> int:
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def thumb_vec(im: Image.Image, size: int = 48) -> np.ndarray:
    # Crop inner 88% when computing matching fingerprint so corner watermarks / slight aspect crops don't perturb matching
    w, h = im.size
    dx, dy = int(w * 0.06), int(h * 0.06)
    sub = im.crop((dx, dy, w - dx, h - dy)).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    v = np.asarray(sub, dtype=np.float32).reshape(-1)
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def full_thumb_vec(im: Image.Image, size: int = 48) -> np.ndarray:
    sub = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    v = np.asarray(sub, dtype=np.float32).reshape(-1)
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def jpeg_info(p: Path) -> dict:
    info = {
        "bytes": int(p.stat().st_size),
        "sha256": sha256_file(p),
        "format": None,
        "size": None,
        "chroma": None,
        "q_dc_luma": None,
        "q_dc_chroma": None,
        "exif_len": 0,
        "icc_len": 0,
        "progressive": False,
    }
    with Image.open(p) as im:
        info["format"] = str(im.format)
        info["size"] = [int(im.size[0]), int(im.size[1])]
        layers = getattr(im, "layer", None)
        if layers:
            info["chroma"] = str(tuple((int(c[1]), int(c[2])) for c in layers))
        if hasattr(im, "quantization") and im.quantization:
            q0 = im.quantization.get(0)
            q1 = im.quantization.get(1)
            if q0:
                info["q_dc_luma"] = int(q0[0])
            if q1:
                info["q_dc_chroma"] = int(q1[0])
        info["exif_len"] = len(im.info.get("exif", b"") or b"")
        info["icc_len"] = len(im.info.get("icc_profile", b"") or b"")
        info["progressive"] = bool(im.info.get("progressive", False))
    return info


def main():
    manifest = json.loads(MANIFEST_IN.read_text(encoding="utf-8"))
    wx_manifest = json.loads(WX_MANIFEST.read_text(encoding="utf-8"))
    wx_filenames = {r["filename"] for r in wx_manifest}

    print(f"Loaded {len(manifest)} pre-platform entries from {MANIFEST_IN}")

    pre_vecs_inner = []
    pre_vecs_full = []
    pre_dhashes = []
    pre_infos = []
    for r in manifest:
        p = PRE_DIR / r["filename"]
        with Image.open(p) as im:
            pre_vecs_inner.append(thumb_vec(im))
            pre_vecs_full.append(full_thumb_vec(im))
            pre_dhashes.append(dhash64(im))
        pre_infos.append(jpeg_info(p))

    pre_mat_inner = np.stack(pre_vecs_inner, axis=0)  # (200, D)
    pre_mat_full = np.stack(pre_vecs_full, axis=0)

    xhs_files = sorted([p for p in XHS_DIR.iterdir() if p.is_file()])
    print(f"Found {len(xhs_files)} files in {XHS_DIR}")

    xhs_vecs_inner = []
    xhs_vecs_full = []
    xhs_dhashes = []
    xhs_infos = []
    for p in xhs_files:
        with Image.open(p) as im:
            xhs_vecs_inner.append(thumb_vec(im))
            xhs_vecs_full.append(full_thumb_vec(im))
            xhs_dhashes.append(dhash64(im))
        xhs_infos.append(jpeg_info(p))

    xhs_mat_inner = np.stack(xhs_vecs_inner, axis=0)  # (M, D)
    xhs_mat_full = np.stack(xhs_vecs_full, axis=0)

    sim_inner = xhs_mat_inner @ pre_mat_inner.T  # (M, 200)
    sim_full = xhs_mat_full @ pre_mat_full.T
    sim_comb = 0.5 * (sim_inner + sim_full)

    # Match each XHS file to its best pre-platform image
    by_pre_idx: dict[int, list[dict]] = defaultdict(list)
    low_sim_xhs = []
    for xi, p in enumerate(xhs_files):
        order = np.argsort(-sim_comb[xi])
        best_j = int(order[0])
        second_j = int(order[1])
        s1 = float(sim_comb[xi, best_j])
        s2 = float(sim_comb[xi, second_j])
        si1 = float(sim_inner[xi, best_j])
        sf1 = float(sim_full[xi, best_j])
        hdist = int((xhs_dhashes[xi] ^ pre_dhashes[best_j]).bit_count())
        rec = {
            "xhs_idx": xi,
            "xhs_name": p.name,
            "xhs_path": str(p),
            "pre_idx": best_j,
            "pre_filename": manifest[best_j]["filename"],
            "sim_comb": round(s1, 6),
            "sim_inner": round(si1, 6),
            "sim_full": round(sf1, 6),
            "sim_gap": round(s1 - s2, 6),
            "second_filename": manifest[second_j]["filename"],
            "dhash_hamming": hdist,
            "xhs_info": xhs_infos[xi],
        }
        if s1 < 0.90:
            low_sim_xhs.append(rec)
        else:
            by_pre_idx[best_j].append(rec)

    matched_records = []
    missing_pre = []
    duplicate_groups = []

    for j, r in enumerate(manifest):
        cands = by_pre_idx.get(j, [])
        if not cands:
            missing_pre.append({
                "index": r["index"],
                "filename": r["filename"],
                "sample_id": r["sample_id"],
                "source": r["source"],
                "label": r["label"],
                "export_size": r["export_size"],
            })
            continue
        # Sort candidates deterministically by highest similarity, then filename
        cands.sort(key=lambda c: (-c["sim_comb"], c["xhs_name"]))
        best = cands[0]
        if len(cands) > 1:
            unique_sha = len({c["xhs_info"]["sha256"] for c in cands})
            duplicate_groups.append({
                "pre_filename": r["filename"],
                "count": len(cands),
                "unique_sha256": unique_sha,
                "xhs_names": [c["xhs_name"] for c in cands],
                "bytes": [c["xhs_info"]["bytes"] for c in cands],
                "sims": [c["sim_comb"] for c in cands],
            })
        xi_info = best["xhs_info"]
        pre_info = pre_infos[j]
        # Compute bottom-right watermark pixel diff vs pre-image resized to xhs size
        with Image.open(PRE_DIR / r["filename"]) as im_p, Image.open(best["xhs_path"]) as im_x:
            im_pr = im_p.convert("RGB").resize(im_x.size, Image.Resampling.BICUBIC)
            ap = np.asarray(im_pr, dtype=np.float32)
            ax = np.asarray(im_x.convert("RGB"), dtype=np.float32)
            diff_all = float(np.mean(np.abs(ax - ap)))
            h, w, _ = ax.shape
            # Bottom-right 10% x 15% corner vs top-left 10% x 15% corner
            br_diff = float(np.mean(np.abs(ax[int(h * 0.92):, int(w * 0.85):] - ap[int(h * 0.92):, int(w * 0.85):])))
            tl_diff = float(np.mean(np.abs(ax[:int(h * 0.08), :int(w * 0.15)] - ap[:int(h * 0.08), :int(w * 0.15)])))
            br_max = float(np.max(np.abs(ax[int(h * 0.92):, int(w * 0.85):] - ap[int(h * 0.92):, int(w * 0.85):])))

        rec_out = {
            "index": r["index"],
            "filename": r["filename"],
            "sample_id": r["sample_id"],
            "suite": r["suite"],
            "source": r["source"],
            "label": int(r["label"]),
            "in_wechat_199": r["filename"] in wx_filenames,
            "orig_size": r["orig_size"],
            "orig_format": r["orig_format"],
            "export_size": r["export_size"],
            "export_bytes": int(r["export_bytes"]),
            "export_sha256": r["export_sha256"],
            "xhs_filename": best["xhs_name"],
            "xhs_format": xi_info["format"],
            "xhs_size": xi_info["size"],
            "xhs_bytes": xi_info["bytes"],
            "xhs_sha256": xi_info["sha256"],
            "xhs_chroma": xi_info["chroma"],
            "xhs_q_dc_luma": xi_info["q_dc_luma"],
            "xhs_q_dc_chroma": xi_info["q_dc_chroma"],
            "xhs_progressive": xi_info["progressive"],
            "xhs_exif_len": xi_info["exif_len"],
            "xhs_icc_len": xi_info["icc_len"],
            "sha256_changed": xi_info["sha256"] != r["export_sha256"],
            "size_changed": xi_info["size"] != r["export_size"],
            "compression_ratio": round(float(r["export_bytes"]) / max(1, xi_info["bytes"]), 3),
            "sim_comb": best["sim_comb"],
            "sim_inner": best["sim_inner"],
            "sim_full": best["sim_full"],
            "sim_gap": best["sim_gap"],
            "dhash_hamming": best["dhash_hamming"],
            "num_duplicate_xhs_files": len(cands),
            "mean_abs_px_diff": round(diff_all, 3),
            "br_corner_diff": round(br_diff, 3),
            "tl_corner_diff": round(tl_diff, 3),
            "br_corner_max_diff": round(br_max, 1),
        }
        matched_records.append(rec_out)

    # Summary statistics
    n_matched = len(matched_records)
    n_real = sum(1 for r in matched_records if r["label"] == 0)
    n_fake = sum(1 for r in matched_records if r["label"] == 1)
    n_both_wx = sum(1 for r in matched_records if r["in_wechat_199"])
    src_counts = dict(Counter(r["source"] for r in matched_records))
    fmt_counts = dict(Counter(r["xhs_format"] for r in matched_records))
    chroma_counts = dict(Counter(r["xhs_chroma"] for r in matched_records))
    q_luma_counts = dict(Counter(r["xhs_q_dc_luma"] for r in matched_records))
    q_chr_counts = dict(Counter(r["xhs_q_dc_chroma"] for r in matched_records))
    prog_counts = dict(Counter(r["xhs_progressive"] for r in matched_records))
    size_chg = sum(1 for r in matched_records if r["size_changed"])
    sha_chg = sum(1 for r in matched_records if r["sha256_changed"])
    long_sides_pre = [max(r["export_size"]) for r in matched_records]
    long_sides_xhs = [max(r["xhs_size"]) for r in matched_records]
    short_sides_xhs = [min(r["xhs_size"]) for r in matched_records]
    kb_pre = [r["export_bytes"] / 1024.0 for r in matched_records]
    kb_xhs = [r["xhs_bytes"] / 1024.0 for r in matched_records]
    ratios = [r["compression_ratio"] for r in matched_records]
    sims = [r["sim_comb"] for r in matched_records]
    gaps = [r["sim_gap"] for r in matched_records]
    hams = [r["dhash_hamming"] for r in matched_records]
    br_diffs = [r["br_corner_diff"] for r in matched_records]
    tl_diffs = [r["tl_corner_diff"] for r in matched_records]
    wm_flag = sum(1 for r in matched_records if r["br_corner_max_diff"] >= 20.0)

    # Size transformation breakdown
    size_pairs = Counter((tuple(r["export_size"]), tuple(r["xhs_size"])) for r in matched_records)
    aspect_diffs = [
        abs((r["export_size"][0] / r["export_size"][1]) - (r["xhs_size"][0] / r["xhs_size"][1]))
        for r in matched_records
    ]

    audit = {
        "total_xhs_files": len(xhs_files),
        "total_pre_images": len(manifest),
        "matched_unique_images": n_matched,
        "matched_real": n_real,
        "matched_fake": n_fake,
        "overlap_with_wechat_199": n_both_wx,
        "missing_pre_count": len(missing_pre),
        "missing_pre": missing_pre,
        "low_sim_unmatched_xhs_count": len(low_sim_xhs),
        "low_sim_unmatched_xhs": low_sim_xhs,
        "duplicate_pre_count": len(duplicate_groups),
        "duplicate_extra_files": sum(d["count"] - 1 for d in duplicate_groups),
        "duplicate_groups": duplicate_groups,
        "source_counts": src_counts,
        "forensics_xhs": {
            "format_counts": fmt_counts,
            "chroma_counts": chroma_counts,
            "q_dc_luma_counts": {str(k): v for k, v in q_luma_counts.items()},
            "q_dc_chroma_counts": {str(k): v for k, v in q_chr_counts.items()},
            "progressive_counts": {str(k): v for k, v in prog_counts.items()},
            "sha256_changed_count": sha_chg,
            "size_changed_count": size_chg,
            "pre_med_kb": round(float(np.median(kb_pre)), 2),
            "xhs_med_kb": round(float(np.median(kb_xhs)), 2),
            "xhs_min_kb": round(float(np.min(kb_xhs)), 2),
            "xhs_max_kb": round(float(np.max(kb_xhs)), 2),
            "compression_ratio_median": round(float(np.median(ratios)), 3),
            "compression_ratio_mean": round(float(np.mean(ratios)), 3),
            "compression_ratio_range": [round(float(np.min(ratios)), 3), round(float(np.max(ratios)), 3)],
            "xhs_long_side_counts": dict(Counter(long_sides_xhs).most_common(10)),
            "xhs_short_side_counts": dict(Counter(short_sides_xhs).most_common(10)),
            "max_aspect_ratio_delta": round(float(max(aspect_diffs)), 4),
            "aspect_cropped_gt_0p02_count": int(sum(1 for a in aspect_diffs if a > 0.02)),
            "top_size_transitions": [[list(k[0]), list(k[1]), v] for k, v in size_pairs.most_common(12)],
            "exif_present_count": sum(1 for r in matched_records if r["xhs_exif_len"] > 0),
            "icc_present_count": sum(1 for r in matched_records if r["xhs_icc_len"] > 0),
        },
        "matching_quality": {
            "min_sim_comb": round(float(min(sims)), 6),
            "median_sim_comb": round(float(np.median(sims)), 6),
            "min_sim_gap": round(float(min(gaps)), 6),
            "max_dhash_hamming": int(max(hams)),
            "median_dhash_hamming": float(np.median(hams)),
            "worst_5_matches": sorted(
                [{"filename": r["filename"], "xhs_filename": r["xhs_filename"], "sim_comb": r["sim_comb"], "sim_gap": r["sim_gap"], "dhash_hamming": r["dhash_hamming"], "export_size": r["export_size"], "xhs_size": r["xhs_size"]} for r in matched_records],
                key=lambda x: x["sim_comb"],
            )[:5],
        },
        "watermark_audit": {
            "br_corner_mean_diff_median": round(float(np.median(br_diffs)), 3),
            "tl_corner_mean_diff_median": round(float(np.median(tl_diffs)), 3),
            "br_corner_max_ge_20_count": wm_flag,
        },
    }

    OUT_MANIFEST.write_text(json.dumps(matched_records, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "=" * 110,
        "REAL XIAOHONGSHU PLATFORM MATCHING & CODEC / WATERMARK FORENSIC AUDIT",
        "=" * 110,
        f"Total files in xiaohongshu/   : {len(xhs_files)}",
        f"Matched unique original images: {n_matched} / {len(manifest)} (Real={n_real}, Fake={n_fake}, Overlap w/ WeChat-199={n_both_wx})",
        f"Missing original images       : {len(missing_pre)}",
        f"Unmatched low-sim XHS files   : {len(low_sim_xhs)}",
        f"Duplicate original groups     : {len(duplicate_groups)} (extra duplicate files={sum(d['count']-1 for d in duplicate_groups)})",
        f"Source counts                 : {src_counts}",
        "",
        "--- MATCHING QUALITY ---",
        f"min sim_comb={audit['matching_quality']['min_sim_comb']:.6f}, median={audit['matching_quality']['median_sim_comb']:.6f}, min gap={audit['matching_quality']['min_sim_gap']:.6f}",
        f"dhash64 Hamming: median={audit['matching_quality']['median_dhash_hamming']}, max={audit['matching_quality']['max_dhash_hamming']}",
        "Worst 5 matches:",
    ]
    for w5 in audit["matching_quality"]["worst_5_matches"]:
        lines.append(f"  {w5['filename']} <- {w5['xhs_filename']} | sim={w5['sim_comb']:.5f} gap={w5['sim_gap']:.5f} ham={w5['dhash_hamming']} pre={w5['export_size']} xhs={w5['xhs_size']}")
    lines += [
        "",
        "--- XIAOHONGSHU CODEC & RESOLUTION FORENSICS ---",
        f"Format         : {fmt_counts}",
        f"Chroma         : {chroma_counts}",
        f"Q_DC_luma      : {q_luma_counts}",
        f"Q_DC_chroma    : {q_chr_counts}",
        f"Progressive    : {prog_counts}",
        f"SHA-256 changed: {sha_chg}/{n_matched} ({sha_chg/max(1,n_matched)*100:.1f}%)",
        f"Size changed   : {size_chg}/{n_matched} ({size_chg/max(1,n_matched)*100:.1f}%)",
        f"Aspect crop>2% : {audit['forensics_xhs']['aspect_cropped_gt_0p02_count']}/{n_matched} (max delta={audit['forensics_xhs']['max_aspect_ratio_delta']})",
        f"Median size    : Pre={audit['forensics_xhs']['pre_med_kb']:.1f} KiB -> XHS={audit['forensics_xhs']['xhs_med_kb']:.1f} KiB [{audit['forensics_xhs']['xhs_min_kb']:.1f}..{audit['forensics_xhs']['xhs_max_kb']:.1f}]",
        f"Compression    : median={audit['forensics_xhs']['compression_ratio_median']:.3f}x, mean={audit['forensics_xhs']['compression_ratio_mean']:.3f}x, range={audit['forensics_xhs']['compression_ratio_range']}",
        f"EXIF / ICC     : exif={audit['forensics_xhs']['exif_present_count']}/{n_matched}, icc={audit['forensics_xhs']['icc_present_count']}/{n_matched}",
        f"Long sides top : {audit['forensics_xhs']['xhs_long_side_counts']}",
        "Top size transitions (Pre -> XHS : count):",
    ]
    for pre_sz, xhs_sz, cnt in audit["forensics_xhs"]["top_size_transitions"]:
        lines.append(f"  {pre_sz} -> {xhs_sz} : {cnt}")
    lines += [
        "",
        "--- WATERMARK AUDIT (Bottom-Right 8%x15% vs Top-Left 8%x15%) ---",
        f"BR corner median abs diff : {audit['watermark_audit']['br_corner_mean_diff_median']:.3f} px",
        f"TL corner median abs diff : {audit['watermark_audit']['tl_corner_mean_diff_median']:.3f} px",
        f"BR corner max diff >= 20  : {audit['watermark_audit']['br_corner_max_ge_20_count']}/{n_matched}",
    ]
    if missing_pre:
        lines.append("\nMissing original images:")
        for m in missing_pre:
            lines.append(f"  {m}")
    if low_sim_xhs:
        lines.append("\nLow-sim unmatched XHS files:")
        for u in low_sim_xhs[:10]:
            lines.append(f"  {u['xhs_name']} best={u['pre_filename']} sim={u['sim_comb']:.4f} xhs_sz={u['xhs_info']['size']}")

    txt = "\n".join(lines) + "\n"
    OUT_TXT.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
