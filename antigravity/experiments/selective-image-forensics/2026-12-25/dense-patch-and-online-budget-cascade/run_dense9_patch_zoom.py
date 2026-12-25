"""
Incremental Dense Multi-Patch Stage-2 Zoom Audit (5-Crop -> 9-Crop 3x3 -> 16-Crop 4x4)
(`antigravity/experiments/selective-image-forensics/2026-12-25/dense-patch-and-online-budget-cascade`)

Key computational insight:
  A 3x3 native-resolution grid (9 crops) consists of the EXACT 5 crops already computed by
  `five_native_crops` (center + 4 corners) PLUS ONLY 4 incremental edge-midpoint crops
  (top-mid, bottom-mid, left-mid, right-mid) — cutting Stage-2 zoom overhead by 55%.

Evaluates on BOTH `PE-Core-L-14-336` (5 / 9 / 16 crops) AND 1.88B flagship `PE-Core-bigG-14-448`
(5 / 9 crops) across ALL 4 zero-confound suites:
  1. wildfake_sq768_jpeg   (100R / 100F, 768x768 native JPEG -> JPEG Q75)
  2. of_reddit_sq768_jpeg  (100R / 100F, 768x768 native JPEG -> JPEG Q75)
  3. aivr_sq768_png        ( 71R /  71F, 768x768 native PNG  -> JPEG Q75)
  4. wx_post_real_mobile   ( 99R / 100F, genuine mobile WeChat 4:2:0 JPEG, 1024px)

Strictly read-only access to D:/research/vfm-risk-forensics.
Heavy `.npz` caches saved in D:/research/cache/antigravity_scratch_20261225/ (never pushed to Git).
"""

from __future__ import annotations

import csv
import gc
import io
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import pyarrow.parquet as pq
import torch
import open_clip
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

from degradations import reencode, resize_short_side
from eval_external_screenshots import load_pebigg_vision_only

OUT_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225")
DATA_DIR = VFM_ROOT / "data"
FEAT_DIR = VFM_ROOT / "features"


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def pauc_1to5(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    dx = np.diff(fpr)
    left = np.maximum(fpr[:-1], 0.01)
    right = np.minimum(fpr[1:], 0.05)
    keep = (dx > 0) & (right > left)
    if not np.any(keep):
        return 0.0
    slope = np.diff(tpr)[keep] / dx[keep]
    tl = tpr[:-1][keep] + slope * (left[keep] - fpr[:-1][keep])
    tr = tpr[:-1][keep] + slope * (right[keep] - fpr[:-1][keep])
    return float(np.sum((right[keep] - left[keep]) * (tl + tr) / 2.0) / 0.04)


def exact_subset_avg_conformal(real_scores: np.ndarray, fake_scores: np.ndarray, n_cal: int, alpha: float = 0.05):
    sr = np.sort(np.asarray(real_scores, dtype=np.float64))
    sf = np.asarray(fake_scores, dtype=np.float64)
    n_r = len(sr)
    n_te = n_r - n_cal
    k = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    if k > n_cal:
        return 0.0, 0.0
    tot = math.comb(n_r, n_cal)
    ef, et = 0.0, 0.0
    for r in range(k - 1, n_r - (n_cal - k)):
        w = (math.comb(r, k - 1) * math.comb(n_r - 1 - r, n_cal - k)) / tot
        tau = sr[r]
        n_gt = int(np.sum(sr > tau))
        up = n_r - 1 - r
        exp_gt = (n_gt * (up - (n_cal - k)) / up) if (up > 0 and n_gt > 0) else 0.0
        ef += w * (exp_gt / n_te)
        et += w * float(np.mean(sf > tau))
    return float(ef), float(et)


def paired_boot(y, sn, sb, fn, n_boot=1000, seed=2026):
    y = np.asarray(y, dtype=np.int64)
    sn = np.asarray(sn, dtype=np.float64)
    sb = np.asarray(sb, dtype=np.float64)
    b0, b1 = float(fn(y, sb)), float(fn(y, sn))
    rng = np.random.default_rng(seed)
    ir, ifk = np.where(y == 0)[0], np.where(y == 1)[0]
    ds = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ir, len(ir), True), rng.choice(ifk, len(ifk), True)])
        ds[b] = float(fn(y[idx], sn[idx])) - float(fn(y[idx], sb[idx]))
    lo, hi = np.quantile(ds, [0.025, 0.975])
    return b0, b1, b1 - b0, float(lo), float(hi)


def four_edge_midpoint_crops(img: Image.Image, crop_size: int) -> list[Image.Image]:
    """Exact 4 complementary edge-midpoint crops completing five_native_crops into a 3x3 grid."""
    x = img.convert("RGB")
    w, h = x.size
    if min(w, h) < crop_size:
        x = resize_short_side(x, crop_size, resample=Image.Resampling.BICUBIC)
        w, h = x.size
    cx = (w - crop_size) // 2
    cy = (h - crop_size) // 2
    boxes = [
        (cx, 0, cx + crop_size, crop_size),
        (cx, h - crop_size, cx + crop_size, h),
        (0, cy, crop_size, cy + crop_size),
        (w - crop_size, cy, w, cy + crop_size),
    ]
    return [x.crop(b) for b in boxes]


def sixteen_grid_crops(img: Image.Image, crop_size: int) -> list[Image.Image]:
    """4x4 uniform overlapping native-resolution crop grid (16 crops)."""
    x = img.convert("RGB")
    w, h = x.size
    if min(w, h) < crop_size:
        x = resize_short_side(x, crop_size, resample=Image.Resampling.BICUBIC)
        w, h = x.size
    xs = [int(round(i * (w - crop_size) / 3.0)) for i in range(4)]
    ys = [int(round(j * (h - crop_size) / 3.0)) for j in range(4)]
    return [x.crop((xx, yy, xx + crop_size, yy + crop_size)) for yy in ys for xx in xs]


def to_square768_q75(im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    sq = im.crop((left, top, left + side, top + side))
    sq = sq.resize((768, 768), resample=Image.Resampling.BICUBIC)
    return reencode(sq, "jpeg", 75)


def load_sq768_cohort(ds_name: str, fmt_want: str, n_per_class: int, seed: int = 20261225):
    tbl = pq.read_table(DATA_DIR / f"{ds_name}.parquet", columns=["sample_id", "label", "raw_bytes"])
    labs = tbl["label"].to_numpy().astype(np.int64)
    if ds_name == "ai_vs_real":
        labs = 1 - labs
    raws = tbl["raw_bytes"].to_pylist()
    r_idx, f_idx = [], []
    for i in range(len(labs)):
        if Image.open(io.BytesIO(raws[i])).format != fmt_want:
            continue
        (r_idx if labs[i] == 0 else f_idx).append(i)
    rng = np.random.default_rng(seed)
    sel = sorted(rng.choice(r_idx, min(n_per_class, len(r_idx)), False).tolist()) + sorted(
        rng.choice(f_idx, min(n_per_class, len(f_idx)), False).tolist()
    )
    imgs = [to_square768_q75(Image.open(io.BytesIO(raws[i]))) for i in sel]
    y = np.array([labs[i] for i in sel], dtype=np.int64)
    return imgs, y


@torch.no_grad()
def extract_custom_crops(enc_fn, imgs: list[Image.Image], crop_fn, n_crops: int, crop_size: int, batch_crops: int) -> np.ndarray:
    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    t0 = time.perf_counter()
    imgs_per_batch = max(1, batch_crops // n_crops)
    out = []
    for s in range(0, len(imgs), imgs_per_batch):
        sub = imgs[s : s + imgs_per_batch]
        arrs = [np.stack([np.asarray(c, dtype=np.uint8) for c in crop_fn(im, crop_size)], axis=0) for im in sub]
        arr = np.concatenate(arrs, axis=0)
        x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            f = enc_fn(x).float()
        f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().reshape(len(sub), n_crops, -1)
        out.append(f)
        if imgs_per_batch == 1 and ((s + 1) % 50 == 0):
            print(f"    {s+1}/{len(imgs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return np.concatenate(out, axis=0).astype(np.float32)


def lse(cs: np.ndarray, tau: float) -> np.ndarray:
    m = cs.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(tau * (cs - m)), axis=1)) / tau


def top_frac_mean(cs: np.ndarray, k: int) -> np.ndarray:
    return np.mean(np.sort(cs, axis=1)[:, -k:], axis=1)


def main():
    t0 = time.perf_counter()
    print("Loading 4 zero-confound cohorts (matching Stage 2 & Round 4 caches byte-for-byte)...", flush=True)
    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_imgs = [Image.open(VFM_ROOT / "data/real_wechat_200/images" / r["wx_saved_filename"]).convert("RGB") for r in wx_man]
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)

    cohorts = {
        "wildfake_sq768_jpeg": load_sq768_cohort("wildfake", "JPEG", 100),
        "of_reddit_sq768_jpeg": load_sq768_cohort("openfake_reddit", "JPEG", 100),
        "aivr_sq768_png": load_sq768_cohort("ai_vs_real", "PNG", 71),
        "wx_post_real_mobile": (wx_imgs, wx_y),
    }

    cache_p = SCRATCH_DIR / "dense9_16_incremental_v1.npz"
    if cache_p.exists():
        print(f"[CACHE] Loading {cache_p}", flush=True)
        inc = dict(np.load(cache_p, allow_pickle=True))
    else:
        inc = {}
        print("\n=== [1/2] PE-Core-L-14-336: 4 edge crops (completing 9-crop) + 16-crop (4x4) ===", flush=True)
        m, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
        m = m.to("cuda", dtype=torch.float16).eval()
        enc_l = lambda x: m.encode_image(x, normalize=True)
        for cname, (imgs, _) in cohorts.items():
            tc = time.perf_counter()
            inc[f"pe__{cname}__4edge"] = extract_custom_crops(enc_l, imgs, four_edge_midpoint_crops, 4, 336, batch_crops=32)
            inc[f"pe__{cname}__16grid"] = extract_custom_crops(enc_l, imgs, sixteen_grid_crops, 16, 336, batch_crops=32)
            print(f"  PE-L {cname}: 4edge + 16grid done in {time.perf_counter()-tc:.1f}s", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

        print("\n=== [2/2] PE-Core-bigG-14-448: ONLY 4 incremental edge crops (completing 9-crop 3x3!) ===", flush=True)
        vis = load_pebigg_vision_only()
        rope = getattr(getattr(vis, "trunk", None), "rope", None)
        if rope is not None and not hasattr(rope, "init_non_persistent_buffers") and getattr(rope, "pos_embed", None) is not None:
            rope.pos_embed = rope._get_pos_embed_values(rope.feat_shape, device="cuda", dtype=rope.pos_embed.dtype)
        for cname in ["of_reddit_sq768_jpeg", "aivr_sq768_png", "wx_post_real_mobile"]:
            imgs, _ = cohorts[cname]
            tc = time.perf_counter()
            print(f"  PE-bigG {cname} 4-edge incremental (n={len(imgs)}):", flush=True)
            inc[f"pebigg__{cname}__4edge"] = extract_custom_crops(lambda x: vis(x), imgs, four_edge_midpoint_crops, 4, 448, batch_crops=4)
            print(f"  Done PE-bigG {cname} 4-edge in {time.perf_counter()-tc:.1f}s", flush=True)
        del vis
        gc.collect()
        torch.cuda.empty_cache()
        np.savez(cache_p, **inc)

    # Load already-cached 5-crop embeddings from Stage 2 & Round 4
    sq_cache = dict(np.load(SCRATCH_DIR / "sq768_stage2_pe_and_bigg_v1.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    lines = []
    lines.append("=" * 126)
    lines.append("STAGE-2 INCREMENTAL DENSE MULTI-PATCH ZOOM AUDIT (5-CROP vs 9-CROP [5+4] vs 16-CROP [4x4], ZERO CONFOUND)")
    lines.append("=" * 126)
    rows = []
    summary = {}

    for btag, bname, w_path, r4, eval_names in [
        (
            "pe",
            "PE-Core-L-14-336",
            FEAT_DIR / "pe_say_directions.npz",
            pe_r4,
            ["wildfake_sq768_jpeg", "of_reddit_sq768_jpeg", "aivr_sq768_png", "wx_post_real_mobile"],
        ),
        (
            "pebigg",
            "PE-Core-bigG-14-448",
            FEAT_DIR / "pebigg_say_directions.npz",
            bg_r4,
            ["of_reddit_sq768_jpeg", "aivr_sq768_png", "wx_post_real_mobile"],
        ),
    ]:
        w = np.load(w_path)["w_say"].astype(np.float64)
        w /= np.linalg.norm(w)
        lines.append(f"\n### BACKBONE: {bname}")
        summary[bname] = {}

        for cname in eval_names:
            _, y = cohorts[cname]
            n_cal = 30 if cname == "aivr_sq768_png" else 40
            z5 = (
                r4["wx_post__z_orig_5crops"]
                if cname == "wx_post_real_mobile"
                else sq_cache[f"{btag}__{cname}"]
            ).astype(np.float64)
            z4 = inc[f"{btag}__{cname}__4edge"].astype(np.float64)
            z9 = np.concatenate([z5, z4], axis=1)  # [N, 9, D] exact 3x3 grid!

            c5 = np.einsum("ncd,d->nc", l2_norm(z5), w)
            c9 = np.einsum("ncd,d->nc", l2_norm(z9), w)

            # Standard baseline: 5-crop embedding mean & 5-crop Patch_LSE50
            s_raw5 = l2_norm(l2_norm(z5).mean(axis=1)) @ w
            s_lse5 = lse(c5, 50.0)

            methods = {
                "5c_RawMean": s_raw5,
                "5c_LSE50": s_lse5,
                "5c_Top2": top_frac_mean(c5, 2),
                "9c_RawMean": l2_norm(l2_norm(z9).mean(axis=1)) @ w,
                "9c_LSE50": lse(c9, 50.0),
                "9c_Top3": top_frac_mean(c9, 3),
                "9c_Top2": top_frac_mean(c9, 2),
            }
            if f"{btag}__{cname}__16grid" in inc:
                z16 = inc[f"{btag}__{cname}__16grid"].astype(np.float64)
                c16 = np.einsum("ncd,d->nc", l2_norm(z16), w)
                methods["16c_RawMean"] = l2_norm(l2_norm(z16).mean(axis=1)) @ w
                methods["16c_LSE50"] = lse(c16, 50.0)
                methods["16c_Top4"] = top_frac_mean(c16, 4)
                methods["16c_Top3"] = top_frac_mean(c16, 3)

            ef0, et_raw5 = exact_subset_avg_conformal(s_raw5[y == 0], s_raw5[y == 1], n_cal, 0.05)
            _, et_lse5 = exact_subset_avg_conformal(s_lse5[y == 0], s_lse5[y == 1], n_cal, 0.05)
            lines.append(
                f"\n  --- {cname} (R={(y==0).sum()}, F={(y==1).sum()} | 5c_Raw: AUC={roc_auc_score(y, s_raw5)*100:.2f}%, "
                f"pAUC={pauc_1to5(y, s_raw5)*100:.2f}%, ExactT={et_raw5*100:.2f}% @ F={ef0*100:.2f}%) ---"
            )
            summary[bname][cname] = {}
            for mname, sc in methods.items():
                _, a1, da_raw, alo, ahi = paired_boot(y, sc, s_raw5, roc_auc_score, 1000)
                _, p1, dp_raw, plo, phi = paired_boot(y, sc, s_raw5, pauc_1to5, 1000)
                _, _, dp_lse5, plo5, phi5 = paired_boot(y, sc, s_lse5, pauc_1to5, 1000)
                ef, et = exact_subset_avg_conformal(sc[y == 0], sc[y == 1], n_cal, 0.05)
                tag_raw = "*" if plo > 0 else ("!" if phi < 0 else " ")
                tag_5 = "*" if plo5 > 0 else ("!" if phi5 < 0 else " ")
                lines.append(
                    f"    {mname:13s}: AUC={a1*100:5.2f}% ({da_raw*100:+5.2f}) "
                    f"| pAUC={p1*100:5.2f}% (vs5Raw:{dp_raw*100:+5.2f}[{plo*100:+4.1f},{phi*100:+4.1f}]{tag_raw} "
                    f"| vs5LSE:{dp_lse5*100:+5.2f}[{plo5*100:+4.1f},{phi5*100:+4.1f}]{tag_5}) "
                    f"| ExactT={et*100:5.2f}% (vs5Raw:{(et-et_raw5)*100:+5.2f} | vs5LSE:{(et-et_lse5)*100:+5.2f})"
                )
                rec = {
                    "backbone": bname, "cohort": cname, "method": mname,
                    "auc": round(a1, 6), "d_auc_vs_5raw": round(da_raw, 6),
                    "pauc": round(p1, 6), "d_pauc_vs_5raw": round(dp_raw, 6), "dp_raw_lo": round(plo, 6), "dp_raw_hi": round(phi, 6),
                    "d_pauc_vs_5lse": round(dp_lse5, 6), "dp_lse_lo": round(plo5, 6), "dp_lse_hi": round(phi5, 6),
                    "exact_fpr": round(ef, 6), "exact_tpr": round(et, 6),
                    "d_tpr_vs_5raw": round(et - et_raw5, 6), "d_tpr_vs_5lse": round(et - et_lse5, 6),
                }
                rows.append(rec)
                summary[bname][cname][mname] = rec

    report = "\n".join(lines) + "\n"
    print("\n" + report, flush=True)
    (OUT_DIR / "dense_zoom_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "dense_zoom_summary.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    with (OUT_DIR / "dense_zoom_table.csv").open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, list(rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(rows)
    print(f"Completed Dense Multi-Patch Zoom Audit in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
