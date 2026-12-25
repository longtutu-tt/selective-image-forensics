"""
Stage 2 Zero-Confound 768x768 Square-Geometry Patch-Pooling Verification
(`PE-Core-L-14-336` + 1.88B Flagship `PE-Core-bigG-14-448`)

Eliminates EVERY possible remaining shortcut simultaneously:
  - Identical 768x768 square pixel geometry (center-square crop -> 768x768 bicubic):
      ZERO resolution difference, ZERO aspect-ratio difference, ZERO 5-crop spatial-overlap difference!
  - Identical native pre-history source format on each cohort:
      1. wildfake_sq768_jpeg  (100R / 100F, both native JPEG -> 768x768 JPEG Q75)
      2. of_reddit_sq768_jpeg (100R / 100F, both native JPEG -> 768x768 JPEG Q75)
      3. aivr_sq768_png       ( 71R /  71F, both native PNG  -> 768x768 JPEG Q75)
  - Plus genuine mobile WeChat 199 pairs (`wx_post`, loaded from verified Stage-0 cache)
    and 90 authentic reference photos (`real_ref_q75_90`) for strictly zero-fake standardization.

Tests whether Neyman-Pearson sparse-artifact patch pooling (`Patch_LSE`, `Patch_Top2`, `Patch_Max`,
and zero-fake `Mean+0.25*Hot`) beats standard Uniform 5-Crop Mean (`Raw_5Mean`) on BOTH backbones
with 1,000-draw paired bootstrap 95% CIs and exact combinatorial Split Conformal FPR/TPR.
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

from degradations import five_native_crops, reencode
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
def extract_5crops(enc_fn, imgs: list[Image.Image], crop_size: int, batch_imgs: int) -> np.ndarray:
    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    t0 = time.perf_counter()
    out = []
    for s in range(0, len(imgs), batch_imgs):
        sub = imgs[s : s + batch_imgs]
        arrs = [np.stack([np.asarray(c, dtype=np.uint8) for c in five_native_crops(im, crop_size)], axis=0) for im in sub]
        arr = np.concatenate(arrs, axis=0)
        x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            f = enc_fn(x).float()
        f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().reshape(len(sub), 5, -1)
        out.append(f)
        if batch_imgs == 1 and ((s + 1) % 50 == 0):
            print(f"    {s+1}/{len(imgs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return np.concatenate(out, axis=0).astype(np.float32)


def lse(cs: np.ndarray, tau: float) -> np.ndarray:
    m = cs.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(tau * (cs - m)), axis=1)) / tau


def make_scores(z_crops: np.ndarray, w: np.ndarray, ref_stats: dict | None = None):
    zc = l2_norm(z_crops.astype(np.float64))
    z_mean_emb = l2_norm(zc.mean(axis=1))
    s_raw_emb = z_mean_emb @ w  # exact standard 5-crop embedding mean score
    cs = np.einsum("ncd,d->nc", zc, w)  # [N, 5] per-crop scores
    s_mean = cs.mean(axis=1)
    s_sorted = np.sort(cs, axis=1)
    s_top2 = s_sorted[:, -2:].mean(axis=1)
    s_max = s_sorted[:, -1]
    s_hot = s_max - np.median(cs, axis=1)
    s_lse20 = lse(cs, 20.0)
    s_lse50 = lse(cs, 50.0)
    if ref_stats is None:
        ref_stats = {
            "m_mu": float(s_raw_emb.mean()), "m_sd": max(float(s_raw_emb.std()), 1e-6),
            "h_mu": float(s_hot.mean()), "h_sd": max(float(s_hot.std()), 1e-6),
        }
    z_m = (s_raw_emb - ref_stats["m_mu"]) / ref_stats["m_sd"]
    z_h = (s_hot - ref_stats["h_mu"]) / ref_stats["h_sd"]
    return {
        "Raw_5MeanEmb": s_raw_emb,
        "Patch_LSE20": s_lse20,
        "Patch_LSE50": s_lse50,
        "Patch_Top2": s_top2,
        "Patch_Max": s_max,
        "Mean_plus_0.25Hot": z_m + 0.25 * z_h,
    }, ref_stats


def main():
    t0 = time.perf_counter()
    print("Building strict 768x768 square-geometry matched-format cohorts...", flush=True)
    cohorts = {
        "wildfake_sq768_jpeg": load_sq768_cohort("wildfake", "JPEG", 100),
        "of_reddit_sq768_jpeg": load_sq768_cohort("openfake_reddit", "JPEG", 100),
        "aivr_sq768_png": load_sq768_cohort("ai_vs_real", "PNG", 71),
    }
    for k, (imgs, y) in cohorts.items():
        assert all(im.size == (768, 768) for im in imgs)
        print(f"  {k:24s}: n={len(imgs):3d} (R={(y==0).sum()}, F={(y==1).sum()}), ALL 768x768 JPEG Q75", flush=True)

    cache_p = SCRATCH_DIR / "sq768_stage2_pe_and_bigg_v1.npz"
    if cache_p.exists():
        print(f"[CACHE] Loading {cache_p}", flush=True)
        store = dict(np.load(cache_p, allow_pickle=True))
    else:
        store = {}
        print("\n=== [1/2] PE-Core-L-14-336 (542 square 768x768 imgs, 1 pass/img) ===", flush=True)
        m, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
        m = m.to("cuda", dtype=torch.float16).eval()
        for cname, (imgs, _) in cohorts.items():
            tc = time.perf_counter()
            store[f"pe__{cname}"] = extract_5crops(lambda x: m.encode_image(x, normalize=True), imgs, 336, batch_imgs=8)
            print(f"  PE-L {cname}: {time.perf_counter()-tc:.1f}s", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

        print("\n=== [2/2] PE-Core-bigG-14-448 (542 square 768x768 imgs, 1 pass/img) ===", flush=True)
        vis = load_pebigg_vision_only()
        rope = getattr(getattr(vis, "trunk", None), "rope", None)
        if rope is not None and not hasattr(rope, "init_non_persistent_buffers") and getattr(rope, "pos_embed", None) is not None:
            rope.pos_embed = rope._get_pos_embed_values(rope.feat_shape, device="cuda", dtype=rope.pos_embed.dtype)
        for cname, (imgs, _) in cohorts.items():
            tc = time.perf_counter()
            print(f"  PE-bigG {cname} (n={len(imgs)}):", flush=True)
            store[f"pebigg__{cname}"] = extract_5crops(lambda x: vis(x), imgs, 448, batch_imgs=1)
            print(f"  Done PE-bigG {cname} in {time.perf_counter()-tc:.1f}s", flush=True)
        del vis
        gc.collect()
        torch.cuda.empty_cache()
        np.savez(cache_p, **store)

    # Also attach verified real WeChat 199 (wx_post) + real_ref_q75 from Round 4 cache for zero-fake standardization
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))
    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)

    lines = []
    lines.append("=" * 124)
    lines.append("STAGE 2 ZERO-CONFOUND 768x768 SQUARE-GEOMETRY + REAL WECHAT 5-CROP PATCH POOLING VERIFICATION")
    lines.append("=" * 124)
    rows = []
    summary = {}

    for btag, bname, w_path, r4 in [
        ("pe", "PE-Core-L-14-336", FEAT_DIR / "pe_say_directions.npz", pe_r4),
        ("pebigg", "PE-Core-bigG-14-448", FEAT_DIR / "pebigg_say_directions.npz", bg_r4),
    ]:
        w = np.load(w_path)["w_say"].astype(np.float64)
        w /= np.linalg.norm(w)
        # Strictly ZERO-FAKE standardization fitted on authentic real_ref_q75 ONLY
        _, ref_stats = make_scores(r4["real_ref_q75__z_orig_5crops"], w, None)

        lines.append(f"\n### BACKBONE: {bname}")
        summary[bname] = {}
        eval_items = [
            ("wildfake_sq768_jpeg", store[f"{btag}__wildfake_sq768_jpeg"], cohorts["wildfake_sq768_jpeg"][1], 40),
            ("of_reddit_sq768_jpeg", store[f"{btag}__of_reddit_sq768_jpeg"], cohorts["of_reddit_sq768_jpeg"][1], 40),
            ("aivr_sq768_png", store[f"{btag}__aivr_sq768_png"], cohorts["aivr_sq768_png"][1], 30),
            ("wx_post_real_mobile", r4["wx_post__z_orig_5crops"], wx_y, 40),
        ]
        for cname, zc, y, n_cal in eval_items:
            sc_map, _ = make_scores(zc, w, ref_stats)
            base = sc_map["Raw_5MeanEmb"]
            ef0, et0 = exact_subset_avg_conformal(base[y == 0], base[y == 1], n_cal=n_cal, alpha=0.05)
            lines.append(
                f"\n  --- {cname} (R={(y==0).sum()}, F={(y==1).sum()} | Raw AUC={roc_auc_score(y, base)*100:.2f}%, "
                f"pAUC={pauc_1to5(y, base)*100:.2f}%, ExactConf[n={n_cal},F={ef0*100:.2f}%] TPR={et0*100:.2f}%) ---"
            )
            summary[bname][cname] = {}
            for mname, sc in sc_map.items():
                _, a1, da, alo, ahi = paired_boot(y, sc, base, roc_auc_score, 1000)
                _, p1, dp, plo, phi = paired_boot(y, sc, base, pauc_1to5, 1000)
                ef, et = exact_subset_avg_conformal(sc[y == 0], sc[y == 1], n_cal=n_cal, alpha=0.05)
                det = et - et0
                tag_a = "*" if alo > 0 else ("!" if ahi < 0 else " ")
                tag_p = "*" if plo > 0 else ("!" if phi < 0 else " ")
                lines.append(
                    f"    {mname:18s}: AUC={a1*100:5.2f}% ({da*100:+5.2f}pp [{alo*100:+5.2f},{ahi*100:+5.2f}]){tag_a} "
                    f"| pAUC={p1*100:5.2f}% ({dp*100:+5.2f}pp [{plo*100:+5.2f},{phi*100:+5.2f}]){tag_p} "
                    f"| ExactConf(F={ef*100:.2f}%): T={et*100:5.2f}% ({det*100:+5.2f}pp)"
                )
                rec = {
                    "backbone": bname, "cohort": cname, "method": mname,
                    "auc": round(a1, 6), "delta_auc": round(da, 6), "da_lo": round(alo, 6), "da_hi": round(ahi, 6),
                    "pauc": round(p1, 6), "delta_pauc": round(dp, 6), "dp_lo": round(plo, 6), "dp_hi": round(phi, 6),
                    "exact_fpr": round(ef, 6), "exact_tpr": round(et, 6), "delta_exact_tpr": round(det, 6),
                }
                rows.append(rec)
                summary[bname][cname][mname] = rec

    report = "\n".join(lines) + "\n"
    print("\n" + report, flush=True)
    (OUT_DIR / "stage2_sq768_patch_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "stage2_sq768_patch_summary.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    with (OUT_DIR / "stage2_sq768_patch_table.csv").open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, list(rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(rows)
    print(f"Completed Stage 2 Square-768 Verification in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
