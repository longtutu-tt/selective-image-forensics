"""
Zero-Cost 5-Crop Patch Pooling & Local-Hotspot Audit on Cached Multi-Backbone Features
(`PE-Core-L-14-336` + `SigLIP2-L-384`, 7 Core Binary Suites + 4 Non-Edited Counterfactuals + Stage-1 Matched-Format Cohorts)

Evaluates whether heterogeneous patch pooling (Neyman-Pearson sparse-artifact pooling:
Patch_Top2, Patch_LSE(tau), Patch_Max, and CropHot) beats standard Uniform 5-Crop Mean (`Raw`)
under IDENTICAL exact standard Split Conformal thresholds (`k = ceil((n+1)(1-alpha))`),
WITHOUT inflating counterfactual FPR (`CF-Orig`, `CF-Rescale`, `CF-Repost`, `CF-WebP50`),
and WITHOUT adding a single GPU forward pass or any fake training label.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

OUT_DIR = Path(__file__).resolve().parent
FEAT_DIR = VFM_ROOT / "features"
SCRATCH_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225")

CORE_SUITES = [
    "wildfake_clean",
    "wildfake_chain",
    "ai_vs_real",
    "openfake_core",
    "openfake_reddit",
    "mllmgenset_clean",
    "mllmgenset_chain",
]
CF_SUITES = [
    "cf_orig",
    "cf_rescale_bicubic",
    "cf_triple_repost",
    "cf_webp50",
]


def std_conformal_quantile(scores: np.ndarray, alpha: float = 0.05) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(s[max(0, k - 1)])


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


def paired_boot_delta(y, s_new, s_base, fn, n_boot=1000, seed=2026):
    y = np.asarray(y, dtype=np.int64)
    s_new = np.asarray(s_new, dtype=np.float64)
    s_base = np.asarray(s_base, dtype=np.float64)
    b0, b1 = float(fn(y, s_base)), float(fn(y, s_new))
    rng = np.random.default_rng(seed)
    ir, ifk = np.where(y == 0)[0], np.where(y == 1)[0]
    ds = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ir, len(ir), True), rng.choice(ifk, len(ifk), True)])
        ds[b] = float(fn(y[idx], s_new[idx])) - float(fn(y[idx], s_base[idx]))
    lo, hi = np.quantile(ds, [0.025, 0.975])
    return b0, b1, b1 - b0, float(lo), float(hi)


def logsumexp_pool(cs: np.ndarray, tau: float) -> np.ndarray:
    m = np.max(cs, axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.mean(np.exp(tau * (cs - m)), axis=1)) / tau)


def score_variants_from_5crops(cs: np.ndarray, ref_stats: dict | None = None) -> dict[str, np.ndarray]:
    """Compute strictly zero-fake patch-pooled scores from [N, 5] per-crop scores."""
    cs = np.asarray(cs, dtype=np.float64)
    s_mean = np.mean(cs, axis=1)
    s_sorted = np.sort(cs, axis=1)
    s_top2 = np.mean(s_sorted[:, -2:], axis=1)
    s_max = s_sorted[:, -1]
    s_hot = s_max - np.median(cs, axis=1)
    s_std = np.std(cs, axis=1)

    if ref_stats is None:
        ref_stats = {
            "m_mu": float(s_mean.mean()),
            "m_sd": max(float(s_mean.std()), 1e-6),
            "h_mu": float(s_hot.mean()),
            "h_sd": max(float(s_hot.std()), 1e-6),
            "s_mu": float(s_std.mean()),
            "s_sd": max(float(s_std.std()), 1e-6),
        }
    z_m = (s_mean - ref_stats["m_mu"]) / ref_stats["m_sd"]
    z_h = (s_hot - ref_stats["h_mu"]) / ref_stats["h_sd"]
    z_s = (s_std - ref_stats["s_mu"]) / ref_stats["s_sd"]

    out = {
        "Raw_5Mean": s_mean,
        "Patch_LSE20": logsumexp_pool(cs, 20.0),
        "Patch_LSE50": logsumexp_pool(cs, 50.0),
        "Patch_Top2": s_top2,
        "Patch_Max": s_max,
        "Mean_plus_0.25_Hot": z_m + 0.25 * z_h,
        "Mean_plus_0.25_Std": z_m + 0.25 * z_s,
    }
    return out, ref_stats


def load_suite_crop_say(prefix: str, suite: str):
    d = np.load(FEAT_DIR / f"{prefix}_{suite}.npz", allow_pickle=True)
    cs = d["crop_say"].astype(np.float64)
    y = d["label"].astype(np.int64) if "label" in d.files else np.zeros(len(cs), dtype=np.int64)
    if suite == "ai_vs_real":
        y = 1 - y
    # Deduplicate exact duplicate z_5crop on openfake_reddit (same as revision_common)
    if "reddit" in suite and "z_5crop" in d.files:
        _, ix = np.unique(d["z_5crop"], axis=0, return_index=True)
        ix = np.sort(ix)
        cs = cs[ix]
        y = y[ix]
    return cs, y


def audit_backbone(prefix: str, label: str) -> dict:
    # Build clean 1-view-per-photo Split Conformal calibration from cal_real (clean & proc: 50/50 split)
    cal_c = np.load(FEAT_DIR / f"{prefix}_cal_real.npz", allow_pickle=True)["crop_say"].astype(np.float64)
    cal_p = np.load(FEAT_DIR / f"{prefix}_cal_real_proc.npz", allow_pickle=True)["crop_say"].astype(np.float64)
    rng = np.random.default_rng(2026)
    n = len(cal_c)
    perm = rng.permutation(n)
    # 1 view per photo (50% clean, 50% proc) -> strictly exchangeable, zero repeated photos
    cal_mix = np.vstack([cal_c[perm[: n // 2]], cal_p[perm[n // 2 :]]])
    # Fit standardization strictly on first half (Fold-A) and conformal quantile strictly on second half (Fold-B)
    fa = cal_mix[: n // 2]
    fb = cal_mix[n // 2 :]
    _, ref_stats = score_variants_from_5crops(fa, None)
    fb_scores, _ = score_variants_from_5crops(fb, ref_stats)
    taus = {m: std_conformal_quantile(sc, alpha=0.05) for m, sc in fb_scores.items()}

    # Counterfactual FPRs at identical Fold-B conformal thresholds
    cf_res = {}
    for cf in CF_SUITES:
        cs, _ = load_suite_crop_say(prefix, cf)
        sc_map, _ = score_variants_from_5crops(cs, ref_stats)
        cf_res[cf] = {m: float(np.mean(sc > taus[m])) for m, sc in sc_map.items()}

    # Core 7 binary suites: AUROC, pAUC(1-5%) + 95% CI vs Raw_5Mean, and deployed FPR/TPR at Fold-B tau
    suite_res = {}
    for st in CORE_SUITES:
        cs, y = load_suite_crop_say(prefix, st)
        sc_map, _ = score_variants_from_5crops(cs, ref_stats)
        base = sc_map["Raw_5Mean"]
        suite_res[st] = {}
        for m, sc in sc_map.items():
            a0, a1, da, alo, ahi = paired_boot_delta(y, sc, base, roc_auc_score, n_boot=1000)
            p0, p1, dp, plo, phi = paired_boot_delta(y, sc, base, pauc_1to5, n_boot=1000)
            fpr = float(np.mean(sc[y == 0] > taus[m]))
            tpr = float(np.mean(sc[y == 1] > taus[m]))
            suite_res[st][m] = {
                "auc": a1, "d_auc": da, "d_auc_ci": [alo, ahi],
                "pauc": p1, "d_pauc": dp, "d_pauc_ci": [plo, phi],
                "fpr": fpr, "tpr": tpr,
            }

    return {"backbone": label, "cf": cf_res, "suites": suite_res}


def main():
    results = {}
    lines = []
    lines.append("=" * 124)
    lines.append("ZERO-COST 5-CROP HETEROGENEOUS PATCH POOLING AUDIT (PE-Core-L + SigLIP2-L, 7 CORE SUITES + 4 COUNTERFACTUALS)")
    lines.append("=" * 124)

    for prefix, label in [("pe", "PE-Core-L-14-336"), ("siglip2", "SigLIP2-L-384 (ZS)")]:
        res = audit_backbone(prefix, label)
        results[label] = res
        methods = list(res["cf"][CF_SUITES[0]].keys())

        lines.append(f"\n### {label}")
        lines.append("  [1] Non-Edited Counterfactual FPRs @ Identical Fold-B Split Conformal (alpha=5%):")
        lines.append(f"    {'Method':22s} | {'CF-Orig':8s} | {'CF-Resc':8s} | {'CF-Repo':8s} | {'CF-W50':8s} | {'CF-Max':8s}")
        for m in methods:
            vals = [res["cf"][c][m] * 100 for c in CF_SUITES]
            lines.append(f"    {m:22s} | {vals[0]:7.2f}% | {vals[1]:7.2f}% | {vals[2]:7.2f}% | {vals[3]:7.2f}% | {max(vals):7.2f}%")

        lines.append("\n  [2] 7-Core Binary Suites Summary (Mean across 7 suites + Per-suite Delta pAUC 1%-5% vs Raw_5Mean):")
        lines.append(
            f"    {'Method':22s} | {'Mean AUC':12s} | {'Mean pAUC1-5':14s} | {'Mean F/T':13s} | "
            f"{'Sig+ / Sig- (pAUC)':18s}"
        )
        for m in methods:
            aucs = [res["suites"][s][m]["auc"] for s in CORE_SUITES]
            daucs = [res["suites"][s][m]["d_auc"] for s in CORE_SUITES]
            paucs = [res["suites"][s][m]["pauc"] for s in CORE_SUITES]
            dpaucs = [res["suites"][s][m]["d_pauc"] for s in CORE_SUITES]
            fprs = [res["suites"][s][m]["fpr"] for s in CORE_SUITES]
            tprs = [res["suites"][s][m]["tpr"] for s in CORE_SUITES]
            sig_pos = sum(1 for s in CORE_SUITES if res["suites"][s][m]["d_pauc_ci"][0] > 0)
            sig_neg = sum(1 for s in CORE_SUITES if res["suites"][s][m]["d_pauc_ci"][1] < 0)
            lines.append(
                f"    {m:22s} | {np.mean(aucs)*100:5.2f}%({np.mean(daucs)*100:+4.2f}) | "
                f"{np.mean(paucs)*100:5.2f}%({np.mean(dpaucs)*100:+5.2f}pp) | "
                f"{np.mean(fprs)*100:4.1f}%/{np.mean(tprs)*100:5.1f}% | "
                f"{sig_pos} / {sig_neg} of 7"
            )

        lines.append("\n  [3] Per-Suite Breakdown for Raw_5Mean vs Patch_LSE50 vs Patch_Top2 vs Mean_plus_0.25_Hot:")
        for st in CORE_SUITES:
            r0 = res["suites"][st]["Raw_5Mean"]
            parts = [f"Raw={r0['pauc']*100:5.1f}%(A={r0['auc']*100:5.1f}%)"]
            for m in ["Patch_LSE50", "Patch_Top2", "Mean_plus_0.25_Hot"]:
                rm = res["suites"][st][m]
                lo, hi = rm["d_pauc_ci"]
                tag = "*" if lo > 0 else ("!" if hi < 0 else " ")
                parts.append(f"{m.replace('Mean_plus_0.25_','+0.25')}={rm['d_pauc']*100:+5.1f}pp[{lo*100:+4.1f},{hi*100:+4.1f}]{tag}")
            lines.append(f"    {st:18s}: " + " | ".join(parts))

    report = "\n".join(lines) + "\n"
    print(report, flush=True)
    (OUT_DIR / "patch_pooling_cpu_audit.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "patch_pooling_cpu_audit.json").write_bytes(
        (json.dumps(results, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )


if __name__ == "__main__":
    main()
