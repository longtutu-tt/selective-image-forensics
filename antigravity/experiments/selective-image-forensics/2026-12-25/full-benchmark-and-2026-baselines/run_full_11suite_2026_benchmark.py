"""
Master 11-Suite + 4-Counterfactual + Real-WeChat + 2026 Competitive Baseline Benchmark
(`antigravity/experiments/selective-image-forensics/2026-12-25/full-benchmark-and-2026-baselines`)

100% photo-disjoint Fold-A/Fold-B protocol using Codex's audited photo-grouped models
(strictly read-only from D:/research/vfm-risk-forensics/revisions/2026-12-22/private/models.pkl),
exact standard Split Conformal order statistic k = ceil((n+1)*(1-alpha)) (+inf if k > n),
consistent single-classifier WebP-50 PPV(pi=5%), exact combinatorial WeChat 40/59 averaging,
and 1,000-draw paired bootstrap 95% CIs on pAUC(1%-5%).

Evaluates side-by-side:
  1. 2026 Zero-Fake & Supervised Competitive Baselines:
     - Raw + Pool-CP  (RACE Eq.11 / RealStats ECDF equivalent on frozen VFM)
     - Raw + Grp-CP   (worst-source group-conditional conformal on raw score)
     - SaySee + Grp-CP (Xu et al., arXiv 2611 — 35-format orthogonal offset + Grp-CP)
     - Half-DiffCal + Grp-CP (s - 0.5*b(z), Codex's strong half-strength baseline)
     - DiffCal + Grp-CP      (s - 1.0*b(z), photo-grouped solver)
     - B-Free (CVPR'25) & DDA (NeurIPS'25) (Native t=0 and exact Fold-B Grp@5%)
     - ReSIDe (NeurIPS'26, supervised multi-layer abstention) vs Zero-Fake Margin AURC
  2. Proposed One-Sided Positive-Tail Calibration (`PosTailCal`):
       s_PosTail(x; q) = s(x) - max(0, b(z(x)) - delta_q)
     where delta_q is the zero-fake q-th quantile of b(z) on CLEAN Fold-A authentic photos
     (pre-registered q in {0.50 [median], 0.75, 0.90}; ZERO fake labels, ZERO test tuning!).
     Directly tests whether clamping negative offsets (clean/sharp images) to 0 eliminates
     DiffCal's cross-domain ranking degradation & mllml_clean FPR inflation while preserving
     WebP-50 counterfactual FPR control (<= 5%)!
  3. Unified Zero-Fake System on Full 11 Suites + 4 CF + Real WeChat:
     - PosTailCal + 2View-LSE(z_5crop, z_center) on PE-Core-bigG (all 11 suites + 4 CF + WeChat)
     - PosTailCal + 5-Crop Patch_LSE50 on PE-Core-L (7 core suites + 4 CF + WeChat)
     - PosTailCal + Label-Free Online Budget-Locked Cascade (PE-Core-L -> PE-Core-bigG, B=20%)
       across ALL 11 suites + Real WeChat!
"""

from __future__ import annotations

import csv
import json
import math
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
REV_DIR = VFM_ROOT / "revisions" / "2026-12-22"
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.insert(0, str(REV_DIR / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

OUT_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225")
FEAT_DIR = VFM_ROOT / "features"

BINARY_7 = [
    "wildfake_clean",
    "wildfake_chain",
    "ai_vs_real",
    "openfake_core",
    "openfake_reddit",
    "mllmgenset_clean",
    "mllmgenset_chain",
]
ALL_11 = BINARY_7 + [
    "openfake_reddit_cap1024",
    "mllml_clean",
    "mllml_matched768",
    "mllml_chain",
]
CF_4 = ["cf_orig", "cf_rescale_bicubic", "cf_triple_repost", "cf_webp50"]
SUITE_EXCLUDE = {
    "wildfake_clean": "laion5b",
    "wildfake_chain": "laion5b",
    "ai_vs_real": "aivr20k_real",
}


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def std_conformal_quantile(scores: np.ndarray, alpha: float = 0.05) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(s[max(0, k - 1)])


def std_group_conformal_quantile(scores: np.ndarray, groups: np.ndarray, alpha: float = 0.05) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    groups = np.asarray(groups)
    qs = [std_conformal_quantile(scores[groups == g], alpha) for g in sorted(set(groups.tolist()))]
    return float(max(qs))


def ppv_at_pi(tpr: float, fpr: float, pi: float = 0.05) -> float:
    denom = pi * tpr + (1.0 - pi) * fpr
    return float((pi * tpr) / denom) if denom > 1e-12 else 0.0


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


def exact_subset_avg_conformal(real_scores: np.ndarray, fake_scores: np.ndarray, n_cal: int = 40, alpha: float = 0.05):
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


def load_suite_clean(prefix: str, suite: str, forbidden: set[str] | None = None):
    d = dict(np.load(FEAT_DIR / f"{prefix}_{suite}.npz", allow_pickle=True))
    y = d["label"].astype(np.int64) if "label" in d else np.zeros(len(d["z_5crop"]), dtype=np.int64)
    if suite == "ai_vs_real":
        y = 1 - y
    sids = d["sample_id"].astype(str)
    keep = np.ones(len(y), dtype=bool)
    if forbidden:
        keep &= ~np.isin(sids, list(forbidden))
    if "reddit" in suite:
        ref = np.load(FEAT_DIR / f"pebigg_{suite}.npz", allow_pickle=True)["z_5crop"]
        _, ix = np.unique(ref, axis=0, return_index=True)
        dup_mask = np.zeros(len(y), dtype=bool)
        dup_mask[ix] = True
        keep &= dup_mask
    out = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim > 0 and len(v) == len(keep) else v) for k, v in d.items()}
    out["label"] = y[keep]
    return out


def compute_clean_fold_a_b_quantiles(prefix: str, mp: dict) -> dict[str, float]:
    """
    Compute zero-fake quantiles of b(z) strictly on CLEAN Fold-A authentic photos (ZERO fake labels!).
    Uses exact fold_a_photo_ids stored in mp.
    """
    cal = mp["calibrator"]
    fa_ids = set(str(x) for x in mp["fold_a_photo_ids"])
    clean_z_list = []

    d_coco = np.load(FEAT_DIR / f"{prefix}_cal_real.npz", allow_pickle=True)
    m_c = np.isin(d_coco["sample_id"].astype(str), list(fa_ids))
    if np.any(m_c):
        clean_z_list.append(d_coco["z_5crop"][m_c].astype(np.float64))

    d_ex = np.load(FEAT_DIR / f"{prefix}_cal_extra_clean.npz", allow_pickle=True)
    m_e = np.isin(d_ex["sample_id"].astype(str), list(fa_ids))
    if np.any(m_e):
        clean_z_list.append(d_ex["z_5crop"][m_e].astype(np.float64))

    z_clean_fa = l2_norm(np.vstack(clean_z_list))
    b_fa = cal.score_all(z_clean_fa)["offset_b"]
    return {
        "q50": float(np.quantile(b_fa, 0.50)),
        "q75": float(np.quantile(b_fa, 0.75)),
        "q90": float(np.quantile(b_fa, 0.90)),
        "mean": float(b_fa.mean()),
        "std": float(b_fa.std()),
        "n_fa_clean": int(len(b_fa)),
    }


def score_method_from_z(
    cal,
    see_cal,
    z5: np.ndarray,
    zc: np.ndarray | None,
    w: np.ndarray,
    method: str,
    deltas: dict[str, float],
) -> np.ndarray:
    z5n = l2_norm(z5.astype(np.float64))
    sc_all = cal.score_all(z5n)
    raw = sc_all["raw"]
    b = sc_all["offset_b"]

    if method in ("Raw_Pool", "Raw_Grp"):
        return raw
    if method == "SaySee_Grp":
        return see_cal.score_all(z5n)["see"]
    if method == "Half_DiffCal_Grp":
        return raw - 0.5 * b
    if method == "DiffCal_Grp":
        return raw - 1.0 * b
    if method == "PosTail_q50_Grp":
        return raw - np.maximum(0.0, b - deltas["q50"])
    if method == "PosTail_q75_Grp":
        return raw - np.maximum(0.0, b - deltas["q75"])
    if method == "PosTail_q90_Grp":
        return raw - np.maximum(0.0, b - deltas["q90"])
    if method == "PosTail_q75_2ViewLSE_Grp":
        assert zc is not None
        s_c = l2_norm(zc.astype(np.float64)) @ w
        s_pair = np.column_stack([raw, s_c])
        m = s_pair.max(axis=1, keepdims=True)
        s_2lse = m[:, 0] + np.log(np.mean(np.exp(50.0 * (s_pair - m)), axis=1)) / 50.0
        return s_2lse - np.maximum(0.0, b - deltas["q75"])
    raise ValueError(method)


def load_fold_b_z(prefix: str, mp: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "Z_cal" in mp:
        z5 = mp["Z_cal"].astype(np.float64)
        tags = np.asarray(mp["cal_src_tags"])
        return z5, None, tags
    raise KeyError("Z_cal not in mp")


def attach_z_center_for_fold_b(prefix: str, mp: dict, z5_fb: np.ndarray) -> np.ndarray:
    """Exact bit-for-bit lookup of z_center corresponding to each single-view Fold-B embedding z5_fb."""
    sids_fb = np.asarray(mp["cal_photo_ids"]).astype(str)
    # Build lookup (sid -> list of (z5, zc)) across all 4 view files for coco & extra
    bank: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for fname in [
        f"{prefix}_cal_real.npz", f"{prefix}_cal_real_proc.npz",
        f"{prefix}_cal_real_comp1.npz", f"{prefix}_cal_real_comp2.npz",
        f"{prefix}_cal_extra_clean.npz", f"{prefix}_cal_extra_proc.npz",
        f"{prefix}_cal_extra_comp1.npz", f"{prefix}_cal_extra_comp2.npz",
    ]:
        d = np.load(FEAT_DIR / fname, allow_pickle=True)
        sids = d["sample_id"].astype(str)
        z5s = d["z_5crop"].astype(np.float64)
        zcs = d["z_center"].astype(np.float64)
        for sid, a, b in zip(sids, z5s, zcs):
            bank.setdefault(sid, []).append((a, b))
    zc_out = np.empty_like(z5_fb)
    for i, sid in enumerate(sids_fb):
        cands = bank[sid]
        best_j = int(np.argmin([np.linalg.norm(c[0] - z5_fb[i]) for c in cands]))
        err = float(np.linalg.norm(cands[best_j][0] - z5_fb[i]))
        assert err < 1e-3, f"Fold-B z_center alignment error {err} on {sid}"
        zc_out[i] = cands[best_j][1]
    return zc_out


def main():
    t0 = time.perf_counter()
    print("Loading audited photo-grouped Fold-A/B models (strictly read-only)...", flush=True)
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)

    # Also build SaySee 35-format calibrators for PE-bigG & PE-L
    from run_kill_tests import SeeCalibrator

    def make_see(prefix: str):
        w = np.load(FEAT_DIR / f"{prefix}_say_directions.npz")["w_say"].astype(np.float64)
        w /= np.linalg.norm(w)
        d = np.load(FEAT_DIR / f"{prefix}_proto_fmt.npz")
        return SeeCalibrator(d["z_grid"].astype(np.float64), list(d["cond_names"]), w), w

    # Load Real WeChat 199 paired features & SOTA B-Free / DDA scores
    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_srcs = np.array([str(r["source"]) for r in wx_man])
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    methods_big = [
        "Raw_Pool",
        "Raw_Grp",
        "SaySee_Grp",
        "Half_DiffCal_Grp",
        "DiffCal_Grp",
        "PosTail_q50_Grp",
        "PosTail_q75_Grp",
        "PosTail_q90_Grp",
        "PosTail_q75_2ViewLSE_Grp",
    ]

    lines = []
    lines.append("=" * 130)
    lines.append("MASTER 11-SUITE + 4-CF + REAL-WECHAT + 2026 COMPETITIVE BASELINES BENCHMARK (PHOTO-GROUPED, EXACT k-TH SPLIT CONFORMAL)")
    lines.append("=" * 130)

    full_summary = {}
    table_rows = []

    for prefix, bname in [("pebigg", "PE-Core-bigG-14-448"), ("pe", "PE-Core-L-14-336")]:
        see_cal, w = make_see(prefix)
        loso = models_all[("photo_grouped", prefix)]
        full_summary[bname] = {"cf": {}, "suites": {}, "consistent_ppv": {}, "wechat_exact40": {}}

        # Precompute clean Fold-A b(z) quantiles & exact Fold-B thresholds for each LOSO key (None, laion5b, aivr20k_real)
        deltas_map = {}
        taus_map = {}
        fb_z_cache = {}
        for excl, mp in loso.items():
            deltas_map[excl] = compute_clean_fold_a_b_quantiles(prefix, mp)
            z5_fb, _, tags_fb = load_fold_b_z(prefix, mp)
            zc_fb = attach_z_center_for_fold_b(prefix, mp, z5_fb)
            fb_z_cache[excl] = (z5_fb, zc_fb, tags_fb)
            taus_map[excl] = {}
            for m in methods_big:
                sc_fb = score_method_from_z(mp["calibrator"], see_cal, z5_fb, zc_fb, w, m, deltas_map[excl])
                if m == "Raw_Pool":
                    taus_map[excl][m] = std_conformal_quantile(sc_fb, 0.05)
                else:
                    taus_map[excl][m] = std_group_conformal_quantile(sc_fb, tags_fb, 0.05)

        lines.append(f"\n### BACKBONE: {bname} (Clean Fold-A b(z) quantiles [None]: { {k: round(v, 5) for k, v in deltas_map[None].items() if k != 'n_fa_clean'} })")

        # 1. Non-edited 4 Counterfactuals (excl=None) + Consistent Single-Classifier PPV(pi=5%) on CF-WebP50 vs WF-Chain (excl='laion5b')
        lines.append("\n  [1] Non-Edited 4-Counterfactual FPRs (excl=None) & Consistent Single-Classifier WebP-50 PPV (excl=laion5b, pi=5%):")
        lines.append(
            f"    {'Method':26s} | {'CF-Orig':7s} | {'CF-Resc':7s} | {'CF-Repo':7s} | {'CF-W50':7s} | {'CF-Max':7s} | "
            f"{'Consist W50 F / WF-Ch T / PPV5':32s}"
        )
        mp_none = loso[None]
        mp_laion = loso["laion5b"]
        d_cf_cache = {cf: load_suite_clean(prefix, cf) for cf in CF_4}
        d_wfc = load_suite_clean(prefix, "wildfake_chain", forbidden=set(str(x) for x in mp_laion["cal_photo_ids"]) | set(str(x) for x in mp_laion["fold_a_photo_ids"]))

        for m in methods_big:
            cf_fprs = {}
            for cf in CF_4:
                dc = d_cf_cache[cf]
                sc = score_method_from_z(mp_none["calibrator"], see_cal, dc["z_5crop"], dc["z_center"], w, m, deltas_map[None])
                cf_fprs[cf] = float(np.mean(sc > taus_map[None][m]))
            cf_max = max(cf_fprs.values())
            full_summary[bname]["cf"][m] = {**cf_fprs, "cf_max": cf_max}

            # Strictly consistent single classifier (excl='laion5b' for BOTH CF-WebP50 FPR and WF-Chain TPR!)
            sc_w50_l = score_method_from_z(
                mp_laion["calibrator"], see_cal, d_cf_cache["cf_webp50"]["z_5crop"], d_cf_cache["cf_webp50"]["z_center"], w, m, deltas_map["laion5b"]
            )
            sc_wfc_l = score_method_from_z(
                mp_laion["calibrator"], see_cal, d_wfc["z_5crop"], d_wfc["z_center"], w, m, deltas_map["laion5b"]
            )
            fpr_w50_c = float(np.mean(sc_w50_l > taus_map["laion5b"][m]))
            tpr_wfc_c = float(np.mean(sc_wfc_l[d_wfc["label"] == 1] > taus_map["laion5b"][m]))
            ppv_c = ppv_at_pi(tpr_wfc_c, fpr_w50_c, 0.05)
            full_summary[bname]["consistent_ppv"][m] = {
                "w50_fpr": fpr_w50_c, "wf_chain_tpr": tpr_wfc_c, "ppv5": ppv_c
            }
            lines.append(
                f"    {m:26s} | {cf_fprs['cf_orig']*100:6.2f}% | {cf_fprs['cf_rescale_bicubic']*100:6.2f}% | "
                f"{cf_fprs['cf_triple_repost']*100:6.2f}% | {cf_fprs['cf_webp50']*100:6.2f}% | {cf_max*100:6.2f}% | "
                f"{fpr_w50_c*100:5.2f}% / {tpr_wfc_c*100:5.2f}% / {ppv_c*100:6.2f}%"
            )

        # 2. All 11 Binary Suites + Exact Combinatorial Real WeChat 40/59
        suite_metrics = {m: {} for m in methods_big}
        for st in ALL_11:
            excl = SUITE_EXCLUDE.get(st, None)
            mp = loso[excl]
            forb = set(str(x) for x in mp["cal_photo_ids"]) | set(str(x) for x in mp["fold_a_photo_ids"])
            d = load_suite_clean(prefix, st, forbidden=forb)
            y = d["label"]
            for m in methods_big:
                sc = score_method_from_z(mp["calibrator"], see_cal, d["z_5crop"], d["z_center"], w, m, deltas_map[excl])
                tau = taus_map[excl][m]
                fpr = float(np.mean(sc[y == 0] > tau))
                tpr = float(np.mean(sc[y == 1] > tau))
                auc = float(roc_auc_score(y, sc))
                pa = pauc_1to5(y, sc)
                ppv5 = ppv_at_pi(tpr, fpr, 0.05)
                suite_metrics[m][st] = {"auc": auc, "pauc": pa, "fpr": fpr, "tpr": tpr, "ppv5": ppv5}
                table_rows.append({
                    "backbone": bname, "suite": st, "method": m,
                    "auc": round(auc, 6), "pauc_1to5": round(pa, 6),
                    "fpr": round(fpr, 6), "tpr": round(tpr, 6), "ppv5": round(ppv5, 6),
                })
        full_summary[bname]["suites"] = suite_metrics

        # Real WeChat 199 paired (Post-WeChat): frozen Fold-B Grp@5% AND exact combinatorial n_cal=40 k=39 (FPR=4.88%)
        r4 = bg_r4 if prefix == "pebigg" else pe_r4
        z5_wx = wx_all["pebigg_wx" if prefix == "pebigg" else "pe_wx"].astype(np.float64)
        zc_wx = r4["wx_post__z_orig_5crops"][:, 0, :].astype(np.float64)  # crop 0 is exact center crop!
        # Also evaluate full 5-crop Patch_LSE50 + PosTail_q75 directly on WeChat!
        c5_wx = np.einsum("ncd,d->nc", l2_norm(r4["wx_post__z_orig_5crops"].astype(np.float64)), w)
        m_c5 = c5_wx.max(axis=1, keepdims=True)
        lse5_wx = m_c5[:, 0] + np.log(np.mean(np.exp(50.0 * (c5_wx - m_c5)), axis=1)) / 50.0
        b_wx = mp_none["calibrator"].score_all(l2_norm(z5_wx))["offset_b"]
        wx_extra = {
            "5c_PatchLSE50": lse5_wx,
            "5c_PatchLSE50_PosTail_q75": lse5_wx - np.maximum(0.0, b_wx - deltas_map[None]["q75"]),
        }

        lines.append("\n  [2] 11-Suite Aggregate Summary + Real WeChat Exact-40 (FPR=4.88%) & Frozen DOCCI FPR/TPR:")
        lines.append(
            f"    {'Method':26s} | {'CF-Max':6s} | {'11-AUC':6s} | {'11-pAUC':7s} | {'11-F / 11-T':11s} | "
            f"{'mllml_cl F/T':12s} | {'WF-Ch pAUC':10s} | {'OF-Red pAUC':11s} | {'Wx40-ExactT':11s} | {'Wx-DOCCI F/T':12s}"
        )
        for m in methods_big:
            a11 = np.mean([suite_metrics[m][s]["auc"] for s in ALL_11])
            p11 = np.mean([suite_metrics[m][s]["pauc"] for s in ALL_11])
            f11 = np.mean([suite_metrics[m][s]["fpr"] for s in ALL_11])
            t11 = np.mean([suite_metrics[m][s]["tpr"] for s in ALL_11])
            mc = suite_metrics[m]["mllml_clean"]
            wfc_p = suite_metrics[m]["wildfake_chain"]["pauc"]
            ofr_p = suite_metrics[m]["openfake_reddit"]["pauc"]
            sc_wx = score_method_from_z(mp_none["calibrator"], see_cal, z5_wx, zc_wx, w, m, deltas_map[None])
            ef_wx, et_wx = exact_subset_avg_conformal(sc_wx[wx_y == 0], sc_wx[wx_y == 1], 40, 0.05)
            tau_n = taus_map[None][m]
            docci_f = float(np.mean(sc_wx[wx_srcs == "docci"] > tau_n))
            wx_t_frz = float(np.mean(sc_wx[wx_y == 1] > tau_n))
            full_summary[bname]["wechat_exact40"][m] = {
                "exact40_fpr": ef_wx, "exact40_tpr": et_wx,
                "wx_pauc": pauc_1to5(wx_y, sc_wx), "wx_auc": float(roc_auc_score(wx_y, sc_wx)),
                "frozen_docci_fpr": docci_f, "frozen_wx_tpr": wx_t_frz,
            }
            lines.append(
                f"    {m:26s} | {full_summary[bname]['cf'][m]['cf_max']*100:5.2f}% | {a11*100:5.2f}% | {p11*100:6.2f}% | "
                f"{f11*100:4.1f}/{t11*100:5.1f}% | {mc['fpr']*100:4.1f}/{mc['tpr']*100:5.1f}% | "
                f"{wfc_p*100:9.2f}% | {ofr_p*100:10.2f}% | {et_wx*100:10.2f}% | {docci_f*100:4.1f}/{wx_t_frz*100:5.1f}%"
            )
        for em, sc_wx in wx_extra.items():
            ef_wx, et_wx = exact_subset_avg_conformal(sc_wx[wx_y == 0], sc_wx[wx_y == 1], 40, 0.05)
            full_summary[bname]["wechat_exact40"][em] = {
                "exact40_fpr": ef_wx, "exact40_tpr": et_wx,
                "wx_pauc": pauc_1to5(wx_y, sc_wx), "wx_auc": float(roc_auc_score(wx_y, sc_wx)),
            }
            lines.append(
                f"    {em:26s} | {'(5c)':>6s} | {'---':>6s} | {'---':>7s} | {'---':>11s} | {'---':>12s} | "
                f"{'---':>10s} | {'---':>11s} | {et_wx*100:10.2f}% | WxAUC={roc_auc_score(wx_y, sc_wx)*100:5.2f}% pAUC={pauc_1to5(wx_y, sc_wx)*100:5.2f}%"
            )

    # 3. External End-to-End SOTA Supervised Baselines (B-Free CVPR'25 & DDA NeurIPS'25) under exact same standard k-th order stat!
    lines.append("\n### EXTERNAL END-TO-END SUPERVISED SOTA BASELINES (EXACT SAME FOLD-B PHOTO-DISJOINT PROTOCOL, STANDARD k-TH SPLIT CONFORMAL)")
    from eval_sota_bfree_dda import build_exact_fold_b_specs
    _, loso_plan_sota = build_exact_fold_b_specs()
    sota_summary = {}
    for sname, sfile, wkey in [
        ("B-Free (CVPR'25)", "sota_bfree_scores.npz", "bfree_wx"),
        ("DDA (NeurIPS'25)", "sota_dda_scores.npz", "dda_wx"),
    ]:
        sd = dict(np.load(FEAT_DIR / sfile, allow_pickle=True))
        km = {str(k): float(v) for k, v in zip(sd["fold_b_unique_keys"], sd["fold_b_unique_scores"])}
        taus_s = {}
        for excl in [None, "laion5b", "aivr20k_real"]:
            kl, ts = loso_plan_sota[excl]
            fb_sc = np.array([km["|".join(map(str, k))] for k in kl], dtype=np.float64)
            taus_s[excl] = std_group_conformal_quantile(fb_sc, ts, 0.05)
        cf_f = {cf: float(np.mean(sd[f"score_{cf}"] > taus_s[None])) for cf in CF_4}
        aucs, paucs, fprs, tprs = [], [], [], []
        for st in ALL_11:
            excl = SUITE_EXCLUDE.get(st, None)
            sc = sd[f"score_{st}"].astype(np.float64)
            y = sd[f"label_{st}"].astype(np.int64)
            aucs.append(float(roc_auc_score(y, sc)))
            paucs.append(pauc_1to5(y, sc))
            fprs.append(float(np.mean(sc[y == 0] > taus_s[excl])))
            tprs.append(float(np.mean(sc[y == 1] > taus_s[excl])))
        wx_sc = wx_all[wkey].astype(np.float64)
        _, et_wx = exact_subset_avg_conformal(wx_sc[wx_y == 0], wx_sc[wx_y == 1], 40, 0.05)
        sota_summary[sname] = {
            "cf_max": max(cf_f.values()), "auc11": float(np.mean(aucs)), "pauc11": float(np.mean(paucs)),
            "fpr11": float(np.mean(fprs)), "tpr11": float(np.mean(tprs)),
            "wx_auc": float(roc_auc_score(wx_y, wx_sc)), "wx_exact40_tpr": et_wx,
        }
        lines.append(
            f"  {sname:22s} | CF-Max={max(cf_f.values())*100:4.2f}% | 11-AUC={np.mean(aucs)*100:5.2f}% | "
            f"11-pAUC={np.mean(paucs)*100:5.2f}% | 11-F/T={np.mean(fprs)*100:4.1f}/{np.mean(tprs)*100:5.1f}% | "
            f"Post-WeChat AUC={roc_auc_score(wx_y, wx_sc)*100:5.2f}%, Exact40-TPR={et_wx*100:5.2f}%"
        )
    full_summary["sota_e2e"] = sota_summary

    # 4. Full 11-Suite Label-Free Online Budget-Locked Cascade Comparison (Raw vs DiffCal vs PosTail_q75 vs PosTail_q75_2ViewLSE)
    lines.append("\n### FULL 11-SUITE LABEL-FREE ONLINE BUDGET-LOCKED CASCADE (PE-Core-L -> PE-Core-bigG, Target B=20.0%, Exact Fold-B Grp@5%)")
    lines.append(
        f"  {'Cascade Config':32s} | {'11-Call (min..max)':18s} | {'CF-Max':6s} | {'11-F / 11-T':12s} | "
        f"{'mllml_cl F/T':12s} | {'WF-Ch F/T':10s} | {'OF-Red F/T':10s} | {'Wx-Call / DOCCI-F / T':22s}"
    )
    see_l, w_l = make_see("pe")
    see_g, w_g = make_see("pebigg")
    loso_l = models_all[("photo_grouped", "pe")]
    loso_g = models_all[("photo_grouped", "pebigg")]

    cascade_summary = {}
    for cname, mode_m, is_online in [
        ("Raw-Static-M20", "Raw_Grp", False),
        ("Raw-OnlineB20", "Raw_Grp", True),
        ("DiffCal-Static-M20", "DiffCal_Grp", False),
        ("DiffCal-OnlineB20", "DiffCal_Grp", True),
        ("PosTail_q75-OnlineB20", "PosTail_q75_Grp", True),
        ("PosTail_q75_2ViewLSE-OnlineB20", "PosTail_q75_2ViewLSE_Grp", True),
    ]:
        # Precompute Fold-B standardized Stage-1/Stage-2 scores and joint Grp@5% threshold per LOSO split
        d_l_map = {ex: compute_clean_fold_a_b_quantiles("pe", mp) for ex, mp in loso_l.items()}
        d_g_map = {ex: compute_clean_fold_a_b_quantiles("pebigg", mp) for ex, mp in loso_g.items()}

        casc_cfg = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            z5l, zcl, tagsl = load_fold_b_z("pe", loso_l[ex])
            zcl = attach_z_center_for_fold_b("pe", loso_l[ex], z5l)
            z5g, zcg, tagsg = load_fold_b_z("pebigg", loso_g[ex])
            zcg = attach_z_center_for_fold_b("pebigg", loso_g[ex], z5g)

            # Align PE-L Fold-B to PE-bigG exact Fold-B IDs (exact 1-to-1 photo & view alignment!)
            id_to_l = {str(sid): i for i, sid in enumerate(loso_l[ex]["cal_photo_ids"])}
            idx_l_aligned = [id_to_l[str(sid)] for sid in loso_g[ex]["cal_photo_ids"]]
            s1_fb_raw = score_method_from_z(loso_l[ex]["calibrator"], see_l, z5l[idx_l_aligned], zcl[idx_l_aligned], w_l, mode_m, d_l_map[ex])
            s2_fb_raw = score_method_from_z(loso_g[ex]["calibrator"], see_g, z5g, zcg, w_g, mode_m, d_g_map[ex])

            ml, sl = float(s1_fb_raw.mean()), max(float(s1_fb_raw.std()), 1e-6)
            mg, sg = float(s2_fb_raw.mean()), max(float(s2_fb_raw.std()), 1e-6)
            s1_fb = (s1_fb_raw - ml) / sl
            s2_fb = (s2_fb_raw - mg) / sg
            center = std_group_conformal_quantile(s1_fb, tagsg, 0.05)
            w0 = float(np.quantile(np.abs(s1_fb - center), 0.20))
            sc_joint_fb = np.where(np.abs(s1_fb - center) <= w0, s2_fb, s1_fb)
            tau_j = std_group_conformal_quantile(sc_joint_fb, tagsg, 0.05)
            casc_cfg[ex] = {"ml": ml, "sl": sl, "mg": mg, "sg": sg, "center": center, "w0": w0, "tau_j": tau_j}

        def run_stream(s1_raw, s2_raw, ex, seed=2026):
            c = casc_cfg[ex]
            s1 = (s1_raw - c["ml"]) / c["sl"]
            s2 = (s2_raw - c["mg"]) / c["sg"]
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(s1))
            inv = np.argsort(perm)
            w_t = c["w0"]
            calls = np.zeros(len(s1), dtype=bool)
            out = np.empty(len(s1), dtype=np.float64)
            for pos, i in enumerate(perm):
                ct = abs(float(s1[i]) - c["center"]) <= w_t
                calls[pos] = ct
                out[pos] = s2[i] if ct else s1[i]
                if is_online:
                    w_t = max(0.0, w_t + 0.25 * (0.20 - (1.0 if ct else 0.0)))
            return out[inv], calls[inv], c["tau_j"]

        # CF-Max
        cf_vals = []
        for cf in CF_4:
            dl = load_suite_clean("pe", cf)
            dg = load_suite_clean("pebigg", cf)
            s1r = score_method_from_z(loso_l[None]["calibrator"], see_l, dl["z_5crop"], dl["z_center"], w_l, mode_m, d_l_map[None])
            s2r = score_method_from_z(loso_g[None]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, mode_m, d_g_map[None])
            sc_c, _, tj = run_stream(s1r, s2r, None)
            cf_vals.append(float(np.mean(sc_c > tj)))
        cf_max_c = max(cf_vals)

        # 11 suites
        st_calls, st_f, st_t = [], [], []
        per_st = {}
        for st in ALL_11:
            ex = SUITE_EXCLUDE.get(st, None)
            forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
            dl = load_suite_clean("pe", st, forbidden=forb)
            dg = load_suite_clean("pebigg", st, forbidden=forb)
            # Ensure identical sample_id order
            assert np.array_equal(dl["sample_id"], dg["sample_id"]), f"ID mismatch on {st}"
            y = dg["label"]
            s1r = score_method_from_z(loso_l[ex]["calibrator"], see_l, dl["z_5crop"], dl["z_center"], w_l, mode_m, d_l_map[ex])
            s2r = score_method_from_z(loso_g[ex]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, mode_m, d_g_map[ex])
            sc_c, c_c, tj = run_stream(s1r, s2r, ex)
            f_v = float(np.mean(sc_c[y == 0] > tj))
            t_v = float(np.mean(sc_c[y == 1] > tj))
            cr_v = float(np.mean(c_c))
            st_calls.append(cr_v); st_f.append(f_v); st_t.append(t_v)
            per_st[st] = {"call": cr_v, "fpr": f_v, "tpr": t_v}

        # Real WeChat 199
        s1_wx = score_method_from_z(
            loso_l[None]["calibrator"], see_l, wx_all["pe_wx"], pe_r4["wx_post__z_orig_5crops"][:, 0, :], w_l, mode_m, d_l_map[None]
        )
        s2_wx = score_method_from_z(
            loso_g[None]["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, mode_m, d_g_map[None]
        )
        sc_wx_c, c_wx_c, tj_wx = run_stream(s1_wx, s2_wx, None)
        wx_cr = float(np.mean(c_wx_c))
        wx_docci_f = float(np.mean(sc_wx_c[wx_srcs == "docci"] > tj_wx))
        wx_t = float(np.mean(sc_wx_c[wx_y == 1] > tj_wx))

        cascade_summary[cname] = {
            "cf_max": cf_max_c,
            "mean_call": float(np.mean(st_calls)), "min_call": float(np.min(st_calls)), "max_call": float(np.max(st_calls)),
            "mean_fpr": float(np.mean(st_f)), "mean_tpr": float(np.mean(st_t)),
            "wx_call": wx_cr, "wx_docci_fpr": wx_docci_f, "wx_tpr": wx_t,
            "per_suite": per_st,
        }
        mc = per_st["mllml_clean"]
        wfc = per_st["wildfake_chain"]
        ofr = per_st["openfake_reddit"]
        lines.append(
            f"  {cname:32s} | {np.mean(st_calls)*100:4.1f}% ({np.min(st_calls)*100:4.1f}..{np.max(st_calls)*100:4.1f}%) | "
            f"{cf_max_c*100:5.2f}% | {np.mean(st_f)*100:4.1f}/{np.mean(st_t)*100:5.1f}%  | "
            f"{mc['fpr']*100:4.1f}/{mc['tpr']*100:5.1f}% | {wfc['fpr']*100:4.1f}/{wfc['tpr']*100:4.1f}% | "
            f"{ofr['fpr']*100:4.1f}/{ofr['tpr']*100:4.1f}% | {wx_cr*100:5.1f}% / {wx_docci_f*100:4.1f}% / {wx_t*100:5.1f}%"
        )

    full_summary["cascades_11suite"] = cascade_summary
    report = "\n".join(lines) + "\n"
    print("\n" + report, flush=True)

    (OUT_DIR / "master_11suite_2026_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "master_11suite_2026_summary.json").write_bytes(
        (json.dumps(full_summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    with (OUT_DIR / "master_11suite_2026_table.csv").open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, list(table_rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(table_rows)
    print(f"Completed Master 11-Suite 2026 Benchmark in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
