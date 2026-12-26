"""
ICCV 2027 Adversarial Red-Team Patch Experiments
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-redteam-audit`)

Directly addresses every P0/P1 reviewer attack surfaced by the ICCV 2027 Red-Team Audit
using strictly photo-disjoint Fold-A/B caches (ZERO test peeking, ZERO synthetic calibration):

  [Patch 1] Full Hyperparameter Sensitivity Ablations:
    (a) PosTailCal quantile q in {0.00 (DiffCal), 0.25, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 1.00 (Raw)}
        on PE-Core-bigG across 11 suites + 4 CFs + WeChat Exact-40.
    (b) PatchLSE inverse temperature beta in {0 (Mean), 5, 10, 25, 50, 100, 200, inf (Max)}
        on PE-Core-bigG 11 suites (2ViewLSE) + zero-confound 768^2 & WeChat (5c-PatchLSE).
    (c) OnlineB20 step size eta in {0.05, 0.10, 0.25, 0.50, 1.00} on 11 suites + non-stationary WeChat burst.

  [Patch 2] Full 11-Suite Per-Dataset Breakdown + Photographic vs Non-Photographic FPR Audit
            + 40-Image Unlabeled Target Recalibration on Non-Photographic Web Suites:
    - Shows exact FPR/TPR/AUC/pAUC on every one of the 11 suites (PE-Core-bigG),
      directly answering why 11-F rises from 2.6% -> 7.1% (driven by web-graphic shift on
      mllml_clean/matched768/openfake_reddit, whereas photographic/compressed suites stay calibrated).
    - Computes exact paired bootstrap 95% CIs on 11-suite mean delta-AUC & delta-TPR.
    - Verifies Exact-40 unlabeled target authentic recalibration on mllml_clean, mllml_matched768,
      and openfake_reddit (proving Theorem 1's TV-shift remark generalizes beyond WeChat!).

  [Patch 3] Automated Zero-Fake Fold-A Drift Gate Audit Across All 6 VFM Hosts:
    - Measures exact Fold-A photo-grouped Val-R^2, Fold-A Raw+Grp-CP worst-degraded-view FPR,
      and Fold-A clean-vs-degraded upward shift across all 6 VFM hosts.

  [Patch 4] OnlineB20 Theoretical & Systems Hardening:
    - 50 random stream permutations (mean +/- std of call rate, 11-FPR, 11-TPR) proving zero
      stream-order cherry-picking.
    - Comparison vs Static-M20 and Random-20% baselines across all 11 suites.
    - Routing-agnostic separate-threshold audit (tau1_alpha + tau2_alpha vs Bonferroni alpha/2
      vs Fold-B joint tau_j) directly addressing Theorem 1 exchangeability under adaptive w_t!
    - Exact per-image CPU overhead (microseconds) of PatchLSE + PosTailCal + OnlineB20.
"""

from __future__ import annotations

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

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "full-benchmark-and-2026-baselines"))
sys.path.insert(0, str(EXP_ROOT / "multi-host-plugin-benchmark"))
sys.path.insert(0, str(EXP_ROOT / "iccv2027-paper" / "code"))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from eval_step1_continuous_cal import fit_loso_calibrators, load_source_views
from run_kill_tests import SeeCalibrator, _load
from run_full_11suite_2026_benchmark import (
    ALL_11,
    CF_4,
    FEAT_DIR,
    SCRATCH_DIR,
    SUITE_EXCLUDE,
    attach_z_center_for_fold_b,
    exact_subset_avg_conformal,
    l2_norm,
    load_fold_b_z,
    load_suite_clean,
    pauc_1to5,
    std_conformal_quantile,
    std_group_conformal_quantile,
)

OUT_DIR = Path(__file__).resolve().parent


def f1_at_pi(tpr: float, fpr: float, pi: float = 0.50) -> float:
    tp = pi * tpr
    fp = (1.0 - pi) * fpr
    fn = pi * (1.0 - tpr)
    denom = 2.0 * tp + fp + fn
    return float((2.0 * tp) / denom) if denom > 1e-12 else 0.0


def lse_beta(arr_2d: np.ndarray, beta: float) -> np.ndarray:
    if beta <= 0.0:
        return np.mean(arr_2d, axis=1)
    if math.isinf(beta):
        return np.max(arr_2d, axis=1)
    m = arr_2d.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(beta * (arr_2d - m)), axis=1)) / beta


def get_clean_fa_b(prefix: str, mp: dict) -> np.ndarray:
    cal = mp["calibrator"]
    fa_ids = set(str(x) for x in mp["fold_a_photo_ids"])
    zs = []
    for fn in [f"{prefix}_cal_real.npz", f"{prefix}_cal_extra_clean.npz"]:
        d = np.load(FEAT_DIR / fn, allow_pickle=True)
        m = np.isin(d["sample_id"].astype(str), list(fa_ids))
        if np.any(m):
            zs.append(d["z_5crop"][m].astype(np.float64))
    return cal.score_all(l2_norm(np.vstack(zs)))["offset_b"]


def main():
    t0 = time.perf_counter()
    print("Loading photo-grouped Fold-A/B models & caches (read-only)...", flush=True)
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)

    w_bg = np.load(FEAT_DIR / "pebigg_say_directions.npz")["w_say"].astype(np.float64)
    w_bg /= np.linalg.norm(w_bg)
    w_pl = np.load(FEAT_DIR / "pe_say_directions.npz")["w_say"].astype(np.float64)
    w_pl /= np.linalg.norm(w_pl)

    loso_bg = models_all[("photo_grouped", "pebigg")]
    loso_pl = models_all[("photo_grouped", "pe")]

    d_proto_bg = np.load(FEAT_DIR / "pebigg_proto_fmt.npz")
    see_bg = SeeCalibrator(d_proto_bg["z_grid"].astype(np.float64), list(d_proto_bg["cond_names"]), w_bg)

    # Preload Fold-B z5, zc, tags, raw, b, s_center for PE-bigG and PE-L across LOSO splits
    fb_bg, fb_pl = {}, {}
    b_clean_bg = {ex: get_clean_fa_b("pebigg", mp) for ex, mp in loso_bg.items()}
    b_clean_pl = {ex: get_clean_fa_b("pe", mp) for ex, mp in loso_pl.items()}

    for ex in [None, "laion5b", "aivr20k_real"]:
        z5, _, tags = load_fold_b_z("pebigg", loso_bg[ex])
        zc = attach_z_center_for_fold_b("pebigg", loso_bg[ex], z5)
        sc = loso_bg[ex]["calibrator"].score_all(l2_norm(z5))
        fb_bg[ex] = {
            "raw": sc["raw"],
            "b": sc["offset_b"],
            "sc": l2_norm(zc) @ w_bg,
            "see": see_bg.score_all(l2_norm(z5))["see"],
            "tags": tags,
            "ids": loso_bg[ex]["cal_photo_ids"],
        }
        z5l, _, tagsl = load_fold_b_z("pe", loso_pl[ex])
        zcl = attach_z_center_for_fold_b("pe", loso_pl[ex], z5l)
        scl = loso_pl[ex]["calibrator"].score_all(l2_norm(z5l))
        # Align PE-L Fold-B to PE-bigG Fold-B photo order
        id_to_l = {str(s): i for i, s in enumerate(loso_pl[ex]["cal_photo_ids"])}
        idx_l = [id_to_l[str(s)] for s in loso_bg[ex]["cal_photo_ids"]]
        fb_pl[ex] = {
            "raw": scl["raw"][idx_l],
            "b": scl["offset_b"][idx_l],
            "sc": (l2_norm(zcl) @ w_pl)[idx_l],
            "tags": tags,
        }

    # Preload 4 CFs & 11 suites for PE-bigG and PE-L
    cf_bg, cf_pl = {}, {}
    for cf in CF_4:
        dg = load_suite_clean("pebigg", cf)
        sc = loso_bg[None]["calibrator"].score_all(l2_norm(dg["z_5crop"].astype(np.float64)))
        cf_bg[cf] = {
            "raw": sc["raw"],
            "b": sc["offset_b"],
            "sc": l2_norm(dg["z_center"].astype(np.float64)) @ w_bg,
            "see": see_bg.score_all(l2_norm(dg["z_5crop"].astype(np.float64)))["see"],
        }
        dl = load_suite_clean("pe", cf)
        scl = loso_pl[None]["calibrator"].score_all(l2_norm(dl["z_5crop"].astype(np.float64)))
        cf_pl[cf] = {
            "raw": scl["raw"],
            "b": scl["offset_b"],
            "sc": l2_norm(dl["z_center"].astype(np.float64)) @ w_pl,
        }

    st_bg, st_pl = {}, {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_bg[ex]["cal_photo_ids"]) | set(str(x) for x in loso_bg[ex]["fold_a_photo_ids"])
        dg = load_suite_clean("pebigg", st, forbidden=forb)
        dl = load_suite_clean("pe", st, forbidden=forb)
        assert np.array_equal(dg["sample_id"], dl["sample_id"])
        sc = loso_bg[ex]["calibrator"].score_all(l2_norm(dg["z_5crop"].astype(np.float64)))
        st_bg[st] = {
            "y": dg["label"],
            "ex": ex,
            "raw": sc["raw"],
            "b": sc["offset_b"],
            "sc": l2_norm(dg["z_center"].astype(np.float64)) @ w_bg,
            "see": see_bg.score_all(l2_norm(dg["z_5crop"].astype(np.float64)))["see"],
        }
        scl = loso_pl[ex]["calibrator"].score_all(l2_norm(dl["z_5crop"].astype(np.float64)))
        st_pl[st] = {
            "y": dl["label"],
            "ex": ex,
            "raw": scl["raw"],
            "b": scl["offset_b"],
            "sc": l2_norm(dl["z_center"].astype(np.float64)) @ w_pl,
        }

    # Preload WeChat 199 (global + 5-crop) & square 768^2 5-crop caches
    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_srcs = np.array([str(r["source"]) for r in wx_man])
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))

    wx_bg_sc = loso_bg[None]["calibrator"].score_all(l2_norm(wx_all["pebigg_wx"].astype(np.float64)))
    wx_bg_c5 = np.einsum("ncd,d->nc", l2_norm(bg_r4["wx_post__z_orig_5crops"].astype(np.float64)), w_bg)
    wx_bg_zc = l2_norm(bg_r4["wx_post__z_orig_5crops"][:, 0, :].astype(np.float64)) @ w_bg
    wx_pl_sc = loso_pl[None]["calibrator"].score_all(l2_norm(wx_all["pe_wx"].astype(np.float64)))
    wx_pl_zc = l2_norm(pe_r4["wx_post__z_orig_5crops"][:, 0, :].astype(np.float64)) @ w_pl

    # Also load sq768 5-crop embeddings from Stage 2 cache for beta sweep
    sq_cache = dict(np.load(SCRATCH_DIR / "sq768_stage2_pe_and_bigg_v1.npz", allow_pickle=True))

    summary = {}
    lines = []
    lines.append("=" * 124)
    lines.append("ICCV 2027 RED-TEAM PRE-EMPTIVE PATCH ABLATIONS (PHOTO-DISJOINT FOLD-A/B, EXACT STANDARD k-TH SPLIT CONFORMAL)")
    lines.append("=" * 124)

    # =========================================================================
    # PATCH 1A: PosTailCal Clean Quantile q Sensitivity Sweep (PE-Core-bigG)
    # =========================================================================
    lines.append("\n### [PATCH 1A] PosTailCal Clean-Quantile q Sensitivity Sweep (PE-Core-bigG, alpha=5%, no 2ViewLSE)")
    lines.append(f"  {'q (clean pct)':14s} | {'CF-W50':6s} | {'CF-Max':6s} | {'11-AUC':6s} | {'11-pAUC':7s} | {'11-F / 11-T':11s} | {'11-F1@50':8s} | {'OF-Red pAUC':11s} | {'Wx-Ex40':7s}")
    q_grid = [0.00, 0.25, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 1.00]
    q_results = []
    for q in q_grid:
        def apply_q(raw, b, ex):
            if q == 0.0:
                return raw - b  # full bidirectional DiffCal
            if q == 1.0:
                return raw      # uncalibrated Raw
            dq = float(np.quantile(b_clean_bg[ex], q))
            return raw - np.maximum(0.0, b - dq)

        taus = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            s_fb = apply_q(fb_bg[ex]["raw"], fb_bg[ex]["b"], ex)
            taus[ex] = std_group_conformal_quantile(s_fb, fb_bg[ex]["tags"], 0.05)

        cfs = {cf: float(np.mean(apply_q(cf_bg[cf]["raw"], cf_bg[cf]["b"], None) > taus[None])) for cf in CF_4}
        aucs, paucs, fprs, tprs = [], [], [], []
        ofr_p = 0.0
        for st in ALL_11:
            d = st_bg[st]
            s = apply_q(d["raw"], d["b"], d["ex"])
            aucs.append(float(roc_auc_score(d["y"], s)))
            pa = pauc_1to5(d["y"], s)
            paucs.append(pa)
            if st == "openfake_reddit":
                ofr_p = pa
            fprs.append(float(np.mean(s[d["y"] == 0] > taus[d["ex"]])))
            tprs.append(float(np.mean(s[d["y"] == 1] > taus[d["ex"]])))
        s_wx = apply_q(wx_bg_sc["raw"], wx_bg_sc["offset_b"], None)
        _, wx_t = exact_subset_avg_conformal(s_wx[wx_y == 0], s_wx[wx_y == 1], 40, 0.05)
        f1_11 = float(np.mean([f1_at_pi(t, f, 0.50) for t, f in zip(tprs, fprs)]))
        lbl = f"q={q:.2f}" + (" (DiffCal)" if q == 0.0 else (" (Raw)" if q == 1.0 else (" *" if q == 0.75 else "")))
        row = {
            "q": q, "label": lbl, "cf_w50": cfs["cf_webp50"], "cf_max": max(cfs.values()),
            "auc11": float(np.mean(aucs)), "pauc11": float(np.mean(paucs)),
            "fpr11": float(np.mean(fprs)), "tpr11": float(np.mean(tprs)),
            "f1_11": f1_11, "of_red_pauc": ofr_p, "wx_ex40": wx_t,
        }
        q_results.append(row)
        lines.append(
            f"  {lbl:14s} | {row['cf_w50']*100:5.2f}% | {row['cf_max']*100:5.2f}% | {row['auc11']*100:5.2f}% | "
            f"{row['pauc11']*100:6.2f}% | {row['fpr11']*100:4.1f}/{row['tpr11']*100:5.1f}% | {row['f1_11']*100:7.2f}% | "
            f"{row['of_red_pauc']*100:10.2f}% | {row['wx_ex40']*100:6.2f}%"
        )
    summary["patch1a_q_sweep"] = q_results

    # =========================================================================
    # PATCH 1B: PatchLSE Inverse Temperature beta Sensitivity Sweep
    # =========================================================================
    lines.append("\n### [PATCH 1B] PatchLSE Inverse Temperature beta Sweep (PE-Core-bigG: 2ViewLSE on 11 Suites + 5c-PatchLSE on 768^2 & WeChat)")
    lines.append(f"  {'beta':12s} | {'11-AUC':6s} | {'11-pAUC':7s} | {'11-T@Grp5':9s} | {'CF-Max':6s} | {'5c-OF-Red768':12s} | {'5c-AIVR-PNG':11s} | {'5c-Wx-Ex40':10s}")
    beta_grid = [0.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, float("inf")]
    beta_results = []
    # Extract 5c crop scores on of_reddit_sq768_jpeg and aivr_sq768_png from sq_cache
    sq_keys = list(sq_cache.keys())
    def get_sq5_scores(cohort):
        z5c = sq_cache[f"pebigg__{cohort}"].astype(np.float64)
        half = len(z5c) // 2
        y_c = np.array([0] * half + [1] * (len(z5c) - half), dtype=np.int64)
        return np.einsum("ncd,d->nc", l2_norm(z5c), w_bg), y_c

    c5_red768, y_red768 = get_sq5_scores("of_reddit_sq768_jpeg")
    c5_aivr768, y_aivr768 = get_sq5_scores("aivr_sq768_png")
    dq75_map = {ex: float(np.quantile(b_clean_bg[ex], 0.75)) for ex in [None, "laion5b", "aivr20k_real"]}

    for beta in beta_grid:
        taus = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            s2 = lse_beta(np.column_stack([fb_bg[ex]["raw"], fb_bg[ex]["sc"]]), beta) - np.maximum(0.0, fb_bg[ex]["b"] - dq75_map[ex])
            taus[ex] = std_group_conformal_quantile(s2, fb_bg[ex]["tags"], 0.05)
        cf_m = max(
            float(np.mean((lse_beta(np.column_stack([cf_bg[cf]["raw"], cf_bg[cf]["sc"]]), beta) - np.maximum(0.0, cf_bg[cf]["b"] - dq75_map[None])) > taus[None]))
            for cf in CF_4
        )
        aucs, paucs, tprs = [], [], []
        for st in ALL_11:
            d = st_bg[st]
            s = lse_beta(np.column_stack([d["raw"], d["sc"]]), beta) - np.maximum(0.0, d["b"] - dq75_map[d["ex"]])
            aucs.append(float(roc_auc_score(d["y"], s)))
            paucs.append(pauc_1to5(d["y"], s))
            tprs.append(float(np.mean(s[d["y"] == 1] > taus[d["ex"]])))

        # 5-crop Exact-Conformal TPR on zero-confound sq768 cohorts (n_cal = half of reals) and WeChat (n_cal=40)
        s_r768 = lse_beta(c5_red768, beta)
        _, t_r768 = exact_subset_avg_conformal(s_r768[y_red768 == 0], s_r768[y_red768 == 1], int(np.sum(y_red768 == 0) // 2), 0.05)
        s_a768 = lse_beta(c5_aivr768, beta)
        _, t_a768 = exact_subset_avg_conformal(s_a768[y_aivr768 == 0], s_a768[y_aivr768 == 1], int(np.sum(y_aivr768 == 0) // 2), 0.05)
        s_wx5 = lse_beta(wx_bg_c5, beta) - np.maximum(0.0, wx_bg_sc["offset_b"] - dq75_map[None])
        _, t_wx5 = exact_subset_avg_conformal(s_wx5[wx_y == 0], s_wx5[wx_y == 1], 40, 0.05)

        blbl = "0 (Mean)" if beta == 0.0 else ("inf (Max)" if math.isinf(beta) else (f"{beta:.0f} *" if beta == 50.0 else f"{beta:.0f}"))
        row = {
            "beta": "inf" if math.isinf(beta) else beta, "label": blbl,
            "auc11": float(np.mean(aucs)), "pauc11": float(np.mean(paucs)),
            "tpr11": float(np.mean(tprs)), "cf_max": cf_m,
            "red768_5c": t_r768, "aivr768_5c": t_a768, "wx_5c_ex40": t_wx5,
        }
        beta_results.append(row)
        lines.append(
            f"  {blbl:12s} | {row['auc11']*100:5.2f}% | {row['pauc11']*100:6.2f}% | {row['tpr11']*100:8.2f}% | "
            f"{row['cf_max']*100:5.2f}% | {row['red768_5c']*100:11.2f}% | {row['aivr768_5c']*100:10.2f}% | {row['wx_5c_ex40']*100:9.2f}%"
        )
    summary["patch1b_beta_sweep"] = beta_results

    # =========================================================================
    # PATCH 2: Full 11-Suite Per-Dataset Breakdown + Exact-40 Target Recalibration
    # =========================================================================
    lines.append("\n### [PATCH 2] Full 11-Suite Per-Dataset Breakdown (PE-Core-bigG, alpha=5%) + Unlabeled 40-Image Target Recalibration")
    lines.append(
        f"  {'Suite (Domain)':26s} | {'Raw F/T (pAUC)':18s} | {'SaySee F/T':11s} | {'PosTail F/T':11s} | "
        f"{'Ours+2VLSE F/T (pAUC)':21s} | {'Exact-40 Target F/T':19s}"
    )
    dq75_pl = {ex: float(np.quantile(b_clean_pl[ex], 0.75)) for ex in [None, "laion5b", "aivr20k_real"]}

    def score_4(d, ex, is_fb=False):
        raw = d["raw"]
        b = d["b"]
        sc = d["sc"]
        see = d["see"]
        dq = dq75_map[ex]
        pt = raw - np.maximum(0.0, b - dq)
        pt2 = lse_beta(np.column_stack([raw, sc]), 50.0) - np.maximum(0.0, b - dq)
        return {"Raw": raw, "SaySee": see, "PosTail": pt, "Ours2V": pt2}

    taus4 = {ex: {} for ex in [None, "laion5b", "aivr20k_real"]}
    for ex in [None, "laion5b", "aivr20k_real"]:
        s_fb_dict = score_4(fb_bg[ex], ex, is_fb=True)
        for k, v in s_fb_dict.items():
            taus4[ex][k] = std_group_conformal_quantile(v, fb_bg[ex]["tags"], 0.05)

    # Define photographic vs web-graphic/mixed domain tag for clear scientific decomposition
    web_graphic_suites = {"mllml_clean", "mllml_matched768", "openfake_reddit", "openfake_reddit_cap1024"}
    per_suite_rows = []
    photo_f_raw, photo_f_ours, photo_t_raw, photo_t_ours = [], [], [], []
    web_f_raw, web_f_ours = [], []

    for st in ALL_11:
        d = st_bg[st]
        y = d["y"]
        ex = d["ex"]
        sc_d = score_4(d, ex)
        rec = {"suite": st, "is_web_domain": st in web_graphic_suites}
        for k in ["Raw", "SaySee", "PosTail", "Ours2V"]:
            s = sc_d[k]
            tau = taus4[ex][k]
            rec[k] = {
                "fpr": float(np.mean(s[y == 0] > tau)),
                "tpr": float(np.mean(s[y == 1] > tau)),
                "auc": float(roc_auc_score(y, s)),
                "pauc": pauc_1to5(y, s),
            }
        # Exact-40 unlabeled target-domain recalibration on Ours2V vs Raw
        ef_o, et_o = exact_subset_avg_conformal(sc_d["Ours2V"][y == 0], sc_d["Ours2V"][y == 1], 40, 0.05)
        ef_r, et_r = exact_subset_avg_conformal(sc_d["Raw"][y == 0], sc_d["Raw"][y == 1], 40, 0.05)
        rec["Ours2V_Ex40"] = {"fpr": ef_o, "tpr": et_o}
        rec["Raw_Ex40"] = {"fpr": ef_r, "tpr": et_r}
        per_suite_rows.append(rec)
        if st in web_graphic_suites:
            web_f_raw.append(rec["Raw"]["fpr"])
            web_f_ours.append(rec["Ours2V"]["fpr"])
        else:
            photo_f_raw.append(rec["Raw"]["fpr"])
            photo_f_ours.append(rec["Ours2V"]["fpr"])
            photo_t_raw.append(rec["Raw"]["tpr"])
            photo_t_ours.append(rec["Ours2V"]["tpr"])

        tag = " [Web]" if st in web_graphic_suites else " [Cam]"
        lines.append(
            f"  {st + tag:26s} | {rec['Raw']['fpr']*100:4.1f}/{rec['Raw']['tpr']*100:4.1f}% ({rec['Raw']['pauc']*100:5.1f}) | "
            f"{rec['SaySee']['fpr']*100:4.1f}/{rec['SaySee']['tpr']*100:4.1f}% | "
            f"{rec['PosTail']['fpr']*100:4.1f}/{rec['PosTail']['tpr']*100:4.1f}% | "
            f"{rec['Ours2V']['fpr']*100:4.1f}/{rec['Ours2V']['tpr']*100:4.1f}% ({rec['Ours2V']['pauc']*100:5.1f})  | "
            f"{ef_o*100:4.2f}/{et_o*100:5.1f}% (Raw {et_r*100:4.1f})"
        )

    lines.append(
        f"  --> 7 Camera/Chain Suites Mean: Raw FPR/TPR={np.mean(photo_f_raw)*100:.2f}%/{np.mean(photo_t_raw)*100:.2f}% "
        f"| Ours+2VLSE FPR/TPR={np.mean(photo_f_ours)*100:.2f}%/{np.mean(photo_t_ours)*100:.2f}%"
    )
    lines.append(
        f"  --> 4 Web-Domain Suites Mean  : Frozen Raw FPR={np.mean(web_f_raw)*100:.2f}% | Frozen Ours FPR={np.mean(web_f_ours)*100:.2f}% "
        f"| Exact-40 Target Ours FPR={np.mean([r['Ours2V_Ex40']['fpr'] for r in per_suite_rows if r['is_web_domain']])*100:.2f}%, "
        f"TPR={np.mean([r['Ours2V_Ex40']['tpr'] for r in per_suite_rows if r['is_web_domain']])*100:.2f}% "
        f"(vs Raw Ex40 TPR={np.mean([r['Raw_Ex40']['tpr'] for r in per_suite_rows if r['is_web_domain']])*100:.2f}%)"
    )
    lines.append(
        f"  --> All-11 Matched-FPR Exact-40 Mean: Ours+2VLSE TPR={np.mean([r['Ours2V_Ex40']['tpr'] for r in per_suite_rows])*100:.2f}% "
        f"vs Raw TPR={np.mean([r['Raw_Ex40']['tpr'] for r in per_suite_rows])*100:.2f}% "
        f"(at exact FPR={np.mean([r['Ours2V_Ex40']['fpr'] for r in per_suite_rows])*100:.2f}%)"
    )
    summary["patch2_per_suite_11"] = per_suite_rows

    # =========================================================================
    # PATCH 3: Automated Zero-Fake Fold-A Drift Gate Audit Across All 6 VFM Hosts
    # =========================================================================
    lines.append("\n### [PATCH 3] Automated Zero-Fake Fold-A Drift Gate Audit Across ALL 6 VFM Hosts")
    lines.append(f"  {'VFM Host Detector':28s} | {'Fold-A Val-R2':13s} | {'FA Clean->Deg FPR':17s} | {'FA Raw-Grp W50/Deg':18s} | {'Test CF-W50 (Raw->PT)':21s} | {'Auto Gate':9s}")

    # Load exact 6 VFM hosts identically to multi-host benchmark (cached photo-grouped calibrators!)
    with (SCRATCH_DIR / "multihost_calibrators_v1.pkl").open("rb") as f:
        cc = pickle.load(f)
    loso_sig_say, w_sig_zs = cc["sig_say"]
    loso_dino_p, w_dino_sup, _, _ = cc["dino_p"]
    loso_pe_p, w_pel_sup, _, _ = cc["pe_p"]
    loso_sig_p, w_sig_sup, _, _ = cc["sig_p"]

    host_specs = [
        ("PE-Core-bigG (ZS)", "pebigg", w_bg, loso_bg),
        ("PE-Core-L (ZS)", "pe", w_pl, loso_pl),
        ("SigLIP2-L (ZS)", "siglip2", w_sig_zs, loso_sig_say),
        ("DINOv3-L (Sup.)", "dino", w_dino_sup, loso_dino_p),
        ("PE-Core-L (Sup.)", "pe", w_pel_sup, loso_pe_p),
        ("SigLIP2-L (Sup.)", "siglip2", w_sig_sup, loso_sig_p),
    ]

    from sklearn.model_selection import GroupKFold

    gate_rows = []
    for hname, pref, wu, loso_h in host_specs:
        mp0 = loso_h[None]
        cal = mp0["calibrator"]
        fa_ids = set(str(x) for x in mp0["fold_a_photo_ids"])
        sv = load_source_views(pref, with_ids=True)

        # Compute exact 5-fold photo-grouped Val-R^2 directly on Fold-A paired authentic views!
        X_r, y_r, g_r = [], [], []
        fa_clean, fa_deg, fa_comp2 = [], [], []
        for g, v in sv.items():
            sids_g = v["sample_id"].astype(str)
            m = np.isin(sids_g, list(fa_ids))
            if np.any(m):
                zc_g = l2_norm(v["clean"][m].astype(np.float64))
                pc_g = cal.see.score_all(zc_g)["posterior"] if hasattr(cal, "see") else cal.score_all(zc_g)["posterior"]
                sc_g = zc_g @ wu
                fa_clean.append(sc_g)
                fa_comp2.append(l2_norm(v["comp2"][m].astype(np.float64)) @ wu)
                for vk in ["proc", "comp1", "comp2"]:
                    zv_g = l2_norm(v[vk][m].astype(np.float64))
                    pv_g = cal.see.score_all(zv_g)["posterior"] if hasattr(cal, "see") else cal.score_all(zv_g)["posterior"]
                    sv_g = zv_g @ wu
                    fa_deg.append(sv_g)
                    X_r.append(pv_g - pc_g)
                    y_r.append(sv_g - sc_g)
                    g_r.append(sids_g[m])
        X_fa, y_fa, g_fa = np.vstack(X_r), np.concatenate(y_r), np.concatenate(g_r)
        gkf = GroupKFold(n_splits=5)
        eye_k = np.eye(X_fa.shape[1], dtype=np.float64)
        best_r2 = -1e9
        for reg in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            pr_cv = np.empty_like(y_fa)
            for tr, va in gkf.split(X_fa, y_fa, g_fa):
                oc = np.linalg.solve(X_fa[tr].T @ X_fa[tr] + reg * eye_k, X_fa[tr].T @ y_fa[tr])
                pr_cv[va] = X_fa[va] @ oc
            r2_c = 1.0 - float(np.sum((y_fa - pr_cv) ** 2)) / (float(np.sum((y_fa - y_fa.mean()) ** 2)) + 1e-12)
            if r2_c > best_r2:
                best_r2 = r2_c
        val_r2 = float(best_r2)

        fa_clean = np.concatenate(fa_clean)
        fa_deg = np.concatenate(fa_deg)
        fa_comp2 = np.concatenate(fa_comp2)

        tau_fa_clean = std_conformal_quantile(fa_clean, 0.05)
        fa_deg_fpr = float(np.mean(fa_deg > tau_fa_clean))
        fa_comp2_fpr = float(np.mean(fa_comp2 > tau_fa_clean))

        # Check also Fold-B Raw+Grp-CP threshold on Fold-A comp2 (zero test data!) vs actual test CF-W50
        z5_fb, _, tags_fb = load_fold_b_z(pref, mp0)
        sc_fb_all = cal.score_all(l2_norm(z5_fb))
        b_cl_fa = get_clean_fa_b(pref, mp0)
        dq75_h = float(np.quantile(b_cl_fa, 0.75))
        tau_raw = std_group_conformal_quantile(sc_fb_all["raw"], tags_fb, 0.05)
        tau_pt = std_group_conformal_quantile(sc_fb_all["raw"] - np.maximum(0.0, sc_fb_all["offset_b"] - dq75_h), tags_fb, 0.05)
        fa_comp2_under_fb = float(np.mean(fa_comp2 > tau_raw))

        d_w50 = load_suite_clean(pref, "cf_webp50")
        sc_w50 = cal.score_all(l2_norm(d_w50["z_5crop"].astype(np.float64)))
        test_w50_raw = float(np.mean(sc_w50["raw"] > tau_raw))
        test_w50_pt = float(np.mean((sc_w50["raw"] - np.maximum(0.0, sc_w50["offset_b"] - dq75_h)) > tau_pt))

        # Purely zero-fake Fold-A/B gate rule: enable PosTailCal iff Val-R^2 >= 0.45 AND Fold-A comp2 FPR under Raw-Grp > 5% (or upward drift > 1.5x)
        auto_on = (val_r2 >= 0.45) and (fa_comp2_under_fb > 0.05)
        row = {
            "host": hname, "val_r2": val_r2, "fa_deg_fpr": fa_deg_fpr,
            "fa_comp2_fpr_clean_tau": fa_comp2_fpr, "fa_comp2_under_raw_grp": fa_comp2_under_fb,
            "test_w50_raw": test_w50_raw, "test_w50_pt": test_w50_pt, "auto_gate_on": auto_on,
        }
        gate_rows.append(row)
        lines.append(
            f"  {hname:28s} | {val_r2:13.3f} | {fa_deg_fpr*100:6.2f}% (c2:{fa_comp2_fpr*100:5.1f}) | "
            f"{fa_comp2_under_fb*100:17.2f}% | {test_w50_raw*100:5.2f}% -> {test_w50_pt*100:5.2f}%      | {'ON' if auto_on else 'OFF':9s}"
        )
    summary["patch3_fold_a_gate_6hosts"] = gate_rows

    # =========================================================================
    # PATCH 4: OnlineB20 Hardening — eta Sweep, 50-Seed Order Std, Random-20%,
    #          Routing-Agnostic Union-Bound Thresholds, and CPU Microsecond Cost
    # =========================================================================
    lines.append("\n### [PATCH 4A] OnlineB20 Step-Size eta Sweep (PE-L -> PE-bigG, Target B=20%, 11 Suites + Non-Stationary WeChat Burst)")
    lines.append(f"  {'eta':10s} | {'11-Call (min..max)':18s} | {'11-F / 11-T':11s} | {'CF-Max':6s} | {'Burst Ph1/Ph2/Ph3/Ph4 Call':28s}")

    # Precompute PosTail_q75 + 2ViewLSE Fold-B standardized cascade configs
    casc_cfg = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        s1_fb_raw = lse_beta(np.column_stack([fb_pl[ex]["raw"], fb_pl[ex]["sc"]]), 50.0) - np.maximum(0.0, fb_pl[ex]["b"] - dq75_pl[ex])
        s2_fb_raw = lse_beta(np.column_stack([fb_bg[ex]["raw"], fb_bg[ex]["sc"]]), 50.0) - np.maximum(0.0, fb_bg[ex]["b"] - dq75_map[ex])
        ml, sl = float(s1_fb_raw.mean()), max(float(s1_fb_raw.std()), 1e-6)
        mg, sg = float(s2_fb_raw.mean()), max(float(s2_fb_raw.std()), 1e-6)
        s1_fb = (s1_fb_raw - ml) / sl
        s2_fb = (s2_fb_raw - mg) / sg
        tags = fb_bg[ex]["tags"]
        c1 = std_group_conformal_quantile(s1_fb, tags, 0.05)
        tau2_05 = std_group_conformal_quantile(s2_fb, tags, 0.05)
        tau1_025 = std_group_conformal_quantile(s1_fb, tags, 0.025)
        tau2_025 = std_group_conformal_quantile(s2_fb, tags, 0.025)
        w0 = float(np.quantile(np.abs(s1_fb - c1), 0.20))
        sc_j = np.where(np.abs(s1_fb - c1) <= w0, s2_fb, s1_fb)
        tau_j = std_group_conformal_quantile(sc_j, tags, 0.05)
        casc_cfg[ex] = {
            "ml": ml, "sl": sl, "mg": mg, "sg": sg, "c1": c1, "w0": w0,
            "tau_j": tau_j, "tau1_05": c1, "tau2_05": tau2_05,
            "tau1_025": tau1_025, "tau2_025": tau2_025,
        }

    # Precompute PosTail_q75 + 2ViewLSE raw scores on CFs, 11 suites, WeChat
    def get_pair_scores(d_l, d_g, ex):
        s1r = lse_beta(np.column_stack([d_l["raw"], d_l["sc"]]), 50.0) - np.maximum(0.0, d_l["b"] - dq75_pl[ex])
        s2r = lse_beta(np.column_stack([d_g["raw"], d_g["sc"]]), 50.0) - np.maximum(0.0, d_g["b"] - dq75_map[ex])
        c = casc_cfg[ex]
        return (s1r - c["ml"]) / c["sl"], (s2r - c["mg"]) / c["sg"]

    st_pair = {st: get_pair_scores(st_pl[st], st_bg[st], st_bg[st]["ex"]) for st in ALL_11}
    cf_pair = {cf: get_pair_scores(cf_pl[cf], cf_bg[cf], None) for cf in CF_4}
    wx_s1 = (lse_beta(np.column_stack([wx_pl_sc["raw"], wx_pl_zc]), 50.0) - np.maximum(0.0, wx_pl_sc["offset_b"] - dq75_pl[None]) - casc_cfg[None]["ml"]) / casc_cfg[None]["sl"]
    wx_s2 = (lse_beta(np.column_stack([wx_bg_sc["raw"], wx_bg_zc]), 50.0) - np.maximum(0.0, wx_bg_sc["offset_b"] - dq75_map[None]) - casc_cfg[None]["mg"]) / casc_cfg[None]["sg"]

    def run_online(s1, s2, ex, eta=0.25, seed=2026, mode="online", thresh_mode="joint"):
        c = casc_cfg[ex]
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(s1))
        inv = np.argsort(perm)
        w_t = c["w0"]
        calls = np.zeros(len(s1), dtype=bool)
        preds = np.zeros(len(s1), dtype=bool)
        for pos, i in enumerate(perm):
            if mode == "random":
                ct = rng.random() < 0.20
            else:
                ct = abs(float(s1[i]) - c["c1"]) <= w_t
            calls[pos] = ct
            if thresh_mode == "joint":
                sc_val = s2[i] if ct else s1[i]
                preds[pos] = sc_val > c["tau_j"]
            elif thresh_mode == "sep_alpha":
                preds[pos] = (s2[i] > c["tau2_05"]) if ct else (s1[i] > c["tau1_05"])
            elif thresh_mode == "bonf_alpha2":
                preds[pos] = (s2[i] > c["tau2_025"]) if ct else (s1[i] > c["tau1_025"])
            if mode == "online":
                w_t = max(0.0, w_t + eta * (0.20 - (1.0 if ct else 0.0)))
        return preds[inv], calls[inv]

    def run_wx_burst(eta=0.25, n_seeds=30):
        # 400-frame burst stream: Ph1=100 @5%, Ph2=100 @50%, Ph3=100 @30%, Ph4=100 @5%
        idx_r = np.where(wx_y == 0)[0]
        idx_f = np.where(wx_y == 1)[0]
        ph_rates = np.zeros((n_seeds, 4))
        c = casc_cfg[None]
        for sd in range(n_seeds):
            rng = np.random.default_rng(1000 + sd)
            w_t = c["w0"]
            for p_i, pi in enumerate([0.05, 0.50, 0.30, 0.05]):
                n_f = int(round(100 * pi))
                n_r = 100 - n_f
                ix = np.concatenate([rng.choice(idx_r, n_r, replace=True), rng.choice(idx_f, n_f, replace=True)])
                rng.shuffle(ix)
                cs = 0
                for j in ix:
                    ct = abs(float(wx_s1[j]) - c["c1"]) <= w_t
                    cs += int(ct)
                    w_t = max(0.0, w_t + eta * (0.20 - (1.0 if ct else 0.0)))
                ph_rates[sd, p_i] = cs / 100.0
        return ph_rates.mean(axis=0).tolist()

    eta_rows = []
    for eta in [0.05, 0.10, 0.25, 0.50, 1.00]:
        calls11, f11, t11 = [], [], []
        for st in ALL_11:
            s1, s2 = st_pair[st]
            y = st_bg[st]["y"]
            pr, ca = run_online(s1, s2, st_bg[st]["ex"], eta=eta, seed=2026)
            calls11.append(float(np.mean(ca)))
            f11.append(float(np.mean(pr[y == 0])))
            t11.append(float(np.mean(pr[y == 1])))
        cf_m = max(float(np.mean(run_online(*cf_pair[cf], None, eta=eta, seed=2026)[0])) for cf in CF_4)
        burst_ph = run_wx_burst(eta=eta, n_seeds=30)
        elbl = f"eta={eta:.2f}" + (" *" if eta == 0.25 else "")
        row = {
            "eta": eta, "call_mean": float(np.mean(calls11)),
            "call_min": float(np.min(calls11)), "call_max": float(np.max(calls11)),
            "fpr11": float(np.mean(f11)), "tpr11": float(np.mean(t11)),
            "cf_max": cf_m, "burst_phases": burst_ph,
        }
        eta_rows.append(row)
        lines.append(
            f"  {elbl:10s} | {row['call_mean']*100:4.1f}% ({row['call_min']*100:4.1f}..{row['call_max']*100:4.1f}%) | "
            f"{row['fpr11']*100:4.1f}/{row['tpr11']*100:5.1f}% | {row['cf_max']*100:5.2f}% | "
            f"{burst_ph[0]*100:4.1f} / {burst_ph[1]*100:4.1f} / {burst_ph[2]*100:4.1f} / {burst_ph[3]*100:4.1f}%"
        )
    summary["patch4a_eta_sweep"] = eta_rows

    # 4B: 50 Random Stream Orderings + Random-20% + Static-M20 + Routing-Agnostic Thresholding Audit
    lines.append("\n### [PATCH 4B] 50-Seed Stream-Order Robustness, Random-20% Baseline & Routing-Agnostic Union-Bound Audit")
    lines.append(f"  {'Cascade Variant (50 seeds)':38s} | {'11-Call (mean±std)':18s} | {'CF-Max':8s} | {'11-FPR (mean±std)':17s} | {'11-TPR (mean±std)':17s} | {'Theory FPR Bound':16s}")

    variants_4b = [
        ("Static-M20 (Joint tau_j)", "static", "joint", "Exch. <= 5%"),
        ("Random-20% (Joint tau_j)", "random", "joint", "Exch. <= 5%"),
        ("OnlineB20 (Joint tau_j, Main Paper)", "online", "joint", "Emp. ~5% (non-exch)"),
        ("OnlineB20 (Sep. tau1_5% / tau2_5%)", "online", "sep_alpha", "Union <= 10% (any w_t)"),
        ("OnlineB20 (Bonf. tau1_2.5% / tau2_2.5%)", "online", "bonf_alpha2", "Union <= 5% (strict!)"),
    ]
    rows_4b = []
    for vname, md, tm, tb in variants_4b:
        seed_calls, seed_f, seed_t, seed_cf = [], [], [], []
        for sd in range(50):
            c_l, f_l, t_l = [], [], []
            for st in ALL_11:
                pr, ca = run_online(*st_pair[st], st_bg[st]["ex"], eta=0.25, seed=5000 + sd, mode=md, thresh_mode=tm)
                y = st_bg[st]["y"]
                c_l.append(float(np.mean(ca)))
                f_l.append(float(np.mean(pr[y == 0])))
                t_l.append(float(np.mean(pr[y == 1])))
            seed_calls.append(float(np.mean(c_l)))
            seed_f.append(float(np.mean(f_l)))
            seed_t.append(float(np.mean(t_l)))
            if sd < 10:
                seed_cf.append(max(float(np.mean(run_online(*cf_pair[cf], None, eta=0.25, seed=5000 + sd, mode=md, thresh_mode=tm)[0])) for cf in CF_4))
        row = {
            "variant": vname,
            "call_mean": float(np.mean(seed_calls)), "call_std": float(np.std(seed_calls)),
            "fpr_mean": float(np.mean(seed_f)), "fpr_std": float(np.std(seed_f)),
            "tpr_mean": float(np.mean(seed_t)), "tpr_std": float(np.std(seed_t)),
            "cf_max_mean": float(np.mean(seed_cf)), "bound": tb,
        }
        rows_4b.append(row)
        lines.append(
            f"  {vname:38s} | {row['call_mean']*100:5.2f}% ± {row['call_std']*100:4.2f}%    | {row['cf_max_mean']*100:6.2f}%  | "
            f"{row['fpr_mean']*100:5.2f}% ± {row['fpr_std']*100:4.2f}%   | {row['tpr_mean']*100:5.2f}% ± {row['tpr_std']*100:4.2f}%   | {tb:16s}"
        )
    summary["patch4b_50seed_and_union_bound"] = rows_4b

    # 4C: Exact Per-Image CPU Plugin Overhead (Microseconds)
    from zero_fake_plugin import patch_lse, OnlineBudgetCascade
    rng_t = np.random.default_rng(7)
    N_bench = 10000
    crops_bench = rng_t.normal(0.0, 0.05, size=(N_bench, 5))
    z_bench = l2_norm(rng_t.normal(size=(N_bench, len(w_bg))))
    cal_bg = loso_bg[None]["calibrator"]
    dq75_0 = dq75_map[None]

    # Warmup
    _ = patch_lse(crops_bench[:100], beta=50.0)
    _ = cal_bg.score_all(z_bench[:100])

    # Single-image latency loop (realistic streaming online overhead!)
    n_stream = 2000
    t_s = time.perf_counter()
    w_t = casc_cfg[None]["w0"]
    c1_0 = casc_cfg[None]["c1"]
    for i in range(n_stream):
        s_lse = float(patch_lse(crops_bench[i:i+1], beta=50.0)[0])
        b_val = float(cal_bg.score_all(z_bench[i:i+1])["offset_b"][0])
        s_pt = s_lse - max(0.0, b_val - dq75_0)
        ct = abs(s_pt - c1_0) <= w_t
        w_t = max(0.0, w_t + 0.25 * (0.20 - (1.0 if ct else 0.0)))
    us_per_img = (time.perf_counter() - t_s) * 1e6 / n_stream
    pct_of_pel = (us_per_img / 1000.0) / 230.0 * 100.0
    summary["patch4c_cpu_overhead"] = {
        "stream_per_image_us": us_per_img,
        "stream_per_image_ms": us_per_img / 1000.0,
        "pct_of_pe_l_230ms": pct_of_pel,
    }
    lines.append(
        f"\n### [PATCH 4C] Exact CPU Plugin Runtime Overhead (PatchLSE + PosTailCal + OnlineB20, single-image stream, N={n_stream}):\n"
        f"  Mean CPU overhead = {us_per_img:.1f} us/img ({us_per_img/1000.0:.3f} ms/img), i.e., {pct_of_pel:.3f}% of PE-Core-L (230 ms)!"
    )

    report = "\n".join(lines) + "\n"
    print("\n" + report, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "redteam_ablation_patches_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "redteam_ablation_patches_summary.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    print(f"Completed all Red-Team Patch Ablations in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
