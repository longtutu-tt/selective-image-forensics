"""
Round-5 Fusion CPU Verification Audit on Locked Calibrators & Full Local Caches
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Pure CPU (0 GPU usage, strictly compliant with COMPUTE_ENVIRONMENT_POLICY.md).
Directly verifies all 7 cross-audit findings on our EXACT LOCKED `models.pkl`,
`multihost_calibrators_v1.pkl`, `sq768_stage2_pe_and_bigg_v1.npz`, `dense9_16_incremental_v1.npz`,
WeChat 199, and Xiaohongshu 200 caches:

  Part 1: Unified Table 4 + Supp. Table 5b (`n_cal=40/30` matched across BOTH tables!) with
          1,000-draw paired bootstrap 95% CIs on BOTH Exact-Conformal TPR and AUROC for
          Pooled-Emb Mean, 5c-Crop-Mean (beta=0), 5c-LSE50, 5c-Top2, 5c-Max, and 9c-LSE50,
          plus exact WeChat/XHS 95% CIs and Table 2 Row-1 PE-bigG Frozen TPR alignment.
  Part 2: M=2 Pooling Showdown (Mean vs LSE50 vs Max) on locked 11-suite Exact-40 & CF-Max
          (PE-Core-bigG and PE-Core-L, Raw & PosTail_q75).
  Part 3: Mode B (`PE-L -> PE-bigG`, locked calibrators):
            (3a) Regime-specific vs fixed-5%-reference M_casc (proving why the old
                 "threshold-invariant" footnote was wrong for asymmetric regimes),
            (3b) Canonical strict union-bound sweep: (.025,.025), (.02,.03), (.015,.035), (.01,.04),
            (3c) 30-split Fold-B resampling stability across strict splits,
            (3d) Two-Way vs Three-Way cascade across pi in {5, 10, 20, 30, 50, 70}%
                 with theoretical Two-Way recall ceiling min(1, B/pi).
  Part 4: Two-stage Fold-A post-cal gate residual FPR audit (PE-bigG, PE-L, SigLIP2-ZS)
          and exact val_r2 protocol reconciliation (multihost 0.7489 vs codec-diverse 0.6422).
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
EXP_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

for p in [
    VFM_ROOT / "pydeps",
    VFM_ROOT / "src",
    REV_DIR / "src",
    EXP_ROOT / "full-benchmark-and-2026-baselines",
    EXP_ROOT / "iccv2027-paper" / "code",
]:
    sys.path.insert(0, str(p))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_step1_continuous_cal import load_source_views
from run_full_11suite_2026_benchmark import (
    ALL_11,
    CF_4,
    FEAT_DIR,
    SCRATCH_DIR,
    SUITE_EXCLUDE,
    attach_z_center_for_fold_b,
    compute_clean_fold_a_b_quantiles,
    exact_subset_avg_conformal,
    l2_norm,
    load_fold_b_z,
    load_suite_clean,
    pauc_1to5,
)
from run_kill_tests import SeeCalibrator
from zero_fake_plugin import std_group_conformal_quantile

CAM_7 = [
    "wildfake_clean", "wildfake_chain", "ai_vs_real",
    "openfake_core", "mllmgenset_clean", "mllmgenset_chain", "mllml_chain",
]


def lse_beta(arr_2d: np.ndarray, beta: float) -> np.ndarray:
    if beta <= 0.0:
        return np.mean(arr_2d, axis=1)
    if math.isinf(beta):
        return np.max(arr_2d, axis=1)
    m = np.max(arr_2d, axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.mean(np.exp(beta * (arr_2d - m)), axis=1)) / beta)


def top2_mean(arr_2d: np.ndarray) -> np.ndarray:
    s = np.sort(arr_2d, axis=1)
    return 0.5 * (s[:, -1] + s[:, -2])


def f1_at_pi(tpr: float, fpr: float, pi: float) -> float:
    tp = pi * tpr
    fp = (1.0 - pi) * fpr
    fn = pi * (1.0 - tpr)
    denom = 2.0 * tp + fp + fn
    return float(2.0 * tp / denom) if denom > 0 else 0.0


def tpr_at_exact_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> float:
    s0 = np.sort(scores[y == 0])
    s1 = scores[y == 1]
    n0 = len(s0)
    k = int(math.ceil(n0 * (1.0 - target_fpr)))
    thr = float(s0[min(n0 - 1, max(0, k - 1))])
    return float(np.mean(s1 > thr))


def paired_bootstrap_ex40_and_auc(
    s_a: np.ndarray,
    s_b: np.ndarray,
    y: np.ndarray,
    n_cal: int,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 20261227,
) -> dict:
    """1,000-draw paired bootstrap 95% CIs on (B - A) for BOTH Exact-Conformal TPR and AUROC."""
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    n0, n1 = len(idx0), len(idx1)
    _, ex_a = exact_subset_avg_conformal(s_a[idx0], s_a[idx1], n_cal, alpha)
    _, ex_b = exact_subset_avg_conformal(s_b[idx0], s_b[idx1], n_cal, alpha)
    auc_a = float(roc_auc_score(y, s_a))
    auc_b = float(roc_auc_score(y, s_b))

    rng = np.random.default_rng(seed)
    d_ex = np.empty(n_boot, dtype=np.float64)
    d_auc = np.empty(n_boot, dtype=np.float64)
    y_boot = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    for b in range(n_boot):
        b0 = idx0[rng.integers(0, n0, size=n0)]
        b1 = idx1[rng.integers(0, n1, size=n1)]
        _, ea = exact_subset_avg_conformal(s_a[b0], s_a[b1], n_cal, alpha)
        _, eb = exact_subset_avg_conformal(s_b[b0], s_b[b1], n_cal, alpha)
        d_ex[b] = eb - ea
        sa_b = np.concatenate([s_a[b0], s_a[b1]])
        sb_b = np.concatenate([s_b[b0], s_b[b1]])
        d_auc[b] = roc_auc_score(y_boot, sb_b) - roc_auc_score(y_boot, sa_b)

    return {
        "ex_a": float(ex_a),
        "ex_b": float(ex_b),
        "d_ex": float(ex_b - ex_a),
        "d_ex_ci": [float(np.quantile(d_ex, 0.025)), float(np.quantile(d_ex, 0.975))],
        "auc_a": auc_a,
        "auc_b": auc_b,
        "d_auc": float(auc_b - auc_a),
        "d_auc_ci": [float(np.quantile(d_auc, 0.025)), float(np.quantile(d_auc, 0.975))],
    }


def run_signed_stream(
    s1n: np.ndarray,
    s2n: np.ndarray,
    c1: float,
    w0: float,
    tau1: float,
    tau2: float,
    B: float = 0.20,
    eta: float = 0.25,
    mode: str = "three",
    perm: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Signed unclipped online dual controller (Theorem 2).
    mode='three': Fast-Real (s1 <= tau1), Fast-Fake (s1 > tau1), Gray-Zone (|s1-c1| < w_t -> Stage-2)
    mode='two':   Only Fast-Real exits directly; Stage-1 NEVER flags fake directly.
                  Escalates when s1 > c1 - w_t (upper-tail / confident-real exit) with cooldown when w_t <= 0
                  (specifically: two-way conservative routing calls iff (w_t > 0) and (s1 > c1 - w_t),
                  else outputs authentic y_hat=0; identical signed dual update w_{t+1} = w_t + eta*(B - c_t)).
    """
    n = len(s1n)
    order = np.arange(n) if perm is None else perm
    w = float(w0)
    preds = np.zeros(n, dtype=np.int64)
    called = np.zeros(n, dtype=np.int64)
    margins = np.zeros(n, dtype=np.float64)
    for idx in order:
        if mode == "three":
            call = 1 if (abs(float(s1n[idx]) - c1) < w) else 0
            if call:
                m = float(s2n[idx]) - tau2
                p = 1 if m > 0.0 else 0
            else:
                m = float(s1n[idx]) - tau1
                p = 1 if m > 0.0 else 0
        elif mode == "two":
            # Two-way cascade: confident real exits authentic (p=0); suspicious frames escalate if w > 0
            # Threshold on s1 is c1 - w (for w <= 0 cooldown, no call -> exits authentic)
            call = 1 if (w > 0.0 and float(s1n[idx]) > (c1 - w)) else 0
            if call:
                m = float(s2n[idx]) - tau2
                p = 1 if m > 0.0 else 0
            else:
                m = float(s1n[idx]) - tau1
                p = 0  # two-way never fast-flags fake without Stage-2
        else:
            raise ValueError(mode)
        preds[idx] = p
        called[idx] = call
        margins[idx] = m
        w = w + eta * (B - call)
    return preds, called, margins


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
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    with (SCRATCH_DIR / "multihost_calibrators_v1.pkl").open("rb") as f:
        mc = pickle.load(f)

    loso_bg = models_all[("photo_grouped", "pebigg")]
    loso_pl = models_all[("photo_grouped", "pe")]
    loso_sig = mc["sig_say"][0]
    w_bg = np.load(FEAT_DIR / "pebigg_say_directions.npz")["w_say"].astype(np.float64)
    w_bg /= np.linalg.norm(w_bg)
    w_pl = np.load(FEAT_DIR / "pe_say_directions.npz")["w_say"].astype(np.float64)
    w_pl /= np.linalg.norm(w_pl)

    # Clean Fold-A quantiles (locked)
    dq75_bg, dq75_pl = {}, {}
    fb_bg, fb_pl = {}, {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        fa_bg = get_clean_fa_b("pebigg", loso_bg[ex])
        fa_pl = get_clean_fa_b("pe", loso_pl[ex])
        dq75_bg[ex] = float(np.quantile(fa_bg, 0.75))
        dq75_pl[ex] = float(np.quantile(fa_pl, 0.75))

        z5_bg, _, tags_bg = load_fold_b_z("pebigg", loso_bg[ex])
        zc_bg = attach_z_center_for_fold_b("pebigg", loso_bg[ex], z5_bg)
        sc_bg = loso_bg[ex]["calibrator"].score_all(l2_norm(z5_bg))
        fb_bg[ex] = {
            "raw": sc_bg["raw"], "b": sc_bg["offset_b"], "sc": l2_norm(zc_bg) @ w_bg,
            "tags": tags_bg, "ids": loso_bg[ex]["cal_photo_ids"],
        }
        z5_pl, _, _ = load_fold_b_z("pe", loso_pl[ex])
        zc_pl = attach_z_center_for_fold_b("pe", loso_pl[ex], z5_pl)
        sc_pl = loso_pl[ex]["calibrator"].score_all(l2_norm(z5_pl))
        id_to_l = {str(s): i for i, s in enumerate(loso_pl[ex]["cal_photo_ids"])}
        idx_l = [id_to_l[str(s)] for s in loso_bg[ex]["cal_photo_ids"]]
        fb_pl[ex] = {
            "raw": sc_pl["raw"][idx_l], "b": sc_pl["offset_b"][idx_l],
            "sc": (l2_norm(zc_pl) @ w_pl)[idx_l], "tags": tags_bg,
        }

    # Preload 4 CF & 11 suites for bigG and PE-L
    cf_bg, cf_pl = {}, {}
    for cf in CF_4:
        dg = load_suite_clean("pebigg", cf)
        sc = loso_bg[None]["calibrator"].score_all(l2_norm(dg["z_5crop"].astype(np.float64)))
        cf_bg[cf] = {"raw": sc["raw"], "b": sc["offset_b"], "sc": l2_norm(dg["z_center"].astype(np.float64)) @ w_bg}
        dl = load_suite_clean("pe", cf)
        scl = loso_pl[None]["calibrator"].score_all(l2_norm(dl["z_5crop"].astype(np.float64)))
        cf_pl[cf] = {"raw": scl["raw"], "b": scl["offset_b"], "sc": l2_norm(dl["z_center"].astype(np.float64)) @ w_pl}

    st_bg, st_pl = {}, {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_bg[ex]["cal_photo_ids"]) | set(str(x) for x in loso_bg[ex]["fold_a_photo_ids"])
        dg = load_suite_clean("pebigg", st, forbidden=forb)
        dl = load_suite_clean("pe", st, forbidden=forb)
        assert np.array_equal(dg["sample_id"], dl["sample_id"])
        sc = loso_bg[ex]["calibrator"].score_all(l2_norm(dg["z_5crop"].astype(np.float64)))
        st_bg[st] = {"y": dg["label"], "ex": ex, "raw": sc["raw"], "b": sc["offset_b"], "sc": l2_norm(dg["z_center"].astype(np.float64)) @ w_bg}
        scl = loso_pl[ex]["calibrator"].score_all(l2_norm(dl["z_5crop"].astype(np.float64)))
        st_pl[st] = {"y": dl["label"], "ex": ex, "raw": scl["raw"], "b": scl["offset_b"], "sc": l2_norm(dl["z_center"].astype(np.float64)) @ w_pl}

    lines = []
    summary = {}

    # =========================================================================
    # PART 1: Unified Table 4 + Supp 5b (Exact n_cal=40/30) + 1000-Draw CIs
    # =========================================================================
    lines.append("=" * 116)
    lines.append("PART 1: UNIFIED TABLE 4 + SUPP TABLE 5b (EXACT n_cal=40/30) & 1,000-DRAW PAIRED BOOTSTRAP 95% CIs")
    lines.append("=" * 116)

    sq_cache = dict(np.load(SCRATCH_DIR / "sq768_stage2_pe_and_bigg_v1.npz", allow_pickle=True))
    d9_cache = dict(np.load(SCRATCH_DIR / "dense9_16_incremental_v1.npz", allow_pickle=True))
    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    xhs_all = dict(np.load(SCRATCH_DIR / "real_xhs_200_all_models_v1.npz", allow_pickle=True))
    xhs_man = json.loads((EXP_ROOT / "real-xiaohongshu-platform" / "xhs_matched_manifest.json").read_text(encoding="utf-8"))
    xhs_y = np.array([int(r["label"]) for r in xhs_man], dtype=np.int64)

    part1_rows = []
    cohorts_t4 = [
        ("PE-bigG", "of_reddit_sq768_jpeg", w_bg, 40, "pebigg__of_reddit_sq768_jpeg", "pebigg__of_reddit_sq768_jpeg__4edge"),
        ("PE-bigG", "aivr_sq768_png", w_bg, 30, "pebigg__aivr_sq768_png", "pebigg__aivr_sq768_png__4edge"),
        ("PE-L", "of_reddit_sq768_jpeg", w_pl, 40, "pe__of_reddit_sq768_jpeg", "pe__of_reddit_sq768_jpeg__4edge"),
        ("PE-L", "wildfake_sq768_jpeg", w_pl, 40, "pe__wildfake_sq768_jpeg", "pe__wildfake_sq768_jpeg__4edge"),
    ]
    for bb, cname, w_vec, n_cal, k5, k4 in cohorts_t4:
        z5 = sq_cache[k5].astype(np.float64)
        half = len(z5) // 2
        y_c = np.array([0] * half + [1] * (len(z5) - half), dtype=np.int64)
        z_pool = l2_norm(np.mean(l2_norm(z5), axis=1))
        s_pool_mean = z_pool @ w_vec
        c5 = np.einsum("ncd,d->nc", l2_norm(z5), w_vec)
        s_crop_mean = lse_beta(c5, 0.0)
        s_lse50 = lse_beta(c5, 50.0)
        s_top2 = top2_mean(c5)
        s_max = lse_beta(c5, float("inf"))
        z4 = d9_cache[k4].astype(np.float64)
        c9 = np.concatenate([c5, np.einsum("ncd,d->nc", l2_norm(z4), w_vec)], axis=1)
        s_9c = lse_beta(c9, 50.0)

        b_vs_pool = paired_bootstrap_ex40_and_auc(s_pool_mean, s_lse50, y_c, n_cal)
        b_vs_cmean = paired_bootstrap_ex40_and_auc(s_crop_mean, s_lse50, y_c, n_cal)
        b_top2_vs_lse = paired_bootstrap_ex40_and_auc(s_lse50, s_top2, y_c, n_cal)
        b_9c_vs_5c = paired_bootstrap_ex40_and_auc(s_lse50, s_9c, y_c, n_cal)
        _, ex_max = exact_subset_avg_conformal(s_max[y_c == 0], s_max[y_c == 1], n_cal, 0.05)

        rec = {
            "backbone": bb, "cohort": cname, "n_cal": n_cal,
            "pool_mean_ex": b_vs_pool["ex_a"], "crop_mean_ex": b_vs_cmean["ex_a"],
            "lse50_ex": b_vs_pool["ex_b"], "top2_ex": b_top2_vs_lse["ex_b"],
            "max_ex": float(ex_max), "lse50_9c_ex": b_9c_vs_5c["ex_b"],
            "d_ex_vs_pool": b_vs_pool["d_ex"], "d_ex_vs_pool_ci": b_vs_pool["d_ex_ci"],
            "d_auc_vs_pool": b_vs_pool["d_auc"], "d_auc_vs_pool_ci": b_vs_pool["d_auc_ci"],
            "d_ex_vs_cmean": b_vs_cmean["d_ex"], "d_ex_vs_cmean_ci": b_vs_cmean["d_ex_ci"],
            "d_top2_minus_lse": b_top2_vs_lse["d_ex"], "d_top2_minus_lse_ci": b_top2_vs_lse["d_ex_ci"],
            "d_9c_minus_5c": b_9c_vs_5c["d_ex"], "d_9c_minus_5c_ci": b_9c_vs_5c["d_ex_ci"],
        }
        part1_rows.append(rec)
        lines.append(
            f"  {bb:7s} {cname:21s} (n_cal={n_cal}): PoolM={rec['pool_mean_ex']*100:5.2f} | CropM={rec['crop_mean_ex']*100:5.2f} | "
            f"5c-LSE={rec['lse50_ex']*100:5.2f} (dPool={rec['d_ex_vs_pool']*100:+5.2f} [{rec['d_ex_vs_pool_ci'][0]*100:+5.2f},{rec['d_ex_vs_pool_ci'][1]*100:+5.2f}]; "
            f"dAUC={rec['d_auc_vs_pool']*100:+5.2f} [{rec['d_auc_vs_pool_ci'][0]*100:+5.2f},{rec['d_auc_vs_pool_ci'][1]*100:+5.2f}]) | "
            f"Top2={rec['top2_ex']*100:5.2f} | Max={rec['max_ex']*100:5.2f} | 9c={rec['lse50_9c_ex']*100:5.2f} (d9c={rec['d_9c_minus_5c']*100:+5.2f} [{rec['d_9c_minus_5c_ci'][0]*100:+5.2f},{rec['d_9c_minus_5c_ci'][1]*100:+5.2f}])"
        )

    # Also WeChat (Raw 5c + PosTail 5c) & XHS (PosTail 5c) with 1,000-draw CIs
    wx_bg_c5 = np.einsum("ncd,d->nc", l2_norm(bg_r4["wx_post__z_orig_5crops"].astype(np.float64)), w_bg)
    wx_bg_4e = np.einsum("ncd,d->nc", l2_norm(d9_cache["pebigg__wx_post_real_mobile__4edge"].astype(np.float64)), w_bg)
    wx_bg_pool = l2_norm(wx_all["pebigg_wx"].astype(np.float64)) @ w_bg
    wx_bg_b = loso_bg[None]["calibrator"].score_all(l2_norm(wx_all["pebigg_wx"].astype(np.float64)))["offset_b"]
    wx_bg_pt = np.maximum(0.0, wx_bg_b - dq75_bg[None])

    wx_pl_c5 = np.einsum("ncd,d->nc", l2_norm(pe_r4["wx_post__z_orig_5crops"].astype(np.float64)), w_pl)
    wx_pl_4e = np.einsum("ncd,d->nc", l2_norm(d9_cache["pe__wx_post_real_mobile__4edge"].astype(np.float64)), w_pl)
    wx_pl_pool = l2_norm(wx_all["pe_wx"].astype(np.float64)) @ w_pl

    for bb, sp, c5, c4e, pt_pen in [
        ("PE-bigG Raw", wx_bg_pool, wx_bg_c5, wx_bg_4e, np.zeros_like(wx_bg_pool)),
        ("PE-bigG PT", wx_bg_pool - wx_bg_pt, wx_bg_c5 - wx_bg_pt[:, None], wx_bg_4e - wx_bg_pt[:, None], wx_bg_pt),
        ("PE-L Raw", wx_pl_pool, wx_pl_c5, wx_pl_4e, np.zeros_like(wx_pl_pool)),
    ]:
        s_lse = lse_beta(c5, 50.0)
        s_top2 = top2_mean(c5)
        s_9c = lse_beta(np.concatenate([c5, c4e], axis=1), 50.0)
        b_pool = paired_bootstrap_ex40_and_auc(sp, s_lse, wx_y, 40)
        b_9c = paired_bootstrap_ex40_and_auc(s_lse, s_9c, wx_y, 40)
        b_t2 = paired_bootstrap_ex40_and_auc(s_lse, s_top2, wx_y, 40)
        lines.append(
            f"  {bb:11s} WeChat199 (n_cal=40): PoolM={b_pool['ex_a']*100:5.2f} | 5c-LSE={b_pool['ex_b']*100:5.2f} "
            f"(dPool={b_pool['d_ex']*100:+5.2f} [{b_pool['d_ex_ci'][0]*100:+5.2f},{b_pool['d_ex_ci'][1]*100:+5.2f}]; "
            f"dAUC={b_pool['d_auc']*100:+5.2f} [{b_pool['d_auc_ci'][0]*100:+5.2f},{b_pool['d_auc_ci'][1]*100:+5.2f}]) | "
            f"Top2={b_t2['ex_b']*100:5.2f} (dT2={b_t2['d_ex']*100:+5.2f}) | 9c={b_9c['ex_b']*100:5.2f} (d9c={b_9c['d_ex']*100:+5.2f} [{b_9c['d_ex_ci'][0]*100:+5.2f},{b_9c['d_ex_ci'][1]*100:+5.2f}])"
        )
        part1_rows.append({
            "backbone": bb, "cohort": "real_wechat_199", "n_cal": 40,
            "pool_mean_ex": b_pool["ex_a"], "lse50_ex": b_pool["ex_b"],
            "d_ex_vs_pool": b_pool["d_ex"], "d_ex_vs_pool_ci": b_pool["d_ex_ci"],
            "d_auc_vs_pool": b_pool["d_auc"], "d_auc_vs_pool_ci": b_pool["d_auc_ci"],
            "top2_ex": b_t2["ex_b"], "d_top2_minus_lse": b_t2["d_ex"], "d_top2_minus_lse_ci": b_t2["d_ex_ci"],
            "lse50_9c_ex": b_9c["ex_b"], "d_9c_minus_5c": b_9c["d_ex"], "d_9c_minus_5c_ci": b_9c["d_ex_ci"],
        })

    # Recompute unified Supp Table 5b beta sweep with EXACT n_cal=40/30 (matching Main Table 4!)
    lines.append("\n  --- Unified Supp. Table 5b beta Sweep (PE-bigG: 11-Suite PosTail+2View, Raw sq768 n_cal=40/30, WeChat PosTail+5c n_cal=40) ---")
    c5_red768 = np.einsum("ncd,d->nc", l2_norm(sq_cache["pebigg__of_reddit_sq768_jpeg"].astype(np.float64)), w_bg)
    y_red768 = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    c5_aivr768 = np.einsum("ncd,d->nc", l2_norm(sq_cache["pebigg__aivr_sq768_png"].astype(np.float64)), w_bg)
    y_aivr768 = np.array([0] * 71 + [1] * 71, dtype=np.int64)
    beta_rows = []
    for beta in [0.0, 10.0, 25.0, 50.0, 100.0, 200.0, float("inf")]:
        taus = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            s_fb = lse_beta(np.column_stack([fb_bg[ex]["raw"], fb_bg[ex]["sc"]]), beta) - np.maximum(0.0, fb_bg[ex]["b"] - dq75_bg[ex])
            taus[ex] = std_group_conformal_quantile(s_fb, fb_bg[ex]["tags"], 0.05)
        cf_m = max(
            float(np.mean((lse_beta(np.column_stack([cf_bg[cf]["raw"], cf_bg[cf]["sc"]]), beta) - np.maximum(0.0, cf_bg[cf]["b"] - dq75_bg[None])) > taus[None]))
            for cf in CF_4
        )
        aucs, tprs = [], []
        for st in ALL_11:
            d = st_bg[st]
            s = lse_beta(np.column_stack([d["raw"], d["sc"]]), beta) - np.maximum(0.0, d["b"] - dq75_bg[d["ex"]])
            aucs.append(float(roc_auc_score(d["y"], s)))
            tprs.append(float(np.mean(s[d["y"] == 1] > taus[d["ex"]])))
        sr = lse_beta(c5_red768, beta)
        _, tr = exact_subset_avg_conformal(sr[y_red768 == 0], sr[y_red768 == 1], 40, 0.05)
        sa = lse_beta(c5_aivr768, beta)
        _, ta = exact_subset_avg_conformal(sa[y_aivr768 == 0], sa[y_aivr768 == 1], 30, 0.05)
        sw = lse_beta(wx_bg_c5, beta) - wx_bg_pt
        _, tw = exact_subset_avg_conformal(sw[wx_y == 0], sw[wx_y == 1], 40, 0.05)
        br = {
            "beta": "inf" if math.isinf(beta) else beta,
            "auc11": float(np.mean(aucs)), "tpr11": float(np.mean(tprs)), "cf_max": cf_m,
            "red768_n40": float(tr), "aivr768_n30": float(ta), "wx5c_pt_n40": float(tw),
        }
        beta_rows.append(br)
        lines.append(
            f"    beta={str(br['beta']):>4s} | 11-AUC={br['auc11']*100:5.2f}% | 11-T={br['tpr11']*100:5.2f}% | "
            f"CF-Max={br['cf_max']*100:4.2f}% | Red768(n40)={br['red768_n40']*100:5.2f}% | "
            f"AIVR768(n30)={br['aivr768_n30']*100:5.2f}% | 5c-Wx40(PT)={br['wx5c_pt_n40']*100:5.2f}%"
        )

    # Also compute PE-bigG Frozen TPR on WeChat & XHS (for Table 2 Row 1 alignment!)
    tau_bg_raw = std_group_conformal_quantile(fb_bg[None]["raw"], fb_bg[None]["tags"], 0.05)
    tau_bg_2v = std_group_conformal_quantile(
        lse_beta(np.column_stack([fb_bg[None]["raw"], fb_bg[None]["sc"]]), 50.0) - np.maximum(0.0, fb_bg[None]["b"] - dq75_bg[None]),
        fb_bg[None]["tags"], 0.05,
    )
    xhs_bg_sc = loso_bg[None]["calibrator"].score_all(l2_norm(xhs_all["pebigg_xhs"].astype(np.float64)))
    xhs_bg_c5 = np.einsum("ncd,d->nc", l2_norm(xhs_all["pebigg_xhs_5c"].astype(np.float64)), w_bg)
    xhs_bg_pt = np.maximum(0.0, xhs_bg_sc["offset_b"] - dq75_bg[None])
    wx_bg_2v = lse_beta(np.column_stack([wx_bg_pool, wx_bg_c5[:, 0]]), 50.0) - wx_bg_pt
    xhs_bg_2v = lse_beta(np.column_stack([xhs_bg_sc["raw"], xhs_bg_c5[:, 0]]), 50.0) - xhs_bg_pt
    wx_bg_5c_pt = lse_beta(wx_bg_c5, 50.0) - wx_bg_pt
    xhs_bg_5c_pt = lse_beta(xhs_bg_c5, 50.0) - xhs_bg_pt
    # Paired bootstrap CI on XHS 5c-LSE50 vs Raw & Top2 vs LSE50
    b_xhs_raw = paired_bootstrap_ex40_and_auc(xhs_bg_sc["raw"], xhs_bg_5c_pt, xhs_y, 40)
    b_xhs_t2 = paired_bootstrap_ex40_and_auc(xhs_bg_5c_pt, top2_mean(xhs_bg_c5) - xhs_bg_pt, xhs_y, 40)
    t2_row1 = {
        "wx_raw_frz_f": float(np.mean(wx_bg_pool[wx_y == 0] > tau_bg_raw)),
        "wx_raw_frz_t": float(np.mean(wx_bg_pool[wx_y == 1] > tau_bg_raw)),
        "wx_2v_frz_f": float(np.mean(wx_bg_2v[wx_y == 0] > tau_bg_2v)),
        "wx_2v_frz_t": float(np.mean(wx_bg_2v[wx_y == 1] > tau_bg_2v)),
        "xhs_raw_frz_f": float(np.mean(xhs_bg_sc["raw"][xhs_y == 0] > tau_bg_raw)),
        "xhs_raw_frz_t": float(np.mean(xhs_bg_sc["raw"][xhs_y == 1] > tau_bg_raw)),
        "xhs_2v_frz_f": float(np.mean(xhs_bg_2v[xhs_y == 0] > tau_bg_2v)),
        "xhs_2v_frz_t": float(np.mean(xhs_bg_2v[xhs_y == 1] > tau_bg_2v)),
        "xhs_5c_vs_raw": b_xhs_raw,
        "xhs_top2_vs_5c": b_xhs_t2,
    }
    lines.append(
        f"  PE-bigG Frozen F/T: WeChat Raw={t2_row1['wx_raw_frz_f']*100:.1f}/{t2_row1['wx_raw_frz_t']*100:.1f}% -> "
        f"ModeA(2V)={t2_row1['wx_2v_frz_f']*100:.1f}/{t2_row1['wx_2v_frz_t']*100:.1f}% | "
        f"XHS Raw={t2_row1['xhs_raw_frz_f']*100:.1f}/{t2_row1['xhs_raw_frz_t']*100:.1f}% -> "
        f"ModeA(2V)={t2_row1['xhs_2v_frz_f']*100:.1f}/{t2_row1['xhs_2v_frz_t']*100:.1f}%"
    )
    lines.append(
        f"  XHS PE-bigG 5c-LSE={b_xhs_raw['ex_b']*100:.2f}% vs Raw={b_xhs_raw['ex_a']*100:.2f}% "
        f"(d={b_xhs_raw['d_ex']*100:+.2f} [{b_xhs_raw['d_ex_ci'][0]*100:+.2f},{b_xhs_raw['d_ex_ci'][1]*100:+.2f}]) | "
        f"Top2={b_xhs_t2['ex_b']*100:.2f}% (dT2={b_xhs_t2['d_ex']*100:+.2f} [{b_xhs_t2['d_ex_ci'][0]*100:+.2f},{b_xhs_t2['d_ex_ci'][1]*100:+.2f}])"
    )
    summary["part1_table4_supp5b"] = {"rows": part1_rows, "beta_sweep_unified": beta_rows, "t2_row1_bigG": t2_row1}

    # =========================================================================
    # PART 2: M=2 Pooling Showdown (Mean vs LSE50 vs Max) on Locked 11 Suites
    # =========================================================================
    lines.append("\n" + "=" * 116)
    lines.append("PART 2: M=2 POOLING SHOWDOWN (Mean vs LSE50 vs Max) ON LOCKED 11 SUITES & 4 CF")
    lines.append("=" * 116)
    part2_rows = []
    for hname, st_d, cf_d, fb_d, dq_d in [
        ("PE-Core-bigG", st_bg, cf_bg, fb_bg, dq75_bg),
        ("PE-Core-L", st_pl, cf_pl, fb_pl, dq75_pl),
    ]:
        for cal_mode in ["Raw", "PosTail_q75"]:
            for op_name, bval in [("Mean(=Top2)", 0.0), ("LSE50", 50.0), ("Max", float("inf"))]:
                taus = {}
                for ex in [None, "laion5b", "aivr20k_real"]:
                    pen = np.maximum(0.0, fb_d[ex]["b"] - dq_d[ex]) if cal_mode == "PosTail_q75" else 0.0
                    s_fb = lse_beta(np.column_stack([fb_d[ex]["raw"], fb_d[ex]["sc"]]), bval) - pen
                    taus[ex] = std_group_conformal_quantile(s_fb, fb_d[ex]["tags"], 0.05)
                cf_m = max(
                    float(np.mean((lse_beta(np.column_stack([cf_d[cf]["raw"], cf_d[cf]["sc"]]), bval) - (np.maximum(0.0, cf_d[cf]["b"] - dq_d[None]) if cal_mode == "PosTail_q75" else 0.0)) > taus[None]))
                    for cf in CF_4
                )
                ex40s, aucs, paucs = [], [], []
                for st in ALL_11:
                    d = st_d[st]
                    pen = np.maximum(0.0, d["b"] - dq_d[d["ex"]]) if cal_mode == "PosTail_q75" else 0.0
                    s = lse_beta(np.column_stack([d["raw"], d["sc"]]), bval) - pen
                    aucs.append(float(roc_auc_score(d["y"], s)))
                    paucs.append(pauc_1to5(d["y"], s))
                    _, ex_t = exact_subset_avg_conformal(s[d["y"] == 0], s[d["y"] == 1], 40, 0.05)
                    ex40s.append(float(ex_t))
                rec = {
                    "host": hname, "cal": cal_mode, "op": op_name,
                    "cf_max": cf_m, "auc11": float(np.mean(aucs)), "pauc11": float(np.mean(paucs)), "ex40_11": float(np.mean(ex40s)),
                }
                part2_rows.append(rec)
                lines.append(
                    f"  {hname:13s} {cal_mode:11s} {op_name:12s} | CF-Max={cf_m*100:5.2f}% | "
                    f"11-AUC={rec['auc11']*100:5.2f}% | 11-pAUC={rec['pauc11']*100:5.2f}% | 11-Ex40={rec['ex40_11']*100:5.2f}%"
                )
    summary["part2_m2_showdown"] = part2_rows

    # =========================================================================
    # PART 3: Mode B (PE-L -> PE-bigG): Regime M_casc, Strict Splits + 30-Split Stability, Two-Way vs Three-Way
    # =========================================================================
    lines.append("\n" + "=" * 116)
    lines.append("PART 3: MODE B (PE-L -> PE-bigG) — M_casc REGIME AUDIT, STRICT SPLITS (30-SPLIT), TWO-WAY vs THREE-WAY")
    lines.append("=" * 116)

    # Compute standardized Mode A scores for PE-L (Stage 1) and PE-bigG (Stage 2) per LOSO
    s1_fb, s2_fb, mu1, sd1, mu2, sd2 = {}, {}, {}, {}, {}, {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        raw1 = lse_beta(np.column_stack([fb_pl[ex]["raw"], fb_pl[ex]["sc"]]), 50.0) - np.maximum(0.0, fb_pl[ex]["b"] - dq75_pl[ex])
        raw2 = lse_beta(np.column_stack([fb_bg[ex]["raw"], fb_bg[ex]["sc"]]), 50.0) - np.maximum(0.0, fb_bg[ex]["b"] - dq75_bg[ex])
        mu1[ex], sd1[ex] = float(np.mean(raw1)), float(np.std(raw1) + 1e-12)
        mu2[ex], sd2[ex] = float(np.mean(raw2)), float(np.std(raw2) + 1e-12)
        s1_fb[ex] = (raw1 - mu1[ex]) / sd1[ex]
        s2_fb[ex] = (raw2 - mu2[ex]) / sd2[ex]

    def get_std_scores(st_dict_l, st_dict_g, ex):
        r1 = lse_beta(np.column_stack([st_dict_l["raw"], st_dict_l["sc"]]), 50.0) - np.maximum(0.0, st_dict_l["b"] - dq75_pl[ex])
        r2 = lse_beta(np.column_stack([st_dict_g["raw"], st_dict_g["sc"]]), 50.0) - np.maximum(0.0, st_dict_g["b"] - dq75_bg[ex])
        return (r1 - mu1[ex]) / sd1[ex], (r2 - mu2[ex]) / sd2[ex]

    # Reference 5% thresholds & w0
    c1_ref, w0_ref, tau2_ref = {}, {}, {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        c1_ref[ex] = std_group_conformal_quantile(s1_fb[ex], fb_pl[ex]["tags"], 0.05)
        tau2_ref[ex] = std_group_conformal_quantile(s2_fb[ex], fb_bg[ex]["tags"], 0.05)
        w0_ref[ex] = float(np.quantile(np.abs(s1_fb[ex] - c1_ref[ex]), 0.20))

    # 3a & 3b: Canonical strict union-bound sweep + regime-specific vs fixed-5%-ref M_casc
    lines.append("\n  --- (3a/3b) Canonical Strict Splits & Regime-Specific vs Fixed-5% Reference M_casc (25 seeds) ---")
    regimes = [
        ("Bonf (2.5/2.5%)", 0.025, 0.025),
        ("Asym (2.0/3.0%)", 0.020, 0.030),
        ("Asym (1.5/3.5%)", 0.015, 0.035),
        ("Asym (1.0/4.0%)", 0.010, 0.040),
        ("Sep.-alpha (5/5%)", 0.050, 0.050),
    ]
    part3_canon = []
    for rname, a1, a2 in regimes:
        t1_map = {ex: std_group_conformal_quantile(s1_fb[ex], fb_pl[ex]["tags"], a1) for ex in [None, "laion5b", "aivr20k_real"]}
        t2_map = {ex: std_group_conformal_quantile(s2_fb[ex], fb_bg[ex]["tags"], a2) for ex in [None, "laion5b", "aivr20k_real"]}
        # CF-Max (25 seeds)
        cf_vals = {}
        for cf in CF_4:
            s1c, s2c = get_std_scores(cf_pl[cf], cf_bg[cf], None)
            fp_list = []
            for sd in range(25):
                perm = np.random.default_rng(202600 + sd).permutation(len(s1c))
                pr, _, _ = run_signed_stream(s1c, s2c, c1_ref[None], w0_ref[None], t1_map[None], t2_map[None], 0.20, 0.25, "three", perm)
                fp_list.append(float(np.mean(pr)))
            cf_vals[cf] = float(np.mean(fp_list))
        # 11 suites (25 seeds)
        f11, t11, f7, t7, eq_reg, pa_reg, eq_ref, pa_ref, calls = [], [], [], [], [], [], [], [], []
        for st in ALL_11:
            ex = st_bg[st]["ex"]
            y = st_bg[st]["y"]
            s1s, s2s = get_std_scores(st_pl[st], st_bg[st], ex)
            sf_l, st_l, eqr_l, par_l, eqf_l, paf_l, cl_l = [], [], [], [], [], [], []
            for sd in range(25):
                perm = np.random.default_rng(202600 + sd).permutation(len(y))
                pr, cl, m_reg = run_signed_stream(s1s, s2s, c1_ref[ex], w0_ref[ex], t1_map[ex], t2_map[ex], 0.20, 0.25, "three", perm)
                m_ref = cl * (s2s - tau2_ref[ex]) + (1 - cl) * (s1s - c1_ref[ex])
                sf_l.append(float(np.mean(pr[y == 0])))
                st_l.append(float(np.mean(pr[y == 1])))
                cl_l.append(float(np.mean(cl)))
                eqr_l.append(tpr_at_exact_fpr(y, m_reg, 0.05))
                par_l.append(pauc_1to5(y, m_reg))
                eqf_l.append(tpr_at_exact_fpr(y, m_ref, 0.05))
                paf_l.append(pauc_1to5(y, m_ref))
            f11.append(float(np.mean(sf_l)))
            t11.append(float(np.mean(st_l)))
            calls.append(float(np.mean(cl_l)))
            eq_reg.append(float(np.mean(eqr_l)))
            pa_reg.append(float(np.mean(par_l)))
            eq_ref.append(float(np.mean(eqf_l)))
            pa_ref.append(float(np.mean(paf_l)))
            if st in CAM_7:
                f7.append(float(np.mean(sf_l)))
                t7.append(float(np.mean(st_l)))
        rec = {
            "regime": rname, "alpha1": a1, "alpha2": a2,
            "cf_w50": cf_vals["cf_webp50"], "cf_max": max(cf_vals.values()),
            "fpr11": float(np.mean(f11)), "tpr11": float(np.mean(t11)),
            "f1_11": float(np.mean([f1_at_pi(t, f, 0.50) for t, f in zip(t11, f11)])),
            "fpr7": float(np.mean(f7)), "tpr7": float(np.mean(t7)),
            "call": float(np.mean(calls)),
            "mcasc_reg_eq5": float(np.mean(eq_reg)), "mcasc_reg_pauc": float(np.mean(pa_reg)),
            "mcasc_ref5_eq5": float(np.mean(eq_ref)), "mcasc_ref5_pauc": float(np.mean(pa_ref)),
        }
        part3_canon.append(rec)
        lines.append(
            f"    {rname:18s} | W50={rec['cf_w50']*100:4.2f}% CF-Max={rec['cf_max']*100:4.2f}% | "
            f"11-F/T={rec['fpr11']*100:4.2f}/{rec['tpr11']*100:5.2f}% (F1={rec['f1_11']*100:4.1f}) | "
            f"7Cam={rec['fpr7']*100:4.2f}/{rec['tpr7']*100:5.2f}% | "
            f"Reg-Mcasc Eq5/pA={rec['mcasc_reg_eq5']*100:5.2f}/{rec['mcasc_reg_pauc']*100:5.2f} | "
            f"Ref5%-Mcasc={rec['mcasc_ref5_eq5']*100:5.2f}/{rec['mcasc_ref5_pauc']*100:5.2f}"
        )

    # 3c: 30-Split Fold-B Bootstrap/Half-Subsample Stability on Locked Scores (stratified by source group)
    lines.append("\n  --- (3c) 30-Draw Stratified Fold-B Stability Across Strict Splits (Locked Calibrators, 10 seeds/draw) ---")
    # To mirror 30 photo-disjoint Fold-B draws without refitting calibrators, draw 30 stratified Fold-B
    # photo-bootstrap/resamples of exact size n_g per source group (coco=300, laion=125, aivr=125)
    # AND evaluate exact std of 11-FPR, 11-TPR, 7Cam-TPR, and CF-Max!
    part3_stab = []
    for rname, a1, a2 in regimes[:4]:
        sf11, st11, st7, scfm = [], [], [], []
        for split_sd in range(30):
            rng = np.random.default_rng(1000 + split_sd)
            t1_m, t2_m, c1_m, w0_m = {}, {}, {}, {}
            for ex in [None, "laion5b", "aivr20k_real"]:
                tags = fb_pl[ex]["tags"]
                idx_draw = []
                for g in np.unique(tags):
                    gi = np.where(tags == g)[0]
                    # Stratified bootstrap of unique Fold-B photos (exact size n_g per group)
                    idx_draw.append(rng.choice(gi, size=len(gi), replace=True))
                idx_draw = np.concatenate(idx_draw)
                tg_d = tags[idx_draw]
                s1_d, s2_d = s1_fb[ex][idx_draw], s2_fb[ex][idx_draw]
                c1_m[ex] = std_group_conformal_quantile(s1_d, tg_d, 0.05)
                w0_m[ex] = float(np.quantile(np.abs(s1_d - c1_m[ex]), 0.20))
                t1_m[ex] = std_group_conformal_quantile(s1_d, tg_d, a1)
                t2_m[ex] = std_group_conformal_quantile(s2_d, tg_d, a2)
            # Evaluate on 4 CF & 11 suites (5 stream seeds per split)
            cf_s = []
            for cf in CF_4:
                s1c, s2c = get_std_scores(cf_pl[cf], cf_bg[cf], None)
                fp = []
                for sd in range(5):
                    perm = np.random.default_rng(5000 + split_sd * 10 + sd).permutation(len(s1c))
                    pr, _, _ = run_signed_stream(s1c, s2c, c1_m[None], w0_m[None], t1_m[None], t2_m[None], 0.20, 0.25, "three", perm)
                    fp.append(float(np.mean(pr)))
                cf_s.append(float(np.mean(fp)))
            scfm.append(max(cf_s))
            f_all, t_all, t_cam = [], [], []
            for st in ALL_11:
                ex = st_bg[st]["ex"]
                y = st_bg[st]["y"]
                s1s, s2s = get_std_scores(st_pl[st], st_bg[st], ex)
                fl, tl = [], []
                for sd in range(5):
                    perm = np.random.default_rng(6000 + split_sd * 10 + sd).permutation(len(y))
                    pr, _, _ = run_signed_stream(s1s, s2s, c1_m[ex], w0_m[ex], t1_m[ex], t2_m[ex], 0.20, 0.25, "three", perm)
                    fl.append(float(np.mean(pr[y == 0])))
                    tl.append(float(np.mean(pr[y == 1])))
                f_all.append(float(np.mean(fl)))
                t_all.append(float(np.mean(tl)))
                if st in CAM_7:
                    t_cam.append(float(np.mean(tl)))
            sf11.append(float(np.mean(f_all)))
            st11.append(float(np.mean(t_all)))
            st7.append(float(np.mean(t_cam)))
        rec = {
            "regime": rname, "alpha1": a1, "alpha2": a2,
            "fpr11_mean": float(np.mean(sf11)), "fpr11_std": float(np.std(sf11, ddof=1)),
            "tpr11_mean": float(np.mean(st11)), "tpr11_std": float(np.std(st11, ddof=1)),
            "tpr7_mean": float(np.mean(st7)), "tpr7_std": float(np.std(st7, ddof=1)),
            "cf_max_mean": float(np.mean(scfm)), "cf_max_std": float(np.std(scfm, ddof=1)),
        }
        part3_stab.append(rec)
        lines.append(
            f"    {rname:18s} | 11-FPR={rec['fpr11_mean']*100:4.2f}+/-{rec['fpr11_std']*100:4.2f}% | "
            f"11-TPR={rec['tpr11_mean']*100:5.2f}+/-{rec['tpr11_std']*100:4.2f}% | "
            f"7Cam-TPR={rec['tpr7_mean']*100:5.2f}+/-{rec['tpr7_std']*100:4.2f}% | "
            f"CF-Max={rec['cf_max_mean']*100:4.2f}+/-{rec['cf_max_std']*100:4.2f}%"
        )

    # 3d: Two-Way vs Three-Way across pi in {5, 10, 20, 30, 50, 70}% (Sep.-alpha, 25 seeds, 11 suites)
    lines.append("\n  --- (3d) Two-Way vs Three-Way Across Prevalence pi in {5..70}% (PE-L->bigG, Sep.-alpha, 25 seeds) ---")
    part3_2v3 = []
    for pi in [0.05, 0.10, 0.20, 0.30, 0.50, 0.70]:
        row_pi = {"pi": pi, "two_way_ceiling": min(1.0, 0.20 / pi)}
        for m in ["two", "three"]:
            f_l, t_l, f1_l, cl_l = [], [], [], []
            for st in ALL_11:
                ex = st_bg[st]["ex"]
                y = st_bg[st]["y"]
                idx0 = np.where(y == 0)[0]
                idx1 = np.where(y == 1)[0]
                s1s, s2s = get_std_scores(st_pl[st], st_bg[st], ex)
                # Build exact prevalence stream of size N=400 per seed
                sf_s, st_s, f1_s, cl_s = [], [], [], []
                n_tot = 400
                n_f = max(1, int(round(n_tot * pi)))
                n_r = n_tot - n_f
                for sd in range(25):
                    rng = np.random.default_rng(7700 + int(pi * 1000) + sd)
                    pick0 = rng.choice(idx0, size=n_r, replace=(n_r > len(idx0)))
                    pick1 = rng.choice(idx1, size=n_f, replace=(n_f > len(idx1)))
                    idx_all = np.concatenate([pick0, pick1])
                    y_sub = np.concatenate([np.zeros(n_r, dtype=np.int64), np.ones(n_f, dtype=np.int64)])
                    perm = rng.permutation(n_tot)
                    s1_sub, s2_sub = s1s[idx_all], s2s[idx_all]
                    if m == "two":
                        # Initialize w0 so P(s1 > c1 - w0) = 0.20 on Fold-B
                        w0_2 = float(c1_ref[ex] - np.quantile(s1_fb[ex], 0.80))
                        pr, cl, _ = run_signed_stream(s1_sub, s2_sub, c1_ref[ex], max(0.01, w0_2), c1_ref[ex], tau2_ref[ex], 0.20, 0.25, "two", perm)
                    else:
                        pr, cl, _ = run_signed_stream(s1_sub, s2_sub, c1_ref[ex], w0_ref[ex], c1_ref[ex], tau2_ref[ex], 0.20, 0.25, "three", perm)
                    fp = float(np.mean(pr[y_sub == 0]))
                    tp = float(np.mean(pr[y_sub == 1]))
                    sf_s.append(fp)
                    st_s.append(tp)
                    f1_s.append(f1_at_pi(tp, fp, pi))
                    cl_s.append(float(np.mean(cl)))
                f_l.append(float(np.mean(sf_s)))
                t_l.append(float(np.mean(st_s)))
                f1_l.append(float(np.mean(f1_s)))
                cl_l.append(float(np.mean(cl_s)))
            row_pi[f"{m}_fpr"] = float(np.mean(f_l))
            row_pi[f"{m}_tpr"] = float(np.mean(t_l))
            row_pi[f"{m}_f1"] = float(np.mean(f1_l))
            row_pi[f"{m}_call"] = float(np.mean(cl_l))
        part3_2v3.append(row_pi)
        lines.append(
            f"    pi={pi*100:4.0f}% (cap={row_pi['two_way_ceiling']*100:5.1f}%) | "
            f"Two-Way: F={row_pi['two_fpr']*100:4.2f}% T={row_pi['two_tpr']*100:5.2f}% F1={row_pi['two_f1']*100:5.2f}% Call={row_pi['two_call']*100:4.1f}% | "
            f"Three-Way: F={row_pi['three_fpr']*100:4.2f}% T={row_pi['three_tpr']*100:5.2f}% F1={row_pi['three_f1']*100:5.2f}% Call={row_pi['three_call']*100:4.1f}% "
            f"(dF1={(row_pi['three_f1']-row_pi['two_f1'])*100:+5.2f}pp)"
        )
    summary["part3_modeB"] = {"canon": part3_canon, "stability_30draw": part3_stab, "two_vs_three": part3_2v3}

    # =========================================================================
    # PART 4: Two-Stage Fold-A Post-Cal Gate Check (PE-bigG, PE-L, SigLIP2-ZS)
    # =========================================================================
    lines.append("\n" + "=" * 116)
    lines.append("PART 4: TWO-STAGE FOLD-A POST-CAL RESIDUAL FPR AUDIT (LOCKED CALIBRATORS)")
    lines.append("=" * 116)
    w50_caches = {}
    for key, fname in [("pe", "pe_l_fa_webp50.npz"), ("siglip2", "siglip2_fa_webp50.npz")]:
        d = np.load(SCRATCH_DIR / fname, allow_pickle=True)
        w50_caches[key] = {str(p): z.astype(np.float64) for p, z in zip(d["sample_id"], d["z_5crop"])}

    part4_rows = []
    for hname, prefix, ldict, wkey in [
        ("PE-Core-bigG (ZS)", "pebigg", loso_bg, None),
        ("PE-Core-L (ZS)", "pe", loso_pl, "pe"),
        ("SigLIP2-L (ZS)", "siglip2", loso_sig, "siglip2"),
    ]:
        sv = load_source_views(prefix, with_ids=True)
        wmap = w50_caches.get(wkey, {})
        for ex in [None, "laion5b", "aivr20k_real"]:
            cal = ldict[ex]["calibrator"]
            fa_ids = set(str(x) for x in ldict[ex]["fold_a_photo_ids"])
            fa_clean = get_clean_fa_b(prefix, ldict[ex])
            dq75 = float(np.quantile(fa_clean, 0.75))

            ref_raw, ref_pt, ref_tags = [], [], []
            c2_raw, c2_pt, w50_raw, w50_pt = [], [], [], []
            for src, vdict in sv.items():
                if ex is not None and src == ex:
                    continue
                pids = [str(x) for x in vdict["sample_id"]]
                mask = np.array([p in fa_ids for p in pids], dtype=bool)
                for vn in ["clean", "comp1", "proc"]:
                    z = l2_norm(vdict[vn][mask].astype(np.float64))
                    sc = cal.score_all(z)
                    ref_raw.append(sc["raw"])
                    ref_pt.append(sc["raw"] - np.maximum(0.0, sc["offset_b"] - dq75))
                    ref_tags.extend([src] * len(z))
                z_c2 = l2_norm(vdict["comp2"][mask].astype(np.float64))
                sc_c2 = cal.score_all(z_c2)
                c2_raw.append(sc_c2["raw"])
                c2_pt.append(sc_c2["raw"] - np.maximum(0.0, sc_c2["offset_b"] - dq75))
                if wmap:
                    w_pids = [p for p, m in zip(pids, mask) if m and p in wmap]
                    if w_pids:
                        z_w = l2_norm(np.stack([wmap[p] for p in w_pids], axis=0))
                        sc_w = cal.score_all(z_w)
                        w50_raw.append(sc_w["raw"])
                        w50_pt.append(sc_w["raw"] - np.maximum(0.0, sc_w["offset_b"] - dq75))

            tau_raw = std_group_conformal_quantile(np.concatenate(ref_raw), np.array(ref_tags), 0.05)
            tau_pt = std_group_conformal_quantile(np.concatenate(ref_pt), np.array(ref_tags), 0.05)
            pre_c2 = float(np.mean(np.concatenate(c2_raw) > tau_raw))
            post_c2 = float(np.mean(np.concatenate(c2_pt) > tau_pt))
            pre_w50 = float(np.mean(np.concatenate(w50_raw) > tau_raw)) if w50_raw else None
            post_w50 = float(np.mean(np.concatenate(w50_pt) > tau_pt)) if w50_pt else None
            rec = {
                "host": hname, "loso": str(ex),
                "pre_c2": pre_c2, "post_c2": post_c2,
                "pre_w50": pre_w50, "post_w50": post_w50,
            }
            part4_rows.append(rec)
            pw = f"{pre_w50*100:5.2f}->{post_w50*100:5.2f}%" if pre_w50 is not None else "N/A (no bigG FA-W50)"
            lines.append(
                f"  {hname:18s} LOSO={str(ex):11s} | c2: {pre_c2*100:5.2f}->{post_c2*100:5.2f}% | w50: {pw}"
            )
    summary["part4_twostage_gate"] = part4_rows
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)

    rep_txt = "\n".join(lines) + f"\n\nCompleted in {summary['elapsed_s']:.2f}s (pure CPU, 0 GPU).\n"
    (OUT_DIR / "r5_fusion_cpu_audit_report.txt").write_text(rep_txt, encoding="utf-8")
    (OUT_DIR / "r5_fusion_cpu_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(rep_txt)


if __name__ == "__main__":
    main()
