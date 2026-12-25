"""
Prevalence-Spectrum (pi in 1%..70%), Conformal Alpha-Sweep (5%/10%/15%),
and High/Shifting-Prevalence Cascade Stress Audit
(`antigravity/experiments/selective-image-forensics/2026-12-25/prevalence-and-operating-point-audit`)

Directly tests the user's real-world critique: "In real life, fake images are not rare."
Uses strictly read-only audited photo-grouped models (`D:/research/vfm-risk-forensics/revisions/2026-12-22/private/models.pkl`),
exact standard k-th order-statistic Split Conformal, and Round 6 real RTX 5060 stage timings.

Three quantitative parts:
  Part 1: Prevalence Spectrum Sweep (pi in {1%, 5%, 10%, 20%, 30%, 50%, 70%})
          PPV(pi), F1(pi), Balanced Accuracy, and 1:1 / 2:1 Error Cost on:
            (a) Consistent single-classifier WebP-50 stress (CF-WebP50 FPR vs WF-Chain TPR)
            (b) 11-suite average (all 11 binary suites)
            (c) Real mobile WeChat 199 (Exact-40 conformal & Frozen Fold-B)
          Comparing Raw_Pool, Raw_Grp, SaySee_Grp, Half_DiffCal_Grp, DiffCal_Grp,
          PosTail_q75_Grp, PosTail_q75_2ViewLSE_Grp, B-Free (CVPR'25), DDA (NeurIPS'25).

  Part 2: Higher-Recall Conformal Operating Points (alpha in {5%, 10%, 15%})
          Zero-retraining threshold shift via exact standard k-th Split Conformal on Fold-B.
          Quantifies whether relaxing alpha to 10% when fakes are abundant (pi=30%-50%)
          boosts F1/TPR while PosTailCal still controls CF-Max <= alpha (whereas Raw_Grp still fails!).

  Part 3: High-Prevalence & Non-Stationary Burst Cascade Stress Test (PE-L -> PE-bigG, B=20%)
          (a) Static-pi streams across pi in {5%, 20%, 35%, 50%, 70%} (30 draws/pi) on 4 suites:
              wildfake_chain, openfake_reddit, mllml_matched768, real_wechat_199.
              Reports exact Call Rate, 3-way routing breakdown (Fast-Real / Escalated / Fast-Fake),
              FPR, TPR, F1(pi), and estimated RTX 5060 latency (ms/img, speedup vs bigG).
          (b) Non-stationary burst stream (400 frames: pi=5% -> 50% -> 30% -> 5%, 30 seeds)
              testing per-phase call-rate tracking and accuracy stability under sudden fake surges.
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

# Reuse exact audited scoring helpers from Round 7
R7_DIR = Path(__file__).resolve().parent.parent / "full-benchmark-and-2026-baselines"
sys.path.insert(0, str(R7_DIR))

import numpy as np
from sklearn.metrics import roc_auc_score

from run_full_11suite_2026_benchmark import (
    ALL_11,
    CF_4,
    FEAT_DIR,
    SCRATCH_DIR,
    SUITE_EXCLUDE,
    attach_z_center_for_fold_b,
    compute_clean_fold_a_b_quantiles,
    exact_subset_avg_conformal,
    load_fold_b_z,
    load_suite_clean,
    pauc_1to5,
    ppv_at_pi,
    score_method_from_z,
    std_conformal_quantile,
    std_group_conformal_quantile,
)

OUT_DIR = Path(__file__).resolve().parent

# Real measured RTX 5060 Laptop GPU per-stage means from Round 6 resident latency benchmark (ms)
# Standalone PE-bigG mean = 1858.0 ms; Stage-1 PE-L fast exit mean = 228.5 ms; Escalated (PE-L + bigG) mean = 2086.5 ms
# Note: in Round 6 80-image resident run, fast-exit images averaged ~240ms median, escalated ~2098ms, bigG-alone 1858ms;
# using the exact empirical Round 6 formula: L_fast = 230.0 ms, L_bigG_add = 1858.0 ms -> matches 230 + 0.1875*1858 = 578.4 ms (observed 578.9 ms!).
L_STAGE1_MS = 230.0
L_STAGE2_ADD_MS = 1858.0


def metrics_at_pi(tpr: float, fpr: float, pi: float) -> dict[str, float]:
    tp = pi * tpr
    fp = (1.0 - pi) * fpr
    fn = pi * (1.0 - tpr)
    tn = (1.0 - pi) * (1.0 - fpr)
    ppv = tp / (tp + fp) if (tp + fp) > 1e-12 else 0.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 1e-12 else 0.0
    acc = tp + tn
    bal_acc = 0.5 * (tpr + (1.0 - fpr))
    # Weighted error rate with FP:FN cost ratio 1:1 (standard error) and 2:1 (false accusation twice as costly as miss)
    err_1to1 = fp + fn
    err_2to1 = 2.0 * fp + fn
    return {
        "ppv": float(ppv),
        "f1": float(f1),
        "acc": float(acc),
        "bal_acc": float(bal_acc),
        "err_1to1": float(err_1to1),
        "err_2to1": float(err_2to1),
    }


def main():
    t0 = time.perf_counter()
    print("Loading audited photo-grouped Fold-A/B models & Round 7 master summary...", flush=True)
    r7 = json.loads((R7_DIR / "master_11suite_2026_summary.json").read_text(encoding="utf-8"))

    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    from run_kill_tests import SeeCalibrator

    def make_see(prefix: str):
        w = np.load(FEAT_DIR / f"{prefix}_say_directions.npz")["w_say"].astype(np.float64)
        w /= np.linalg.norm(w)
        d = np.load(FEAT_DIR / f"{prefix}_proto_fmt.npz")
        return SeeCalibrator(d["z_grid"].astype(np.float64), list(d["cond_names"]), w), w

    lines = []
    lines.append("=" * 132)
    lines.append("PREVALENCE-SPECTRUM (pi=1%..70%), CONFORMAL ALPHA-SWEEP (5%/10%/15%) & HIGH/SHIFTING-PI CASCADE STRESS AUDIT")
    lines.append("=" * 132)

    summary = {"part1_prevalence_spectrum": {}, "part2_alpha_sweep": {}, "part3_cascade_pi_stress": {}}

    # =========================================================================
    # PART 1: PREVALENCE SPECTRUM SWEEP (pi in {1%, 5%, 10%, 20%, 30%, 50%, 70%})
    # =========================================================================
    pis = [0.01, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
    m_list = [
        "Raw_Pool",
        "Raw_Grp",
        "SaySee_Grp",
        "Half_DiffCal_Grp",
        "DiffCal_Grp",
        "PosTail_q75_Grp",
        "PosTail_q75_2ViewLSE_Grp",
    ]
    bg = r7["PE-Core-bigG-14-448"]

    lines.append("\n### PART 1A: CONSISTENT SINGLE-CLASSIFIER WEBP-50 STRESS (PE-Core-bigG, alpha=5%, excl=laion5b)")
    lines.append("    (Tests whether WebP-50 false-alarm explosion still hurts when fakes are abundant: pi = 20%, 30%, 50%!)")
    lines.append(
        f"    {'Method':25s} | {'W50-F/WFC-T':11s} | {'BalAcc':6s} | "
        f"{'pi=5% PPV/F1':13s} | {'pi=20% PPV/F1':13s} | {'pi=30% PPV/F1':13s} | {'pi=50% PPV/F1':13s} | {'pi=70% PPV/F1':13s}"
    )
    p1a = {}
    for m in m_list:
        fpr = bg["consistent_ppv"][m]["w50_fpr"]
        tpr = bg["consistent_ppv"][m]["wf_chain_tpr"]
        res_pi = {f"{int(p*100)}": metrics_at_pi(tpr, fpr, p) for p in pis}
        p1a[m] = {"fpr": fpr, "tpr": tpr, "by_pi": res_pi}
        lines.append(
            f"    {m:25s} | {fpr*100:4.1f}/{tpr*100:5.1f}% | {res_pi['50']['bal_acc']*100:5.2f}% | "
            f"{res_pi['5']['ppv']*100:5.1f}/{res_pi['5']['f1']*100:5.1f}% | "
            f"{res_pi['20']['ppv']*100:5.1f}/{res_pi['20']['f1']*100:5.1f}% | "
            f"{res_pi['30']['ppv']*100:5.1f}/{res_pi['30']['f1']*100:5.1f}% | "
            f"{res_pi['50']['ppv']*100:5.1f}/{res_pi['50']['f1']*100:5.1f}% | "
            f"{res_pi['70']['ppv']*100:5.1f}/{res_pi['70']['f1']*100:5.1f}%"
        )
    summary["part1_prevalence_spectrum"]["webp50_stress_bigG"] = p1a

    lines.append("\n### PART 1B: FULL 11-SUITE AVERAGE ACROSS PREVALENCE SPECTRUM (PE-Core-bigG + Supervised SOTA, alpha=5%)")
    lines.append(
        f"    {'Method':25s} | {'11-F / 11-T':11s} | {'BalAcc':6s} | "
        f"{'pi=5% PPV/F1':13s} | {'pi=20% PPV/F1':13s} | {'pi=30% PPV/F1':13s} | {'pi=50% PPV/F1':13s} | {'pi=70% PPV/F1':13s}"
    )
    p1b = {}
    for m in m_list:
        # Compute macro-average metrics across the 11 suites (each suite evaluated at pi, then averaged)
        f11 = float(np.mean([bg["suites"][m][s]["fpr"] for s in ALL_11]))
        t11 = float(np.mean([bg["suites"][m][s]["tpr"] for s in ALL_11]))
        by_pi_macro = {}
        for p in pis:
            ms = [metrics_at_pi(bg["suites"][m][s]["tpr"], bg["suites"][m][s]["fpr"], p) for s in ALL_11]
            by_pi_macro[f"{int(p*100)}"] = {k: float(np.mean([x[k] for x in ms])) for k in ms[0]}
        p1b[m] = {"fpr11": f11, "tpr11": t11, "by_pi_macro11": by_pi_macro}
        r = by_pi_macro
        lines.append(
            f"    {m:25s} | {f11*100:4.1f}/{t11*100:5.1f}% | {r['50']['bal_acc']*100:5.2f}% | "
            f"{r['5']['ppv']*100:5.1f}/{r['5']['f1']*100:5.1f}% | "
            f"{r['20']['ppv']*100:5.1f}/{r['20']['f1']*100:5.1f}% | "
            f"{r['30']['ppv']*100:5.1f}/{r['30']['f1']*100:5.1f}% | "
            f"{r['50']['ppv']*100:5.1f}/{r['50']['f1']*100:5.1f}% | "
            f"{r['70']['ppv']*100:5.1f}/{r['70']['f1']*100:5.1f}%"
        )
    for sname in ["B-Free (CVPR'25)", "DDA (NeurIPS'25)"]:
        sd = r7["sota_e2e"][sname]
        res_pi = {f"{int(p*100)}": metrics_at_pi(sd["tpr11"], sd["fpr11"], p) for p in pis}
        p1b[sname] = {"fpr11": sd["fpr11"], "tpr11": sd["tpr11"], "by_pi_agg": res_pi}
        r = res_pi
        lines.append(
            f"    {sname:25s} | {sd['fpr11']*100:4.1f}/{sd['tpr11']*100:5.1f}% | {r['50']['bal_acc']*100:5.2f}% | "
            f"{r['5']['ppv']*100:5.1f}/{r['5']['f1']*100:5.1f}% | "
            f"{r['20']['ppv']*100:5.1f}/{r['20']['f1']*100:5.1f}% | "
            f"{r['30']['ppv']*100:5.1f}/{r['30']['f1']*100:5.1f}% | "
            f"{r['50']['ppv']*100:5.1f}/{r['50']['f1']*100:5.1f}% | "
            f"{r['70']['ppv']*100:5.1f}/{r['70']['f1']*100:5.1f}%"
        )
    summary["part1_prevalence_spectrum"]["all11_bigG_and_sota"] = p1b

    lines.append("\n### PART 1C: REAL MOBILE WECHAT 199 (EXACT-40 CONFORMAL, FPR=4.88%) ACROSS PREVALENCE SPECTRUM")
    lines.append(
        f"    {'Method':27s} | {'Ex40-T':6s} | {'BalAcc':6s} | "
        f"{'pi=5% PPV/F1':13s} | {'pi=20% PPV/F1':13s} | {'pi=30% PPV/F1':13s} | {'pi=50% PPV/F1':13s} | {'pi=70% PPV/F1':13s}"
    )
    p1c = {}
    for m in ["Raw_Grp", "SaySee_Grp", "DiffCal_Grp", "PosTail_q75_Grp", "PosTail_q75_2ViewLSE_Grp", "5c_PatchLSE50_PosTail_q75"]:
        wd = bg["wechat_exact40"][m]
        ef, et = wd["exact40_fpr"], wd["exact40_tpr"]
        res_pi = {f"{int(p*100)}": metrics_at_pi(et, ef, p) for p in pis}
        p1c[m] = {"fpr": ef, "tpr": et, "by_pi": res_pi}
        r = res_pi
        lines.append(
            f"    {m:27s} | {et*100:5.2f}% | {r['50']['bal_acc']*100:5.2f}% | "
            f"{r['5']['ppv']*100:5.1f}/{r['5']['f1']*100:5.1f}% | "
            f"{r['20']['ppv']*100:5.1f}/{r['20']['f1']*100:5.1f}% | "
            f"{r['30']['ppv']*100:5.1f}/{r['30']['f1']*100:5.1f}% | "
            f"{r['50']['ppv']*100:5.1f}/{r['50']['f1']*100:5.1f}% | "
            f"{r['70']['ppv']*100:5.1f}/{r['70']['f1']*100:5.1f}%"
        )
    for sname in ["B-Free (CVPR'25)", "DDA (NeurIPS'25)"]:
        sd = r7["sota_e2e"][sname]
        ef, et = 0.0488, sd["wx_exact40_tpr"]
        res_pi = {f"{int(p*100)}": metrics_at_pi(et, ef, p) for p in pis}
        p1c[sname] = {"fpr": ef, "tpr": et, "by_pi": res_pi}
        r = res_pi
        lines.append(
            f"    {sname:27s} | {et*100:5.2f}% | {r['50']['bal_acc']*100:5.2f}% | "
            f"{r['5']['ppv']*100:5.1f}/{r['5']['f1']*100:5.1f}% | "
            f"{r['20']['ppv']*100:5.1f}/{r['20']['f1']*100:5.1f}% | "
            f"{r['30']['ppv']*100:5.1f}/{r['30']['f1']*100:5.1f}% | "
            f"{r['50']['ppv']*100:5.1f}/{r['50']['f1']*100:5.1f}% | "
            f"{r['70']['ppv']*100:5.1f}/{r['70']['f1']*100:5.1f}%"
        )
    summary["part1_prevalence_spectrum"]["wechat_exact40_bigG"] = p1c

    # =========================================================================
    # PART 2: CONFORMAL OPERATING-POINT SWEEP alpha in {5%, 10%, 15%} (ZERO RETRAINING!)
    # =========================================================================
    lines.append("\n" + "=" * 132)
    lines.append("### PART 2: ZERO-RETRAINING CONFORMAL ALPHA SWEEP (alpha in {5%, 10%, 15%}) ON PE-Core-bigG")
    lines.append("    (When real-world fake rate pi is high [30%-50%], operator can relax alpha 5%->10% instantly without retraining!)")

    see_g, w_g = make_see("pebigg")
    loso_g = models_all[("photo_grouped", "pebigg")]
    deltas_g = {ex: compute_clean_fold_a_b_quantiles("pebigg", mp) for ex, mp in loso_g.items()}
    fb_g = {}
    for ex, mp in loso_g.items():
        z5, _, tags = load_fold_b_z("pebigg", mp)
        zc = attach_z_center_for_fold_b("pebigg", mp, z5)
        fb_g[ex] = (z5, zc, tags)

    d_cf_g = {cf: load_suite_clean("pebigg", cf) for cf in CF_4}
    d_suites_g = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        d_suites_g[st] = load_suite_clean("pebigg", st, forbidden=forb)

    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_srcs = np.array([str(r["source"]) for r in wx_man])
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    alpha_methods = ["Raw_Grp", "DiffCal_Grp", "PosTail_q75_Grp", "PosTail_q75_2ViewLSE_Grp"]
    p2_res = {}
    for alpha in [0.05, 0.10, 0.15]:
        akey = f"alpha_{int(alpha*100)}"
        p2_res[akey] = {}
        lines.append(
            f"\n  [alpha = {int(alpha*100)}% Target Group FPR] "
            f"{'Method':25s} | {'CF-W50':6s} | {'CF-Max':6s} | {'11-F / 11-T':11s} | "
            f"{'11-F1@30%':9s} | {'11-F1@50%':9s} | {'11-BalAcc':9s} | {'WxEx40-T':8s} | {'Wx-F1@50%':9s}"
        )
        for m in alpha_methods:
            taus = {}
            for ex, mp in loso_g.items():
                z5, zc, tags = fb_g[ex]
                sc_fb = score_method_from_z(mp["calibrator"], see_g, z5, zc, w_g, m, deltas_g[ex])
                taus[ex] = std_group_conformal_quantile(sc_fb, tags, alpha)
            cf_f = {}
            for cf in CF_4:
                dc = d_cf_g[cf]
                sc = score_method_from_z(loso_g[None]["calibrator"], see_g, dc["z_5crop"], dc["z_center"], w_g, m, deltas_g[None])
                cf_f[cf] = float(np.mean(sc > taus[None]))
            f_list, t_list, f1_30, f1_50, ba_list = [], [], [], [], []
            for st in ALL_11:
                ex = SUITE_EXCLUDE.get(st, None)
                d = d_suites_g[st]
                sc = score_method_from_z(loso_g[ex]["calibrator"], see_g, d["z_5crop"], d["z_center"], w_g, m, deltas_g[ex])
                y = d["label"]
                fv = float(np.mean(sc[y == 0] > taus[ex]))
                tv = float(np.mean(sc[y == 1] > taus[ex]))
                f_list.append(fv); t_list.append(tv)
                f1_30.append(metrics_at_pi(tv, fv, 0.30)["f1"])
                f1_50.append(metrics_at_pi(tv, fv, 0.50)["f1"])
                ba_list.append(0.5 * (tv + 1.0 - fv))
            # Exact-40 WeChat at this alpha!
            sc_wx = score_method_from_z(
                loso_g[None]["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, m, deltas_g[None]
            )
            ef_wx, et_wx = exact_subset_avg_conformal(sc_wx[wx_y == 0], sc_wx[wx_y == 1], 40, alpha)
            wx_f1_50 = metrics_at_pi(et_wx, ef_wx, 0.50)["f1"]

            p2_res[akey][m] = {
                "cf_webp50": cf_f["cf_webp50"], "cf_max": max(cf_f.values()),
                "fpr11": float(np.mean(f_list)), "tpr11": float(np.mean(t_list)),
                "f1_30": float(np.mean(f1_30)), "f1_50": float(np.mean(f1_50)),
                "bal_acc11": float(np.mean(ba_list)),
                "wx_ex40_fpr": ef_wx, "wx_ex40_tpr": et_wx, "wx_f1_50": wx_f1_50,
            }
            lines.append(
                f"  {'':26s} {m:25s} | {cf_f['cf_webp50']*100:5.2f}% | {max(cf_f.values())*100:5.2f}% | "
                f"{np.mean(f_list)*100:4.1f}/{np.mean(t_list)*100:5.1f}% | "
                f"{np.mean(f1_30)*100:8.2f}% | {np.mean(f1_50)*100:8.2f}% | {np.mean(ba_list)*100:8.2f}% | "
                f"{et_wx*100:7.2f}% | {wx_f1_50*100:8.2f}%"
            )
    summary["part2_alpha_sweep"] = p2_res

    # =========================================================================
    # PART 3: HIGH-PREVALENCE & NON-STATIONARY BURST CASCADE STRESS TEST
    # =========================================================================
    lines.append("\n" + "=" * 132)
    lines.append("### PART 3: HIGH-PREVALENCE & NON-STATIONARY BURST CASCADE STRESS TEST (PE-L -> PE-bigG, Target B=20.0%, alpha=5%)")
    lines.append("    Tests whether static margins blow up as fake prevalence pi rises (5% -> 70%) while OnlineB20 locks compute & 3-way routes!")

    see_l, w_l = make_see("pe")
    loso_l = models_all[("photo_grouped", "pe")]
    deltas_l = {ex: compute_clean_fold_a_b_quantiles("pe", mp) for ex, mp in loso_l.items()}
    fb_l = {}
    for ex, mp in loso_l.items():
        z5, _, tags = load_fold_b_z("pe", mp)
        zc = attach_z_center_for_fold_b("pe", mp, z5)
        fb_l[ex] = (z5, zc, tags)

    # Pre-load 4 representative suites for streaming prevalence sweep
    stream_suites = ["wildfake_chain", "openfake_reddit", "mllml_matched768", "real_wechat_199"]
    suite_pair_data = {}
    for st in stream_suites:
        if st == "real_wechat_199":
            suite_pair_data[st] = {
                "excl": None,
                "y": wx_y,
                "l_z5": wx_all["pe_wx"], "l_zc": pe_r4["wx_post__z_orig_5crops"][:, 0, :],
                "g_z5": wx_all["pebigg_wx"], "g_zc": bg_r4["wx_post__z_orig_5crops"][:, 0, :],
            }
        else:
            ex = SUITE_EXCLUDE.get(st, None)
            forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
            dl = load_suite_clean("pe", st, forbidden=forb)
            dg = load_suite_clean("pebigg", st, forbidden=forb)
            assert np.array_equal(dl["sample_id"], dg["sample_id"])
            suite_pair_data[st] = {
                "excl": ex,
                "y": dg["label"],
                "l_z5": dl["z_5crop"], "l_zc": dl["z_center"],
                "g_z5": dg["z_5crop"], "g_zc": dg["z_center"],
            }

    casc_configs = [
        ("Raw-Static-M20", "Raw_Grp", False),
        ("DiffCal-Static-M20", "DiffCal_Grp", False),
        ("PosTail_q75-Static-M20", "PosTail_q75_Grp", False),
        ("PosTail_q75-OnlineB20", "PosTail_q75_Grp", True),
        ("PosTail_q75_2ViewLSE-OnlineB20", "PosTail_q75_2ViewLSE_Grp", True),
    ]

    # Precompute Fold-B standardized cascade configs
    cfg_bank = {}
    for cname, mode_m, is_online in casc_configs:
        cfg_bank[cname] = {"mode": mode_m, "online": is_online, "by_ex": {}}
        for ex in [None, "laion5b", "aivr20k_real"]:
            z5l, zcl, _ = fb_l[ex]
            z5g, zcg, tagsg = fb_g[ex]
            id_to_l = {str(sid): i for i, sid in enumerate(loso_l[ex]["cal_photo_ids"])}
            idx_l = [id_to_l[str(sid)] for sid in loso_g[ex]["cal_photo_ids"]]
            s1_fb_raw = score_method_from_z(loso_l[ex]["calibrator"], see_l, z5l[idx_l], zcl[idx_l], w_l, mode_m, deltas_l[ex])
            s2_fb_raw = score_method_from_z(loso_g[ex]["calibrator"], see_g, z5g, zcg, w_g, mode_m, deltas_g[ex])
            ml, sl = float(s1_fb_raw.mean()), max(float(s1_fb_raw.std()), 1e-6)
            mg, sg = float(s2_fb_raw.mean()), max(float(s2_fb_raw.std()), 1e-6)
            s1_fb = (s1_fb_raw - ml) / sl
            s2_fb = (s2_fb_raw - mg) / sg
            center = std_group_conformal_quantile(s1_fb, tagsg, 0.05)
            w0 = float(np.quantile(np.abs(s1_fb - center), 0.20))
            sc_j = np.where(np.abs(s1_fb - center) <= w0, s2_fb, s1_fb)
            tau_j = std_group_conformal_quantile(sc_j, tagsg, 0.05)
            cfg_bank[cname]["by_ex"][ex] = {"ml": ml, "sl": sl, "mg": mg, "sg": sg, "center": center, "w0": w0, "tau_j": tau_j}

    def sim_cascade_stream(s1_all, s2_all, y_all, idx_seq, c, is_online):
        s1 = (s1_all[idx_seq] - c["ml"]) / c["sl"]
        s2 = (s2_all[idx_seq] - c["mg"]) / c["sg"]
        y = y_all[idx_seq]
        w_t = c["w0"]
        n = len(idx_seq)
        calls = np.zeros(n, dtype=bool)
        fast_real = np.zeros(n, dtype=bool)
        fast_fake = np.zeros(n, dtype=bool)
        out = np.empty(n, dtype=np.float64)
        for t in range(n):
            diff = float(s1[t]) - c["center"]
            ct = abs(diff) <= w_t
            calls[t] = ct
            if ct:
                out[t] = s2[t]
            else:
                out[t] = s1[t]
                if s1[t] > c["tau_j"]:
                    fast_fake[t] = True
                else:
                    fast_real[t] = True
            if is_online:
                w_t = max(0.0, w_t + 0.25 * (0.20 - (1.0 if ct else 0.0)))
        pred = out > c["tau_j"]
        fpr = float(np.mean(pred[y == 0])) if np.any(y == 0) else 0.0
        tpr = float(np.mean(pred[y == 1])) if np.any(y == 1) else 0.0
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        fn = float(np.sum((~pred) & (y == 1)))
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        cr = float(np.mean(calls))
        est_ms = L_STAGE1_MS + cr * L_STAGE2_ADD_MS
        return {
            "call": cr,
            "fast_real": float(np.mean(fast_real)),
            "fast_fake": float(np.mean(fast_fake)),
            "fpr": fpr,
            "tpr": tpr,
            "ppv": ppv,
            "f1": f1,
            "est_ms": est_ms,
            "speedup": L_STAGE2_ADD_MS / est_ms,
            "calls_vec": calls,
        }

    # 3A: Static-pi streams across pi in {5%, 20%, 35%, 50%, 70%} (30 draws per pi, stream len = 200)
    stream_pis = [0.05, 0.20, 0.35, 0.50, 0.70]
    p3a = {}
    for st in stream_suites:
        sd = suite_pair_data[st]
        ex = sd["excl"]
        y_all = sd["y"]
        r_idx = np.where(y_all == 0)[0]
        f_idx = np.where(y_all == 1)[0]
        p3a[st] = {}
        lines.append(f"\n  [3A] Suite = {st} (30 draws x 200-image stream per pi):")
        lines.append(
            f"    {'Cascade Config':31s} | {'pi=5% Call/F1/x':16s} | {'pi=20% Call/F1/x':16s} | "
            f"{'pi=35% Call/F1/x':16s} | {'pi=50% Call/F1/x':16s} | {'pi=70% Call/F1/x':16s} | {'@50% (FR/Esc/FF)':18s}"
        )
        # Precompute scores per config
        for cname, mode_m, is_online in casc_configs:
            s1_all = score_method_from_z(loso_l[ex]["calibrator"], see_l, sd["l_z5"], sd["l_zc"], w_l, mode_m, deltas_l[ex])
            s2_all = score_method_from_z(loso_g[ex]["calibrator"], see_g, sd["g_z5"], sd["g_zc"], w_g, mode_m, deltas_g[ex])
            c = cfg_bank[cname]["by_ex"][ex]
            p3a[st][cname] = {}
            cols = []
            tri50 = ""
            for pi in stream_pis:
                n_stream = 200
                n_f = int(round(n_stream * pi))
                n_r = n_stream - n_f
                draws = []
                for seed in range(30):
                    rng = np.random.default_rng(10000 + int(pi * 1000) + seed)
                    ir = rng.choice(r_idx, size=n_r, replace=(n_r > len(r_idx)))
                    ifk = rng.choice(f_idx, size=n_f, replace=(n_f > len(f_idx)))
                    seq = np.concatenate([ir, ifk])
                    rng.shuffle(seq)
                    draws.append(sim_cascade_stream(s1_all, s2_all, y_all, seq, c, is_online))
                agg = {k: float(np.mean([d[k] for d in draws])) for k in ["call", "fast_real", "fast_fake", "fpr", "tpr", "ppv", "f1", "est_ms", "speedup"]}
                p3a[st][cname][f"{int(pi*100)}"] = agg
                cols.append(f"{agg['call']*100:4.1f}%/{agg['f1']*100:4.1f}/{agg['speedup']:4.2f}x")
                if abs(pi - 0.50) < 1e-6:
                    tri50 = f"{agg['fast_real']*100:4.1f}/{agg['call']*100:4.1f}/{agg['fast_fake']*100:4.1f}%"
            lines.append(
                f"    {cname:31s} | {cols[0]:16s} | {cols[1]:16s} | {cols[2]:16s} | {cols[3]:16s} | {cols[4]:16s} | {tri50:18s}"
            )
    summary["part3_cascade_pi_stress"]["static_pi_streams"] = p3a

    # 3B: Non-Stationary Fake-Surge Burst Stream (4 phases x 100 images = 400 images: pi = 5% -> 50% -> 30% -> 5%, 30 seeds)
    lines.append("\n  [3B] NON-STATIONARY FAKE-SURGE BURST STREAM (400 frames: Ph1 pi=5% -> Ph2 pi=50% -> Ph3 pi=30% -> Ph4 pi=5%, 30 seeds)")
    p3b = {}
    phases = [("Ph1_5%", 0.05), ("Ph2_50%", 0.50), ("Ph3_30%", 0.30), ("Ph4_5%", 0.05)]
    for st in ["openfake_reddit", "real_wechat_199"]:
        sd = suite_pair_data[st]
        ex = sd["excl"]
        y_all = sd["y"]
        r_idx = np.where(y_all == 0)[0]
        f_idx = np.where(y_all == 1)[0]
        p3b[st] = {}
        lines.append(f"\n    Suite = {st}:")
        lines.append(
            f"      {'Cascade Config':31s} | {'Ph1(5%) Call':12s} | {'Ph2(50%) Call':13s} | {'Ph3(30%) Call':13s} | "
            f"{'Ph4(5%) Call':12s} | {'Total Call':10s} | {'Total F/T/F1':17s} | {'Speedup':7s}"
        )
        for cname, mode_m, is_online in casc_configs:
            s1_all = score_method_from_z(loso_l[ex]["calibrator"], see_l, sd["l_z5"], sd["l_zc"], w_l, mode_m, deltas_l[ex])
            s2_all = score_method_from_z(loso_g[ex]["calibrator"], see_g, sd["g_z5"], sd["g_zc"], w_g, mode_m, deltas_g[ex])
            c = cfg_bank[cname]["by_ex"][ex]
            ph_calls = {p[0]: [] for p in phases}
            tot_stats = []
            for seed in range(30):
                rng = np.random.default_rng(77000 + seed)
                segs = []
                for _, pi in phases:
                    nf = int(round(100 * pi))
                    nr = 100 - nf
                    ir = rng.choice(r_idx, size=nr, replace=(nr > len(r_idx)))
                    ifk = rng.choice(f_idx, size=nf, replace=(nf > len(f_idx)))
                    seg = np.concatenate([ir, ifk])
                    rng.shuffle(seg)
                    segs.append(seg)
                seq = np.concatenate(segs)
                res = sim_cascade_stream(s1_all, s2_all, y_all, seq, c, is_online)
                cv = res["calls_vec"]
                for pi_i, (pname, _) in enumerate(phases):
                    ph_calls[pname].append(float(np.mean(cv[pi_i * 100 : (pi_i + 1) * 100])))
                tot_stats.append(res)
            agg = {
                "phases": {k: float(np.mean(v)) for k, v in ph_calls.items()},
                "total_call": float(np.mean([d["call"] for d in tot_stats])),
                "total_fpr": float(np.mean([d["fpr"] for d in tot_stats])),
                "total_tpr": float(np.mean([d["tpr"] for d in tot_stats])),
                "total_f1": float(np.mean([d["f1"] for d in tot_stats])),
                "speedup": float(np.mean([d["speedup"] for d in tot_stats])),
            }
            p3b[st][cname] = agg
            lines.append(
                f"      {cname:31s} | {agg['phases']['Ph1_5%']*100:11.1f}% | {agg['phases']['Ph2_50%']*100:12.1f}% | "
                f"{agg['phases']['Ph3_30%']*100:12.1f}% | {agg['phases']['Ph4_5%']*100:11.1f}% | "
                f"{agg['total_call']*100:9.1f}% | {agg['total_fpr']*100:4.1f}/{agg['total_tpr']*100:4.1f}/{agg['total_f1']*100:5.1f}% | "
                f"{agg['speedup']:6.2f}x"
            )
    summary["part3_cascade_pi_stress"]["burst_streams"] = p3b

    report = "\n".join(line.rstrip() for line in lines) + "\n"
    print("\n" + report, flush=True)
    (OUT_DIR / "prevalence_audit_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "prevalence_audit_summary.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    print(f"Completed Prevalence & Operating-Point Audit in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
