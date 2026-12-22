"""
Step 3 Reviewer-Proof Evaluation:
1. Zero-Label Over-Correction Diagnostic (CDR = 1 - Spearman(raw, cal) & Std(b)/Std(raw))
   across all binary suites, expanded MLLMGenSet-Large, Reddit-Cap1024, and all 4 CFs.
2. 100% FPR-Aligned Selective Abstention: Zero-Fake Margin |s_cal - tau| vs ReSIDe (arXiv:2605.08574, 2,000 labeled fakes)
   under IDENTICAL base score (DiffCal) & IDENTICAL 1-view Split Conformal threshold tau,
   plus 1,000-bootstrap 95% CIs on AURC and low-prevalence wAURC (pi=5%).
3. 100% FPR-Aligned Budgeted Conformal Orthogonal Cascade (Split Conformal + Asymmetric LSE):
   Compares Stage-1 Standalone vs Stage-2 Standalone vs Full LSE vs Budgeted Cascade (B ~ 5%, 10%, 20%),
   reporting LOSO Split-Conformal FPR/TPR/PPV@5%, Exact Matched-5%FPR TPR, and GPU ms/img.
"""

from __future__ import annotations
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

from run_kill_tests import _load, conformal_quantile, ppv_at_pi, eval_binary_at_tau, FEAT_DIR, RES_DIR
from run_full_benchmark import (
    load_backbone_bundle,
    ReSIDeBaseline,
    compute_aurc,
    compute_weighted_aurc,
    BINARY_SUITES,
    CF_SUITES,
    SUITE_EXCLUDE,
)
from eval_step1_continuous_cal import fit_loso_calibrators, cdr_metrics


def tpr_at_exact_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> float:
    s0 = scores[y == 0]
    s1 = scores[y == 1]
    thr = float(np.quantile(s0, 1.0 - target_fpr))
    return float(np.mean(s1 > thr))


def bootstrap_diff_ci(y, yp, conf_a, conf_b, fn, n_boot=1000, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = fn(y[idx], yp[idx], conf_a[idx]) - fn(y[idx], yp[idx], conf_b[idx])
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def run_part1_cdr_audit(bundles_and_loso: dict) -> list[dict]:
    print("\n" + "=" * 116)
    print("PART A: ZERO-LABEL OVER-CORRECTION DIAGNOSTIC (CDR = 1 - Spearman(raw, cal), b_ratio = Std(b)/Std(raw))")
    print("=" * 116)
    print(f"{'Model':26s} | {'Suite':23s} | {'RawAUC':7s} | {'CalAUC':7s} | {'dAUC':7s} | {'CDR':7s} | {'b_std/r':7s} | {'Flag':6s}")
    print("-" * 116)

    rows = []
    extra_tags = ["openfake_reddit_cap1024", "mllml_clean", "mllml_chain", "mllml_matched768"]
    for label, (prefix, data, see, loso) in bundles_and_loso.items():
        suites_to_check = BINARY_SUITES + [t for t in extra_tags if (FEAT_DIR / f"{prefix}_{t}.npz").exists()] + CF_SUITES
        for suite in suites_to_check:
            excl = SUITE_EXCLUDE.get(suite, None)
            cal = loso[excl]["calibrator"]
            d_s = data[suite] if suite in data else _load(prefix, suite)
            sd = cal.score_all(d_s["z_5crop"])
            cdr, brat = cdr_metrics(sd["raw"], sd["diff_het"], sd["offset_b"])
            # Principled zero-label over-correction trigger: rank distortion >= 0.08 AND offset energy >= 0.35 of raw score std
            flag = (cdr >= 0.08 and brat >= 0.35)
            if suite not in CF_SUITES:
                y = d_s["label"]
                ra = float(roc_auc_score(y, sd["raw"]))
                ca = float(roc_auc_score(y, sd["diff_het"]))
                da = ca - ra
                print(
                    f"{label:26s} | {suite:23s} | {ra*100:6.1f}% | {ca*100:6.1f}% | {da*100:+6.1f}% | "
                    f"{cdr:7.3f} | {brat:7.3f} | {'ALERT' if flag else 'ok':6s}"
                )
                rows.append({
                    "model": label, "suite": suite, "is_cf": False,
                    "raw_auc": ra, "cal_auc": ca, "delta_auc": da,
                    "cdr": cdr, "b_std_ratio": brat, "alert": flag,
                })
            else:
                print(
                    f"{label:26s} | {suite:23s} | {'CF':>7s} | {'CF':>7s} | {'---':>7s} | "
                    f"{cdr:7.3f} | {brat:7.3f} | {'ALERT' if flag else 'ok':6s}"
                )
                rows.append({
                    "model": label, "suite": suite, "is_cf": True,
                    "cdr": cdr, "b_std_ratio": brat, "alert": flag,
                })
    return rows


def run_part2_fair_reside(prefix: str, label: str, data, see, loso, alpha: float = 0.05) -> list[dict]:
    """
    100% FPR-Aligned Head-to-Head Selective Abstention:
    ReSIDe (trained on 2,000 labeled OpenFake samples) vs Zero-Fake Threshold-Aligned Margin |s - tau|
    under the EXACT SAME calibrated score (DiffCal) AND EXACT SAME 1-view Split Conformal threshold tau!
    """
    print("\n" + "=" * 124)
    print(f"PART B: 100% FPR-ALIGNED SELECTIVE ABSTENTION vs ReSIDe (arXiv:2605.08574): {label} (alpha={alpha*100:.1f}%)")
    print("  Both methods use IDENTICAL DiffCal scores & IDENTICAL 1-view photo-split Conformal tau (* = OpenFake train family!)")
    print("=" * 124)

    tr_lay = dict(np.load(FEAT_DIR / f"{prefix}_layers_openfake_train_sub.npz", allow_pickle=True))
    tr_5crop = _load(prefix, "openfake_train_clean")["z_5crop"]
    assert len(tr_5crop) == len(tr_lay["label"])

    m0 = loso[None]
    cal0 = m0["calibrator"]
    t_base0 = conformal_quantile(m0["sc_diff_cal"]["diff_het"], alpha)
    sc_tr = cal0.score_all(tr_5crop)["diff_het"]
    reside = ReSIDeBaseline(tr_lay["layers"], tr_lay["label"], sc_tr, t_base0)
    print(f"  ReSIDe learned layer weights [base, L6, L12, L18, L24]: {np.round(reside.weights, 3)}")
    print(
        f"{'Suite':18s} | {'Margin AURC':11s} | {'ReSIDe AURC':11s} | {'dAURC (95% CI)':22s} | "
        f"{'Marg/ReS wAURC5':16s} | {'Marg@85 F/T/P5':16s} | {'ReS@85 F/T/P5':16s}"
    )
    print("-" * 124)

    rows = []
    for suite in BINARY_SUITES:
        excl = SUITE_EXCLUDE.get(suite, None)
        mp = loso[excl]
        cal = mp["calibrator"]
        tau = conformal_quantile(mp["sc_diff_cal"]["diff_het"], alpha)
        cal_margin_scale = max(float(np.std(np.abs(mp["sc_diff_cal"]["diff_het"] - tau))), 1e-6)

        d_s = data[suite]
        y = d_s["label"]
        s_t = cal.score_all(d_s["z_5crop"])["diff_het"]
        lay_t = np.load(FEAT_DIR / f"{prefix}_layers_{suite}.npz")["layers"]
        yp = (s_t > tau).astype(int)

        conf_margin = np.abs(s_t - tau) / cal_margin_scale
        conf_reside = reside.confidence(lay_t, s_t, tau)

        a_m = compute_aurc(y, yp, conf_margin)
        a_r = compute_aurc(y, yp, conf_reside)
        dm, dlo, dhi = bootstrap_diff_ci(y, yp, conf_margin, conf_reside, compute_aurc, n_boot=1000)

        wa_m = compute_weighted_aurc(y, yp, conf_margin, pi=0.05)
        wa_r = compute_weighted_aurc(y, yp, conf_reside, pi=0.05)

        def sel85(conf):
            k = int(round(0.85 * len(y)))
            keep = np.argsort(-conf)[:k]
            yk, sk = y[keep], s_t[keep]
            fpr = float(np.mean(sk[yk == 0] > tau))
            tpr = float(np.mean(sk[yk == 1] > tau))
            return fpr, tpr, ppv_at_pi(tpr, fpr, 0.05)

        mf, mt, mp5 = sel85(conf_margin)
        rf, rt, rp5 = sel85(conf_reside)
        tag_s = suite + ("*" if suite.startswith("openfake") else "")
        print(
            f"{tag_s:18s} | {a_m:11.4f} | {a_r:11.4f} | {dm:+7.4f} [{dlo:+.4f},{dhi:+.4f}] | "
            f"{wa_m:.4f} / {wa_r:.4f} | {mf*100:4.1f}/{mt*100:4.1f}/{mp5*100:4.1f}% | {rf*100:4.1f}/{rt*100:4.1f}/{rp5*100:4.1f}%"
        )
        rows.append({
            "backbone": label, "suite": suite, "alpha": alpha,
            "aurc_margin": a_m, "aurc_reside": a_r,
            "diff_margin_minus_reside": dm, "ci95": [dlo, dhi],
            "waurc5_margin": wa_m, "waurc5_reside": wa_r,
            "margin85_fpr": mf, "margin85_tpr": mt, "margin85_ppv5": mp5,
            "reside85_fpr": rf, "reside85_tpr": rt, "reside85_ppv5": rp5,
        })
    return rows


def run_part3_aligned_cascade(
    name_a: str, pack_a, lat_a_ms: float,
    name_b: str, pack_b, lat_b_ms: float,
    alpha: float = 0.05,
    gamma: float = 2.0,
) -> list[dict]:
    """
    100% FPR-Aligned Split-Conformal Orthogonal Cascade.
    Both single models and cascades use the EXACT SAME photo-disjoint 1-view Fold-B Split Conformal calibration!
    """
    pref_a, data_a, _, loso_a = pack_a
    pref_b, data_b, _, loso_b = pack_b

    print("\n" + "=" * 144)
    print(f"PART C: FPR-ALIGNED SPLIT-CONFORMAL ORTHOGONAL CASCADE: {name_a} ({lat_a_ms:.1f}ms) -> {name_b} ({lat_b_ms:.1f}ms) | alpha={alpha*100:.1f}%")
    print("=" * 144)
    print(
        f"{'Suite':22s} | {'A (DiffCal) F/T [T@5]':21s} | {'B (DiffCal) F/T [T@5]':21s} | "
        f"{'LSE-Full F/T [T@5]':18s} | {'Casc~10% F/T (Call/ms)':22s} | {'Casc~20% F/T (Call/ms)':22s}"
    )
    print("-" * 144)

    extra_tags = ["openfake_reddit_cap1024", "mllml_clean", "mllml_chain", "mllml_matched768"]
    suites = BINARY_SUITES + [t for t in extra_tags if (FEAT_DIR / f"{pref_a}_{t}.npz").exists() and (FEAT_DIR / f"{pref_b}_{t}.npz").exists()]

    rows = []
    for suite in suites:
        excl = SUITE_EXCLUDE.get(suite, None)
        ma_p, mb_p = loso_a[excl], loso_b[excl]
        sa_cal = ma_p["sc_diff_cal"]["diff_het"]
        sb_cal = mb_p["sc_diff_cal"]["diff_het"]
        assert len(sa_cal) == len(sb_cal)
        assert np.array_equal(ma_p["cal_photo_ids"], mb_p["cal_photo_ids"]), "Fold-B photo IDs misaligned!"

        # Standardize strictly on Fold-B calibration reals (actually use Fold-A mean/std = 0/1 already, refine on Fold-A?
        # Even cleaner: DiffCal-Het is ALREADY standardized on Fold A (mean~0, std~1)! So zero Fold-B parameter fitting!)
        za_cal, zb_cal = sa_cal, sb_cal
        lse_cal = np.logaddexp(gamma * za_cal, gamma * zb_cal) / gamma - np.log(2.0) / gamma

        # Clean multi-budget Fold-A escalation bands (strictly zero Fold-B leakage!):
        #   B~5%:  [1.30, 1.90], B~10%: [1.10, 2.10], B~20%: [0.80, 2.40]
        q_lo, q_hi = (1.10, 2.10) if alpha >= 0.04 else (1.75, 2.75)

        def casc_score(z1, z_comb, lo=q_lo, hi=q_hi):
            return np.where(z1 > hi, 100.0 + z1, np.where(z1 < lo, -100.0 + z1, z_comb))

        sc_casc_cal = casc_score(za_cal, lse_cal)

        # EXACT photo-disjoint Split Conformal thresholds on Fold B (identical sample set for ALL methods!)
        ta = conformal_quantile(za_cal, alpha)
        tb = conformal_quantile(zb_cal, alpha)
        t_lse = conformal_quantile(lse_cal, alpha)
        t_casc = conformal_quantile(sc_casc_cal, alpha)

        # Also evaluate tight (~5%) and wide (~20%) budget points on the Pareto curve
        sc_c5_cal = casc_score(za_cal, lse_cal, 1.30, 1.90)
        sc_c20_cal = casc_score(za_cal, lse_cal, 0.80, 2.40)
        t_c5 = conformal_quantile(sc_c5_cal, alpha)
        t_c20 = conformal_quantile(sc_c20_cal, alpha)

        da = data_a[suite] if suite in data_a else _load(pref_a, suite)
        db = data_b[suite] if suite in data_b else _load(pref_b, suite)
        y = da["label"]
        sca = ma_p["calibrator"].score_all(da["z_5crop"])
        scb = mb_p["calibrator"].score_all(db["z_5crop"])
        za, zb = sca["diff_het"], scb["diff_het"]
        lse_t = np.logaddexp(gamma * za, gamma * zb) / gamma - np.log(2.0) / gamma
        casc_t = casc_score(za, lse_t)
        c5_t = casc_score(za, lse_t, 1.30, 1.90)
        c20_t = casc_score(za, lse_t, 0.80, 2.40)

        cdr_a, _ = cdr_metrics(sca["raw"], za, sca["offset_b"])
        cdr_b, _ = cdr_metrics(scb["raw"], zb, scb["offset_b"])

        ea = eval_binary_at_tau(y, za, ta)
        eb = eval_binary_at_tau(y, zb, tb)
        el = eval_binary_at_tau(y, lse_t, t_lse)
        ec = eval_binary_at_tau(y, casc_t, t_casc)
        ec5 = eval_binary_at_tau(y, c5_t, t_c5)
        ec20 = eval_binary_at_tau(y, c20_t, t_c20)
        call_c = float(np.mean((za >= q_lo) & (za <= q_hi)))
        call_c5 = float(np.mean((za >= 1.30) & (za <= 1.90)))
        call_c20 = float(np.mean((za >= 0.80) & (za <= 2.40)))
        lat_c = lat_a_ms + call_c * lat_b_ms
        lat_c5 = lat_a_ms + call_c5 * lat_b_ms
        lat_c20 = lat_a_ms + call_c20 * lat_b_ms

        t5_a = tpr_at_exact_fpr(y, za, alpha)
        t5_b = tpr_at_exact_fpr(y, zb, alpha)
        t5_l = tpr_at_exact_fpr(y, lse_t, alpha)
        t5_c = tpr_at_exact_fpr(y, casc_t, alpha)

        tag_s = suite + ("*" if suite.startswith("openfake") else "")
        print(
            f"{tag_s:22s} | {ea['fpr']*100:4.1f}/{ea['tpr']*100:4.1f} [{t5_a*100:4.1f}]     | "
            f"{eb['fpr']*100:4.1f}/{eb['tpr']*100:4.1f} [{t5_b*100:4.1f}]     | "
            f"{el['fpr']*100:4.1f}/{el['tpr']*100:4.1f} [{t5_l*100:4.1f}]  | "
            f"{ec['fpr']*100:4.1f}/{ec['tpr']*100:4.1f} ({call_c*100:4.1f}%/{lat_c:4.0f}) | "
            f"{ec20['fpr']*100:4.1f}/{ec20['tpr']*100:4.1f} ({call_c20*100:4.1f}%/{lat_c20:4.0f})"
        )
        rows.append({
            "pair": f"{name_a}->{name_b}", "suite": suite, "alpha": alpha,
            "a_auc": float(roc_auc_score(y, za)), "a_fpr": ea["fpr"], "a_tpr": ea["tpr"], "a_tpr_at_exact_alpha": t5_a, "a_cdr": cdr_a,
            "b_auc": float(roc_auc_score(y, zb)), "b_fpr": eb["fpr"], "b_tpr": eb["tpr"], "b_tpr_at_exact_alpha": t5_b, "b_cdr": cdr_b,
            "lse_auc": float(roc_auc_score(y, lse_t)), "lse_fpr": el["fpr"], "lse_tpr": el["tpr"], "lse_tpr_at_exact_alpha": t5_l,
            "casc5_fpr": ec5["fpr"], "casc5_tpr": ec5["tpr"], "casc5_call": call_c5, "casc5_ms": lat_c5,
            "casc_fpr": ec["fpr"], "casc_tpr": ec["tpr"], "casc_tpr_at_exact_alpha": t5_c, "casc_call": call_c, "casc_ms": lat_c,
            "casc20_fpr": ec20["fpr"], "casc20_tpr": ec20["tpr"], "casc20_call": call_c20, "casc20_ms": lat_c20,
            "a_ppv5": ea["ppv_pi5"], "casc_ppv5": ppv_at_pi(ec["tpr"], ec["fpr"], 0.05),
        })
    return rows


def main():
    specs = [
        ("PE-Core-L (Zero-Shot)", "pe", "say", 101.83),
        ("SigLIP2-L-384 (Zero-Shot)", "siglip2", "say", 80.69),
        ("SigLIP2-L-384 (Probe)", "siglip2", "openfake_clean", 80.69),
        ("DINOv3-L-Full (Probe)", "dino", "openfake_full", 42.62),
    ]
    bundles = {}
    lats = {}
    for label, prefix, mode, lat in specs:
        data, see, _, _, _ = load_backbone_bundle(prefix, mode=mode)
        loso = fit_loso_calibrators(prefix, see)
        bundles[label] = (prefix, data, see, loso)
        lats[label] = lat

    out = {}
    out["cdr_audit"] = run_part1_cdr_audit(bundles)

    out["fair_reside"] = []
    for label in ["PE-Core-L (Zero-Shot)", "DINOv3-L-Full (Probe)"]:
        prefix, data, see, loso = bundles[label]
        if (FEAT_DIR / f"{prefix}_layers_openfake_train_sub.npz").exists():
            out["fair_reside"].extend(run_part2_fair_reside(prefix, label, data, see, loso, alpha=0.05))

    out["aligned_cascade"] = []
    out["aligned_cascade"].extend(
        run_part3_aligned_cascade(
            "PE-Core-L (Zero-Shot)", bundles["PE-Core-L (Zero-Shot)"], lats["PE-Core-L (Zero-Shot)"],
            "DINOv3-L-Full (Probe)", bundles["DINOv3-L-Full (Probe)"], lats["DINOv3-L-Full (Probe)"],
            alpha=0.05,
        )
    )
    out["aligned_cascade"].extend(
        run_part3_aligned_cascade(
            "PE-Core-L (Zero-Shot)", bundles["PE-Core-L (Zero-Shot)"], lats["PE-Core-L (Zero-Shot)"],
            "SigLIP2-L-384 (Probe)", bundles["SigLIP2-L-384 (Probe)"], lats["SigLIP2-L-384 (Probe)"],
            alpha=0.05,
        )
    )

    out_p = RES_DIR / "step3_risk_and_cascade_summary.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
