"""
Causal Component Ablation on Flagship PE-Core-bigG-14-448 (v3 — 100% Strict LOSO + Strict 1-View Fold-B):
Decomposes how (1) w-orthogonal subspace projection, (2) balanced 50/50 multi-source real semantic
covariance Sigma_sem, (3) compound propagation prototypes (K=35 -> K=55), and (4) Group-Conditional
Worst-Source Split Conformal affect both:
  - Out-of-domain AI video-frame detection (OpenFake-Reddit), and
  - Multi-step social-media propagation & non-edited counterfactual FPR (WildFake-Chain [STRICT LOSO!],
    MLLMGenSet, CF-Rescale, CF-WebP50).
"""

from __future__ import annotations
import json
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from scipy.special import softmax

from run_kill_tests import _load, SeeCalibrator, conformal_quantile, eval_binary_at_tau, FEAT_DIR, RES_DIR
from eval_step1_continuous_cal import (
    load_source_views,
    fit_loso_calibrators,
    group_conformal_quantile,
)
from run_full_benchmark import SUITE_EXCLUDE


def project_orth_w(z: np.ndarray, w_unit: np.ndarray) -> np.ndarray:
    return z - (z @ w_unit)[:, None] * w_unit[None, :]


def fit_35grid_variant(z_grid: np.ndarray, w_unit: np.ndarray, orth: bool, z_sem_extra: np.ndarray | None, orig_idx: int = 0):
    """35-format GDA calibrator ablating w-orthogonalization and balanced 50/50 multi-source Sigma_sem."""
    N, K, D = z_grid.shape
    w = w_unit.astype(np.float64)
    z = z_grid.astype(np.float64)
    zp = project_orth_w(z.reshape(-1, D), w).reshape(N, K, D) if orth else z

    s_all = np.einsum("nkd,d->nk", z, w)
    mu_p = zp.mean(axis=0)
    offsets = s_all.mean(axis=0) - s_all[:, orig_idx].mean()

    res_grid = (zp - mu_p[None, :, :]).reshape(-1, D)
    cov_grid = LedoitWolf().fit(res_grid).covariance_
    if z_sem_extra is not None:
        ze = project_orth_w(z_sem_extra.astype(np.float64), w) if orth else z_sem_extra.astype(np.float64)
        res_sem = ze - ze.mean(axis=0, keepdims=True)
        cov_sem = LedoitWolf().fit(res_sem).covariance_
        cov = 0.5 * cov_grid + 0.5 * cov_sem
    else:
        cov = cov_grid

    prec = np.linalg.pinv(cov + 1e-4 * np.eye(D), rcond=1e-5)
    if orth:
        P = np.eye(D) - np.outer(w, w)
        prec = P @ prec @ P
    gA = mu_p @ prec
    gc = -0.5 * np.sum(gA * mu_p, axis=1)

    n_tr = int(N * 0.8)
    zv = zp[n_tr:].reshape(-1, D)
    yv = np.tile(np.arange(K), N - n_tr)
    logits = zv @ gA.T + gc[None, :]
    best_lam, best_nll = 0.05, 1e18
    for lam in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
        p = softmax(lam * logits, axis=-1)
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(yv)), yv], 1e-12, None))))
        if nll < best_nll:
            best_nll, best_lam = nll, lam

    def score_fn(z_in: np.ndarray):
        z64 = z_in.astype(np.float64)
        raw = z64 @ w
        zf = project_orth_w(z64, w) if orth else z64
        p = softmax(best_lam * (zf @ gA.T + gc[None, :]), axis=-1)
        b = p @ offsets
        return raw - b, b

    return score_fn


def main():
    say = dict(np.load(FEAT_DIR / "pebigg_say_directions.npz", allow_pickle=True))
    w_unit = say["w_say"].astype(np.float64)
    w_unit /= max(np.linalg.norm(w_unit), 1e-12)
    proto = dict(np.load(FEAT_DIR / "pebigg_proto_fmt.npz", allow_pickle=True))
    z_grid = proto["z_grid"].astype(np.float64)
    see = SeeCalibrator(z_grid, list(proto["cond_names"]), w_unit)
    sv = load_source_views("pebigg", with_ids=True)
    loso = fit_loso_calibrators("pebigg", see)

    # Fit strictly per LOSO exclusion (None vs "laion5b") so wildfake_chain has ZERO LAION leakage!
    by_excl = {}
    for excl in [None, "laion5b"]:
        ks = [k for k in sv if k != excl]
        z_fa_clean = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in ks])
        fn_ss = fit_35grid_variant(z_grid, w_unit, orth=False, z_sem_extra=None, orig_idx=see.ref_idx)
        fn_or = fit_35grid_variant(z_grid, w_unit, orth=True, z_sem_extra=None, orig_idx=see.ref_idx)
        fn_mo = fit_35grid_variant(z_grid, w_unit, orth=True, z_sem_extra=z_fa_clean, orig_idx=see.ref_idx)
        cal = loso[excl]["calibrator"]

        def _make_diff(c):
            return lambda z: (c.score_all(z)["diff_cal"], c.score_all(z)["offset_b"])

        by_excl[excl] = {
            "Z_cal": loso[excl]["Z_cal"],  # strict 1-view-per-unique-photo Fold B!
            "tags": loso[excl]["cal_src_tags"],
            "fns": {
                "Raw Say": lambda z: (z.astype(np.float64) @ w_unit, np.zeros(len(z))),
                "SaySee-1F (Non-Orth, 1-Src K=35)": fn_ss,
                "Orth-See (Orth-w, 1-Src K=35)": fn_or,
                "MultiSrc-Orth-See (Orth-w, Bal-Cov K=35)": fn_mo,
                "DiffCal (Orth-w, Bal-Cov K=55, Pooled)": _make_diff(cal),
                "DiffCal-Grp (Orth-w, Bal-Cov K=55, Grp)": _make_diff(cal),
            },
        }

    variant_order = list(by_excl[None]["fns"].keys())
    suites = ["openfake_reddit", "wildfake_chain", "mllmgenset_clean", "mllmgenset_chain", "cf_rescale_bicubic", "cf_webp50"]

    print("=" * 134)
    print("CAUSAL MECHANISM ABLATION ON FLAGSHIP PE-Core-bigG-14-448 (100% Strict LOSO + 1-View-Per-Photo Split Conformal, alpha=5%)")
    print("=" * 134)
    out = []
    for name in variant_order:
        use_grp = name.endswith("Grp)")
        row = {"variant": name}
        parts = []
        for s in suites:
            excl = SUITE_EXCLUDE.get(s, None)
            pack = by_excl[excl]
            fn = pack["fns"][name]
            sc_cal, _ = fn(pack["Z_cal"])
            tau5 = group_conformal_quantile(sc_cal, pack["tags"], 0.05) if use_grp else conformal_quantile(sc_cal, 0.05)
            tau1 = group_conformal_quantile(sc_cal, pack["tags"], 0.01) if use_grp else conformal_quantile(sc_cal, 0.01)

            d = _load("pebigg", s)
            z = d["z_5crop"].astype(np.float64)
            sc, bias = fn(z)
            if s.startswith("cf_"):
                fpr5 = float((sc > tau5).mean())
                row[s] = {"fpr5": fpr5, "bias_mean": float(bias.mean())}
                parts.append(f"{s}={fpr5*100:4.1f}%")
            else:
                y = d["label"].astype(int)
                auc = float(roc_auc_score(y, sc))
                m5 = eval_binary_at_tau(y, sc, tau5)
                m1 = eval_binary_at_tau(y, sc, tau1)
                b_r = float(bias[y == 0].mean())
                b_f = float(bias[y == 1].mean())
                row[s] = {
                    "auc": auc, "fpr5": m5["fpr"], "tpr5": m5["tpr"],
                    "fpr1": m1["fpr"], "tpr1": m1["tpr"],
                    "b_real": b_r, "b_fake": b_f, "b_gap_f_minus_r": b_f - b_r,
                }
                parts.append(f"{s}={auc*100:4.1f}%({m5['fpr']*100:3.1f}/{m5['tpr']*100:4.1f})")
        out.append(row)
        print(f"{name:42s} | " + " | ".join(parts))

    print("\nDetailed Bias Leakage (b_fake - b_real) on OpenFake-Reddit (AI Video Frames vs Real Photos):")
    for r in out:
        rr = r["openfake_reddit"]
        print(
            f"  {r['variant']:42s} | AUC={rr['auc']*100:5.2f}% | "
            f"@5% F/T={rr['fpr5']*100:4.1f}/{rr['tpr5']*100:4.1f}% | @1% F/T={rr['fpr1']*100:4.1f}/{rr['tpr1']*100:4.1f}% | "
            f"b_real={rr['b_real']:+.4f} b_fake={rr['b_fake']:+.4f} gap={rr['b_gap_f_minus_r']:+.4f}"
        )

    with open(RES_DIR / "pebigg_reddit_mechanism.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {RES_DIR / 'pebigg_reddit_mechanism.json'}")


if __name__ == "__main__":
    main()
