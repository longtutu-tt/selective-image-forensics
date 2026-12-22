"""
Surgery #1 Complete Evaluation:
- Strictly Leave-One-Source-Out (LOSO) multi-source real-only calibration (ZERO fakes, ZERO source leakage!)
- Properly centered Heteroscedastic Z-score (CtrZ-See)
- Fisher-whitened format subspace (LDA-6, strictly orthogonal to w) Weighted Conformal Prediction (LDA-WCP)
- Fisher-format-space Epistemic Support Ternary Abstention (Coverage + Selective FPR/TPR + PPV at pi=1%/5%)
- Evaluated on BOTH PE-Core-L (SaySee) AND Format-Augmented DINOv3-L (SimplicityPrevails-Aug).
"""

from __future__ import annotations
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from run_kill_tests import (
    _load,
    SeeCalibrator,
    conformal_quantile,
    weighted_conformal_quantile,
    estimate_nuisance_weights,
    ppv_at_pi,
    eval_binary_at_tau,
    FEAT_DIR,
    RES_DIR,
)


class FisherFormatSpace:
    """
    Semantic-whitened Fisher Discriminant format subspace (strictly orthogonal to authenticity direction w).
    Whitens out scene semantics using Sigma_f^{-1/2} from real_proto, then extracts top-r between-format axes.
    """

    def __init__(self, see: SeeCalibrator, z_grid: np.ndarray, r: int = 6):
        self.see = see
        self.r = r
        self.mu_ref = float((z_grid[:, see.ref_idx, :] @ see.w).mean())
        self.mu_bar = see.mu.mean(axis=0, keepdims=True)

        # Within-format semantic covariance Sigma_f (Ledoit-Wolf)
        res = (z_grid - see.mu[None, :, :]).reshape(-1, z_grid.shape[-1])
        cov = LedoitWolf().fit(res).covariance_
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.clip(eigvals, 1e-6, None)
        inv_sqrt = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T  # Sigma_f^{-1/2}
        sqrt_cov = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T  # Sigma_f^{+1/2}

        # Exact statistical uncorrelation: Cov(F_lda z, w^T z | k) = V^T (Sigma_f^{1/2} w) = 0
        w_tilde = sqrt_cov @ see.w_unit
        w_tilde /= np.linalg.norm(w_tilde)
        mu_w = (see.mu - self.mu_bar) @ inv_sqrt
        mu_w_perp = mu_w - np.outer(mu_w @ w_tilde, w_tilde)
        _, svals, vt = np.linalg.svd(mu_w_perp, full_matrices=False)
        self.svals = svals
        self.F_lda = vt[:r] @ inv_sqrt  # [r, D]

        # Precompute 35 prototype centers in r-dim Fisher format space
        self.proto_lda = (see.mu - self.mu_bar) @ self.F_lda.T  # [35, r]

        # Verify orthogonality in whitened inner product: F_lda @ Sigma_f @ w_unit == 0
        ortho_err = float(np.max(np.abs((self.F_lda @ cov) @ see.w_unit)))
        assert ortho_err < 1e-5, f"Fisher orthogonality error: {ortho_err}"

    def transform(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        sc = self.see.score_all(z)
        sc["ctrz"] = (sc["see"] - self.mu_ref) / sc["cond_std"]
        c_lda = (z - self.mu_bar) @ self.F_lda.T  # [N, r]
        # Nearest Euclidean distance in whitened r-dim Fisher format space to the 35 format prototypes
        diffs = c_lda[:, None, :] - self.proto_lda[None, :, :]  # [N, 35, r]
        d_proto_lda = np.sqrt(np.sum(diffs ** 2, axis=-1)).min(axis=-1)  # [N]
        return c_lda, d_proto_lda, sc


def fit_support_detector(c_cal: np.ndarray, d_proto_cal: np.ndarray, delta: float = 0.05):
    """Fit real-only Mahalanobis + prototype-residual support threshold in Fisher format space."""
    scaler = StandardScaler().fit(c_cal)
    xc = scaler.transform(c_cal)
    cov = LedoitWolf().fit(xc).covariance_
    prec = np.linalg.pinv(cov, rcond=1e-5)
    mu = xc.mean(axis=0)

    def maha(c):
        x = scaler.transform(c) - mu
        return np.sqrt(np.clip(np.sum((x @ prec) * x, axis=1), 0.0, None))

    # Standardized combination of global Fisher-LDA Mahalanobis & nearest-prototype residual
    m_cal = maha(c_cal)
    m_med, m_iqr = float(np.median(m_cal)), max(float(np.percentile(m_cal, 75) - np.percentile(m_cal, 25)), 1e-6)
    d_med, d_iqr = float(np.median(d_proto_cal)), max(float(np.percentile(d_proto_cal, 75) - np.percentile(d_proto_cal, 25)), 1e-6)

    def ood_score(c, d_proto):
        s1 = (maha(c) - m_med) / m_iqr
        s2 = (d_proto - d_med) / d_iqr
        return np.maximum(s1, s2)

    cal_ood = ood_score(c_cal, d_proto_cal)
    tau_sup = conformal_quantile(cal_ood, delta)
    return ood_score, tau_sup


def evaluate_backbone(name: str, see: SeeCalibrator, fspace: FisherFormatSpace, cal_sources: dict[str, np.ndarray], data_map: dict[str, dict], alpha: float = 0.05):
    print("\n" + "=" * 118)
    print(f"SURGERY #1 EVALUATION: {name} | target alpha={alpha*100:.1f}% | LOSO Multi-Source Real-Only Calibration")
    print("=" * 118)

    # Map test suite -> which calibration source MUST be excluded (Leave-One-Source-Out, ZERO leakage!)
    suite_exclude = {
        "wildfake_clean": "laion5b",
        "wildfake_chain": "laion5b",
        "ai_vs_real": "aivr20k_real",
        "openfake_core": None,       # completely unseen (imagenet/docci)
        "openfake_reddit": None,     # completely unseen (reddit)
        "mllmgenset_clean": None,    # completely unseen (mllmgenset)
        "mllmgenset_chain": None,    # completely unseen
        "cf_orig": None,             # disjoint COCO scenes from cal_real
        "cf_rescale_bicubic": None,
        "cf_triple_repost": None,
        "cf_webp50": None,
    }

    # Pre-transform calibration sources
    cal_cache = {}
    for src_name, z_arr in cal_sources.items():
        c, dp, sc = fspace.transform(z_arr)
        cal_cache[src_name] = (c, dp, sc)

    def get_loso_cal(excl: str | None):
        keys = [k for k in cal_sources if k != excl]
        c = np.vstack([cal_cache[k][0] for k in keys])
        dp = np.concatenate([cal_cache[k][1] for k in keys])
        sc = {m: np.concatenate([cal_cache[k][2][m] for k in keys]) for m in ["raw", "see", "ctrz"]}
        return c, dp, sc, "+".join(keys)

    binary_suites = [
        "wildfake_clean", "wildfake_chain", "ai_vs_real",
        "openfake_core", "openfake_reddit", "mllmgenset_clean", "mllmgenset_chain",
    ]
    cf_suites = ["cf_orig", "cf_rescale_bicubic", "cf_triple_repost", "cf_webp50"]

    print(f"{'Suite':18s} | {'AUC':5s} | {'See F/T':11s} | {'CtrZ F/T':11s} | {'LDA6-WCP F/T':13s} {'ESS6':5s} | {'Ternary Cov / SelFPR / SelTPR / PPV5%':37s}")
    print("-" * 118)

    rng = np.random.default_rng(2026)
    records = []

    for suite in binary_suites:
        c_cal, dp_cal, sc_cal, cal_tag = get_loso_cal(suite_exclude[suite])
        t_see = conformal_quantile(sc_cal["see"], alpha)
        t_ctrz = conformal_quantile(sc_cal["ctrz"], alpha)
        ood_fn, tau_sup = fit_support_detector(c_cal, dp_cal, delta=0.05)

        d = data_map[suite]
        y = d["label"]
        c_t, dp_t, sc_t = fspace.transform(d["z_5crop"])
        auc = float(roc_auc_score(y, sc_t["ctrz"]))

        e_see = eval_binary_at_tau(y, sc_t["see"], t_see)
        e_ctrz = eval_binary_at_tau(y, sc_t["ctrz"], t_ctrz)

        # Streaming pi=5% LDA6-WCP (30 MC draws of m=300 unlabeled images)
        i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
        wf, wt, esss = [], [], []
        tw_list = []
        for _ in range(30):
            idx = np.concatenate([rng.choice(i0, 285, True), rng.choice(i1, 15, True)])
            w, eraw, _, _ = estimate_nuisance_weights(c_cal, c_t[idx], ess_floor=0.15, C=0.5)
            tw = weighted_conformal_quantile(sc_cal["ctrz"], w, alpha)
            tw_list.append(tw)
            wf.append(float(np.mean(sc_t["ctrz"][i0] > tw)))
            wt.append(float(np.mean(sc_t["ctrz"][i1] > tw)))
            esss.append(eraw)
        mean_ess = float(np.mean(esss))
        tw_med = float(np.median(tw_list))

        # Ternary Decision: abstain on samples outside Fisher-format real support (ood > tau_sup)
        ood_t = ood_fn(c_t, dp_t)
        accept = (ood_t <= tau_sup)
        cov = float(np.mean(accept))
        acc_r = accept & (y == 0)
        acc_f = accept & (y == 1)
        # Use WCP threshold when ESS >= 0.05, else fall back to conservative max(t_ctrz, tw_med) on accepted samples
        t_use = tw_med if mean_ess >= 0.05 else max(t_ctrz, tw_med)
        sel_fpr = float(np.mean(sc_t["ctrz"][acc_r] > t_use)) if np.any(acc_r) else np.nan
        sel_tpr = float(np.mean(sc_t["ctrz"][acc_f] > t_use)) if np.any(acc_f) else np.nan
        sel_ppv5 = ppv_at_pi(sel_tpr, sel_fpr, 0.05) if (not np.isnan(sel_fpr) and not np.isnan(sel_tpr)) else np.nan

        print(
            f"{suite:18s} | {auc*100:4.1f}% | "
            f"{e_see['fpr']*100:4.1f}/{e_see['tpr']*100:5.1f} | "
            f"{e_ctrz['fpr']*100:4.1f}/{e_ctrz['tpr']*100:5.1f} | "
            f"{np.mean(wf)*100:4.1f}/{np.mean(wt)*100:5.1f}   {mean_ess:5.3f} | "
            f"Cov={cov*100:5.1f}%  FPR={sel_fpr*100:4.1f}%  TPR={sel_tpr*100:5.1f}%  PPV5={sel_ppv5*100:4.1f}%"
        )
        records.append({
            "backbone": name, "alpha": alpha, "suite": suite, "cal": cal_tag, "auc": auc,
            "see_fpr": e_see["fpr"], "see_tpr": e_see["tpr"],
            "ctrz_fpr": e_ctrz["fpr"], "ctrz_tpr": e_ctrz["tpr"],
            "wcp_fpr": float(np.mean(wf)), "wcp_tpr": float(np.mean(wt)), "ess6": mean_ess,
            "tern_cov": cov, "tern_fpr": sel_fpr, "tern_tpr": sel_tpr, "tern_ppv5": sel_ppv5,
        })

    # Counterfactual non-edited reals
    c_cal, dp_cal, sc_cal, _ = get_loso_cal(None)
    t_raw = conformal_quantile(sc_cal["raw"], alpha)
    t_see = conformal_quantile(sc_cal["see"], alpha)
    t_ctrz = conformal_quantile(sc_cal["ctrz"], alpha)
    ood_fn, tau_sup = fit_support_detector(c_cal, dp_cal, delta=0.05)
    print("\n  Non-edited Real CF FPR (LOSO Multi-Source Real Cal):")
    for cs in cf_suites:
        c_t, dp_t, sc_t = fspace.transform(data_map[cs]["z_5crop"])
        w, eraw, _, _ = estimate_nuisance_weights(c_cal, c_t, ess_floor=0.15, C=0.5)
        tw = weighted_conformal_quantile(sc_cal["ctrz"], w, alpha)
        accept = (ood_fn(c_t, dp_t) <= tau_sup)
        cov = float(np.mean(accept))
        t_use = tw if eraw >= 0.05 else max(t_ctrz, tw)
        sel_fpr = float(np.mean(sc_t["ctrz"][accept] > t_use)) if np.any(accept) else np.nan
        print(
            f"    {cs:20s} | Raw={np.mean(sc_t['raw']>t_raw)*100:5.1f}% | See={np.mean(sc_t['see']>t_see)*100:5.1f}% | "
            f"CtrZ={np.mean(sc_t['ctrz']>t_ctrz)*100:5.1f}% | LDA6-WCP={np.mean(sc_t['ctrz']>tw)*100:5.1f}% (ESS6={eraw:.3f}) | "
            f"Ternary: Cov={cov*100:5.1f}%, SelFPR={sel_fpr*100:4.1f}%"
        )
    return records


def main():
    binary_suites = [
        "wildfake_clean", "wildfake_chain", "ai_vs_real",
        "openfake_core", "openfake_reddit", "mllmgenset_clean", "mllmgenset_chain",
    ]
    cf_suites = ["cf_orig", "cf_rescale_bicubic", "cf_triple_repost", "cf_webp50"]

    pe_data = {t: _load("pe", t) for t in binary_suites + cf_suites}
    di_data = {t: _load("dino", t) for t in binary_suites + cf_suites}
    pe_data["ai_vs_real"]["label"] = (1 - pe_data["ai_vs_real"]["label"]).astype(np.int8)
    di_data["ai_vs_real"]["label"] = (1 - di_data["ai_vs_real"]["label"]).astype(np.int8)

    # 1. PE-Core-L (SaySee)
    w_say = np.load(FEAT_DIR / "pe_say_directions.npz")["w_say"].astype(np.float64)
    pe_proto = dict(np.load(FEAT_DIR / "pe_proto_fmt.npz", allow_pickle=True))
    pe_zg = pe_proto["z_grid"].astype(np.float64)
    pe_see = SeeCalibrator(pe_zg, pe_proto["cond_names"], w_say)
    pe_fs = FisherFormatSpace(pe_see, pe_zg, r=6)

    # Group multi-source real calibration by source (clean + proc views per source!)
    pe_ex_c = _load("pe", "cal_extra_clean")
    pe_ex_p = _load("pe", "cal_extra_proc")
    pe_cal_sources = {
        "coco": np.vstack([_load("pe", "cal_real")["z_5crop"], _load("pe", "cal_real_proc")["z_5crop"]]),
        "laion5b": np.vstack([pe_ex_c["z_5crop"][pe_ex_c["source"] == "laion5b"], pe_ex_p["z_5crop"][pe_ex_p["source"] == "laion5b"]]),
        "aivr20k_real": np.vstack([pe_ex_c["z_5crop"][pe_ex_c["source"] == "aivr20k_real"], pe_ex_p["z_5crop"][pe_ex_p["source"] == "aivr20k_real"]]),
    }
    print("Multi-source cal counts (PE):", {k: len(v) for k, v in pe_cal_sources.items()})

    # 2. DINOv3-L (SimplicityPrevails-Aug: trained on clean + format-augmented dino_train!)
    d_tr_c = _load("dino", "dino_train")
    d_tr_a = _load("dino", "dino_train_aug")
    X_tr = np.vstack([d_tr_c["z_5crop"], d_tr_a["z_5crop"]])
    y_tr = np.concatenate([d_tr_c["label"], d_tr_a["label"]])
    clf_dino_aug = LogisticRegression(C=1.0, max_iter=1000).fit(X_tr, y_tr)
    w_dino_aug = clf_dino_aug.coef_[0].astype(np.float64)

    di_proto = dict(np.load(FEAT_DIR / "dino_proto_fmt.npz", allow_pickle=True))
    di_zg = di_proto["z_grid"].astype(np.float64)
    di_see = SeeCalibrator(di_zg, di_proto["cond_names"], w_dino_aug)
    di_fs = FisherFormatSpace(di_see, di_zg, r=6)

    di_ex_c = _load("dino", "cal_extra_clean")
    di_ex_p = _load("dino", "cal_extra_proc")
    di_cal_sources = {
        "coco": np.vstack([_load("dino", "cal_real")["z_5crop"], _load("dino", "cal_real_proc")["z_5crop"]]),
        "laion5b": np.vstack([di_ex_c["z_5crop"][di_ex_c["source"] == "laion5b"], di_ex_p["z_5crop"][di_ex_p["source"] == "laion5b"]]),
        "aivr20k_real": np.vstack([di_ex_c["z_5crop"][di_ex_c["source"] == "aivr20k_real"], di_ex_p["z_5crop"][di_ex_p["source"] == "aivr20k_real"]]),
    }

    all_rec = []
    all_rec.extend(evaluate_backbone("PE-Core-L (SaySee)", pe_see, pe_fs, pe_cal_sources, pe_data, alpha=0.05))
    all_rec.extend(evaluate_backbone("PE-Core-L (SaySee)", pe_see, pe_fs, pe_cal_sources, pe_data, alpha=0.01))
    all_rec.extend(evaluate_backbone("DINOv3-L (SimplicityPrevails-Aug)", di_see, di_fs, di_cal_sources, di_data, alpha=0.05))
    all_rec.extend(evaluate_backbone("DINOv3-L (SimplicityPrevails-Aug)", di_see, di_fs, di_cal_sources, di_data, alpha=0.01))

    with open(RES_DIR / "surgery1_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_rec, f, indent=2)
    print(f"\nSaved {RES_DIR / 'surgery1_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
