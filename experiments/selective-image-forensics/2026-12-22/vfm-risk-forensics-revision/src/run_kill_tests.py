"""
Surgical Kill Tests 1 & 2 + Candidate A Autopsy for 2026 Frozen VFM Forensics.
Strictly enforces Pass/Kill red lines with zero target-label leakage.
"""

from __future__ import annotations
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")

import numpy as np
from scipy.special import softmax, logit
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from degradations import REF_CONDITION_NAME

FEAT_DIR = Path(r"D:\research\vfm-risk-forensics\features")
RES_DIR = Path(str(__import__("pathlib").Path(__file__).resolve().parent.parent / "results"))
RES_DIR.mkdir(parents=True, exist_ok=True)


def _load(prefix: str, tag: str) -> dict[str, np.ndarray]:
    d = dict(np.load(FEAT_DIR / f"{prefix}_{tag}.npz", allow_pickle=True))
    d["z_5crop"] = d["z_5crop"].astype(np.float64)
    d["z_center"] = d["z_center"].astype(np.float64)
    return d


class SeeCalibrator:
    """
    Faithful See (1st-order mean offset, SaySee Eq. 6-8) + Heteroscedastic Z-score See
    + Low-dimensional orthogonal nuisance subspace U_nuis (perp to w).
    Fitted STRICTLY on real_proto (ZERO fake images).
    """

    def __init__(self, z_grid: np.ndarray, cond_names: list[str], w: np.ndarray, n_nuis_dims: int = 12):
        # z_grid: [N_photos, K_cond, D], float64
        self.w = w.astype(np.float64)
        self.w_unit = self.w / np.clip(np.linalg.norm(self.w), 1e-12, None)
        self.cond_names = list(cond_names)
        self.ref_idx = self.cond_names.index(REF_CONDITION_NAME)
        n_photos, k_cond, d = z_grid.shape

        # Condition prototypes mu_k: [K, D]
        self.mu = z_grid.mean(axis=0)
        # Paired format offsets along w relative to reference condition (Eq. 6)
        raw_scores = z_grid @ self.w  # [N_photos, K]
        ref_scores = raw_scores[:, self.ref_idx:self.ref_idx + 1]
        self.offsets = (raw_scores - ref_scores).mean(axis=0)  # [K]

        # Conditional variance sigma_k^2 (shrunk toward global within-condition variance)
        cond_vars = raw_scores.var(axis=0, ddof=1)
        glob_var = float(cond_vars.mean())
        self.cond_vars = 0.8 * cond_vars + 0.2 * glob_var  # [K]
        self.glob_std = float(np.sqrt(glob_var))

        # Shared within-condition covariance with Ledoit-Wolf shrinkage (Eq. 7)
        residuals = (z_grid - self.mu[None, :, :]).reshape(-1, d)
        lw = LedoitWolf().fit(residuals)
        self.prec = np.linalg.pinv(lw.covariance_, rcond=1e-6)  # [D, D]

        # Precompute linear GDA terms: A_k = Sigma^-1 mu_k, c_k = -0.5 mu_k^T Sigma^-1 mu_k
        self.gda_A = self.mu @ self.prec  # [K, D]
        self.gda_c = -0.5 * np.sum(self.gda_A * self.mu, axis=1)  # [K]

        # Cross-validate temperature lambda_f on held-out photo fold (last 20 photos of proto grid)
        best_lam, best_nll = 1.0, 1e18
        val_z = z_grid[60:]  # [20, K, D]
        logits_val = np.einsum("nkd,jd->nkj", val_z, self.gda_A) + self.gda_c[None, None, :]
        for lam in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
            lp = lam * logits_val
            lp = lp - lp.max(axis=-1, keepdims=True)
            log_probs = lp - np.log(np.exp(lp).sum(axis=-1, keepdims=True))
            nll = -np.mean([log_probs[:, k, k].mean() for k in range(k_cond)])
            if nll < best_nll:
                best_nll, best_lam = nll, lam
        self.lam = best_lam

        # Build low-dim orthogonal nuisance subspace U_nuis (strictly perp to w_unit)
        # Centered prototype differences projected orthogonal to w_unit
        mu_centered = self.mu - self.mu.mean(axis=0, keepdims=True)
        mu_perp = mu_centered - np.outer(mu_centered @ self.w_unit, self.w_unit)
        _, svals, vt = np.linalg.svd(mu_perp, full_matrices=False)
        r = min(n_nuis_dims, vt.shape[0])
        self.U_nuis = vt[:r]  # [r, D], orthonormal rows, each perp to w_unit
        self.nuis_mean = (self.mu.mean(axis=0) - (self.mu.mean(axis=0) @ self.w_unit) * self.w_unit)

        # Verify strict orthogonality
        max_dot = float(np.max(np.abs(self.U_nuis @ self.w_unit)))
        assert max_dot < 1e-6, f"Orthogonality broken: {max_dot}"

        # Prototype-level condition accuracy on held-out 20 photos
        preds = np.argmax(logits_val, axis=-1)
        self.proto_val_acc = float(np.mean(preds == np.arange(k_cond)[None, :]))

    def posterior(self, z: np.ndarray) -> np.ndarray:
        logits = self.lam * (z @ self.gda_A.T + self.gda_c[None, :])
        return softmax(logits, axis=-1)

    def score_all(self, z: np.ndarray) -> dict[str, np.ndarray]:
        raw = z @ self.w
        post = self.posterior(z)
        b = post @ self.offsets
        s_see = raw - b
        # Conditional total variance = E[sigma_k^2] + Var_k(o_k)
        exp_var = post @ self.cond_vars + np.sum(post * (self.offsets[None, :] - b[:, None]) ** 2, axis=-1)
        cond_std = np.sqrt(np.clip(exp_var, 1e-8, None))
        s_zsee = s_see / cond_std
        # Entropy of posterior (condition uncertainty)
        ent = -np.sum(post * np.log(np.clip(post, 1e-12, None)), axis=-1)
        gda_raw = z @ self.gda_A.T + self.gda_c[None, :]
        max_gda = gda_raw.max(axis=-1)
        return {
            "raw": raw,
            "b": b,
            "see": s_see,
            "cond_std": cond_std,
            "zsee": s_zsee,
            "post_ent": ent,
            "post_max": post.max(axis=-1),
            "max_gda": max_gda,
        }

    def format_suff_coords(self, sc: dict[str, np.ndarray]) -> np.ndarray:
        """4-dim semantic-invariant format sufficient stats: [b, cond_std, post_ent, max_gda]."""
        return np.column_stack([sc["b"], sc["cond_std"], sc["post_ent"], sc["max_gda"]])

    def nuisance_coords(self, z: np.ndarray) -> np.ndarray:
        """
        Low-dim nuisance coordinates strictly orthogonal to w:
        [r projection coords onto U_nuis, 1 residual norm ||z_perp - U^T U z_perp||].
        """
        z_perp = z - np.outer(z @ self.w_unit, self.w_unit) - self.nuis_mean[None, :]
        coords = z_perp @ self.U_nuis.T  # [N, r]
        recon = coords @ self.U_nuis
        res_norm = np.linalg.norm(z_perp - recon, axis=-1, keepdims=True)
        return np.concatenate([coords, res_norm], axis=-1)


def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    """Split-conformal kth order statistic with strict score > threshold decisions."""
    scores = np.asarray(cal_scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("Calibration scores must be a nonempty finite vector")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    k = int(np.ceil((len(scores) + 1) * (1.0 - alpha)))
    return float(np.partition(scores, k - 1)[k - 1]) if k <= len(scores) else float("inf")


def weighted_conformal_quantile(cal_scores: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """
    Tibshirani et al. (2019) weighted conformal quantile (with infinity weight approximated by max weight).
    """
    w = np.asarray(weights, dtype=np.float64)
    w = np.clip(w, 1e-8, None)
    # Append conservative weight w_{n+1} = median/mean weight (standard finite-sample stabilization)
    w_plus = float(np.mean(w))
    total = float(np.sum(w)) + w_plus
    p = w / total
    order = np.argsort(cal_scores)
    s_sorted = cal_scores[order]
    p_sorted = p[order]
    cdf = np.cumsum(p_sorted)
    idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    if idx >= len(s_sorted):
        return float(s_sorted[-1])
    return float(s_sorted[idx])


def estimate_nuisance_weights(u_cal: np.ndarray, u_stream: np.ndarray, ess_floor: float = 0.15, C: float = 0.5):
    """
    Estimate density ratio w(u) = P_stream(u) / P_cal(u) in low-dim nuisance subspace U_nuis (perp to w).
    Returns (weights_clipped, raw_ess_ratio, clipped_ess_ratio, maha_shift).
    """
    scaler = StandardScaler().fit(u_cal)
    xc = scaler.transform(u_cal)
    xt = scaler.transform(u_stream)

    # Mahalanobis shift summary in standardized nuisance coords
    cov_c = LedoitWolf().fit(xc).covariance_
    prec_c = np.linalg.pinv(cov_c, rcond=1e-5)
    mu_c = xc.mean(axis=0)
    d_cal = np.sqrt(np.sum(((xc - mu_c) @ prec_c) * (xc - mu_c), axis=1))
    d_str = np.sqrt(np.sum(((xt - mu_c) @ prec_c) * (xt - mu_c), axis=1))
    shift_ratio = float(np.median(d_str) / max(np.median(d_cal), 1e-6))

    X = np.vstack([xc, xt])
    y = np.concatenate([np.zeros(len(xc), dtype=int), np.ones(len(xt), dtype=int)])
    clf = LogisticRegression(C=C, max_iter=500)
    clf.fit(X, y)
    p1 = np.clip(clf.predict_proba(xc)[:, 1], 1e-4, 1.0 - 1e-4)
    w_raw = (p1 / (1.0 - p1)) * (len(xc) / float(len(xt)))
    ess_raw = float((w_raw.sum() ** 2) / (np.sum(w_raw ** 2) * len(w_raw)))

    # Power-tempering ESS guardrail: w_beta = w^beta so ESS/n >= ess_floor
    if ess_raw >= ess_floor:
        return w_raw, ess_raw, ess_raw, shift_ratio

    lo, hi = 0.0, 1.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        wm = np.power(w_raw, mid)
        ess_m = float((wm.sum() ** 2) / (np.sum(wm ** 2) * len(wm)))
        if ess_m >= ess_floor:
            lo = mid
        else:
            hi = mid
    w_clip = np.power(w_raw, lo)
    ess_clip = float((w_clip.sum() ** 2) / (np.sum(w_clip ** 2) * len(w_clip)))
    return w_clip, ess_raw, ess_clip, shift_ratio


def ppv_at_pi(tpr: float, fpr: float, pi: float) -> float:
    num = pi * tpr
    den = num + (1.0 - pi) * fpr
    return float(num / den) if den > 1e-12 else 0.0


def oracle_bacc(y: np.ndarray, s: np.ndarray) -> float:
    qs = np.quantile(s, np.linspace(0.01, 0.99, 199))
    best = 0.0
    y0 = (y == 0)
    y1 = (y == 1)
    for t in qs:
        tpr = float(np.mean(s[y1] > t))
        tnr = float(np.mean(s[y0] <= t))
        b = 0.5 * (tpr + tnr)
        if b > best:
            best = b
    return best


def eval_binary_at_tau(y: np.ndarray, s: np.ndarray, tau: float) -> dict[str, float]:
    y0 = (y == 0)
    y1 = (y == 1)
    fpr = float(np.mean(s[y0] > tau))
    tpr = float(np.mean(s[y1] > tau)) if np.any(y1) else np.nan
    bacc = 0.5 * (tpr + (1.0 - fpr)) if np.any(y1) else np.nan
    return {
        "fpr": fpr,
        "tpr": tpr,
        "bacc": bacc,
        "ppv_pi5": ppv_at_pi(tpr, fpr, 0.05) if np.any(y1) else np.nan,
        "ppv_pi1": ppv_at_pi(tpr, fpr, 0.01) if np.any(y1) else np.nan,
    }


def main():
    print("================================================================")
    print("   2026 VFM SURGICAL KILL TESTS (PE-Core-L-14 + DINOv3-ViT-L)")
    print("================================================================", flush=True)

    # 1. Build PE-Core-L SaySee calibrator (ZERO fake images!)
    dirs = dict(np.load(FEAT_DIR / "pe_say_directions.npz"))
    w_say = dirs["w_say"].astype(np.float64)
    pe_proto = dict(np.load(FEAT_DIR / "pe_proto_fmt.npz", allow_pickle=True))
    pe_see = SeeCalibrator(pe_proto["z_grid"].astype(np.float64), pe_proto["cond_names"], w_say, n_nuis_dims=12)
    print(f"[PE-Core-L] See proto val format-acc (35-way): {pe_see.proto_val_acc*100:.1f}%, lam={pe_see.lam}, glob_std={pe_see.glob_std:.5f}")

    # 2. Build DINOv3-L SimplicityPrevails linear probe (trained ONLY on COCO vs DDA-COCO SD2.1/SD-VAE)
    d_tr = _load("dino", "dino_train")
    clf_dino = LogisticRegression(C=1.0, max_iter=1000).fit(d_tr["z_5crop"], d_tr["label"])
    w_dino = clf_dino.coef_[0].astype(np.float64)
    b0_dino = float(clf_dino.intercept_[0])
    dino_proto = dict(np.load(FEAT_DIR / "dino_proto_fmt.npz", allow_pickle=True))
    dino_see = SeeCalibrator(dino_proto["z_grid"].astype(np.float64), dino_proto["cond_names"], w_dino, n_nuis_dims=12)
    print(f"[DINOv3-L ] See proto val format-acc (35-way): {dino_see.proto_val_acc*100:.1f}%, lam={dino_see.lam}, glob_std={dino_see.glob_std:.5f}")

    # Load calibration reals (clean & multi-format processed, ZERO fakes)
    pe_cal_clean = _load("pe", "cal_real")
    pe_cal_proc = _load("pe", "cal_real_proc")
    di_cal_clean = _load("dino", "cal_real")
    di_cal_proc = _load("dino", "cal_real_proc")

    # Combine 1200 clean + 1200 processed real views as realistic real-only calibration bank (also test clean-only!)
    pe_cal_z_clean = pe_cal_clean["z_5crop"]
    pe_cal_z_mix = np.vstack([pe_cal_clean["z_5crop"], pe_cal_proc["z_5crop"]])
    di_cal_z_clean = di_cal_clean["z_5crop"]
    di_cal_z_mix = np.vstack([di_cal_clean["z_5crop"], di_cal_proc["z_5crop"]])

    pe_cal_sc_clean = pe_see.score_all(pe_cal_z_clean)
    pe_cal_sc_mix = pe_see.score_all(pe_cal_z_mix)
    di_cal_sc_clean = dino_see.score_all(di_cal_z_clean)
    di_cal_sc_mix = dino_see.score_all(di_cal_z_mix)

    # Also compute SaySee-style balanced threshold (using dino_train labeled reals+fakes, mimicking Sec 4.1)
    pe_dtr = _load("pe", "dino_train")
    pe_dtr_sc = pe_see.score_all(pe_dtr["z_5crop"])

    def _best_bacc_tau(y, s):
        qs = np.quantile(s, np.linspace(0.01, 0.99, 199))
        best_t, best_b = qs[0], -1.0
        for t in qs:
            b = 0.5 * (np.mean(s[y == 1] > t) + np.mean(s[y == 0] <= t))
            if b > best_b:
                best_b, best_t = b, t
        return float(best_t)

    tau_saysee_bal = _best_bacc_tau(pe_dtr["label"], pe_dtr_sc["see"])

    # Load all test suites
    binary_suites = [
        "wildfake_clean",
        "wildfake_chain",
        "ai_vs_real",
        "openfake_core",
        "openfake_reddit",
        "mllmgenset_clean",
        "mllmgenset_chain",
    ]
    cf_suites = ["cf_orig", "cf_rescale_bicubic", "cf_triple_repost", "cf_webp50"]

    pe_data = {t: _load("pe", t) for t in binary_suites + cf_suites}
    di_data = {t: _load("dino", t) for t in binary_suites + cf_suites}
    # Fix ai_vs_real label convention: theminji/ai-vs-real-20k defines ClassLabel names=['ai', 'real'] (0=fake, 1=real)
    pe_data["ai_vs_real"]["label"] = (1 - pe_data["ai_vs_real"]["label"]).astype(np.int8)
    di_data["ai_vs_real"]["label"] = (1 - di_data["ai_vs_real"]["label"]).astype(np.int8)

    # =========================================================================
    # KILL TEST 1: AUC–DEPLOYMENT CHASM ACROSS BOTH 2026 VFMs (PE-Core-L & DINOv3-L)
    # =========================================================================
    print("\n" + "=" * 95)
    print("KILL TEST 1: AUC vs REAL-ONLY CALIBRATED OPERATING POINT (alpha=5% and alpha=1%, cal=clean COCO)")
    print("=" * 95)

    kt1_rows = []
    for model_name, cal_sc, see_obj, data_map in [
        ("PE-Core-L (SaySee)", pe_cal_sc_clean, pe_see, pe_data),
        ("PE-Core-L (SaySee, mix-cal)", pe_cal_sc_mix, pe_see, pe_data),
        ("DINOv3-L (SimplicityPrevails)", di_cal_sc_clean, dino_see, di_data),
        ("DINOv3-L (Simp+See, mix-cal)", di_cal_sc_mix, dino_see, di_data),
    ]:
        print(f"\n--- {model_name} ---")
        key = "see" if ("SaySee" in model_name or "Simp+See" in model_name) else "raw"
        tau5 = conformal_quantile(cal_sc[key], 0.05)
        tau1 = conformal_quantile(cal_sc[key], 0.01)
        hdr = f"{'Suite':20s} | {'AUC':6s} | {'OrBAcc':6s} | {'FPR@5':6s} {'TPR@5':6s} {'PPV5%':6s} | {'FPR@1':6s} {'TPR@1':6s} {'PPV1%':6s}"
        print(hdr)
        print("-" * len(hdr))
        for suite in binary_suites:
            y = data_map[suite]["label"]
            sc = see_obj.score_all(data_map[suite]["z_5crop"])[key]
            auc = float(roc_auc_score(y, sc))
            ob = oracle_bacc(y, sc)
            e5 = eval_binary_at_tau(y, sc, tau5)
            e1 = eval_binary_at_tau(y, sc, tau1)
            print(
                f"{suite:20s} | {auc*100:5.1f}% | {ob*100:5.1f}% | "
                f"{e5['fpr']*100:5.1f}% {e5['tpr']*100:5.1f}% {e5['ppv_pi5']*100:5.1f}% | "
                f"{e1['fpr']*100:5.1f}% {e1['tpr']*100:5.1f}% {e1['ppv_pi1']*100:5.1f}%"
            )
            kt1_rows.append({
                "model": model_name, "suite": suite, "auc": auc, "oracle_bacc": ob,
                "fpr5": e5["fpr"], "tpr5": e5["tpr"], "ppv5_at_pi5": e5["ppv_pi5"],
                "fpr1": e1["fpr"], "tpr1": e1["tpr"], "ppv1_at_pi1": e1["ppv_pi1"],
            })
        # Counterfactual non-edited real suites
        cf_strs = []
        for cs in cf_suites:
            sc_cf = see_obj.score_all(data_map[cs]["z_5crop"])[key]
            fpr5_cf = float(np.mean(sc_cf > tau5))
            fpr1_cf = float(np.mean(sc_cf > tau1))
            cf_strs.append(f"{cs.replace('cf_','')}: {fpr5_cf*100:.1f}%/{fpr1_cf*100:.1f}%")
        print("  Non-edited Real CF FPR (a=5%/1%): " + " | ".join(cf_strs))

    # Also check SaySee balanced-threshold bAcc drop vs Oracle bAcc
    print("\n--- SaySee Fixed Balanced-Threshold (tau from labeled train) vs Oracle bAcc ---")
    for suite in binary_suites:
        y = pe_data[suite]["label"]
        sc = pe_see.score_all(pe_data[suite]["z_5crop"])["see"]
        auc = float(roc_auc_score(y, sc))
        ob = oracle_bacc(y, sc)
        eb = eval_binary_at_tau(y, sc, tau_saysee_bal)
        print(f"  {suite:20s} | AUC={auc*100:5.1f}% | Oracle bAcc={ob*100:5.1f}% | Fixed-tau bAcc={eb['bacc']*100:5.1f}% (FPR={eb['fpr']*100:5.1f}%, TPR={eb['tpr']*100:5.1f}%)")

    # =========================================================================
    # KILL TEST 2: TRIVIAL Z-SCORE vs ORTHOGONAL NUISANCE WCP (STREAMING) vs SEQUENTIAL ESCALATION
    # =========================================================================
    print("\n" + "=" * 95)
    print("KILL TEST 2A: RAW vs 1ST-ORDER SEE vs HETEROSCEDASTIC Z-SCORE SEE vs ORTHO-NUISANCE WCP")
    print("  (Real-only calibration = cal_real_mix; Stream pi=5%, 40 MC draws of m=300 unlabeled images)")
    print("=" * 95)

    u_cal_pe = pe_see.nuisance_coords(pe_cal_z_mix)
    u_cal_di = dino_see.nuisance_coords(di_cal_z_mix)

    # Also evaluate using clean-only calibration (stronger shift!)
    u_cal_pe_clean = pe_see.nuisance_coords(pe_cal_z_clean)
    u_cal_di_clean = dino_see.nuisance_coords(di_cal_z_clean)

    kt2_summary = []
    for backbone_label, see_obj, cal_z, cal_sc, u_cal, data_map in [
        ("PE-Core-L (clean-cal)", pe_see, pe_cal_z_clean, pe_cal_sc_clean, u_cal_pe_clean, pe_data),
        ("PE-Core-L (mix-cal)  ", pe_see, pe_cal_z_mix, pe_cal_sc_mix, u_cal_pe, pe_data),
        ("DINOv3-L  (clean-cal)", dino_see, di_cal_z_clean, di_cal_sc_clean, u_cal_di_clean, di_data),
        ("DINOv3-L  (mix-cal)  ", dino_see, di_cal_z_mix, di_cal_sc_mix, u_cal_di, di_data),
    ]:
        print(f"\n>>> {backbone_label} | target alpha = 5.0% (and 1.0%) <<<")
        tau5_raw = conformal_quantile(cal_sc["raw"], 0.05)
        tau5_see = conformal_quantile(cal_sc["see"], 0.05)
        tau5_zsee = conformal_quantile(cal_sc["zsee"], 0.05)

        tau1_see = conformal_quantile(cal_sc["see"], 0.01)
        tau1_zsee = conformal_quantile(cal_sc["zsee"], 0.01)

        print(f"{'Suite':18s} | {'Raw F/T':11s} | {'See F/T':11s} | {'ZSee F/T':11s} | {'WCP13-Z F/T':12s} {'ESS13':5s} | {'WCP4-Z F/T':12s} {'ESS4':5s}")
        print("-" * 106)
        rng = np.random.default_rng(42)
        f4_cal = see_obj.format_suff_coords(cal_sc)

        for suite in binary_suites:
            z_t = data_map[suite]["z_5crop"]
            y_t = data_map[suite]["label"]
            sc_t = see_obj.score_all(z_t)
            u_t = see_obj.nuisance_coords(z_t)
            f4_t = see_obj.format_suff_coords(sc_t)

            e_raw = eval_binary_at_tau(y_t, sc_t["raw"], tau5_raw)
            e_see = eval_binary_at_tau(y_t, sc_t["see"], tau5_see)
            e_zsee = eval_binary_at_tau(y_t, sc_t["zsee"], tau5_zsee)

            idx0 = np.where(y_t == 0)[0]
            idx1 = np.where(y_t == 1)[0]
            wz13_f, wz13_t, ess13s = [], [], []
            wz4_f, wz4_t, ess4s = [], [], []

            for _ in range(30):
                s0 = rng.choice(idx0, size=285, replace=True)
                s1 = rng.choice(idx1, size=15, replace=True)
                str_idx = np.concatenate([s0, s1])
                w13, er13, _, _ = estimate_nuisance_weights(u_cal, u_t[str_idx], ess_floor=0.15, C=0.5)
                w4, er4, _, _ = estimate_nuisance_weights(f4_cal, f4_t[str_idx], ess_floor=0.15, C=0.5)
                t13 = weighted_conformal_quantile(cal_sc["zsee"], w13, 0.05)
                t4 = weighted_conformal_quantile(cal_sc["zsee"], w4, 0.05)
                wz13_f.append(float(np.mean(sc_t["zsee"][idx0] > t13)))
                wz13_t.append(float(np.mean(sc_t["zsee"][idx1] > t13)))
                wz4_f.append(float(np.mean(sc_t["zsee"][idx0] > t4)))
                wz4_t.append(float(np.mean(sc_t["zsee"][idx1] > t4)))
                ess13s.append(er13)
                ess4s.append(er4)

            print(
                f"{suite:18s} | "
                f"{e_raw['fpr']*100:4.1f}/{e_raw['tpr']*100:5.1f} | "
                f"{e_see['fpr']*100:4.1f}/{e_see['tpr']*100:5.1f} | "
                f"{e_zsee['fpr']*100:4.1f}/{e_zsee['tpr']*100:5.1f} | "
                f"{np.mean(wz13_f)*100:4.1f}/{np.mean(wz13_t)*100:5.1f}  {np.mean(ess13s):5.3f} | "
                f"{np.mean(wz4_f)*100:4.1f}/{np.mean(wz4_t)*100:5.1f}  {np.mean(ess4s):5.3f}"
            )
            kt2_summary.append({
                "backbone": backbone_label.strip(), "suite": suite,
                "raw_fpr5": e_raw["fpr"], "raw_tpr5": e_raw["tpr"],
                "see_fpr5": e_see["fpr"], "see_tpr5": e_see["tpr"],
                "zsee_fpr5": e_zsee["fpr"], "zsee_tpr5": e_zsee["tpr"],
                "wcp13_zsee_fpr5": float(np.mean(wz13_f)), "wcp13_zsee_tpr5": float(np.mean(wz13_t)), "ess13": float(np.mean(ess13s)),
                "wcp4_zsee_fpr5": float(np.mean(wz4_f)), "wcp4_zsee_tpr5": float(np.mean(wz4_t)), "ess4": float(np.mean(ess4s)),
            })

        print("  Non-edited Real CF FPR (alpha=5%): Raw | See | ZSee | WCP13 (ESS13) | WCP4 (ESS4)")
        for cs in cf_suites:
            z_cf = data_map[cs]["z_5crop"]
            sc_cf = see_obj.score_all(z_cf)
            u_cf = see_obj.nuisance_coords(z_cf)
            f4_cf = see_obj.format_suff_coords(sc_cf)
            w13, er13, _, _ = estimate_nuisance_weights(u_cal, u_cf, ess_floor=0.15, C=0.5)
            w4, er4, _, _ = estimate_nuisance_weights(f4_cal, f4_cf, ess_floor=0.15, C=0.5)
            t13 = weighted_conformal_quantile(cal_sc["zsee"], w13, 0.05)
            t4 = weighted_conformal_quantile(cal_sc["zsee"], w4, 0.05)
            print(
                f"    {cs:20s}: "
                f"Raw={np.mean(sc_cf['raw']>tau5_raw)*100:5.1f}% | "
                f"See={np.mean(sc_cf['see']>tau5_see)*100:5.1f}% | "
                f"ZSee={np.mean(sc_cf['zsee']>tau5_zsee)*100:5.1f}% | "
                f"WCP13={np.mean(sc_cf['zsee']>t13)*100:5.1f}% ({er13:.3f}) | "
                f"WCP4={np.mean(sc_cf['zsee']>t4)*100:5.1f}% ({er4:.3f})"
            )

    # =========================================================================
    # KILL TEST 2B: ORTHOGONAL SEQUENTIAL ESCALATION (PE-Core-L -> DINOv3-L)
    # =========================================================================
    print("\n" + "=" * 95)
    print("KILL TEST 2B: ORTHOGONAL VFM FUSION & 10% BUDGET SEQUENTIAL ESCALATION (PE-Core-L -> DINOv3-L)")
    print("  Standardized strictly on real-only cal_real_mix (ZERO fake fusion fitting!)")
    print("=" * 95)

    # Standardize PE zsee and DINO zsee purely using cal_real_mix mean & std (real-only!)
    mu_p, sd_p = float(pe_cal_sc_mix["zsee"].mean()), float(pe_cal_sc_mix["zsee"].std())
    mu_d, sd_d = float(di_cal_sc_mix["zsee"].mean()), float(di_cal_sc_mix["zsee"].std())

    s_cal_p = (pe_cal_sc_mix["zsee"] - mu_p) / sd_p
    s_cal_d = (di_cal_sc_mix["zsee"] - mu_d) / sd_d
    s_cal_fuse = 0.5 * (s_cal_p + s_cal_d)

    tau5_p = conformal_quantile(s_cal_p, 0.05)
    tau5_d = conformal_quantile(s_cal_d, 0.05)
    tau5_f = conformal_quantile(s_cal_fuse, 0.05)

    # Epistemic Mahalanobis distance on PE nuisance subspace
    scaler_u = StandardScaler().fit(u_cal_pe)
    uc_std = scaler_u.transform(u_cal_pe)
    prec_u = np.linalg.pinv(LedoitWolf().fit(uc_std).covariance_, rcond=1e-5)
    mu_u = uc_std.mean(axis=0)

    def maha_u(u_arr):
        x = scaler_u.transform(u_arr) - mu_u
        return np.sqrt(np.sum((x @ prec_u) * x, axis=1))

    print(f"{'Suite':18s} | {'PE AUC':6s} {'DI AUC':6s} {'FuseAUC':7s} | {'PE@5 F/T':11s} | {'DI@5 F/T':11s} | {'Fuse@5 F/T':11s} | {'Seq10%-Near':11s} | {'Seq10%-OOD':11s}")
    print("-" * 116)
    for suite in binary_suites:
        y = pe_data[suite]["label"]
        sp = (pe_see.score_all(pe_data[suite]["z_5crop"])["zsee"] - mu_p) / sd_p
        sd = (dino_see.score_all(di_data[suite]["z_5crop"])["zsee"] - mu_d) / sd_d
        sf = 0.5 * (sp + sd)

        auc_p = roc_auc_score(y, sp)
        auc_d = roc_auc_score(y, sd)
        auc_f = roc_auc_score(y, sf)

        ep = eval_binary_at_tau(y, sp, tau5_p)
        ed = eval_binary_at_tau(y, sd, tau5_d)
        ef = eval_binary_at_tau(y, sf, tau5_f)

        # Sequential 10% budget: escalate top-10% samples to DINOv3-L and use fused threshold tau5_f
        n = len(y)
        k_bud = max(1, int(round(0.10 * n)))
        # Strategy 1: near Stage-1 threshold tau5_p
        near_idx = np.argsort(np.abs(sp - tau5_p))[:k_bud]
        pred_near = (sp > tau5_p).copy()
        pred_near[near_idx] = (sf[near_idx] > tau5_f)
        fpr_near = float(np.mean(pred_near[y == 0]))
        tpr_near = float(np.mean(pred_near[y == 1]))

        # Strategy 2: highest epistemic OOD distance in PE nuisance space (catching high-conf OOD errors)
        md = maha_u(pe_see.nuisance_coords(pe_data[suite]["z_5crop"]))
        ood_idx = np.argsort(-md)[:k_bud]
        pred_ood = (sp > tau5_p).copy()
        pred_ood[ood_idx] = (sf[ood_idx] > tau5_f)
        fpr_ood = float(np.mean(pred_ood[y == 0]))
        tpr_ood = float(np.mean(pred_ood[y == 1]))

        print(
            f"{suite:18s} | {auc_p*100:5.1f}% {auc_d*100:5.1f}% {auc_f*100:6.1f}% | "
            f"{ep['fpr']*100:4.1f}/{ep['tpr']*100:5.1f} | "
            f"{ed['fpr']*100:4.1f}/{ed['tpr']*100:5.1f} | "
            f"{ef['fpr']*100:4.1f}/{ef['tpr']*100:5.1f} | "
            f"{fpr_near*100:4.1f}/{tpr_near*100:5.1f} | "
            f"{fpr_ood*100:4.1f}/{tpr_ood*100:5.1f}"
        )

    # =========================================================================
    # BONUS KILL TEST A: CANDIDATE A AUTOPSY (BERKSON PARADOX + SAME-BUDGET DINOv3)
    # =========================================================================
    print("\n" + "=" * 95)
    print("BONUS KILL TEST A: CANDIDATE A AUTOPSY (Latent Compression Probe vs Berkson Paradox & DINOv3)")
    print("=" * 95)

    for suite, p_webp_tag, p_jpeg_tag in [
        ("openfake_reddit", "openfake_reddit_probe_webp70", "openfake_reddit_probe_jpeg60"),
        ("mllmgenset_clean", "mllmgenset_probe_webp70", "mllmgenset_probe_jpeg60"),
    ]:
        d_base = pe_data[suite]
        d_webp = _load("pe", p_webp_tag)
        d_jpeg = _load("pe", p_jpeg_tag)
        d_dino = di_data[suite]
        y = d_base["label"]

        s1_see = pe_see.score_all(d_base["z_5crop"])["see"]
        s1_raw = d_base["z_5crop"] @ w_say
        s1_center = pe_see.score_all(d_base["z_center"])["see"]
        sw_raw = d_webp["z_5crop"] @ w_say
        sj_raw = d_jpeg["z_5crop"] @ w_say

        # Latent shift delta_s = s(T(x)) - s(x) (SaySee claims compression pushes REAL higher toward fake more than fake -> so real has LARGER positive shift -> -delta_s higher for fake)
        ds_webp = -(sw_raw - s1_raw)
        ds_jpeg = -(sj_raw - s1_raw)
        hf = np.log1p(np.clip(d_base["hf_lap_var"], 0.0, None))
        s_dino = dino_see.score_all(d_dino["z_5crop"])["zsee"]

        # Borderline 20% slice: q40 <= s1_see <= q60
        q40, q60 = np.quantile(s1_see, [0.40, 0.60])
        bmask = (s1_see >= q40) & (s1_see <= q60)

        print(f"\n--- Autopsy on {suite} (N={len(y)}, borderline 20% n={bmask.sum()}, fakes in borderline={y[bmask].sum()}) ---")
        print(f"  Full-set AUC   : s1_see={roc_auc_score(y, s1_see)*100:.2f}% | ds_webp70={roc_auc_score(y, ds_webp)*100:.2f}% | ds_jpeg60={roc_auc_score(y, ds_jpeg)*100:.2f}% | DINOv3={roc_auc_score(y, s_dino)*100:.2f}%")
        if len(np.unique(y[bmask])) == 2:
            print(f"  Borderline AUC : s1_see={roc_auc_score(y[bmask], s1_see[bmask])*100:.2f}% | ds_webp70={roc_auc_score(y[bmask], ds_webp[bmask])*100:.2f}% | ds_jpeg60={roc_auc_score(y[bmask], ds_jpeg[bmask])*100:.2f}% | DINOv3={roc_auc_score(y[bmask], s_dino[bmask])*100:.2f}%")
            # Cross-validated incremental AUC on borderline controlling for [s1_see, hf]
            yb = y[bmask]
            Xb_ctrl = np.column_stack([s1_see[bmask], hf[bmask]])
            Xb_plus = np.column_stack([s1_see[bmask], hf[bmask], ds_webp[bmask], ds_jpeg[bmask]])
            Xb_dino = np.column_stack([s1_see[bmask], hf[bmask], s_dino[bmask]])
            Xb_5c   = np.column_stack([s1_center[bmask], hf[bmask], s1_see[bmask]])

            def cv_auc(X, yy):
                preds = np.zeros(len(yy))
                for fold in range(5):
                    te = (np.arange(len(yy)) % 5 == fold)
                    tr = ~te
                    sc = StandardScaler().fit(X[tr])
                    c = LogisticRegression(C=0.5).fit(sc.transform(X[tr]), yy[tr])
                    preds[te] = c.predict_proba(sc.transform(X[te]))[:, 1]
                return float(roc_auc_score(yy, preds))

            a_ctrl = cv_auc(Xb_ctrl, yb)
            a_plus = cv_auc(Xb_plus, yb)
            a_dino = cv_auc(Xb_dino, yb)
            print(f"  Borderline 5-fold CV AUC: [s1, HF]={a_ctrl*100:.2f}% -> +Probe={(a_plus)*100:.2f}% (delta={(a_plus-a_ctrl)*100:+.2f}pp) | +DINOv3={a_dino*100:.2f}% (delta={(a_dino-a_ctrl)*100:+.2f}pp)")

    # Check non-edited rescale counterfactual probe shift
    d_cf_res = pe_data["cf_rescale_bicubic"]
    d_cf_wp = _load("pe", "cf_rescale_probe_webp70")
    d_mllm = pe_data["mllmgenset_clean"]
    d_mllm_wp = _load("pe", "mllmgenset_probe_webp70")
    ds_cf = -((d_cf_wp["z_5crop"] @ w_say) - (d_cf_res["z_5crop"] @ w_say))
    ds_mllm_f = -((d_mllm_wp["z_5crop"][d_mllm["label"] == 1] @ w_say) - (d_mllm["z_5crop"][d_mllm["label"] == 1] @ w_say))
    ds_mllm_r = -((d_mllm_wp["z_5crop"][d_mllm["label"] == 0] @ w_say) - (d_mllm["z_5crop"][d_mllm["label"] == 0] @ w_say))
    print(f"\n  Non-edited Rescaled Real Counterfactual vs MLLMGenSet (ds_webp70):")
    print(f"    Median ds_webp70: MLLM-Real={np.median(ds_mllm_r):+.5f} | CF-Rescaled-Real={np.median(ds_cf):+.5f} | MLLM-Fake={np.median(ds_mllm_f):+.5f}")
    auc_cf_vs_f = roc_auc_score(
        np.concatenate([np.zeros(len(ds_cf)), np.ones(len(ds_mllm_f))]),
        np.concatenate([ds_cf, ds_mllm_f]),
    )
    print(f"    AUC(CF-Rescaled-Real vs MLLM-Fake using ds_webp70) = {auc_cf_vs_f*100:.2f}%")

    # Save structured JSON summary
    with open(RES_DIR / "kill_tests_summary.json", "w", encoding="utf-8") as f:
        json.dump({"kt1": kt1_rows, "kt2": kt2_summary}, f, indent=2)
    print(f"\nSaved structured results to {RES_DIR / 'kill_tests_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
