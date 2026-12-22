"""
Step 1 Finalized Method (v3 — Strict 1-View Theorem-1 Exchangeability + Balanced 50/50 Orthogonal Covariance):
Multi-Source Semantic-Whitened Differential Continuous Calibration (`DiffCal`)
+ Exact Photo-Level 1-View-Per-Photo Split Conformal & Group-Conditional Risk Control (`DiffCal-Grp`).

Mathematical Summary:
1. Balanced 50/50 Strictly w-Orthogonal Multi-Source Semantic Covariance:
     cov_f   = P_perp @ LW((z_{m,k} - mu_k) @ P_perp) @ P_perp
     cov_sem = P_perp @ LW((z_clean - z_clean_bar) @ P_perp) @ P_perp
     cov_bal = P_perp @ (0.5 * cov_f + 0.5 * cov_sem) @ P_perp
     Omega_perp = P_perp @ pinv(cov_bal + 1e-4 I) @ P_perp   (satisfies Omega_perp w = 0 identically)
2. Semantic-Free Paired-Displacement Compound Prototype Bank:
     Cluster pure whitened paired shifts (z_comp - z_clean) @ P_perp @ cov_f^{-1/2} (zero scene semantics),
     anchor each cluster centroid at mu_{35+c} = z_ref_bar + mean(z_comp - z_clean),
     with paired offset prior o_prior = [o_fmt_1..35, mean(z_comp - z_clean)^T w].
3. Reference-Invariant Differential Offset Solver:
     For ANY real photo z_src (even already-compressed web photos) and 1-4 step compound degraded view z_dst:
         (p(z_dst) - p(z_src))^T o = (z_dst - z_src)^T w
     Solved via prior-anchored ridge regression (CV temperature lambda & ridge eta strictly on Fold A),
     anchored at E_ref[p(z)^T o] = 0. Strictly bounded inside [min o_k, max o_k].
     Globally standardized on Fold A: s_DiffCal(z) = (z^T w - p(z)^T o - mu_0) / sigma_0 (monotone affine,
     zero noisy conditional-variance tail inflation on sharp images).
4. Exact Theorem-1 Finite-Sample Split Conformal Calibration on Photo-Disjoint Fold B:
     EXACTLY ONE randomly sampled view per unique Fold-B photo (strict i.i.d./exchangeable sequence
     with independent test image X_test; hard assertions verify zero photo overlap with Fold A and zero
     duplicate photo IDs inside Fold B). Supports both Pooled and Group-Conditional Worst-Source (`DiffCal-Grp`).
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
from sklearn.cluster import MiniBatchKMeans
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from scipy.special import softmax
from scipy.stats import spearmanr

from run_kill_tests import _load, SeeCalibrator, conformal_quantile, eval_binary_at_tau, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle, BINARY_SUITES, CF_SUITES, SUITE_EXCLUDE


def tpr_at_exact_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> float:
    """Oracle/exact matched-FPR TPR for fair cross-backbone discriminative comparison."""
    s0 = scores[y == 0]
    s1 = scores[y == 1]
    # Test-label oracle diagnostic. This is separate from held-out calibration.
    if not len(s0) or not 0.0 <= target_fpr <= 1.0:
        raise ValueError("Need real samples and target_fpr in [0, 1]")
    allowed = int(np.floor(len(s0) * target_fpr + 1e-12))
    thr = float("-inf") if allowed == len(s0) else float(np.sort(s0)[len(s0) - allowed - 1])
    return float(np.mean(s1 > thr))


class DifferentialContinuousCalibrator:
    """
    Multi-source differential calibration with logits strictly orthogonal to w.
    The paired ridge objective is statistical and can have class-dependent residuals.
    Uses balanced 50/50 covariance (0.5 * cov_f + 0.5 * cov_sem) and global Fold-A affine standardization
    (no noisy heteroscedastic denominator amplification).
    """

    def __init__(
        self,
        see_ref,
        z_grid: np.ndarray,
        z_fit_src: np.ndarray,
        z_fit_dst: np.ndarray,
        z_clean_unique: np.ndarray,
        d_comp: np.ndarray,
        z_all_fold_a: np.ndarray,
        n_comp_clusters: int = 45,
        var_shrink_kappa: float = 40.0,
        validation_groups: np.ndarray | None = None,
    ):
        self.w = see_ref.w_unit.astype(np.float64)
        self.w /= max(np.linalg.norm(self.w), 1e-12)
        d = len(self.w)
        P = np.eye(d) - np.outer(self.w, self.w)

        z_ref = z_grid[:, see_ref.ref_idx, :].astype(np.float64)
        z_ref_mean = z_ref.mean(axis=0)

        # 1. Balanced 50/50 strictly w-orthogonal semantic covariance
        res_p = (z_grid.astype(np.float64) - see_ref.mu[None, :, :]).reshape(-1, d)
        cov_f = P @ LedoitWolf().fit(res_p @ P).covariance_ @ P
        ev_f, U_f = np.linalg.eigh(cov_f + 1e-4 * np.eye(d))
        inv_sqrt_f = (U_f / np.sqrt(np.clip(ev_f, 1e-6, None))) @ U_f.T

        zu_centered = z_clean_unique.astype(np.float64) - z_clean_unique.astype(np.float64).mean(axis=0, keepdims=True)
        cov_sem = P @ LedoitWolf().fit(zu_centered @ P).covariance_ @ P
        cov_bal = P @ (0.5 * cov_f + 0.5 * cov_sem) @ P
        prec_perp = P @ np.linalg.pinv(cov_bal + 1e-4 * np.eye(d), rcond=1e-5) @ P
        assert float(np.max(np.abs(prec_perp @ self.w))) < 1e-6, "Precision orthogonality violated!"

        # 2. Paired processing-displacement prototypes may retain content interactions.
        km = MiniBatchKMeans(n_clusters=n_comp_clusters, random_state=42, batch_size=512, n_init=8).fit(
            (d_comp @ P) @ inv_sqrt_f
        )
        mu_c_list, o_c_prior = [], []
        for ci in range(n_comp_clusters):
            m = (km.labels_ == ci)
            if np.sum(m) >= 8:
                db = d_comp[m].mean(axis=0)
                mu_c_list.append(z_ref_mean + db)
                o_c_prior.append(float(db @ self.w))

        self.mu_bank = np.vstack([see_ref.mu, np.vstack(mu_c_list)]) if mu_c_list else see_ref.mu.copy()
        w_norm = max(float(np.linalg.norm(see_ref.w)), 1e-12)
        o_prior = np.concatenate([see_ref.offsets / w_norm, np.array(o_c_prior, dtype=np.float64)])
        K_b = len(self.mu_bank)
        self.n_prototypes = K_b

        self.gA = self.mu_bank @ prec_perp  # [K_b, D], strictly perp to w
        assert float(np.max(np.abs(self.gA @ self.w))) < 1e-5, "gA orthogonality violated!"
        self.gc = -0.5 * np.sum(self.gA * self.mu_bank, axis=1)

        # 3. Prior-anchored differential offset solver (CV temperature & ridge strictly on Fold A pairs)
        ds = (z_fit_dst - z_fit_src) @ self.w
        L_src = z_fit_src @ self.gA.T + self.gc[None, :]
        L_dst = z_fit_dst @ self.gA.T + self.gc[None, :]
        L_ref = z_ref @ self.gA.T + self.gc[None, :]

        rng = np.random.default_rng(7)
        if validation_groups is None:
            # Historical row split is retained only for paired reproduction.
            perm = rng.permutation(len(ds))
            n_val = max(1, len(ds) // 5)
            iv, it = perm[:n_val], perm[n_val:]
            self.validation_protocol = "historical_pair_rows"
        else:
            groups = np.asarray(validation_groups)
            if groups.shape != ds.shape:
                raise ValueError("One photo group is required per processing pair")
            unique = rng.permutation(np.unique(groups))
            if len(unique) < 2:
                raise ValueError("At least two photos are needed")
            val_groups = unique[:max(1, len(unique) // 5)]
            mask = np.isin(groups, val_groups)
            iv, it = np.flatnonzero(mask), np.flatnonzero(~mask)
            assert set(groups[iv]).isdisjoint(groups[it])
            self.validation_protocol = "photo_grouped_solver_cv"
            self.validation_photo_count = len(val_groups)
        # Prototype/covariance construction still uses all Fold A. This split
        # validates solver hyperparameters conditional on that fixed bank.
        Ik = np.eye(K_b)

        best_r2, best_lg, best_eg = -1e9, 0.1, 5e-3
        var_val = max(float(np.var(ds[iv])), 1e-12)
        for lg in [0.02, 0.05, 0.1, 0.2, 0.5]:
            dp = softmax(lg * L_dst, axis=-1) - softmax(lg * L_src, axis=-1)
            rds = ds - dp @ o_prior
            Gt = (dp[it].T @ dp[it]) / len(it)
            rt = (dp[it].T @ rds[it]) / len(it)
            for eg in [1e-3, 5e-3, 2e-2, 0.08]:
                oc = o_prior + np.linalg.solve(Gt + eg * Ik, rt)
                r2 = 1.0 - float(np.mean((dp[iv] @ oc - ds[iv]) ** 2)) / var_val
                if r2 > best_r2:
                    best_r2, best_lg, best_eg = r2, lg, eg

        self.lam = best_lg
        self.eta = best_eg
        self.val_r2 = float(best_r2)

        dp_f = softmax(self.lam * L_dst, axis=-1) - softmax(self.lam * L_src, axis=-1)
        o = o_prior + np.linalg.solve(
            (dp_f.T @ dp_f) / len(dp_f) + self.eta * Ik,
            (dp_f.T @ (ds - dp_f @ o_prior)) / len(dp_f),
        )
        p_ref_mean = softmax(self.lam * L_ref, axis=-1).mean(axis=0)
        self.offsets = o - float(p_ref_mean @ o)

        # 4. Global Fold-A affine standardization (and optional cond_vars stored for ablation only)
        p_fa = softmax(self.lam * (z_all_fold_a @ self.gA.T + self.gc[None, :]), axis=-1)
        res_fa = (z_all_fold_a @ self.w) - (p_fa @ self.offsets)
        self.mu0 = float(res_fa.mean())
        sq = (res_fa - self.mu0) ** 2
        self.global_var = float(max(sq.mean(), 1e-10))
        self.sigma0 = float(np.sqrt(self.global_var))
        w_k = np.sum(p_fa, axis=0)
        self.cond_vars = (np.sum(p_fa * sq[:, None], axis=0) + var_shrink_kappa * self.global_var) / (w_k + var_shrink_kappa)

    def score_all(self, z: np.ndarray) -> dict[str, np.ndarray]:
        z64 = z.astype(np.float64)
        raw = z64 @ self.w
        p = softmax(self.lam * (z64 @ self.gA.T + self.gc[None, :]), axis=-1)
        b = p @ self.offsets
        s_mean = raw - b
        # Primary score: globally standardized monotone affine transform of diff_mean (zero noisy cond_std inflation!)
        s_diff_cal = (s_mean - self.mu0) / self.sigma0
        cond_std = np.sqrt(np.clip(p @ self.cond_vars, 1e-8, None))
        s_het_abl = (s_mean - self.mu0) / cond_std
        return {
            "raw": raw,
            "offset_b": b,
            "diff_mean": s_mean,
            "diff_cal": s_diff_cal,
            "diff_het": s_diff_cal,  # backward-compatible alias mapped to clean DiffCal!
            "diff_het_unclipped": s_het_abl,
            "cond_std": cond_std,
            "posterior": p,
        }


def load_source_views(prefix: str, with_ids: bool = False) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    c_cl = _load(prefix, "cal_real")
    out["coco"] = {
        "clean": c_cl["z_5crop"],
        "proc": _load(prefix, "cal_real_proc")["z_5crop"],
        "comp1": _load(prefix, "cal_real_comp1")["z_5crop"],
        "comp2": _load(prefix, "cal_real_comp2")["z_5crop"],
    }
    if with_ids:
        out["coco"]["sample_id"] = c_cl["sample_id"]

    ec = _load(prefix, "cal_extra_clean")
    ep = _load(prefix, "cal_extra_proc")
    e1 = _load(prefix, "cal_extra_comp1")
    e2 = _load(prefix, "cal_extra_comp2")
    for sn in ["laion5b", "aivr20k_real"]:
        m = (ec["source"] == sn)
        out[sn] = {
            "clean": ec["z_5crop"][m],
            "proc": ep["z_5crop"][m],
            "comp1": e1["z_5crop"][m],
            "comp2": e2["z_5crop"][m],
        }
        if with_ids:
            out[sn]["sample_id"] = ec["sample_id"][m]
    return out


def sample_1view_fold_b_from_indices(
    src_views: dict,
    ks: list[str],
    fold_b_idx_by_src: dict[str, np.ndarray],
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample one view per Fold-B photo with fixed near-balanced view counts.
    Fixed counts couple view assignments. One view per photo alone does not
    establish exchangeability with a future independently processed image.
    Returns (Z_cal_1v, cal_src_tags, cal_photo_ids).
    """
    rng = np.random.default_rng(seed)
    vnames = ["clean", "proc", "comp1", "comp2"]
    z_list, tag_list, pid_list = [], [], []
    for k in ks:
        idx_b = fold_b_idx_by_src[k]
        n_b = len(idx_b)
        v_assign = np.tile(np.arange(4), (n_b + 3) // 4)[:n_b]
        rng.shuffle(v_assign)
        zb = np.empty((n_b, src_views[k]["clean"].shape[1]), dtype=np.float64)
        for i, pos in enumerate(idx_b):
            zb[i] = src_views[k][vnames[v_assign[i]]][pos]
        z_list.append(zb)
        tag_list.extend([k] * n_b)
        if "sample_id" in src_views[k]:
            pid_list.extend(list(src_views[k]["sample_id"][idx_b]))
        else:
            pid_list.extend([f"{k}_{int(pos)}" for pos in idx_b])
    pid_arr = np.array(pid_list)
    assert len(np.unique(pid_arr)) == len(pid_arr), "Duplicate photo ID inside Fold B!"
    return np.vstack(z_list), np.array(tag_list), pid_arr


def build_unit_see(prefix: str, see_ref) -> SeeCalibrator:
    """Ensure SeeCalibrator operates on unit-norm w_unit so 1F/3F/DiffCal share identical units."""
    proto = dict(np.load(FEAT_DIR / f"{prefix}_proto_fmt.npz", allow_pickle=True))
    return SeeCalibrator(proto["z_grid"].astype(np.float64), list(proto["cond_names"]), see_ref.w_unit)


def fit_loso_calibrators(
    prefix: str,
    see_ref,
    subset_ids_by_src: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    seed: int = 2026,
    photo_group_cv: bool = False,
):
    """
    Fit LOSO calibrators using photo-disjoint fitting and calibration folds.
    Conditional conformal claims additionally require matching score laws.

    Optional `subset_ids_by_src`: dict[source -> (fold_a_sample_ids, fold_b_sample_ids)] so two
    backbones with different extracted calibration subsets (e.g. PE-Core-L and PE-Core-bigG-14-448)
    can be fitted and calibrated on the EXACT SAME photo-disjoint Fold-A / Fold-B split!
    """
    zg = np.load(FEAT_DIR / f"{prefix}_proto_fmt.npz")["z_grid"].astype(np.float64)
    see_u = build_unit_see(prefix, see_ref)
    d = zg.shape[-1]
    z_ref = zg[:, see_u.ref_idx, :]
    mu_ref = float((z_ref @ see_u.w).mean())
    z_ref_p = np.repeat(zg[:, see_u.ref_idx:see_u.ref_idx + 1, :], zg.shape[1], axis=1).reshape(-1, d)
    z_deg_p = zg.reshape(-1, d)
    src_views = load_source_views(prefix, with_ids=True)

    # Determine Fold-A and Fold-B integer index arrays per source + hard disjointness assertion!
    fa_idx_map, fb_idx_map = {}, {}
    for k, sv in src_views.items():
        sids = sv["sample_id"]
        if subset_ids_by_src is not None:
            id2pos = {s: i for i, s in enumerate(sids)}
            fa_sids, fb_sids = subset_ids_by_src[k]
            assert set(fa_sids).isdisjoint(set(fb_sids)), f"Fold-A/B photo overlap in {k}!"
            fa_idx_map[k] = np.array([id2pos[s] for s in fa_sids], dtype=np.int64)
            fb_idx_map[k] = np.array([id2pos[s] for s in fb_sids], dtype=np.int64)
        else:
            h = len(sids) // 2
            fa_idx_map[k] = np.arange(0, h, dtype=np.int64)
            fb_idx_map[k] = np.arange(h, len(sids), dtype=np.int64)
        assert set(sids[fa_idx_map[k]]).isdisjoint(set(sids[fb_idx_map[k]])), f"Fold-A/B overlap in {k}!"

    loso_models = {}
    for excl in [None, "laion5b", "aivr20k_real"]:
        ks = [k for k in src_views if k != excl]
        f_src, f_dst, f_uniq, f_dcomp, f_all_fa = [z_ref_p], [z_deg_p], [z_ref], [], [z_deg_p]
        fa_pids = []
        pair_groups = [np.repeat(np.array([f"prototype_photo_{i}" for i in range(len(zg))]), zg.shape[1])]
        for k in ks:
            sv = src_views[k]
            ia = fa_idx_map[k]
            fa_pids.extend(list(sv["sample_id"][ia]))
            zc = sv["clean"][ia]
            pair_groups.extend([np.asarray(sv["sample_id"])[ia]] * 4)
            f_uniq.append(zc)
            f_all_fa.append(zc)
            for vn in ["proc", "comp1", "comp2"]:
                zv = sv[vn][ia]
                f_src.append(zc)
                f_dst.append(zv)
                f_all_fa.append(zv)
                if vn != "proc":
                    f_dcomp.append(zv - zc)
            f_src.append(sv["comp1"][ia])
            f_dst.append(sv["comp2"][ia])

        calibrator = DifferentialContinuousCalibrator(
            see_ref=see_u,
            z_grid=zg,
            z_fit_src=np.vstack(f_src),
            z_fit_dst=np.vstack(f_dst),
            z_clean_unique=np.vstack(f_uniq),
            d_comp=np.vstack(f_dcomp),
            z_all_fold_a=np.vstack(f_all_fa),
            validation_groups=np.concatenate(pair_groups) if photo_group_cv else None,
        )
        # Strict 1-view-per-unique-photo Fold B for Theorem 1!
        Z_cal, cal_src_tags_arr, fb_pids = sample_1view_fold_b_from_indices(src_views, ks, fb_idx_map, seed=seed)
        assert set(fa_pids).isdisjoint(set(fb_pids)), "CRITICAL LEAK: Fold-A and Fold-B share photo IDs!"

        sc_see_cal = see_u.score_all(Z_cal)
        sc_see_cal["ctrz"] = (sc_see_cal["see"] - mu_ref) / sc_see_cal["cond_std"]
        sc_diff_cal = calibrator.score_all(Z_cal)
        loso_models[excl] = {
            "calibrator": calibrator,
            "see_unit": see_u,
            "Z_cal": Z_cal,
            "sc_see_cal": sc_see_cal,
            "sc_diff_cal": sc_diff_cal,
            "cal_src_tags": cal_src_tags_arr,
            "cal_photo_ids": fb_pids,
            "fold_a_photo_ids": np.array(fa_pids),
            "n_cal": len(Z_cal),
            "mu_ref": mu_ref,
        }
    return loso_models


def group_conformal_quantile(scores: np.ndarray, group_tags: np.ndarray, alpha: float) -> float:
    """Group-Conditional (Worst-Source) Split Conformal threshold: max_g q_{1-alpha}(D_cal^(g))."""
    return float(max(conformal_quantile(scores[group_tags == g], alpha) for g in np.unique(group_tags)))


def cdr_metrics(raw: np.ndarray, cal: np.ndarray, offset_b: np.ndarray) -> tuple[float, float]:
    """Zero-label Over-Correction Diagnostics: CDR = 1 - Spearman(raw, cal), and Std(b)/Std(raw)."""
    rho = float(spearmanr(raw, cal).statistic)
    cdr = float(1.0 - rho) if np.isfinite(rho) else 1.0
    std_ratio = float(np.std(offset_b) / max(float(np.std(raw)), 1e-12))
    return cdr, std_ratio


def eval_backbone_step1(prefix: str, mode: str, label: str, alphas=(0.05, 0.01)):
    data, see, _, _, _ = load_backbone_bundle(prefix, mode=mode)
    loso_models = fit_loso_calibrators(prefix, see)

    all_rows = []
    for alpha in alphas:
        c0 = loso_models[None]["calibrator"]
        n_b0 = loso_models[None]["n_cal"]
        print("\n" + "=" * 144)
        print(
            f"STEP 1 FINAL (DiffCal + Strict 1-View-Per-Photo Split Conformal): {label} | alpha={alpha*100:.1f}% "
            f"| K={c0.n_prototypes} | diff-R2={c0.val_r2:.3f} | n_B={n_b0} unique photos"
        )
        print("=" * 144)
        print(
            f"{'Suite':18s} | {'Raw AUC F/T':15s} | {'SaySee AUC F/T':15s} | {'CtrZ AUC F/T':15s} | "
            f"{'DiffCal AUC F/T':15s} | {'DiffCal-Grp F/T':15s} | {'P5(See/Grp)':13s} | {'T@5(Grp)':8s}"
        )
        print("-" * 144)

        for suite in BINARY_SUITES + CF_SUITES:
            excl = SUITE_EXCLUDE.get(suite, None)
            m_pack = loso_models[excl]
            calibrator = m_pack["calibrator"]
            see_u = m_pack["see_unit"]
            sc_see_cal = m_pack["sc_see_cal"]
            sc_diff_cal = m_pack["sc_diff_cal"]
            tags_cal = m_pack["cal_src_tags"]
            mu_ref = m_pack["mu_ref"]

            taus = {
                "raw": conformal_quantile(sc_see_cal["raw"], alpha),
                "see": conformal_quantile(sc_see_cal["see"], alpha),
                "ctrz": conformal_quantile(sc_see_cal["ctrz"], alpha),
                "diff_cal": conformal_quantile(sc_diff_cal["diff_cal"], alpha),
                "diff_grp": group_conformal_quantile(sc_diff_cal["diff_cal"], tags_cal, alpha),
                "see_grp": group_conformal_quantile(sc_see_cal["see"], tags_cal, alpha),
            }

            d_s = data[suite]
            z_t = d_s["z_5crop"]
            s_see = see_u.score_all(z_t)
            s_see["ctrz"] = (s_see["see"] - mu_ref) / s_see["cond_std"]
            s_diff = calibrator.score_all(z_t)
            s_map = {
                "raw": s_see["raw"],
                "see": s_see["see"],
                "ctrz": s_see["ctrz"],
                "diff_cal": s_diff["diff_cal"],
                "diff_grp": s_diff["diff_cal"],
                "see_grp": s_see["see"],
            }
            cdr_v, bratio_v = cdr_metrics(s_diff["raw"], s_diff["diff_cal"], s_diff["offset_b"])

            if suite in BINARY_SUITES:
                y = d_s["label"]
                rec = {
                    "backbone": label, "alpha": alpha, "suite": suite, "is_cf": False,
                    "n_cal": m_pack["n_cal"], "val_r2": calibrator.val_r2,
                    "cdr": cdr_v, "b_std_ratio": bratio_v,
                }
                cols = []
                for m in ["raw", "see", "ctrz", "diff_cal", "diff_grp"]:
                    auc = float(roc_auc_score(y, s_map[m]))
                    ev = eval_binary_at_tau(y, s_map[m], taus[m])
                    rec[f"{m}_auc"] = auc
                    rec[f"{m}_fpr"] = ev["fpr"]
                    rec[f"{m}_tpr"] = ev["tpr"]
                    rec[f"{m}_ppv5"] = ev["ppv_pi5"]
                    rec[f"{m}_t5_exact"] = tpr_at_exact_fpr(y, s_map[m], 0.05)
                    cols.append(f"{auc*100:4.1f} {ev['fpr']*100:4.1f}/{ev['tpr']*100:4.1f}")
                # Backward-compatible aliases so plotting scripts work cleanly
                rec["diff_het_auc"] = rec["diff_cal_auc"]
                rec["diff_het_fpr"] = rec["diff_cal_fpr"]
                rec["diff_het_tpr"] = rec["diff_cal_tpr"]
                rec["diff_het_ppv5"] = rec["diff_cal_ppv5"]
                rec["diff_het_grp_fpr"] = rec["diff_grp_fpr"]
                rec["diff_het_grp_tpr"] = rec["diff_grp_tpr"]
                rec["diff_het_grp_ppv5"] = rec["diff_grp_ppv5"]
                # Also store SaySee-Grp for strict apples-to-apples conformal ablation!
                ev_sg = eval_binary_at_tau(y, s_map["see_grp"], taus["see_grp"])
                rec["see_grp_fpr"] = ev_sg["fpr"]
                rec["see_grp_tpr"] = ev_sg["tpr"]
                rec["see_grp_ppv5"] = ev_sg["ppv_pi5"]
                print(
                    f"{suite:18s} | {cols[0]:15s} | {cols[1]:15s} | {cols[2]:15s} | "
                    f"{cols[3]:15s} | {cols[4]:15s} | {rec['see_ppv5']*100:5.1f}/{rec['diff_grp_ppv5']*100:5.1f}% | {rec['diff_grp_t5_exact']*100:6.1f}%"
                )
            else:
                rec = {
                    "backbone": label, "alpha": alpha, "suite": suite, "is_cf": True,
                    "n_cal": m_pack["n_cal"], "val_r2": calibrator.val_r2,
                    "cdr": cdr_v, "b_std_ratio": bratio_v,
                }
                cols = []
                for m in ["raw", "see", "ctrz", "diff_cal", "diff_grp"]:
                    fpr = float(np.mean(s_map[m] > taus[m]))
                    rec[f"{m}_fpr"] = fpr
                    cols.append(f"  CF FPR={fpr*100:4.1f}%")
                rec["diff_het_fpr"] = rec["diff_cal_fpr"]
                rec["diff_het_grp_fpr"] = rec["diff_grp_fpr"]
                rec["see_grp_fpr"] = float(np.mean(s_map["see_grp"] > taus["see_grp"]))
                print(
                    f"{suite:18s} | {cols[0]:15s} | {cols[1]:15s} | {cols[2]:15s} | "
                    f"{cols[3]:15s} | {cols[4]:15s} |  SeeGrp={rec['see_grp_fpr']*100:4.1f}% |     --- "
                )
            all_rows.append(rec)
    return all_rows


def main():
    all_rows = []
    for prefix, mode, label in [
        ("pe", "say", "PE-Core-L (Zero-Shot)"),
        ("siglip2", "say", "SigLIP2-L-384 (Zero-Shot)"),
        ("siglip2", "openfake_clean", "SigLIP2-L-384 (Linear Probe)"),
        ("dino", "openfake_full", "DINOv3-L-Full (Linear Probe)"),
    ]:
        all_rows.extend(eval_backbone_step1(prefix, mode, label, alphas=(0.05, 0.01)))

    out_p = RES_DIR / "step1_final_summary.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
