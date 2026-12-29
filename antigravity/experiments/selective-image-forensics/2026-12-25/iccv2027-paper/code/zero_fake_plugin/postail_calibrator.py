"""
One-Sided Positive-Tail Calibration (PosTailCal) + Zero-Fake Fold-A Drift Gate.

Strictly uses authentic images only (ZERO fake images, ZERO test tuning):
  1. Orthogonal projection (Omega_perp w = 0) to guarantee exact axis invariance b(z + gamma*w) = b(z).
  2. Photo-grouped cross-validated Ridge regression of paired authentic score shifts Delta(p(z))^T o ~= Delta(z)^T w.
  3. Clean authentic Fold-A quantile delta_q (default q=0.75) clamping clean/sharp photos to 0 modification:
         s_PosTail(x) = s_base(x) - max(0, b(z(x)) - delta_q).
  4. Zero-fake Fold-A safety gate disabling subtraction when Val-R^2 < 0.45 or no upward degraded drift exists.
"""

from __future__ import annotations

import numpy as np
from scipy.special import softmax
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import GroupKFold

from .conformal_and_cascade import std_conformal_quantile, std_group_conformal_quantile
from .patch_pooling import l2_normalize


class PosTailCalibrator:
    def __init__(
        self,
        q_clean: float = 0.75,
        n_nuis_dims: int = 12,
        r2_gate_min: float = 0.45,
        alpha: float = 0.05,
        ridge_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    ):
        self.q_clean = float(q_clean)
        self.n_nuis_dims = int(n_nuis_dims)
        self.r2_gate_min = float(r2_gate_min)
        self.alpha = float(alpha)
        self.ridge_grid = ridge_grid

        self.w_unit: np.ndarray | None = None
        self.u_perp: np.ndarray | None = None
        self.gda_A: np.ndarray | None = None
        self.gda_c: np.ndarray | None = None
        self.gamma_gda: float = 1.0
        self.o_hat: np.ndarray | None = None
        self.delta_q: float = 0.0
        self.val_r2: float = 0.0
        self.tau_fa_mv: float = 0.0
        self.fa_comp2_fpr: float = 0.0
        self.fa_stress_fprs: dict[int, float] = {}
        self.gate_active: bool = False

    @property
    def gda_lam(self) -> float:
        """Backward-compatible alias for GDA inverse temperature gamma_GDA."""
        return self.gamma_gda

    def _project_perp(self, z: np.ndarray) -> np.ndarray:
        assert self.w_unit is not None and self.u_perp is not None
        z_perp = z - np.outer(z @ self.w_unit, self.w_unit)
        return z_perp @ self.u_perp.T

    def posterior(self, z: np.ndarray, normalize: bool = False) -> np.ndarray:
        """Evaluate axis-invariant format posterior p(z) via orthogonal projection Omega_perp.

        For unit-norm embeddings z in S^{d-1}, normalize=False preserves exact additive axis
        invariance b(z + gamma * w) = b(z) to machine precision (<1e-12; Proposition 2(1)).
        """
        zn = l2_normalize(z) if normalize else np.asarray(z, dtype=np.float64)
        zp = self._project_perp(zn)
        logits = self.gamma_gda * (zp @ self.gda_A.T + self.gda_c[None, :])
        return softmax(logits, axis=-1)

    def estimate_drift(self, z: np.ndarray, normalize: bool = False) -> np.ndarray:
        assert self.o_hat is not None
        return self.posterior(z, normalize=normalize) @ self.o_hat

    def fit_from_paired_authentic(
        self,
        z_grid: np.ndarray,
        ref_idx: int,
        w_dir: np.ndarray,
        z_fa_clean: np.ndarray,
        z_fa_views: list[np.ndarray],
        photo_ids: np.ndarray,
        source_tags: np.ndarray | None = None,
        comp2_view_idx: int = -1,
        stress_view_indices: tuple[int, ...] | None = None,
    ) -> "PosTailCalibrator":
        """
        Strictly Fold-A authentic fitting (ZERO Fold-B, ZERO test data, ZERO fake images).

        Args:
            z_grid: [N_proto, K_cond, D] paired authentic format-prototype embeddings.
            ref_idx: Index of clean reference format condition in z_grid.
            w_dir: Scoring axis [D] (will be unit-normalized).
            z_fa_clean: [N_fa, D] clean Fold-A authentic embeddings.
            z_fa_views: List of [N_fa, D] degraded Fold-A views paired 1-to-1 with z_fa_clean
                (e.g., [proc, comp1, comp2] or codec-diverse [proc, comp1, comp2, webp50]).
            photo_ids: [N_fa] unique photo IDs enforcing strictly photo-grouped CV.
            source_tags: Optional [N_fa] authentic source labels for Fold-A group-conformal gating.
            comp2_view_idx: Legacy single stress-view index when stress_view_indices is None (default: -1).
            stress_view_indices: Optional tuple of stress-view indices in z_fa_views (e.g., (2, 3) for
                codec-diverse [comp2, webp50]) excluded from the leave-compressed-out Fold-A reference
                quantile tau_FA^{(-S)} and evaluated via max_{v in S} FPR_v > alpha.
        """
        w = np.asarray(w_dir, dtype=np.float64)
        self.w_unit = w / max(float(np.linalg.norm(w)), 1e-12)

        zg = l2_normalize(z_grid)
        n_proto, k_cond, _ = zg.shape

        # Build orthonormal nuisance subspace strictly orthogonal to w_unit (Omega_perp w = 0)
        mu = zg.mean(axis=0)  # [K, D]
        mu_c = mu - mu.mean(axis=0, keepdims=True)
        mu_perp = mu_c - np.outer(mu_c @ self.w_unit, self.w_unit)
        _, _, vt = np.linalg.svd(mu_perp, full_matrices=False)
        r = min(self.n_nuis_dims, vt.shape[0])
        self.u_perp = vt[:r]  # [r, D]
        assert float(np.max(np.abs(self.u_perp @ self.w_unit))) < 1e-8

        # Strictly held-out prototype split (75% fit / 25% val) to select GDA temperature gamma_GDA (distinct from ridge lambda)
        zg_p = self._project_perp(zg.reshape(-1, zg.shape[-1])).reshape(n_proto, k_cond, r)
        n_val = max(4, n_proto // 4)
        tr_p, val_p = zg_p[:-n_val], zg_p[-n_val:]
        mu_tr = tr_p.mean(axis=0)  # [K, r]
        res_tr = (tr_p - mu_tr[None, :, :]).reshape(-1, r)
        prec_tr = np.linalg.pinv(LedoitWolf().fit(res_tr).covariance_, rcond=1e-6)
        gda_A_tr = mu_tr @ prec_tr
        gda_c_tr = -0.5 * np.sum(gda_A_tr * mu_tr, axis=1)

        logits_v = np.einsum("nkr,jr->nkj", val_p, gda_A_tr) + gda_c_tr[None, None, :]
        best_gamma, best_nll = 1.0, 1e18
        for gamma_cand in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
            lp = gamma_cand * logits_v
            lp = lp - lp.max(axis=-1, keepdims=True)
            logp = lp - np.log(np.exp(lp).sum(axis=-1, keepdims=True))
            nll = -float(np.mean([logp[:, k, k].mean() for k in range(k_cond)]))
            if nll < best_nll:
                best_nll, best_gamma = nll, gamma_cand
        self.gamma_gda = best_gamma

        # Refit final orthogonalized GDA on all prototype photos with selected temperature
        mu_p = zg_p.mean(axis=0)  # [K, r]
        res = (zg_p - mu_p[None, :, :]).reshape(-1, r)
        prec = np.linalg.pinv(LedoitWolf().fit(res).covariance_, rcond=1e-6)
        self.gda_A = mu_p @ prec
        self.gda_c = -0.5 * np.sum(self.gda_A * mu_p, axis=1)

        # Paired Fold-A authentic differences for Ridge drift solver (Eq. 2)
        zc = l2_normalize(z_fa_clean)
        pc = self.posterior(zc)
        sc = zc @ self.w_unit

        X_rows, y_rows, g_rows = [], [], []
        view_scores = []
        pids = np.asarray(photo_ids)
        for zv_raw in z_fa_views:
            zv = l2_normalize(zv_raw)
            pv = self.posterior(zv)
            sv = zv @ self.w_unit
            X_rows.append(pv - pc)
            y_rows.append(sv - sc)
            g_rows.append(pids)
            view_scores.append(sv)

        X = np.vstack(X_rows)
        y = np.concatenate(y_rows)
        groups = np.concatenate(g_rows)

        # Strictly photo-grouped 5-fold CV for Ridge regularization & Val-R^2
        n_splits = min(5, len(np.unique(groups)))
        gkf = GroupKFold(n_splits=n_splits)
        best_r2, best_reg = -1e9, 1.0
        eye = np.eye(k_cond, dtype=np.float64)
        for reg in self.ridge_grid:
            preds = np.empty_like(y)
            for tr, va in gkf.split(X, y, groups):
                o_cv = np.linalg.solve(X[tr].T @ X[tr] + reg * eye, X[tr].T @ y[tr])
                preds[va] = X[va] @ o_cv
            ss_res = float(np.sum((y - preds) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
            r2 = 1.0 - ss_res / ss_tot
            if r2 > best_r2:
                best_r2, best_reg = r2, reg

        self.val_r2 = float(best_r2)
        self.o_hat = np.linalg.solve(X.T @ X + best_reg * eye, X.T @ y)
        # Anchor reference condition offset to 0 (constant shift invariant under conformal thresholding)
        self.o_hat = self.o_hat - self.o_hat[ref_idx]

        # Compute clean Fold-A quantile delta_q and strictly-Fold-A leave-compressed-out drift gate:
        # Exclude stress view(s) S (e.g., comp2 alone, or codec-diverse {comp2, webp50}) from the
        # reference quantile so heavy compression cannot self-inflate tau_FA^{(-S)}.
        # g_cal = I[Val-R^2 >= 0.45 AND max_{v in S} P_{FA}(s_raw(x_v) > tau_FA^{(-S)}) > alpha]
        b_clean = self.estimate_drift(zc)
        self.delta_q = float(np.quantile(b_clean, self.q_clean))

        n_v = len(view_scores)
        if stress_view_indices is None:
            s_idxs = (comp2_view_idx if comp2_view_idx >= 0 else n_v + comp2_view_idx,)
        else:
            s_idxs = tuple(i if i >= 0 else n_v + i for i in stress_view_indices)
        s_set = set(s_idxs)
        ref_views = [sc] + [vs for idx_v, vs in enumerate(view_scores) if idx_v not in s_set]
        fa_ref_scores = np.concatenate(ref_views)
        if source_tags is not None:
            st = np.asarray(source_tags)
            fa_ref_tags = np.concatenate([st] * len(ref_views))
            self.tau_fa_mv = std_group_conformal_quantile(fa_ref_scores, fa_ref_tags, self.alpha)
        else:
            self.tau_fa_mv = std_conformal_quantile(fa_ref_scores, self.alpha)
        self.fa_stress_fprs = {idx_s: float(np.mean(view_scores[idx_s] > self.tau_fa_mv)) for idx_s in s_idxs}
        self.fa_comp2_fpr = max(self.fa_stress_fprs.values())
        self.gate_active = (self.val_r2 >= self.r2_gate_min) and (self.fa_comp2_fpr > self.alpha)
        return self

    def score(self, z: np.ndarray, s_base: np.ndarray | None = None, respect_gate: bool = True) -> np.ndarray:
        """Apply One-Sided Positive-Tail Calibration (Eq. 3): s_base - max(0, b(z) - delta_q)."""
        assert self.w_unit is not None
        z_arr = np.asarray(z, dtype=np.float64)
        base = (l2_normalize(z_arr) @ self.w_unit) if s_base is None else np.asarray(s_base, dtype=np.float64)
        if respect_gate and not self.gate_active:
            return base.copy()
        b = self.estimate_drift(z_arr, normalize=False)
        return base - np.maximum(0.0, b - self.delta_q)
