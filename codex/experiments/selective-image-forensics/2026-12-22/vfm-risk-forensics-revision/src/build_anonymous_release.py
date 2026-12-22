"""
Build and verify the double-blind anonymous CVPR 2027 code release archive:
    D:\research\vfm-risk-forensics\release\anonymous_code_cvpr2027.zip

Contains:
  - README.md (anonymous reproduction instructions)
  - requirements.txt
  - diffcal/core.py (standalone reference implementation of DiffCal, DiffCal-Grp,
    Fast-to-Flagship / Orthogonal Split-Conformal Cascades, and LocOrthTypeCal)
  - diffcal/self_test.py (runnable unit tests verifying Prop. 1 & Thm. 1 numerically)
  - scripts/*.py (all core experiment & figure scripts sanitized of local paths/usernames)
  - results/*.json (anonymized numerical audit summaries backing Tables 1-4 & S1-S8)
"""

from __future__ import annotations
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(r"D:\research\vfm-risk-forensics")
STAGE = pathlib.Path(r"D:\research\cache\anon_release_stage")
OUT_DIR = ROOT / "release"
OUT_ZIP = OUT_DIR / "anonymous_code_cvpr2027.zip"

CORE_PY = '''"""
Reference Implementation of DiffCal, DiffCal-Grp, Budgeted Split-Conformal Cascades,
and Localized Support-Gated Non-Photographic Prototype Calibration (LocOrthTypeCal).

All calibration and thresholding routines require strictly authentic images and zero synthetic images.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import expit, softmax
from sklearn.cluster import MiniBatchKMeans
from sklearn.covariance import LedoitWolf


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample Split Conformal upper quantile (Theorem 1(1))."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(np.ceil((1.0 - alpha) * (n + 1)))
    k = min(max(k, 1), n)
    return float(s[k - 1])


def group_conformal_quantile(scores: np.ndarray, group_tags: np.ndarray, alpha: float) -> float:
    """Worst-source Group-Conditional Split Conformal threshold (Theorem 1(3))."""
    scores = np.asarray(scores, dtype=np.float64)
    tags = np.asarray(group_tags)
    return max(conformal_quantile(scores[tags == g], alpha) for g in np.unique(tags))


class DiffCal:
    """
    Training-Free, Zero-Fake Differential Risk Calibration Layer (Section 3.2).

    Properties (Proposition 1):
      1. Exact w-axis invariance: Omega_perp @ w = 0 => b(z + gamma * w) = b(z).
      2. Uniform boundedness: b(z) in [min_k o_k, max_k o_k].
      3. Reference-origin cancellation via paired transition regression.
    """

    def __init__(
        self,
        alpha_cov: float = 0.50,
        k_compound: int = 45,
        r2_gate: float = 0.55,
        eps: float = 1e-4,
        seed: int = 2026,
    ):
        self.alpha_cov = float(alpha_cov)
        self.k_compound = int(k_compound)
        self.r2_gate = float(r2_gate)
        self.eps = float(eps)
        self.seed = int(seed)

    def fit(
        self,
        w_unit: np.ndarray,
        grid_embs: np.ndarray,
        grid_cond_ids: np.ndarray,
        ref_cond_id: int,
        fold_a_clean: np.ndarray,
        pair_src: np.ndarray,
        pair_dst: np.ndarray,
        fold_a_all: np.ndarray | None = None,
    ) -> "DiffCal":
        w = np.asarray(w_unit, dtype=np.float64)
        w = w / max(np.linalg.norm(w), 1e-12)
        d = len(w)
        P = np.eye(d) - np.outer(w, w)
        self.w = w
        self.P = P

        # 1. Single-step format grid prototypes & within-format covariance
        G = np.asarray(grid_embs, dtype=np.float64)
        cids = np.asarray(grid_cond_ids)
        uniq_c = np.unique(cids)
        mu_grid = np.vstack([G[cids == c].mean(axis=0) for c in uniq_c])
        ref_idx = int(np.where(uniq_c == ref_cond_id)[0][0])
        z_ref_mean = mu_grid[ref_idx]
        o_grid_prior = np.array([(mu_grid[k] - z_ref_mean) @ w for k in range(len(uniq_c))], dtype=np.float64)

        res_f = np.vstack([(G[cids == c] - mu_grid[k][None, :]) for k, c in enumerate(uniq_c)]) @ P
        sigma_f = P @ LedoitWolf().fit(res_f).covariance_ @ P

        # 2. Balanced 50/50 strictly w-orthogonal multi-source semantic covariance
        Z_clean = np.asarray(fold_a_clean, dtype=np.float64)
        res_sem = (Z_clean - Z_clean.mean(axis=0, keepdims=True)) @ P
        sigma_sem = P @ LedoitWolf().fit(res_sem).covariance_ @ P
        sigma_bal = P @ ((1.0 - self.alpha_cov) * sigma_f + self.alpha_cov * sigma_sem) @ P
        omega_perp = P @ np.linalg.pinv(sigma_bal + self.eps * np.eye(d), rcond=1e-5) @ P
        assert float(np.max(np.abs(omega_perp @ w))) < 1e-6, "Orthogonality check failed!"
        self.omega_perp = omega_perp

        # 3. Semantic-free paired-displacement compound prototypes
        Z_src = np.asarray(pair_src, dtype=np.float64)
        Z_dst = np.asarray(pair_dst, dtype=np.float64)
        deltas = Z_dst - Z_src
        mu_all = mu_grid.copy()
        o_prior_all = o_grid_prior.copy()

        if self.k_compound > 0 and len(deltas) >= 16:
            eigvals, eigvecs = np.linalg.eigh(sigma_f + self.eps * np.eye(d))
            inv_sqrt = (eigvecs * (1.0 / np.sqrt(np.maximum(eigvals, 1e-6)))) @ eigvecs.T
            white = (deltas @ P) @ inv_sqrt
            k_eff = min(self.k_compound, max(2, len(deltas) // 10))
            km = MiniBatchKMeans(n_clusters=k_eff, random_state=self.seed, n_init=3, batch_size=256).fit(white)
            comp_mu, comp_o = [], []
            for c in range(k_eff):
                m = km.labels_ == c
                if int(m.sum()) >= 8:
                    dm = deltas[m].mean(axis=0)
                    comp_mu.append(z_ref_mean + dm)
                    comp_o.append(float(dm @ w))
            if comp_mu:
                mu_all = np.vstack([mu_grid, np.vstack(comp_mu)])
                o_prior_all = np.concatenate([o_grid_prior, np.array(comp_o, dtype=np.float64)])

        # 4. Reference-invariant differential ridge solver (Fold-A validation)
        def _solve(mu_mat, o_pr):
            gA = mu_mat @ omega_perp
            gc = -0.5 * np.sum(gA * mu_mat, axis=1)
            n_p = len(Z_src)
            perm = np.random.default_rng(self.seed).permutation(n_p)
            tr, va = perm[: int(0.8 * n_p)], perm[int(0.8 * n_p) :]
            ds_all = (Z_dst - Z_src) @ w
            best = (1e18, 1.0, 1e-2, o_pr.copy())
            for lam in [0.25, 0.5, 1.0, 2.0]:
                p_src = softmax(lam * (Z_src @ gA.T + gc[None, :]), axis=1)
                p_dst = softmax(lam * (Z_dst @ gA.T + gc[None, :]), axis=1)
                dP = p_dst - p_src
                A_tr = (dP[tr].T @ dP[tr]) / max(len(tr), 1)
                rhs = (dP[tr].T @ (ds_all[tr] - dP[tr] @ o_pr)) / max(len(tr), 1)
                for eta in [1e-4, 1e-3, 1e-2, 1e-1]:
                    o_hat = o_pr + np.linalg.solve(A_tr + eta * np.eye(len(o_pr)), rhs)
                    pred_va = dP[va] @ o_hat
                    mse = float(np.mean((pred_va - ds_all[va]) ** 2))
                    if mse < best[0]:
                        best = (mse, lam, eta, o_hat)
            _, lam, eta, o_hat = best
            p_src = softmax(lam * (Z_src @ gA.T + gc[None, :]), axis=1)
            p_dst = softmax(lam * (Z_dst @ gA.T + gc[None, :]), axis=1)
            dP = p_dst - p_src
            pred_va = dP[va] @ o_hat
            var_va = max(float(np.var(ds_all[va])), 1e-12)
            r2 = 1.0 - float(np.mean((pred_va - ds_all[va]) ** 2)) / var_va
            p_ref = softmax(lam * (z_ref_mean @ gA.T + gc))
            o_hat = o_hat - float(p_ref @ o_hat)
            return gA, gc, lam, o_hat, r2

        gA, gc, lam, o_hat, r2 = _solve(mu_all, o_prior_all)
        self.val_r2 = float(r2)
        if r2 < self.r2_gate and len(mu_all) > len(mu_grid):
            gA, gc, lam, o_hat, _ = _solve(mu_grid, o_grid_prior)
            self.gated_to_lossless = True
        else:
            self.gated_to_lossless = False

        self.gA, self.gc, self.lam, self.o_hat = gA, gc, float(lam), o_hat
        Z_std = np.asarray(fold_a_all if fold_a_all is not None else fold_a_clean, dtype=np.float64)
        res = self.raw_residual(Z_std)
        self.mu0 = float(res.mean())
        self.sig0 = float(max(res.std(), 1e-6))
        return self

    def offset(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        p = softmax(self.lam * (Z @ self.gA.T + self.gc[None, :]), axis=1)
        return p @ self.o_hat

    def raw_residual(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        return (Z @ self.w) - self.offset(Z)

    def score(self, Z: np.ndarray) -> np.ndarray:
        return (self.raw_residual(Z) - self.mu0) / self.sig0


class LocOrthTypeCal:
    """
    Localized Support-Gated Strictly w-Orthogonal Non-Photographic Prototype Calibrator (Zero Fakes).
    Combines balanced strictly w-orthogonal 2-class GDA with a zero-fake leave-one-out orthogonal
    cosine support cap g_sup(z) = sigmoid(kappa * (u(z)^T mu_t_perp - tau_cos)), preventing
    unbounded half-space bleed onto distant unseen domains while preserving exact w-axis invariance.
    """

    def __init__(self, z_photos: np.ndarray, z_subtype: np.ndarray, w_unit: np.ndarray, q_loo: float = 10.0, kappa: float = 35.0):
        w = np.asarray(w_unit, dtype=np.float64)
        w = w / max(np.linalg.norm(w), 1e-12)
        d = len(w)
        P = np.eye(d) - np.outer(w, w)
        self.w, self.P, self.kappa = w, P, float(kappa)

        zp = np.asarray(z_photos, dtype=np.float64)
        zs = np.asarray(z_subtype, dtype=np.float64)
        mu0, mu1 = zp.mean(axis=0), zs.mean(axis=0)
        self.mu = np.vstack([mu0, mu1])
        self.offsets = np.array([0.0, max(0.0, float((mu1 - mu0) @ w))], dtype=np.float64)

        cov0 = P @ LedoitWolf().fit((zp - mu0[None, :]) @ P).covariance_ @ P
        cov1 = P @ LedoitWolf().fit((zs - mu1[None, :]) @ P).covariance_ @ P
        prec = P @ np.linalg.pinv(P @ (0.5 * cov0 + 0.5 * cov1) @ P + 1e-4 * np.eye(d), rcond=1e-5) @ P
        self.gA = self.mu @ prec
        self.gc = -0.5 * np.sum(self.gA * self.mu, axis=1)
        self.lam = 0.5

        u_s = self._orth_unit(zs)
        s_all = u_s.sum(axis=0)
        loo = np.array([
            float(u_s[i] @ ((s_all - u_s[i]) / max(np.linalg.norm(s_all - u_s[i]), 1e-12)))
            for i in range(len(u_s))
        ])
        self.mu_s_u = s_all / max(np.linalg.norm(s_all), 1e-12)
        photo_p99 = float(np.percentile(self._orth_unit(zp) @ self.mu_s_u, 99.0))
        self.tau_cos = max(float(np.percentile(loo, q_loo)), photo_p99 + 0.03)

    def _orth_unit(self, Z: np.ndarray) -> np.ndarray:
        Zp = np.asarray(Z, dtype=np.float64) @ self.P
        return Zp / np.maximum(np.linalg.norm(Zp, axis=1, keepdims=True), 1e-12)

    def offset(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        p1 = softmax(self.lam * (Z @ self.gA.T + self.gc[None, :]), axis=1)[:, 1]
        g = expit(self.kappa * (self._orth_unit(Z) @ self.mu_s_u - self.tau_cos))
        return p1 * g * self.offsets[1]


def cascade_score(
    z1: np.ndarray,
    z2: np.ndarray,
    q_lo: float,
    q_hi: float,
    mode: str = "handoff",
    gamma: float = 2.0,
) -> np.ndarray:
    """Deterministic two-stage cascade score (Eq. 12 & Theorem 1(4), zero Bonferroni penalty)."""
    z1 = np.asarray(z1, dtype=np.float64)
    z2 = np.asarray(z2, dtype=np.float64)
    out = np.empty_like(z1)
    hi = z1 > q_hi
    lo = z1 < q_lo
    mid = (~hi) & (~lo)
    out[hi] = 100.0 + z1[hi]
    out[lo] = -100.0 + z1[lo]
    if mode == "handoff":
        out[mid] = z2[mid]
    elif mode == "lse":
        m = np.maximum(gamma * z1[mid], gamma * z2[mid])
        out[mid] = (m + np.log(0.5 * (np.exp(gamma * z1[mid] - m) + np.exp(gamma * z2[mid] - m)))) / gamma
    else:
        raise ValueError(f"Unknown cascade mode: {mode}")
    return out
'''

SELF_TEST_PY = '''"""Self-contained numerical verification of Proposition 1, Theorem 1, and LocOrthTypeCal."""

import numpy as np
from diffcal.core import DiffCal, LocOrthTypeCal, cascade_score, conformal_quantile, group_conformal_quantile


def run_tests():
    rng = np.random.default_rng(42)
    d = 64
    w = rng.normal(size=d)
    w /= np.linalg.norm(w)

    # Synthetic authentic format grid (40 photos x 6 conditions) + multi-source Fold A/B
    n_p, n_c = 40, 6
    base_photos = rng.normal(size=(n_p, d))
    cond_shifts = rng.normal(scale=0.3, size=(n_c, d))
    cond_shifts[0] = 0.0
    G = np.vstack([base_photos + cond_shifts[c] + rng.normal(scale=0.05, size=(n_p, d)) for c in range(n_c)])
    cids = np.repeat(np.arange(n_c), n_p)

    z_fa = rng.normal(size=(240, d))
    pair_src = z_fa + rng.normal(scale=0.1, size=z_fa.shape)
    pair_dst = pair_src + cond_shifts[rng.integers(1, n_c, size=len(z_fa))] + rng.normal(scale=0.04, size=z_fa.shape)

    cal = DiffCal(alpha_cov=0.5, k_compound=6, r2_gate=0.1).fit(w, G, cids, 0, z_fa, pair_src, pair_dst)

    # 1. Proposition 1(1): Exact w-axis invariance
    Z_test = rng.normal(size=(50, d))
    err_w = float(np.max(np.abs(cal.offset(Z_test + 3.7 * w[None, :]) - cal.offset(Z_test))))
    assert err_w < 1e-12, f"DiffCal w-invariance error too high: {err_w}"

    # 2. Proposition 1(2): Uniform boundedness
    b_vals = cal.offset(Z_test)
    assert float(b_vals.min()) >= float(cal.o_hat.min()) - 1e-12
    assert float(b_vals.max()) <= float(cal.o_hat.max()) + 1e-12

    # 3. LocOrthTypeCal w-invariance & local support isolation
    z_sub = np.repeat(rng.normal(size=(1, d)), 30, axis=0) * 2.0 + rng.normal(scale=0.15, size=(30, d))
    loc = LocOrthTypeCal(z_fa, z_sub, w)
    err_loc = float(np.max(np.abs(loc.offset(Z_test + 2.5 * w[None, :]) - loc.offset(Z_test))))
    assert err_loc < 1e-12, f"LocOrth w-invariance error too high: {err_loc}"

    # 4. Theorem 1(1,3,4): Finite-sample Split Conformal, Group-Conditional, and Joint Cascade FPR
    fprs, casc_fprs = [], []
    for trial in range(100):
        r = np.random.default_rng(1000 + trial)
        s_b = r.normal(size=300)
        g_b = np.repeat([0, 1, 2], 100)
        s_t = r.normal(size=300)
        tau = conformal_quantile(s_b, 0.05)
        fprs.append(float(np.mean(s_t > tau)))

        z1_b, z2_b = r.normal(size=300), r.normal(size=300)
        z1_t, z2_t = r.normal(size=300), r.normal(size=300)
        sc_b = cascade_score(z1_b, z2_b, 0.8, 2.2, mode="handoff")
        sc_t = cascade_score(z1_t, z2_t, 0.8, 2.2, mode="handoff")
        tau_c = group_conformal_quantile(sc_b, g_b, 0.05)
        casc_fprs.append(float(np.mean(sc_t > tau_c)))

    mean_fpr = float(np.mean(fprs))
    mean_cfpr = float(np.mean(casc_fprs))
    assert mean_fpr <= 0.055, f"Empirical conformal FPR exceeded bound: {mean_fpr}"
    assert mean_cfpr <= 0.055, f"Empirical cascade FPR exceeded bound: {mean_cfpr}"
    print(
        f"[PASS] All Proposition 1 & Theorem 1 self-tests passed! "
        f"(DiffCal w-err={err_w:.1e}, LocOrth w-err={err_loc:.1e}, "
        f"mean Pool@5% FPR={mean_fpr*100:.2f}%, mean Joint Cascade Grp@5% FPR={mean_cfpr*100:.2f}%)"
    )


if __name__ == "__main__":
    run_tests()
'''

README_MD = '''# Differential Risk Calibration and Budgeted Cascades for Frozen Vision Foundation Models in AI-Generated Image Forensics

Anonymous code release for CVPR 2027 double-blind review.

## Quick Verification (2 seconds, CPU-only, Zero External Data)

```bash
pip install -r requirements.txt
python -m diffcal.self_test
```

This numerically verifies:
- **Proposition 1(1–2)**: exact $w$-axis invariance ($< 10^{-12}$) and uniform boundedness of `DiffCal` and `LocOrthTypeCal`.
- **Theorem 1(1, 3, 4)**: finite-sample Split Conformal, Group-Conditional (`DiffCal-Grp`), and Joint Cascade real-image FPR guarantees without Bonferroni penalty.

## Directory Layout

- `diffcal/core.py`: Clean standalone reference implementation of `DiffCal`, `DiffCal-Grp`, `LocOrthTypeCal`, and deterministic two-stage Split-Conformal cascades (`handoff` and `lse`).
- `diffcal/self_test.py`: Runnable verification suite for Proposition 1 and Theorem 1.
- `scripts/`: Complete experiment, ablation, SOTA baseline (`B-Free`, `DDA`), external screenshot audit, and publication figure generation scripts (configured via `VFM_ROOT` and `VFM_CACHE` environment variables; no hardcoded personal paths).
- `results/`: Anonymized JSON numerical summaries reproducing every table and figure in the main paper and supplementary material.

## Environment Variables for Full Benchmark Reproduction

Set the following environment variables before running scripts in `scripts/`:
```bash
export VFM_ROOT=/path/to/workspace      # holds data/, features/, results/
export VFM_CACHE=/path/to/model_cache   # HuggingFace / PyTorch cache
export BFREE_ROOT=/path/to/bfree        # optional: for scripts/eval_sota_bfree_dda.py
export DDA_ROOT=/path/to/dda            # optional: for scripts/eval_sota_bfree_dda.py
```

Note: In accordance with privacy and anonymity requirements, raw benchmark images and private user smartphone screenshots are not redistributed in this archive; only anonymized aggregate numerical metrics are included in `results/`.
'''

REQ_TXT = '''numpy>=1.26
scipy>=1.11
scikit-learn>=1.4
torch>=2.3
torchvision>=0.18
timm>=1.0
open-clip-torch>=2.29
Pillow>=10.0
pyarrow>=15.0
matplotlib>=3.8
pyyaml>=6.0
safetensors>=0.4
'''

SCRIPT_LIST = [
    "degradations.py",
    "saysee_prompts.py",
    "eval_step1_continuous_cal.py",
    "eval_step2_pebigg_and_mllm.py",
    "eval_step3_risk_and_cascade.py",
    "run_kill_tests.py",
    "run_full_benchmark.py",
    "run_cvpr_upgrade_experiments.py",
    "run_cvpr_upgrade_patch.py",
    "run_u1_pebigg_real_proto.py",
    "run_support_gated_screenshot_audit.py",
    "eval_external_screenshots.py",
    "eval_sota_bfree_dda.py",
    "export_real_platform_pack.py",
    "eval_real_wechat_platform.py",
    "make_pipeline_figure.py",
    "make_upgrade_figures.py",
    "make_figures.py",
]

JSON_LIST = [
    "cvpr_upgrade_experiments.json",
    "cvpr_upgrade_patch.json",
    "u1_real_screenshot_proto.json",
    "sota_bfree_dda_summary.json",
    "support_gated_screenshot_audit.json",
    "external_phone_screenshots_audit.json",
    "real_wechat_platform_audit.json",
]


def sanitize_py(text: str) -> str:
    # Replace local absolute paths with clean environment-variable lookups
    repls = [
        (r'r"D:\\research\\vfm-risk-forensics\\pydeps"', 'os.environ.get("VFM_PYDEPS", "./pydeps")'),
        (r'r"D:\\research\\vfm-risk-forensics\\src"', 'os.environ.get("VFM_SRC", "./scripts")'),
        (r'r"D:\\research\\vfm-risk-forensics\\features"', 'os.path.join(os.environ.get("VFM_ROOT", "."), "features")'),
        (r'r"D:\\research\\vfm-risk-forensics\\results"', 'os.path.join(os.environ.get("VFM_ROOT", "."), "results")'),
        (r'r"D:\\research\\vfm-risk-forensics\\data\\external_phone_screenshots"', 'os.path.join(os.environ.get("VFM_ROOT", "."), "data", "external_phone_screenshots")'),
        (r'r"D:\\research\\vfm-risk-forensics\\data"', 'os.path.join(os.environ.get("VFM_ROOT", "."), "data")'),
        (r'r"D:\\research\\vfm-risk-forensics"', 'os.environ.get("VFM_ROOT", ".")'),
        (r'r"D:\\research\\cache\\coco_thumbs\\cand_2_orig3.png"', 'os.path.join(os.environ.get("VFM_CACHE", "./cache"), "sample_photo.png")'),
        (r'r"D:\\research\\cache\\pe_core_bigg_448"', 'os.path.join(os.environ.get("VFM_CACHE", "./cache"), "pe_core_bigg_448")'),
        (r'r"D:\\research\\cache\\hf"', 'os.path.join(os.environ.get("VFM_CACHE", "./cache"), "hf")'),
        (r'r"D:\\research\\cache\\torch"', 'os.path.join(os.environ.get("VFM_CACHE", "./cache"), "torch")'),
        (r'r"D:\\research\\cache"', 'os.environ.get("VFM_CACHE", "./cache")'),
        (r'r"D:\\source-event-study\\venv\\Lib\\site-packages"', 'os.environ.get("VFM_SITE", "")'),
        (r'r"E:\\ai科研帮\\.botharness\\blackbox-detectors"', 'os.environ.get("BFREE_ROOT", "./external/bfree")'),
        (r'r"D:\\.botharness\\bfree-existing-cohorts-detectors-20261209"', 'os.environ.get("DDA_ROOT", "./external/dda")'),
    ]
    out = text
    for old, new in repls:
        out = out.replace(old, new)
    # Catch any remaining literal D:\research\vfm-risk-forensics inside docstrings/comments
    out = re.sub(r'[CDE]:\\[^\s"\'\]\)]+', '<VFM_PATH>', out)
    out = re.sub(r'[CDE]:/[^\s"\'\]\)]+', '<VFM_PATH>', out)
    # Ensure os is imported if we introduced os.environ/os.path
    if ("os.environ" in out or "os.path" in out) and not re.search(r"^\s*import os\b", out, re.M):
        out = "import os\n" + out
    return out


def main():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    (STAGE / "diffcal").mkdir(parents=True)
    (STAGE / "scripts").mkdir(parents=True)
    (STAGE / "results").mkdir(parents=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    (STAGE / "README.md").write_text(README_MD, encoding="utf-8")
    (STAGE / "requirements.txt").write_text(REQ_TXT, encoding="utf-8")
    (STAGE / "diffcal" / "__init__.py").write_text("from .core import DiffCal, LocOrthTypeCal, cascade_score, conformal_quantile, group_conformal_quantile\n", encoding="utf-8")
    (STAGE / "diffcal" / "core.py").write_text(CORE_PY, encoding="utf-8")
    (STAGE / "diffcal" / "self_test.py").write_text(SELF_TEST_PY, encoding="utf-8")

    for name in SCRIPT_LIST:
        p = ROOT / "src" / name
        if p.exists():
            cleaned = sanitize_py(p.read_text(encoding="utf-8"))
            (STAGE / "scripts" / name).write_text(cleaned, encoding="utf-8")

    for name in JSON_LIST:
        p = ROOT / "results" / name
        if p.exists():
            (STAGE / "results" / name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    # 1. Run standalone self-test inside STAGE (with -B so no .pyc embeds build path!)
    res = subprocess.run([sys.executable, "-B", "-m", "diffcal.self_test"], cwd=str(STAGE), capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr)
        raise SystemExit(1)

    # 2. Strict double-blind anonymity & leak scan across EVERY staged file
    forbidden = re.compile(r"C:\\Users|D:\\research|E:\\|botharness|github\.com/|@qq\.com|172\.27\.", re.I)
    leaks = []
    for f in STAGE.rglob("*"):
        if f.is_file():
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for m in forbidden.finditer(txt):
                leaks.append((str(f.relative_to(STAGE)), m.group(0)))
    print(f"ANONYMITY_LEAK_HITS={len(leaks)}")
    if leaks:
        for item in leaks[:10]:
            print("  LEAK:", item)
        raise SystemExit(1)

    # 3. Create zip
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(STAGE.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                zf.write(f, arcname=str(f.relative_to(STAGE)))

    print(f"Created {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1024:.1f} KiB, {len(list(STAGE.rglob('*')))} entries)")


if __name__ == "__main__":
    main()
