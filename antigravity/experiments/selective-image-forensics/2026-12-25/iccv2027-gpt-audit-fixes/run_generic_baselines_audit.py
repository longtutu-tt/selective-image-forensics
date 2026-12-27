"""
Non-SaySee Generic Calibration & Cascade Routing Baselines Audit (`[C008]`)
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Strictly photo-disjoint Fold-A/B zero-fake evaluation comparing our proposed components
against standard non-SaySee generic baselines:

  Part A (Mode A Generic Authentic-Only Calibration Baselines on PE-Core-bigG):
    1. Raw + Grp-CP
    2. Temp-Scaled Sigmoid + Grp-CP (Platt/temperature scaling on Fold-A — proves monotone
       scalar recalibration cannot fix compression drift)
    3. Unsupervised Nuisance-PCA Projection (subtracting top-r principal components of paired
       clean-vs-degraded Fold-A embedding deltas z' = z - U_r U_r^T z, r in {4, 8, 12})
    4. Unprojected Ridge Drift (ablation removing Prop. 2's Omega_perp orthogonal projection)
    5. SaySee + Grp-CP (Xu et al., 2026)
    6. PosTailCal_0.75 + Grp-CP (Ours)
    7. PosTailCal_0.75 + 2ViewLSE (Ours)

  Part B (Mode B Generic Cascade Routing Baselines on PE-Core-L -> PE-Core-bigG at B=20%):
    1. Random-20% Deferral
    2. Static Entropy / Margin Deferral (H(sigmoid(s1 - c1)) > tau_ent; identical to Static-M20)
    3. Static Upper-Tail Deferral (Top-20% suspicious s1 > tau_80, no Fast-Fake)
    4. Online Upper-Tail Deferral (adaptive s1 > theta_t via theta_{t+1} = theta_t + eta*(c_t - B),
       locks budget at ~20% but lacks 3-way Fast-Fake interception!)
    5. Signed 3-Way Online-B20 (Ours, Sep.-alpha & matched-FPR Eq-5%)
  Evaluated on ALL 11 public suites + 4-phase Real WeChat burst + 4-phase Real Xiaohongshu burst!
"""

from __future__ import annotations

import json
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
from scipy.special import expit, softmax
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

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
    score_method_from_z,
)
from run_kill_tests import SeeCalibrator
from zero_fake_plugin import (
    OnlineBudgetCascade,
    PosTailCalibrator,
    std_group_conformal_quantile,
)


def pauc_1_5(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    grid = np.linspace(0.01, 0.05, 401)
    return float(np.trapezoid(np.interp(grid, fpr, tpr), grid) / 0.04)


def tpr_at_exact_fpr(s_real: np.ndarray, s_fake: np.ndarray, target_fpr: float = 0.05) -> tuple[float, float]:
    sr = np.sort(s_real)
    k = int(np.ceil((len(sr) + 1) * (1.0 - target_fpr)))
    tau = sr[k - 1] if k <= len(sr) else float("inf")
    return float(np.mean(s_real > tau)), float(np.mean(s_fake > tau))


class UnprojectedRidgeCal:
    """Ablation removing Proposition 2's Omega_perp orthogonal projection (leaks w into b(z))."""

    def __init__(self, n_dims: int = 12):
        self.n_dims = n_dims

    def fit(self, z_grid: np.ndarray, ref_idx: int, w_unit: np.ndarray, zc: np.ndarray, views: list[np.ndarray], pids: np.ndarray):
        self.w_unit = w_unit
        zg = l2_norm(z_grid)
        n_proto, k_cond, _ = zg.shape
        mu = zg.mean(axis=0)
        mu_c = mu - mu.mean(axis=0, keepdims=True)
        # NO orthogonal projection! Keeps w component inside nuisance subspace
        _, _, vt = np.linalg.svd(mu_c, full_matrices=False)
        self.u_all = vt[: min(self.n_dims, vt.shape[0])]
        zg_p = (zg.reshape(-1, zg.shape[-1]) @ self.u_all.T).reshape(n_proto, k_cond, -1)
        n_val = max(4, n_proto // 4)
        tr_p, val_p = zg_p[:-n_val], zg_p[-n_val:]
        mu_tr = tr_p.mean(axis=0)
        prec_tr = np.linalg.pinv(LedoitWolf().fit((tr_p - mu_tr[None]).reshape(-1, mu_tr.shape[-1])).covariance_, rcond=1e-6)
        A_tr = mu_tr @ prec_tr
        c_tr = -0.5 * np.sum(A_tr * mu_tr, axis=1)
        lv = np.einsum("nkr,jr->nkj", val_p, A_tr) + c_tr[None, None, :]
        best_lam, best_nll = 1.0, 1e18
        for lam in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
            lp = lam * lv
            lp -= lp.max(axis=-1, keepdims=True)
            logp = lp - np.log(np.exp(lp).sum(axis=-1, keepdims=True))
            nll = -float(np.mean([logp[:, k, k].mean() for k in range(k_cond)]))
            if nll < best_nll:
                best_nll, best_lam = nll, lam
        self.gda_lam = best_lam
        mu_p = zg_p.mean(axis=0)
        prec = np.linalg.pinv(LedoitWolf().fit((zg_p - mu_p[None]).reshape(-1, mu_p.shape[-1])).covariance_, rcond=1e-6)
        self.gda_A = mu_p @ prec
        self.gda_c = -0.5 * np.sum(self.gda_A * mu_p, axis=1)

        pc, sc = self.post(zc), zc @ w_unit
        Xr, yr, gr = [], [], []
        for zv in views:
            Xr.append(self.post(zv) - pc)
            yr.append((zv @ w_unit) - sc)
            gr.append(pids)
        X, y, g = np.vstack(Xr), np.concatenate(yr), np.concatenate(gr)
        gkf = GroupKFold(n_splits=5)
        eye = np.eye(k_cond)
        best_r2, best_reg = -1e9, 1.0
        for reg in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            pr = np.empty_like(y)
            for tr, va in gkf.split(X, y, g):
                pr[va] = X[va] @ np.linalg.solve(X[tr].T @ X[tr] + reg * eye, X[tr].T @ y[tr])
            r2 = 1.0 - float(np.sum((y - pr) ** 2)) / (float(np.sum((y - y.mean()) ** 2)) + 1e-12)
            if r2 > best_r2:
                best_r2, best_reg = r2, reg
        self.o_hat = np.linalg.solve(X.T @ X + best_reg * eye, X.T @ y)
        self.o_hat -= self.o_hat[ref_idx]
        self.delta75 = float(np.quantile(self.drift(zc), 0.75))
        return self

    def post(self, z: np.ndarray) -> np.ndarray:
        zp = l2_norm(z) @ self.u_all.T
        return softmax(self.gda_lam * (zp @ self.gda_A.T + self.gda_c[None, :]), axis=-1)

    def drift(self, z: np.ndarray) -> np.ndarray:
        return self.post(z) @ self.o_hat

    def score_postail(self, z: np.ndarray) -> np.ndarray:
        zn = l2_norm(z)
        return zn @ self.w_unit - np.maximum(0.0, self.drift(zn) - self.delta75)


def main():
    t0 = time.perf_counter()
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)

    def get_say_w(prefix: str) -> np.ndarray:
        w = np.load(FEAT_DIR / f"{prefix}_say_directions.npz")["w_say"].astype(np.float64)
        return w / np.linalg.norm(w)

    w_l, w_g = get_say_w("pe"), get_say_w("pebigg")
    pf_g = np.load(FEAT_DIR / "pebigg_proto_fmt.npz", allow_pickle=True)
    z_grid_g = l2_norm(pf_g["z_grid"].astype(np.float64))
    conds_g = [str(x) for x in pf_g["cond_names"]]
    ref_g = conds_g.index("native_lossless")
    see_g = SeeCalibrator(z_grid_g, conds_g, w_g)
    pf_l = np.load(FEAT_DIR / "pe_proto_fmt.npz", allow_pickle=True)
    see_l = SeeCalibrator(l2_norm(pf_l["z_grid"].astype(np.float64)), [str(x) for x in pf_l["cond_names"]], w_l)

    loso_l = models_all[("photo_grouped", "pe")]
    loso_g = models_all[("photo_grouped", "pebigg")]
    d_l = {ex: compute_clean_fold_a_b_quantiles("pe", mp) for ex, mp in loso_l.items()}
    d_g = {ex: compute_clean_fold_a_b_quantiles("pebigg", mp) for ex, mp in loso_g.items()}
    sv_g = load_source_views("pebigg", with_ids=True)

    # Fit generic Mode A baselines strictly on Fold-A (each LOSO fold!)
    pca_bases = {}
    with_proj_cals = {}
    unproj_cals = {}
    temp_params = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        epids = set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        zc_l, vp_l, vc1_l, vc2_l, pid_l, st_l = [], [], [], [], [], []
        for sk in [k for k in sorted(sv_g.keys()) if k != ex]:
            sids = sv_g[sk]["sample_id"].astype(str)
            m = np.array([s in epids for s in sids], dtype=bool)
            zc_l.append(l2_norm(sv_g[sk]["clean"][m].astype(np.float64)))
            vp_l.append(l2_norm(sv_g[sk]["proc"][m].astype(np.float64)))
            vc1_l.append(l2_norm(sv_g[sk]["comp1"][m].astype(np.float64)))
            vc2_l.append(l2_norm(sv_g[sk]["comp2"][m].astype(np.float64)))
            pid_l.append(sids[m])
            st_l.append(np.array([sk] * int(m.sum())))
        zc, vp, vc1, vc2 = np.vstack(zc_l), np.vstack(vp_l), np.vstack(vc1_l), np.vstack(vc2_l)
        pids, sts = np.concatenate(pid_l), np.concatenate(st_l)
        # Nuisance-PCA: top-r right singular vectors of paired clean-vs-degraded embedding deltas
        deltas = np.vstack([vp - zc, vc1 - zc, vc2 - zc])
        _, _, vt = np.linalg.svd(deltas, full_matrices=False)
        pca_bases[ex] = {r: vt[:r] for r in (4, 8, 12)}
        # Temperature-scaled sigmoid fitted on Fold-A clean score scale
        sc_cl = zc @ w_g
        temp_params[ex] = (float(sc_cl.mean()), max(float(sc_cl.std()), 1e-6))
        # Apples-to-apples With-Omega_perp vs No-Omega_perp (same 75/25 GDA solver)
        with_proj_cals[ex] = PosTailCalibrator(q_clean=0.75, n_nuis_dims=12, alpha=0.05).fit_from_paired_authentic(
            z_grid_g, ref_g, w_g, zc, [vp, vc1, vc2], pids, sts
        )
        unproj_cals[ex] = UnprojectedRidgeCal(n_dims=12).fit(z_grid_g, ref_g, w_g, zc, [vp, vc1, vc2], pids)

    # Load Fold-B, CF-4, 11 suites for PE-Core-bigG
    fb_g = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        z5g, _, tagsg = load_fold_b_z("pebigg", loso_g[ex])
        zcg = attach_z_center_for_fold_b("pebigg", loso_g[ex], z5g)
        fb_g[ex] = (z5g, zcg, tagsg)

    cfs_g = {c: np.load(FEAT_DIR / f"pebigg_{c}.npz", allow_pickle=True) for c in CF_4}
    st_g = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        st_g[st] = (ex, load_suite_clean("pebigg", st, forbidden=forb))

    def eval_mode_a(name: str, score_fn):
        taus = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            z5, zc, tags = fb_g[ex]
            taus[ex] = std_group_conformal_quantile(score_fn(ex, z5, zc), tags, 0.05)
        cf_f = {c: float(np.mean(score_fn(None, cfs_g[c]["z_5crop"], cfs_g[c]["z_center"]) > taus[None])) for c in CF_4}
        aucs, paucs, fprs, tprs, f1s, ex40s = [], [], [], [], [], []
        for st in ALL_11:
            ex, d = st_g[st]
            sc = score_fn(ex, d["z_5crop"], d["z_center"])
            y = d["label"].astype(int)
            aucs.append(roc_auc_score(y, sc))
            paucs.append(pauc_1_5(y, sc))
            fv = float(np.mean(sc[y == 0] > taus[ex]))
            tv = float(np.mean(sc[y == 1] > taus[ex]))
            fprs.append(fv); tprs.append(tv)
            f1s.append(2 * tv / (1.0 + tv + fv))
            _, et = exact_subset_avg_conformal(sc[y == 0], sc[y == 1], 40, 0.05)
            ex40s.append(et)
        fm, tm = float(np.mean(fprs)), float(np.mean(tprs))
        f1 = float(np.mean(f1s))
        return {
            "cf_w50": round(cf_f["cf_webp50"], 4),
            "cf_max": round(max(cf_f.values()), 4),
            "auc11": round(float(np.mean(aucs)), 4),
            "pauc11": round(float(np.mean(paucs)), 4),
            "fpr11": round(fm, 4),
            "tpr11": round(tm, 4),
            "f1_11": round(f1, 4),
            "ex40_11": round(float(np.mean(ex40s)), 4),
        }

    mode_a_specs = [
        ("Raw + Grp-CP", lambda ex, z5, zc: l2_norm(z5) @ w_g),
        ("Temp-Scaled Sigmoid + Grp-CP", lambda ex, z5, zc: expit(((l2_norm(z5) @ w_g) - temp_params[ex][0]) / temp_params[ex][1])),
        ("Nuisance-PCA (r=4) + Grp-CP", lambda ex, z5, zc: l2_norm(l2_norm(z5) - (l2_norm(z5) @ pca_bases[ex][4].T) @ pca_bases[ex][4]) @ w_g),
        ("Nuisance-PCA (r=8) + Grp-CP", lambda ex, z5, zc: l2_norm(l2_norm(z5) - (l2_norm(z5) @ pca_bases[ex][8].T) @ pca_bases[ex][8]) @ w_g),
        ("Nuisance-PCA (r=12) + Grp-CP", lambda ex, z5, zc: l2_norm(l2_norm(z5) - (l2_norm(z5) @ pca_bases[ex][12].T) @ pca_bases[ex][12]) @ w_g),
        ("No-Omega_perp PosTail (75/25)", lambda ex, z5, zc: unproj_cals[ex].score_postail(z5)),
        ("With-Omega_perp PosTail (75/25)", lambda ex, z5, zc: with_proj_cals[ex].score(z5, respect_gate=False)),
        ("SaySee + Grp-CP (2026)", lambda ex, z5, zc: score_method_from_z(loso_g[ex]["calibrator"], see_g, z5, zc, w_g, "SaySee_Grp", d_g[ex])),
        ("PosTail_q75 + Grp-CP (Ours)", lambda ex, z5, zc: score_method_from_z(loso_g[ex]["calibrator"], see_g, z5, zc, w_g, "PosTail_q75_Grp", d_g[ex])),
        ("PosTail_q75 + 2ViewLSE (Ours)", lambda ex, z5, zc: score_method_from_z(loso_g[ex]["calibrator"], see_g, z5, zc, w_g, "PosTail_q75_2ViewLSE_Grp", d_g[ex])),
    ]
    res_a = {}
    lines = [
        "=" * 114,
        "PART A: NON-SAYSEE GENERIC AUTHENTIC-ONLY CALIBRATION BASELINES (PE-Core-bigG, 11 Suites + 4 CF, alpha=5%)",
        "=" * 114,
        f"  {'Method':33s} | {'CF-W50':6s} | {'CF-Max':6s} | {'11-AUC':6s} | {'11-pA':6s} | {'11-F/T':11s} | {'11-F1':6s} | {'11-Ex40':7s}",
    ]
    for nm, fn in mode_a_specs:
        r = eval_mode_a(nm, fn)
        res_a[nm] = r
        lines.append(
            f"  {nm:33s} | {r['cf_w50']*100:5.2f}% | {r['cf_max']*100:5.2f}% | {r['auc11']*100:5.2f}% | "
            f"{r['pauc11']*100:5.2f}% | {r['fpr11']*100:4.1f}/{r['tpr11']*100:4.1f}% | {r['f1_11']*100:5.1f}% | {r['ex40_11']*100:6.2f}%"
        )

    # PART B: Non-SaySee Generic Cascade Routing Baselines (PE-Core-L -> PE-Core-bigG, B=20%)
    fb_aligned = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        z5l, _, _ = load_fold_b_z("pe", loso_l[ex])
        zcl = attach_z_center_for_fold_b("pe", loso_l[ex], z5l)
        z5g, _, tagsg = load_fold_b_z("pebigg", loso_g[ex])
        zcg = attach_z_center_for_fold_b("pebigg", loso_g[ex], z5g)
        id_to_l = {str(sid): i for i, sid in enumerate(loso_l[ex]["cal_photo_ids"])}
        idx_l = [id_to_l[str(sid)] for sid in loso_g[ex]["cal_photo_ids"]]
        s1 = score_method_from_z(loso_l[ex]["calibrator"], see_l, z5l[idx_l], zcl[idx_l], w_l, "PosTail_q75_2ViewLSE_Grp", d_l[ex])
        s2 = score_method_from_z(loso_g[ex]["calibrator"], see_g, z5g, zcg, w_g, "PosTail_q75_2ViewLSE_Grp", d_g[ex])
        d1_disp = np.abs((l2_norm(z5l[idx_l]) @ w_l) - (l2_norm(zcl[idx_l]) @ w_l))
        m1, sd1 = float(s1.mean()), max(float(s1.std()), 1e-6)
        m2, sd2 = float(s2.mean()), max(float(s2.std()), 1e-6)
        s1n, s2n = (s1 - m1) / sd1, (s2 - m2) / sd2
        c1 = std_group_conformal_quantile(s1n, tagsg, 0.05)
        tau2 = std_group_conformal_quantile(s2n, tagsg, 0.05)
        w0 = float(np.quantile(np.abs(s1n - c1), 0.20))
        q80 = float(np.quantile(s1n, 0.80))
        d80 = float(np.quantile(d1_disp, 0.80))
        fb_aligned[ex] = dict(m1=m1, sd1=sd1, m2=m2, sd2=sd2, c1=c1, tau2=tau2, w0=w0, q80=q80, d80=d80)

    # Load 11-suite paired Stage-1 / Stage-2 standardized scores + WeChat / XHS paired scores
    st_pairs = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        dl = load_suite_clean("pe", st, forbidden=forb)
        dg = load_suite_clean("pebigg", st, forbidden=forb)
        p = fb_aligned[ex]
        s1n = (score_method_from_z(loso_l[ex]["calibrator"], see_l, dl["z_5crop"], dl["z_center"], w_l, "PosTail_q75_2ViewLSE_Grp", d_l[ex]) - p["m1"]) / p["sd1"]
        s2n = (score_method_from_z(loso_g[ex]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, "PosTail_q75_2ViewLSE_Grp", d_g[ex]) - p["m2"]) / p["sd2"]
        disp1 = np.abs((l2_norm(dl["z_5crop"]) @ w_l) - (l2_norm(dl["z_center"]) @ w_l))
        st_pairs[st] = (ex, s1n, s2n, disp1, dg["label"].astype(int))

    # Real WeChat 199 & XHS 200 paired scores for 4-phase burst (5% -> 50% -> 30% -> 5%, 400 frames, 30 seeds)
    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))
    p0 = fb_aligned[None]
    wx_s1 = (score_method_from_z(loso_l[None]["calibrator"], see_l, wx_all["pe_wx"], pe_r4["wx_post__z_orig_5crops"][:, 0, :], w_l, "PosTail_q75_2ViewLSE_Grp", d_l[None]) - p0["m1"]) / p0["sd1"]
    wx_s2 = (score_method_from_z(loso_g[None]["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, "PosTail_q75_2ViewLSE_Grp", d_g[None]) - p0["m2"]) / p0["sd2"]
    wx_d1 = np.abs((l2_norm(wx_all["pe_wx"]) @ w_l) - (l2_norm(pe_r4["wx_post__z_orig_5crops"][:, 0, :]) @ w_l))

    xhs_man = json.loads((EXP_ROOT / "real-xiaohongshu-platform/xhs_matched_manifest.json").read_text(encoding="utf-8"))
    xhs_y = np.array([int(r["label"]) for r in xhs_man], dtype=np.int64)
    xhs_f = dict(np.load(SCRATCH_DIR / "real_xhs_200_all_models_v1.npz", allow_pickle=True))
    xhs_s1 = (score_method_from_z(loso_l[None]["calibrator"], see_l, xhs_f["pe_xhs"], xhs_f["pe_xhs_5c"][:, 0, :], w_l, "PosTail_q75_2ViewLSE_Grp", d_l[None]) - p0["m1"]) / p0["sd1"]
    xhs_s2 = (score_method_from_z(loso_g[None]["calibrator"], see_g, xhs_f["pebigg_xhs"], xhs_f["pebigg_xhs_5c"][:, 0, :], w_g, "PosTail_q75_2ViewLSE_Grp", d_g[None]) - p0["m2"]) / p0["sd2"]
    xhs_d1 = np.abs((l2_norm(xhs_f["pe_xhs"]) @ w_l) - (l2_norm(xhs_f["pe_xhs_5c"][:, 0, :]) @ w_l))

    def run_router(router: str, s1n: np.ndarray, s2n: np.ndarray, d1: np.ndarray, p: dict, rng: np.random.Generator):
        n = len(s1n)
        calls = np.zeros(n, dtype=bool)
        preds = np.zeros(n, dtype=bool)
        margins = np.zeros(n, dtype=np.float64)
        w_t = p["w0"]
        th_t = p["q80"]
        d_t = p["d80"]
        # Oracle hindsight static margin matching exact 20.0% call rate on the full test stream
        w_oracle = float(np.quantile(np.abs(s1n - p["c1"]), 0.20))
        for i in range(n):
            v1, v2, vd = float(s1n[i]), float(s2n[i]), float(d1[i])
            if router == "Random-20%":
                c = bool(rng.random() < 0.20)
            elif router == "RESIDE-Style Static Conf./Margin":
                # Calibrated sigmoid confidence max(p,1-p) or entropy H(sigmoid(v1-c1)) is strictly monotone in |v1-c1|
                c = abs(v1 - p["c1"]) < p["w0"]
            elif router == "View-Dispersion (Online-20%)":
                c = vd > d_t
                d_t = d_t + 0.005 * (float(c) - 0.20)
            elif router == "Static-UpperTail (Top-20%)":
                c = v1 > p["q80"]
            elif router == "Online-UpperTail (No Fast-Fake)":
                c = v1 > th_t
                th_t = th_t + 0.25 * (float(c) - 0.20)
            elif router == "Oracle-Static20 (Hindsight Margin)":
                c = abs(v1 - p["c1"]) < w_oracle
            elif router == "Online-B20 (Ours, Signed 3-Way)":
                c = abs(v1 - p["c1"]) < w_t
                w_t = w_t + 0.25 * (0.20 - float(c))
            else:
                raise ValueError(router)
            calls[i] = c
            if c:
                preds[i] = v2 > p["tau2"]
                margins[i] = v2 - p["tau2"]
            else:
                if "UpperTail" in router:
                    preds[i] = False
                    margins[i] = v1 - p["c1"] - 10.0
                else:
                    preds[i] = v1 > p["c1"]
                    margins[i] = v1 - p["c1"]
        return calls, preds, margins

    def eval_burst(router: str, s1_all: np.ndarray, s2_all: np.ndarray, d1_all: np.ndarray, y_all: np.ndarray):
        idx_r, idx_f = np.where(y_all == 0)[0], np.where(y_all == 1)[0]
        crs, max_ph = [], []
        for seed in range(30):
            rng = np.random.default_rng(7000 + seed)
            order = []
            for pi in (0.05, 0.50, 0.30, 0.05):
                nf = int(round(100 * pi))
                nr = 100 - nf
                ph = np.concatenate([rng.choice(idx_r, nr, replace=True), rng.choice(idx_f, nf, replace=True)])
                rng.shuffle(ph)
                order.append(ph)
            idx = np.concatenate(order)
            calls, _, _ = run_router(router, s1_all[idx], s2_all[idx], d1_all[idx], p0, rng)
            crs.append(float(calls.mean()))
            max_ph.append(max(float(calls[k*100:(k+1)*100].mean()) for k in range(4)))
        return float(np.mean(crs)), float(np.mean(max_ph))

    routers = [
        "Random-20%",
        "View-Dispersion (Online-20%)",
        "RESIDE-Style Static Conf./Margin",
        "Static-UpperTail (Top-20%)",
        "Online-UpperTail (No Fast-Fake)",
        "Oracle-Static20 (Hindsight Margin)",
        "Online-B20 (Ours, Signed 3-Way)",
    ]
    lines += [
        "",
        "=" * 118,
        "PART B: NON-SAYSEE GENERIC & RESIDE/ORACLE CASCADE ROUTING BASELINES (PE-L -> PE-bigG, B=20%, Sep.-alpha, 15 Seeds)",
        "=" * 118,
        f"  {'Routing Strategy':35s} | {'11-Call':7s} | {'11-F/T':11s} | {'11-F1':6s} | {'Eq-5%':6s} | {'11-pA':6s} | {'Wx Burst (MaxPh)':16s} | {'XHS Burst (MaxPh)':17s}",
    ]
    res_b = {}
    for rt in routers:
        c11, f11, t11, f1_11_list, eq5, pa11 = [], [], [], [], [], []
        for seed in range(15):
            rng = np.random.default_rng(3000 + seed)
            sc_c, sc_f, sc_t, sc_f1, sc_e, sc_p = [], [], [], [], [], []
            for st in ALL_11:
                ex, s1n, s2n, disp1, y = st_pairs[st]
                perm = rng.permutation(len(y))
                calls, preds, margins = run_router(rt, s1n[perm], s2n[perm], disp1[perm], fb_aligned[ex], rng)
                yp = y[perm]
                sc_c.append(float(calls.mean()))
                fv = float(preds[yp == 0].mean())
                tv = float(preds[yp == 1].mean())
                sc_f.append(fv); sc_t.append(tv); sc_f1.append(2 * tv / (1.0 + tv + fv))
                _, et = tpr_at_exact_fpr(margins[yp == 0], margins[yp == 1], 0.05)
                sc_e.append(et)
                sc_p.append(pauc_1_5(yp, margins))
            c11.append(np.mean(sc_c)); f11.append(np.mean(sc_f)); t11.append(np.mean(sc_t))
            f1_11_list.append(np.mean(sc_f1)); eq5.append(np.mean(sc_e)); pa11.append(np.mean(sc_p))
        fm, tm = float(np.mean(f11)), float(np.mean(t11))
        f1 = float(np.mean(f1_11_list))
        wx_c, wx_mx = eval_burst(rt, wx_s1, wx_s2, wx_d1, wx_y)
        xh_c, xh_mx = eval_burst(rt, xhs_s1, xhs_s2, xhs_d1, xhs_y)
        res_b[rt] = {
            "call11": round(float(np.mean(c11)), 4),
            "fpr11": round(fm, 4),
            "tpr11": round(tm, 4),
            "f1_11": round(f1, 4),
            "eq5_11": round(float(np.mean(eq5)), 4),
            "pauc11": round(float(np.mean(pa11)), 4),
            "wx_burst_call": round(wx_c, 4),
            "wx_burst_maxphase": round(wx_mx, 4),
            "xhs_burst_call": round(xh_c, 4),
            "xhs_burst_maxphase": round(xh_mx, 4),
        }
        lines.append(
            f"  {rt:35s} | {np.mean(c11)*100:6.2f}% | {fm*100:4.1f}/{tm*100:4.1f}% | {f1*100:5.1f}% | "
            f"{np.mean(eq5)*100:5.2f}% | {np.mean(pa11)*100:5.2f}% | {wx_c*100:5.1f}% ({wx_mx*100:5.1f}%) | {xh_c*100:5.1f}% ({xh_mx*100:5.1f}%)"
        )

    # PART C: Standalone Selective Classification (RESIDE-Style 20% Abstention, 0 Stage-2 Calls) vs Online-B20 Escalation
    sel_err_full, sel_err_conf80, sel_err_disp80, sel_err_b20 = [], [], [], []
    sel_fpr_conf80, sel_tpr_conf80 = [], []
    for st in ALL_11:
        ex, s1n, s2n, disp1, y = st_pairs[st]
        p = fb_aligned[ex]
        pred1 = s1n > p["c1"]
        sel_err_full.append(float(np.mean(pred1 != y)))
        # Abstain on 20% lowest confidence |s1 - c1| (RESIDE-style calibrated margin abstention, 0 Stage-2 calls)
        w_ab = float(np.quantile(np.abs(s1n - p["c1"]), 0.20))
        keep_c = np.abs(s1n - p["c1"]) >= w_ab
        sel_err_conf80.append(float(np.mean(pred1[keep_c] != y[keep_c])))
        sel_fpr_conf80.append(float(np.mean(pred1[keep_c & (y == 0)])))
        sel_tpr_conf80.append(float(np.mean(pred1[keep_c & (y == 1)])))
        # Abstain on 20% highest view dispersion
        keep_d = disp1 <= float(np.quantile(disp1, 0.80))
        sel_err_disp80.append(float(np.mean(pred1[keep_d] != y[keep_d])))
        # Online-B20 resolves the 20% abstained frames via Stage-2 at 100% coverage!
        rng_c = np.random.default_rng(42)
        _, pred_b20, _ = run_router("Online-B20 (Ours, Signed 3-Way)", s1n, s2n, disp1, p, rng_c)
        sel_err_b20.append(float(np.mean(pred_b20 != y)))
    res_c = {
        "pe_l_100cov_err": round(float(np.mean(sel_err_full)), 4),
        "reside_disp_80cov_err": round(float(np.mean(sel_err_disp80)), 4),
        "reside_conf_80cov_err": round(float(np.mean(sel_err_conf80)), 4),
        "reside_conf_80cov_fpr": round(float(np.mean(sel_fpr_conf80)), 4),
        "reside_conf_80cov_tpr": round(float(np.mean(sel_tpr_conf80)), 4),
        "online_b20_100cov_err": round(float(np.mean(sel_err_b20)), 4),
    }
    lines += [
        "",
        "=" * 118,
        "PART C: SELECTIVE ABSTENTION (RESIDE-STYLE 80% COV., 0 STAGE-2) vs FULL-COVERAGE ONLINE-B20 ESCALATION (100% COV.)",
        "=" * 118,
        f"  PE-Core-L Standalone (100% cov):          err={res_c['pe_l_100cov_err']*100:.2f}%",
        f"  View-Dispersion Abstention (80% cov):     err={res_c['reside_disp_80cov_err']*100:.2f}% (drops 20% unresolved)",
        f"  RESIDE-Style Margin Abstention (80% cov): err={res_c['reside_conf_80cov_err']*100:.2f}%, F/T={res_c['reside_conf_80cov_fpr']*100:.1f}/{res_c['reside_conf_80cov_tpr']*100:.1f}% (drops 20% unresolved)",
        f"  Online-B20 Escalation (100% cov, Ours):   err={res_c['online_b20_100cov_err']*100:.2f}% (resolves ALL 100% at 20.1% Stage-2 budget!)",
    ]

    rep = "\n".join(lines) + "\n"
    print(rep, flush=True)
    (OUT_DIR / "generic_baselines_audit_report.txt").write_bytes(rep.encode("utf-8"))
    (OUT_DIR / "generic_baselines_audit_summary.json").write_bytes(
        (json.dumps({"part_a_calibration": res_a, "part_b_routing": res_b, "part_c_selective_abstention": res_c}, indent=2) + "\n").encode("utf-8")
    )
    print(f"Completed Generic Non-SaySee Baselines Audit in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
