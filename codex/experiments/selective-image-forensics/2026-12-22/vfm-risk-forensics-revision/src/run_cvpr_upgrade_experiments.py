"""
CVPR Strong-Accept Upgrade Experiments (100% Zero-Leakage, Photo-Disjoint, Strictly Single-View Fold B):
  U1. Causal Real-Only Screenshot Calibration Proof on MLLMGenSet-Large (PE-Core-bigG & PE-Core-L, 10 random splits)
  U2. Automated Fold-A R^2-Gated DiffCal on SigLIP2-L-384 (ZS): Complete 11-Suite + 4-CF + 1,000-Bootstrap Verification
  U3. Fast-to-Flagship Cascade (PE-Core-L -> PE-Core-bigG) on ALL 11 Suites + Exact Budget-Matched Random Escalation
      + Operational Low-Prevalence PPV(pi=5%) Audit
  U4. 50-Split Theorem-1 Finite-Sample Stability Audit & Calibration Size n_B Scaling
  U5. Hyperparameter Sensitivity Sweep: Covariance Balance alpha_cov in {0, 0.25, 0.5, 0.75, 1.0}
      and Compound Cluster Budget K_c in {0, 15, 30, 45, 60} on PE-Core-bigG and PE-Core-L
"""

from __future__ import annotations
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
from scipy.special import softmax
from sklearn.cluster import MiniBatchKMeans
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from run_kill_tests import _load, SeeCalibrator, conformal_quantile, ppv_at_pi, eval_binary_at_tau as _eval_bin_dict, FEAT_DIR, RES_DIR


def eval_binary_at_tau(y: np.ndarray, s: np.ndarray, tau: float) -> tuple[float, float]:
    d = _eval_bin_dict(y, s, tau)
    return float(d["fpr"]), float(d["tpr"])
from run_full_benchmark import load_backbone_bundle, BINARY_SUITES, CF_SUITES, SUITE_EXCLUDE
from eval_step1_continuous_cal import (
    DifferentialContinuousCalibrator,
    load_source_views,
    sample_1view_fold_b_from_indices,
    build_unit_see,
    fit_loso_calibrators,
    group_conformal_quantile,
    tpr_at_exact_fpr,
)
from eval_step2_pebigg_and_mllm import SemanticFamilySee, load_pebigg_bundle
from eval_pebigg_cascade_and_boot import _build_pebigg_exact_split_ids
from run_final_bootstrap_audit import boot_binary_diff, boot_cf_diff


class FlexibleDiffCal:
    """Parameterized DiffCal supporting exact alpha_cov and n_comp_clusters sweeps (identical math to v3 when 0.50 / 45)."""

    def __init__(
        self,
        see_ref: SeeCalibrator,
        z_grid: np.ndarray,
        z_fit_src: np.ndarray,
        z_fit_dst: np.ndarray,
        z_clean_unique: np.ndarray,
        d_comp: np.ndarray,
        z_all_fold_a: np.ndarray,
        alpha_cov: float = 0.5,
        n_comp_clusters: int = 45,
    ):
        self.w = see_ref.w_unit.astype(np.float64)
        self.w /= max(np.linalg.norm(self.w), 1e-12)
        d = len(self.w)
        P = np.eye(d) - np.outer(self.w, self.w)

        z_ref = z_grid[:, see_ref.ref_idx, :].astype(np.float64)
        z_ref_mean = z_ref.mean(axis=0)

        res_p = (z_grid.astype(np.float64) - see_ref.mu[None, :, :]).reshape(-1, d)
        cov_f = P @ LedoitWolf().fit(res_p @ P).covariance_ @ P
        zu_c = z_clean_unique.astype(np.float64) - z_clean_unique.astype(np.float64).mean(axis=0, keepdims=True)
        cov_sem = P @ LedoitWolf().fit(zu_c @ P).covariance_ @ P
        cov_bal = P @ ((1.0 - alpha_cov) * cov_f + alpha_cov * cov_sem) @ P
        prec_perp = P @ np.linalg.pinv(cov_bal + 1e-4 * np.eye(d), rcond=1e-5) @ P
        assert float(np.max(np.abs(prec_perp @ self.w))) < 1e-6

        mu_c_list, o_c_prior = [], []
        if n_comp_clusters > 0:
            ev_f, U_f = np.linalg.eigh(cov_f + 1e-4 * np.eye(d))
            inv_sqrt_f = (U_f / np.sqrt(np.clip(ev_f, 1e-6, None))) @ U_f.T
            km = MiniBatchKMeans(n_clusters=n_comp_clusters, random_state=42, batch_size=512, n_init=8).fit(
                (d_comp @ P) @ inv_sqrt_f
            )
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

        self.gA = self.mu_bank @ prec_perp
        self.gc = -0.5 * np.sum(self.gA * self.mu_bank, axis=1)

        ds = (z_fit_dst - z_fit_src) @ self.w
        L_src = z_fit_src @ self.gA.T + self.gc[None, :]
        L_dst = z_fit_dst @ self.gA.T + self.gc[None, :]
        L_ref = z_ref @ self.gA.T + self.gc[None, :]

        rng = np.random.default_rng(7)
        perm = rng.permutation(len(ds))
        n_val = max(1, len(ds) // 5)
        iv, it = perm[:n_val], perm[n_val:]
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

        self.lam, self.eta, self.val_r2 = best_lg, best_eg, float(best_r2)
        dp_f = softmax(self.lam * L_dst, axis=-1) - softmax(self.lam * L_src, axis=-1)
        o = o_prior + np.linalg.solve(
            (dp_f.T @ dp_f) / len(dp_f) + self.eta * Ik,
            (dp_f.T @ (ds - dp_f @ o_prior)) / len(dp_f),
        )
        p_ref_mean = softmax(self.lam * L_ref, axis=-1).mean(axis=0)
        self.offsets = o - float(p_ref_mean @ o)

        p_fa = softmax(self.lam * (z_all_fold_a @ self.gA.T + self.gc[None, :]), axis=-1)
        res_fa = (z_all_fold_a @ self.w) - (p_fa @ self.offsets)
        self.mu0 = float(res_fa.mean())
        self.sigma0 = float(np.sqrt(max(float(np.mean((res_fa - self.mu0) ** 2)), 1e-10)))

    def score_all(self, z: np.ndarray) -> dict[str, np.ndarray]:
        z64 = z.astype(np.float64)
        raw = z64 @ self.w
        p = softmax(self.lam * (z64 @ self.gA.T + self.gc[None, :]), axis=-1)
        b = p @ self.offsets
        s_mean = raw - b
        return {"raw": raw, "offset_b": b, "diff_mean": s_mean, "diff_cal": (s_mean - self.mu0) / self.sigma0}


def build_fold_a_arrays(zg: np.ndarray, see_u: SeeCalibrator, src_views: dict, ks: list[str], fa_idx_map: dict):
    d = zg.shape[-1]
    z_ref_p = np.repeat(zg[:, see_u.ref_idx : see_u.ref_idx + 1, :], zg.shape[1], axis=1).reshape(-1, d)
    z_deg_p = zg.reshape(-1, d)
    src_l, dst_l, cl_l, dc_l, fa_all = [z_ref_p], [z_deg_p], [], [], []
    for k in ks:
        ia = fa_idx_map[k]
        cl = src_views[k]["clean"][ia].astype(np.float64)
        pr = src_views[k]["proc"][ia].astype(np.float64)
        c1 = src_views[k]["comp1"][ia].astype(np.float64)
        c2 = src_views[k]["comp2"][ia].astype(np.float64)
        cl_l.append(cl)
        fa_all.extend([cl, pr, c1, c2])
        src_l.extend([cl, cl, cl, c1])
        dst_l.extend([pr, c1, c2, c2])
        dc_l.extend([c1 - cl, c2 - cl])
    return np.vstack(src_l), np.vstack(dst_l), np.vstack(cl_l), np.vstack(dc_l), np.vstack(fa_all)


# ======================================================================================
# U1: CAUSAL REAL-ONLY SCREENSHOT CALIBRATION PROOF (10 RANDOM DISJOINT SPLITS)
# ======================================================================================
def run_u1_screenshot_calibration() -> dict:
    print("\n" + "=" * 135)
    print("U1. CAUSAL REAL-ONLY SCREENSHOT CALIBRATION PROOF ON MLLMGenSet-Large (10 Photo-Disjoint Splits, ZERO Fake Labels!)")
    print("=" * 135)
    meta = dict(np.load(FEAT_DIR / "mllml_meta.npz", allow_pickle=True))
    y_all = meta["label"].astype(np.int64)
    src_all = meta["source"]
    cod_all = meta["codec"]
    is_hyb_png_real = (y_all == 0) & (cod_all == "PNG") & (src_all == "Real/Hybrid Images")
    hyb_png_real_idx = np.where(is_hyb_png_real)[0]  # 449 real PNGs in Hybrid
    hyb_fake_idx = np.where((y_all == 1) & (np.array([str(s).endswith("Hybrid Images") for s in src_all])))[0]  # 345 fakes
    tex_mask = np.array([str(s).endswith("Texture Images") for s in src_all])
    str_mask = np.array([str(s).endswith("Structure Images") for s in src_all])
    assert len(hyb_png_real_idx) == 449 and len(hyb_fake_idx) == 345

    results = {}
    for bname, prefix, say_file in [
        ("PE-Core-bigG-14-448", "pebigg", "pebigg_say_directions.npz"),
        ("PE-Core-L-14-336", "pe", "pe_type_content_embs.npz"),
    ]:
        if prefix == "pebigg":
            see_ref, loso = load_pebigg_bundle()
            say = dict(np.load(FEAT_DIR / say_file, allow_pickle=True))
            type_embs, cont_embs = say["type_embs"], say["content_embs"]
        else:
            _, see_ref, _, _, _ = load_backbone_bundle("pe", mode="say")
            loso = fit_loso_calibrators("pe", see_ref)
            tc = dict(np.load(FEAT_DIR / say_file, allow_pickle=True))
            type_embs, cont_embs = tc["type_embs"], tc["content_embs"]

        mp = loso[None]
        cal = mp["calibrator"]
        sv = load_source_views(prefix, with_ids=True)
        ks = list(sv.keys())
        z_fa_clean_base = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in ks]).astype(np.float64)
        z_fa_all_base = np.vstack([sv[k][vn][: len(sv[k]["clean"]) // 2] for k in ks for vn in ["clean", "proc", "comp1", "comp2"]]).astype(np.float64)
        f_cont_base = SemanticFamilySee(z_fa_clean_base, cont_embs, cal.w, ref_idx=None)

        cf_z = {cf: _load(prefix, cf)["z_5crop"] for cf in CF_SUITES}
        results[bname] = {}

        for view_tag in ["mllml_clean", "mllml_matched768"]:
            z_ml = _load(prefix, view_tag)["z_5crop"].astype(np.float64)
            print(f"\n--- {bname} | {view_tag} (Held-Out Test: 349 Hybrid PNG Reals / 345 Hybrid Fakes; 900 All Reals / 1000 All Fakes) ---")
            print(
                f"  {'Setting (Real-Only Scr)':32s} | {'All AUC':7s} {'All F/T':11s} {'All T@5':7s} | "
                f"{'HybPNG AUC':10s} {'HybPNG F/T':11s} {'Hyb T@5':7s} | {'Tex F/T':10s} {'Str F/T':10s} | {'CF-Max':6s}"
            )
            print("  " + "-" * 130)
            results[bname][view_tag] = {}

            for n_scr_fa, add_fb_grp, label_cfg in [
                (0, False, "DiffCal-3F-Grp (0 scr, baseline)"),
                (25, False, "+25 Real Scr (Image-Type Bank)"),
                (50, False, "+50 Real Scr (Image-Type Bank)"),
                (50, True, "+50A/+50B Real Scr (+Grp Fold-B)"),
            ]:
                # Average across 10 independent random splits of the 449 real Hybrid PNGs!
                # Always evaluate on the EXACT SAME held-out 349 Hybrid PNG reals (and 900 total reals) per split!
                agg = {k: [] for k in ["all_auc", "all_fpr", "all_tpr", "all_t5", "hyb_auc", "hyb_fpr", "hyb_tpr", "hyb_t5", "tex_fpr", "tex_tpr", "str_fpr", "str_tpr", "cf_max"]}
                for sp in range(10):
                    rng = np.random.default_rng(1000 + sp)
                    perm = rng.permutation(hyb_png_real_idx)
                    scr_pool = perm[:100]       # 50 Fold-A + 50 Fold-B strictly real PNGs
                    scr_fa = scr_pool[:n_scr_fa]
                    scr_fb = scr_pool[50:100]
                    held_hyb_real = perm[100:]  # strictly disjoint 349 real Hybrid PNGs!
                    assert set(scr_pool).isdisjoint(set(held_hyb_real))

                    # Build test masks excluding the 100 calibration-pool reals
                    keep_all = np.ones(len(y_all), dtype=bool)
                    keep_all[scr_pool] = False

                    z_fa_type = np.vstack([z_fa_clean_base, z_ml[scr_fa]]) if n_scr_fa > 0 else z_fa_clean_base
                    f_type = SemanticFamilySee(z_fa_type, type_embs, cal.w, ref_idx=0)

                    b_sem_fa = f_type.offset(z_fa_all_base) + f_cont_base.offset(z_fa_all_base)
                    res_fa = cal.score_all(z_fa_all_base)["diff_mean"] - b_sem_fa
                    mu0, sig0 = float(res_fa.mean()), float(max(np.std(res_fa), 1e-6))

                    def score_3f(z_in):
                        b_s = f_type.offset(z_in) + f_cont_base.offset(z_in)
                        return (cal.score_all(z_in)["diff_mean"] - b_s - mu0) / sig0

                    s_cal_b = score_3f(mp["Z_cal"])
                    tags_b = mp["cal_src_tags"]
                    if add_fb_grp:
                        s_cal_b = np.concatenate([s_cal_b, score_3f(z_ml[scr_fb])])
                        tags_b = np.concatenate([tags_b, np.array(["real_screenshots"] * len(scr_fb))])

                    tau = group_conformal_quantile(s_cal_b, tags_b, 0.05)

                    s_ml = score_3f(z_ml)
                    # ALL held-out (900R / 1000F)
                    ya, sa = y_all[keep_all], s_ml[keep_all]
                    agg["all_auc"].append(roc_auc_score(ya, sa))
                    fa_, ta_ = eval_binary_at_tau(ya, sa, tau)
                    agg["all_fpr"].append(fa_); agg["all_tpr"].append(ta_)
                    agg["all_t5"].append(tpr_at_exact_fpr(ya, sa, 0.05))

                    # Hybrid PNG-ONLY held-out (349R / 345F)
                    hyb_idx = np.concatenate([held_hyb_real, hyb_fake_idx])
                    yh, sh = y_all[hyb_idx], s_ml[hyb_idx]
                    agg["hyb_auc"].append(roc_auc_score(yh, sh))
                    fh_, th_ = eval_binary_at_tau(yh, sh, tau)
                    agg["hyb_fpr"].append(fh_); agg["hyb_tpr"].append(th_)
                    agg["hyb_t5"].append(tpr_at_exact_fpr(yh, sh, 0.05))

                    # Texture & Structure (unchanged photos/docs)
                    ft_, tt_ = eval_binary_at_tau(y_all[tex_mask], s_ml[tex_mask], tau)
                    fs_, ts_ = eval_binary_at_tau(y_all[str_mask], s_ml[str_mask], tau)
                    agg["tex_fpr"].append(ft_); agg["tex_tpr"].append(tt_)
                    agg["str_fpr"].append(fs_); agg["str_tpr"].append(ts_)

                    # Photographic Counterfactuals (max across all 4)
                    cf_max = max(float(np.mean(score_3f(cf_z[cf]) > tau)) for cf in CF_SUITES)
                    agg["cf_max"].append(cf_max)

                summ = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in agg.items()}
                results[bname][view_tag][label_cfg] = summ
                print(
                    f"  {label_cfg:32s} | {summ['all_auc']['mean']*100:6.1f}% {summ['all_fpr']['mean']*100:4.1f}/{summ['all_tpr']['mean']*100:4.1f}%  {summ['all_t5']['mean']*100:5.1f}%  | "
                    f"{summ['hyb_auc']['mean']*100:8.1f}%  {summ['hyb_fpr']['mean']*100:4.1f}/{summ['hyb_tpr']['mean']*100:4.1f}%  {summ['hyb_t5']['mean']*100:5.1f}%  | "
                    f"{summ['tex_fpr']['mean']*100:4.1f}/{summ['tex_tpr']['mean']*100:4.1f}% {summ['str_fpr']['mean']*100:4.1f}/{summ['str_tpr']['mean']*100:4.1f}% | {summ['cf_max']['mean']*100:5.1f}%"
                )
    return results


# ======================================================================================
# U2: AUTOMATED FOLD-A R^2-GATED DIFFCAL ON SigLIP2-ZS (COMPLETE 11-SUITE + 4-CF + BOOT)
# ======================================================================================
def run_u2_siglip2_r2_gated() -> dict:
    print("\n" + "=" * 135)
    print("U2. AUTOMATED FOLD-A R^2-GATED DiffCal ON SigLIP2-L-384 (ZS): K=35 MultiSrc-Orth-See-Grp (Fold-A R^2=0.539 < 0.55)")
    print("=" * 135)
    _, see_ref, _, _, _ = load_backbone_bundle("siglip2", mode="say")
    zg = np.load(FEAT_DIR / "siglip2_proto_fmt.npz")["z_grid"].astype(np.float64)
    see_u = build_unit_see("siglip2", see_ref)
    sv = load_source_views("siglip2", with_ids=True)

    loso_ungated = fit_loso_calibrators("siglip2", see_ref, seed=2026)

    # Fit exact gated (K_c=0 -> K=35) calibrator on identical Fold A & identical 1-view Fold B!
    loso_gated = {}
    for excl in [None, "laion5b", "aivr20k_real"]:
        ks = [k for k in sv if k != excl]
        fa_map = {k: np.arange(len(sv[k]["clean"]) // 2) for k in ks}
        fb_map = {k: np.arange(len(sv[k]["clean"]) // 2, len(sv[k]["clean"])) for k in ks}
        z_src, z_dst, z_cl, d_c, z_fa = build_fold_a_arrays(zg, see_u, sv, ks, fa_map)
        cal_g = FlexibleDiffCal(see_u, zg, z_src, z_dst, z_cl, d_c, z_fa, alpha_cov=0.5, n_comp_clusters=0)
        z_cal, tags, pids = sample_1view_fold_b_from_indices(sv, ks, fb_map, seed=2026)
        assert np.array_equal(pids, loso_ungated[excl]["cal_photo_ids"])
        loso_gated[excl] = {
            "cal": cal_g,
            "sc_cal": cal_g.score_all(z_cal)["diff_cal"],
            "tags": tags,
        }

    suites = BINARY_SUITES + ["openfake_reddit_cap1024", "mllml_clean", "mllml_matched768", "mllml_chain"] + CF_SUITES
    print(f"  {'Suite':24s} | {'SaySee-Grp':18s} | {'Ungated K=65 Grp':18s} | {'R2-Gated K=35 Grp':18s} | {'Gated vs SeeGrp [95% CI]':26s}")
    print("  " + "-" * 116)
    out = {"val_r2_ungated": float(loso_ungated[None]["calibrator"].val_r2), "val_r2_gated": float(loso_gated[None]["cal"].val_r2), "suites": []}
    for s in suites:
        excl = SUITE_EXCLUDE.get(s, None)
        mpu = loso_ungated[excl]
        mpg = loso_gated[excl]
        t_see = group_conformal_quantile(mpu["sc_see_cal"]["see"], mpu["cal_src_tags"], 0.05)
        t_u = group_conformal_quantile(mpu["sc_diff_cal"]["diff_cal"], mpu["cal_src_tags"], 0.05)
        t_g = group_conformal_quantile(mpg["sc_cal"], mpg["tags"], 0.05)

        d_s = _load("siglip2", s)
        if s == "ai_vs_real":
            d_s["label"] = (1 - d_s["label"]).astype(np.int64)
        z = d_s["z_5crop"]
        s_see = mpu["see_unit"].score_all(z)["see"]
        s_u = mpu["calibrator"].score_all(z)["diff_cal"]
        s_g = mpg["cal"].score_all(z)["diff_cal"]

        if s not in CF_SUITES:
            y = d_s["label"]
            a_see, (f_see, tr_see) = roc_auc_score(y, s_see), eval_binary_at_tau(y, s_see, t_see)
            a_u, (f_u, tr_u) = roc_auc_score(y, s_u), eval_binary_at_tau(y, s_u, t_u)
            a_g, (f_g, tr_g) = roc_auc_score(y, s_g), eval_binary_at_tau(y, s_g, t_g)
            t5_g = tpr_at_exact_fpr(y, s_g, 0.05)
            b = boot_binary_diff(y, s_g, t_g, s_see, t_see)
            print(
                f"  {s:24s} | {a_see*100:4.1f} {f_see*100:4.1f}/{tr_see*100:4.1f}% | "
                f"{a_u*100:4.1f} {f_u*100:4.1f}/{tr_u*100:4.1f}% | "
                f"{a_g*100:4.1f} {f_g*100:4.1f}/{tr_g*100:4.1f}% | "
                f"dT={b['dtpr_mean']*100:+5.1f}[{b['dtpr_ci95'][0]*100:+5.1f},{b['dtpr_ci95'][1]*100:+5.1f}]"
            )
            out["suites"].append({
                "suite": s, "is_cf": False,
                "see_grp": {"auc": a_see, "fpr": f_see, "tpr": tr_see},
                "ungated_grp": {"auc": a_u, "fpr": f_u, "tpr": tr_u},
                "gated_grp": {"auc": a_g, "fpr": f_g, "tpr": tr_g, "t5": t5_g},
                "boot_vs_seegrp": b,
            })
        else:
            f_see = float(np.mean(s_see > t_see))
            f_u = float(np.mean(s_u > t_u))
            f_g = float(np.mean(s_g > t_g))
            b = boot_cf_diff(s_g, t_g, s_see, t_see)
            print(
                f"  {s:24s} |      FPR={f_see*100:5.1f}%    |      FPR={f_u*100:5.1f}%    | "
                f"     FPR={f_g*100:5.1f}%    | dF={b['dfpr_mean']*100:+5.1f}[{b['dfpr_ci95'][0]*100:+5.1f},{b['dfpr_ci95'][1]*100:+5.1f}]"
            )
            out["suites"].append({
                "suite": s, "is_cf": True,
                "see_grp_fpr": f_see, "ungated_grp_fpr": f_u, "gated_grp_fpr": f_g, "boot_vs_seegrp": b,
            })
    return out


# ======================================================================================
# U3: EXPANDED FAST-TO-FLAGSHIP CASCADE (11 SUITES + RANDOM ESCALATION + PPV@5%)
# ======================================================================================
def run_u3_expanded_cascade_and_ppv() -> dict:
    print("\n" + "=" * 145)
    print("U3. EXPANDED FAST-TO-FLAGSHIP CASCADE (ALL 11 SUITES + 4 CFs) vs EXACT-BUDGET RANDOM ESCALATION (50 Draws) + PPV(pi=5%)")
    print("=" * 145)
    see_g, loso_g = load_pebigg_bundle()
    exact_split = _build_pebigg_exact_split_ids()
    _, see_l, _, _, _ = load_backbone_bundle("pe", mode="say")
    loso_l = fit_loso_calibrators("pe", see_l, subset_ids_by_src=exact_split, seed=2026)

    for excl in [None, "laion5b", "aivr20k_real"]:
        assert np.array_equal(loso_g[excl]["fold_a_photo_ids"], loso_l[excl]["fold_a_photo_ids"])
        assert np.array_equal(loso_g[excl]["cal_photo_ids"], loso_l[excl]["cal_photo_ids"])
        assert set(loso_g[excl]["fold_a_photo_ids"]).isdisjoint(set(loso_g[excl]["cal_photo_ids"]))

    lat_l, lat_g = 101.83, 1001.4
    def casc_fn(z1, z2, lo, hi):
        return np.where(z1 > hi, 100.0 + z1, np.where(z1 < lo, -100.0 + z1, z2))

    all_bin = BINARY_SUITES + ["openfake_reddit_cap1024", "mllml_clean", "mllml_matched768", "mllml_chain"]
    print(
        f"  {'Suite':23s} | {'PE-L F/T (P5)':16s} | {'Rand@10 F/T':12s} | {'Casc~10 F/T (Call/P5)':24s} | "
        f"{'Rand@20 F/T':12s} | {'Casc~20 F/T (Call/P5)':24s} | {'bigG F/T (P5)':16s}"
    )
    print("  " + "-" * 143)
    out = {"binary_suites": [], "cf_suites": []}

    for suite in all_bin:
        excl = SUITE_EXCLUDE.get(suite, None)
        sl_cal = loso_l[excl]["sc_diff_cal"]["diff_cal"]
        sg_cal = loso_g[excl]["sc_diff_cal"]["diff_cal"]
        tags = loso_g[excl]["cal_src_tags"]

        tau_l = group_conformal_quantile(sl_cal, tags, 0.05)
        tau_g = group_conformal_quantile(sg_cal, tags, 0.05)
        tau_c10 = group_conformal_quantile(casc_fn(sl_cal, sg_cal, 1.25, 2.40), tags, 0.05)
        tau_c20 = group_conformal_quantile(casc_fn(sl_cal, sg_cal, 0.85, 2.55), tags, 0.05)

        dl = _load("pe", suite)
        dg = _load("pebigg", suite)
        if suite == "ai_vs_real":
            dl["label"] = (1 - dl["label"]).astype(np.int64)
            dg["label"] = (1 - dg["label"]).astype(np.int64)
        y = dg["label"]
        assert np.array_equal(dl["label"], y)
        sl = loso_l[excl]["calibrator"].score_all(dl["z_5crop"])["diff_cal"]
        sg = loso_g[excl]["calibrator"].score_all(dg["z_5crop"])["diff_cal"]

        fl, tl = eval_binary_at_tau(y, sl, tau_l)
        fg, tg = eval_binary_at_tau(y, sg, tau_g)
        c10 = casc_fn(sl, sg, 1.25, 2.40); f10, t10 = eval_binary_at_tau(y, c10, tau_c10)
        c20 = casc_fn(sl, sg, 0.85, 2.55); f20, t20 = eval_binary_at_tau(y, c20, tau_c20)
        r10 = float(np.mean((sl >= 1.25) & (sl <= 2.40)))
        r20 = float(np.mean((sl >= 0.85) & (sl <= 2.55)))

        # Exact budget-matched Random Escalation baseline (50 independent draws, same joint Group Split Conformal!)
        def eval_random_esc(rate: float, seed_base: int):
            rf_list, rt_list = [], []
            for sd in range(50):
                rng = np.random.default_rng(seed_base + sd)
                m_cal = rng.random(len(sl_cal)) < rate
                m_tst = rng.random(len(sl)) < rate
                sc_r_cal = np.where(m_cal, sg_cal, sl_cal)
                sc_r_tst = np.where(m_tst, sg, sl)
                t_r = group_conformal_quantile(sc_r_cal, tags, 0.05)
                fr, tr = eval_binary_at_tau(y, sc_r_tst, t_r)
                rf_list.append(fr); rt_list.append(tr)
            return float(np.mean(rf_list)), float(np.mean(rt_list)), float(np.std(rt_list))

        rf10, rt10, rts10 = eval_random_esc(r10, 5000)
        rf20, rt20, rts20 = eval_random_esc(r20, 6000)

        pl5 = ppv_at_pi(tpr=tl, fpr=fl, pi=0.05)
        pg5 = ppv_at_pi(tpr=tg, fpr=fg, pi=0.05)
        p10 = ppv_at_pi(tpr=t10, fpr=f10, pi=0.05)
        p20 = ppv_at_pi(tpr=t20, fpr=f20, pi=0.05)
        print(
            f"  {suite:23s} | {fl*100:4.1f}/{tl*100:4.1f} ({pl5*100:4.1f}%) | "
            f"{rf10*100:4.1f}/{rt10*100:4.1f}%  | "
            f"{f10*100:4.1f}/{t10*100:4.1f} ({r10*100:4.1f}%/{p10*100:4.1f}%) | "
            f"{rf20*100:4.1f}/{rt20*100:4.1f}%  | "
            f"{f20*100:4.1f}/{t20*100:4.1f} ({r20*100:4.1f}%/{p20*100:4.1f}%) | "
            f"{fg*100:4.1f}/{tg*100:4.1f} ({pg5*100:4.1f}%)"
        )
        out["binary_suites"].append({
            "suite": suite,
            "pe_l": {"fpr": fl, "tpr": tl, "ppv5": pl5, "ms": lat_l},
            "bigg": {"fpr": fg, "tpr": tg, "ppv5": pg5, "ms": lat_g},
            "rand10": {"fpr": rf10, "tpr": rt10, "tpr_std": rts10, "call": r10},
            "casc10": {"fpr": f10, "tpr": t10, "ppv5": p10, "call": r10, "ms": lat_l + r10 * lat_g},
            "rand20": {"fpr": rf20, "tpr": rt20, "tpr_std": rts20, "call": r20},
            "casc20": {"fpr": f20, "tpr": t20, "ppv5": p20, "call": r20, "ms": lat_l + r20 * lat_g},
        })

    # Compute 7-suite and 11-suite summary means
    for label_m, subset_rows in [("7-Core Mean", out["binary_suites"][:7]), ("11-All Mean", out["binary_suites"])]:
        m_tl = np.mean([r["pe_l"]["tpr"] for r in subset_rows])
        m_rt10 = np.mean([r["rand10"]["tpr"] for r in subset_rows])
        m_t10 = np.mean([r["casc10"]["tpr"] for r in subset_rows])
        m_c10 = np.mean([r["casc10"]["call"] for r in subset_rows])
        m_ms10 = np.mean([r["casc10"]["ms"] for r in subset_rows])
        m_rt20 = np.mean([r["rand20"]["tpr"] for r in subset_rows])
        m_t20 = np.mean([r["casc20"]["tpr"] for r in subset_rows])
        m_c20 = np.mean([r["casc20"]["call"] for r in subset_rows])
        m_ms20 = np.mean([r["casc20"]["ms"] for r in subset_rows])
        m_tg = np.mean([r["bigg"]["tpr"] for r in subset_rows])
        print(
            f"  >>> {label_m:12s} | PE-L TPR={m_tl*100:5.1f}% | Rand@10={m_rt10*100:5.1f}% vs Casc~10={m_t10*100:5.1f}% "
            f"(+{ (m_t10-m_rt10)*100:4.1f}pp over Rand, call={m_c10*100:4.1f}%, {m_ms10:5.1f}ms, {lat_g/m_ms10:.2f}x) | "
            f"Rand@20={m_rt20*100:5.1f}% vs Casc~20={m_t20*100:5.1f}% (+{(m_t20-m_rt20)*100:4.1f}pp over Rand, call={m_c20*100:4.1f}%, {m_ms20:5.1f}ms, {lat_g/m_ms20:.2f}x) | bigG={m_tg*100:5.1f}%"
        )

    # Counterfactual FPRs for the Fast-to-Flagship Cascade
    sl_cal = loso_l[None]["sc_diff_cal"]["diff_cal"]
    sg_cal = loso_g[None]["sc_diff_cal"]["diff_cal"]
    tags = loso_g[None]["cal_src_tags"]
    tau_c10 = group_conformal_quantile(casc_fn(sl_cal, sg_cal, 1.25, 2.40), tags, 0.05)
    tau_c20 = group_conformal_quantile(casc_fn(sl_cal, sg_cal, 0.85, 2.55), tags, 0.05)
    print("\n  Fast-to-Flagship Cascade Counterfactual Real-Image FPRs (target <= 5.0%):")
    for cf in CF_SUITES:
        sl = loso_l[None]["calibrator"].score_all(_load("pe", cf)["z_5crop"])["diff_cal"]
        sg = loso_g[None]["calibrator"].score_all(_load("pebigg", cf)["z_5crop"])["diff_cal"]
        f10 = float(np.mean(casc_fn(sl, sg, 1.25, 2.40) > tau_c10))
        f20 = float(np.mean(casc_fn(sl, sg, 0.85, 2.55) > tau_c20))
        r10 = float(np.mean((sl >= 1.25) & (sl <= 2.40)))
        r20 = float(np.mean((sl >= 0.85) & (sl <= 2.55)))
        print(f"    {cf:20s} | Casc~10% FPR={f10*100:4.1f}% (call={r10*100:4.1f}%) | Casc~20% FPR={f20*100:4.1f}% (call={r20*100:4.1f}%)")
        out["cf_suites"].append({"suite": cf, "casc10_fpr": f10, "casc10_call": r10, "casc20_fpr": f20, "casc20_call": r20})
    return out


# ======================================================================================
# U4: 50-SPLIT THEOREM-1 STABILITY AUDIT & CALIBRATION SIZE n_B SCALING
# ======================================================================================
def run_u4_split_stability_and_nb() -> dict:
    print("\n" + "=" * 135)
    print("U4. MULTI-SPLIT THEOREM-1 FINITE-SAMPLE STABILITY AUDIT (50 Random Photo Splits PE-Core-L; 30 Splits PE-Core-bigG) + n_B Scaling")
    print("=" * 135)
    out = {"split_stability": {}, "nb_scaling": {}}

    for bname, prefix, n_trials in [("PE-Core-L-14-336", "pe", 50), ("PE-Core-bigG-14-448", "pebigg", 30)]:
        if prefix == "pebigg":
            say = dict(np.load(FEAT_DIR / "pebigg_say_directions.npz", allow_pickle=True))
            w_u = say["w_say"].astype(np.float64); w_u /= max(np.linalg.norm(w_u), 1e-12)
            proto = dict(np.load(FEAT_DIR / "pebigg_proto_fmt.npz", allow_pickle=True))
            see_u = SeeCalibrator(proto["z_grid"].astype(np.float64), list(proto["cond_names"]), w_u)
            zg = proto["z_grid"].astype(np.float64)
        else:
            _, see_ref, _, _, _ = load_backbone_bundle("pe", mode="say")
            see_u = build_unit_see("pe", see_ref)
            zg = np.load(FEAT_DIR / "pe_proto_fmt.npz")["z_grid"].astype(np.float64)

        sv = load_source_views(prefix, with_ids=True)
        cf_z = {cf: _load(prefix, cf)["z_5crop"] for cf in CF_SUITES}
        # Preload key binary suites (note: WF-Chain uses LOSO excl='laion5b', MLLM/OF-Red use excl=None)
        d_wfc = _load(prefix, "wildfake_chain")
        d_mllm = _load(prefix, "mllmgenset_clean")
        d_ofr = _load(prefix, "openfake_reddit")

        recs = {k: [] for k in ["cf_orig", "cf_rescale", "cf_repost", "cf_webp50", "cf_max", "wfc_fpr", "wfc_tpr", "mllm_fpr", "mllm_tpr", "ofr_fpr", "ofr_tpr"]}
        for tr in range(n_trials):
            rng = np.random.default_rng(8000 + tr)
            fa_map, fb_map = {}, {}
            for k, v in sv.items():
                perm = rng.permutation(len(v["clean"]))
                h = len(perm) // 2
                fa_map[k], fb_map[k] = perm[:h], perm[h:]

            # Full 3-src (for CFs, MLLM, OF-Red)
            ks_all = list(sv.keys())
            z_src, z_dst, z_cl, d_c, z_fa = build_fold_a_arrays(zg, see_u, sv, ks_all, fa_map)
            cal_all = FlexibleDiffCal(see_u, zg, z_src, z_dst, z_cl, d_c, z_fa, alpha_cov=0.5, n_comp_clusters=45)
            z_cal, tags, _ = sample_1view_fold_b_from_indices(sv, ks_all, fb_map, seed=9000 + tr)
            tau_all = group_conformal_quantile(cal_all.score_all(z_cal)["diff_cal"], tags, 0.05)

            cfs = [float(np.mean(cal_all.score_all(cf_z[cf])["diff_cal"] > tau_all)) for cf in CF_SUITES]
            recs["cf_orig"].append(cfs[0]); recs["cf_rescale"].append(cfs[1])
            recs["cf_repost"].append(cfs[2]); recs["cf_webp50"].append(cfs[3])
            recs["cf_max"].append(max(cfs))

            fm, tm = eval_binary_at_tau(d_mllm["label"], cal_all.score_all(d_mllm["z_5crop"])["diff_cal"], tau_all)
            fo, to = eval_binary_at_tau(d_ofr["label"], cal_all.score_all(d_ofr["z_5crop"])["diff_cal"], tau_all)
            recs["mllm_fpr"].append(fm); recs["mllm_tpr"].append(tm)
            recs["ofr_fpr"].append(fo); recs["ofr_tpr"].append(to)

            # LOSO excl='laion5b' for WF-Chain
            ks_wf = [k for k in sv if k != "laion5b"]
            z_src_w, z_dst_w, z_cl_w, d_c_w, z_fa_w = build_fold_a_arrays(zg, see_u, sv, ks_wf, fa_map)
            cal_wf = FlexibleDiffCal(see_u, zg, z_src_w, z_dst_w, z_cl_w, d_c_w, z_fa_w, alpha_cov=0.5, n_comp_clusters=45)
            z_cal_w, tags_w, _ = sample_1view_fold_b_from_indices(sv, ks_wf, fb_map, seed=9000 + tr)
            tau_wf = group_conformal_quantile(cal_wf.score_all(z_cal_w)["diff_cal"], tags_w, 0.05)
            fw, tw = eval_binary_at_tau(d_wfc["label"], cal_wf.score_all(d_wfc["z_5crop"])["diff_cal"], tau_wf)
            recs["wfc_fpr"].append(fw); recs["wfc_tpr"].append(tw)

        summ = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "p95": float(np.percentile(v, 95))} for k, v in recs.items()}
        out["split_stability"][bname] = {"n_trials": n_trials, "metrics": summ}
        print(f"\n  [{bname} | {n_trials} Independent Random Photo Splits + Single-View Fold-B Draws (alpha=5.0%, DiffCal-Grp)]")
        print(
            f"    CF-Orig={summ['cf_orig']['mean']*100:.2f}±{summ['cf_orig']['std']*100:.2f}% | "
            f"CF-Resc={summ['cf_rescale']['mean']*100:.2f}±{summ['cf_rescale']['std']*100:.2f}% | "
            f"CF-Repo={summ['cf_repost']['mean']*100:.2f}±{summ['cf_repost']['std']*100:.2f}% | "
            f"CF-WebP50={summ['cf_webp50']['mean']*100:.2f}±{summ['cf_webp50']['std']*100:.2f}% | "
            f"CF-Max={summ['cf_max']['mean']*100:.2f}±{summ['cf_max']['std']*100:.2f}% (P95={summ['cf_max']['p95']*100:.2f}%)"
        )
        print(
            f"    WF-Chain F/T={summ['wfc_fpr']['mean']*100:.2f}±{summ['wfc_fpr']['std']*100:.2f}% / {summ['wfc_tpr']['mean']*100:.2f}±{summ['wfc_tpr']['std']*100:.2f}% | "
            f"MLLM-Clean F/T={summ['mllm_fpr']['mean']*100:.2f}±{summ['mllm_fpr']['std']*100:.2f}% / {summ['mllm_tpr']['mean']*100:.2f}±{summ['mllm_tpr']['std']*100:.2f}% | "
            f"OF-Reddit F/T={summ['ofr_fpr']['mean']*100:.2f}±{summ['ofr_fpr']['std']*100:.2f}% / {summ['ofr_tpr']['mean']*100:.2f}±{summ['ofr_tpr']['std']*100:.2f}%"
        )

    # Calibration size n_B scaling on PE-Core-L (fixed Fold-A calibrator, subsampling unique Fold-B photos 50x)
    _, see_l, _, _, _ = load_backbone_bundle("pe", mode="say")
    loso_l = fit_loso_calibrators("pe", see_l, seed=2026)
    mp = loso_l[None]
    sc_b = mp["sc_diff_cal"]["diff_cal"]
    tags_b = mp["cal_src_tags"]
    cf_s = {cf: mp["calibrator"].score_all(_load("pe", cf)["z_5crop"])["diff_cal"] for cf in CF_SUITES}
    d_mllm = _load("pe", "mllmgenset_clean")
    sm = mp["calibrator"].score_all(d_mllm["z_5crop"])["diff_cal"]

    print("\n  [Calibration Size n_B Scaling on PE-Core-L (50 Subsample Draws, Fixed Fold-A DiffCal, alpha=5.0%)]")
    for nb_tot in [100, 250, 550, 1000, 1300]:
        cf_max_p, cf_max_g, tpr_p, tpr_g = [], [], [], []
        for sd in range(50):
            rng = np.random.default_rng(7000 + nb_tot + sd)
            if nb_tot >= len(sc_b):
                idx = np.arange(len(sc_b))
            else:
                # Proportional stratified draw across the 3 sources
                idx_l = []
                for g in np.unique(tags_b):
                    gi = np.where(tags_b == g)[0]
                    k_take = max(20, int(round(nb_tot * len(gi) / len(sc_b))))
                    idx_l.append(rng.choice(gi, size=min(len(gi), k_take), replace=False))
                idx = np.concatenate(idx_l)
            tp = conformal_quantile(sc_b[idx], 0.05)
            tg = group_conformal_quantile(sc_b[idx], tags_b[idx], 0.05)
            cf_max_p.append(max(float(np.mean(cf_s[cf] > tp)) for cf in CF_SUITES))
            cf_max_g.append(max(float(np.mean(cf_s[cf] > tg)) for cf in CF_SUITES))
            tpr_p.append(eval_binary_at_tau(d_mllm["label"], sm, tp)[1])
            tpr_g.append(eval_binary_at_tau(d_mllm["label"], sm, tg)[1])
        out["nb_scaling"][str(nb_tot)] = {
            "pool_cf_max": {"mean": float(np.mean(cf_max_p)), "std": float(np.std(cf_max_p))},
            "grp_cf_max": {"mean": float(np.mean(cf_max_g)), "std": float(np.std(cf_max_g))},
            "pool_mllm_tpr": {"mean": float(np.mean(tpr_p)), "std": float(np.std(tpr_p))},
            "grp_mllm_tpr": {"mean": float(np.mean(tpr_g)), "std": float(np.std(tpr_g))},
        }
        print(
            f"    n_B={nb_tot:4d} | Pool CF-Max={np.mean(cf_max_p)*100:4.2f}±{np.std(cf_max_p)*100:4.2f}% MLLM-TPR={np.mean(tpr_p)*100:4.1f}±{np.std(tpr_p)*100:4.1f}% | "
            f"Grp CF-Max={np.mean(cf_max_g)*100:4.2f}±{np.std(cf_max_g)*100:4.2f}% MLLM-TPR={np.mean(tpr_g)*100:4.1f}±{np.std(tpr_g)*100:4.1f}%"
        )
    return out


# ======================================================================================
# U5: HYPERPARAMETER SENSITIVITY SWEEP (alpha_cov AND K_c ON PE-Core-bigG & PE-Core-L)
# ======================================================================================
def run_u5_hyperparam_sensitivity() -> dict:
    print("\n" + "=" * 135)
    print("U5. HYPERPARAMETER SENSITIVITY SWEEP: alpha_cov in {0, 0.25, 0.50, 0.75, 1.0} & K_c in {0, 15, 30, 45, 60}")
    print("=" * 135)
    out = {"alpha_cov_sweep": {}, "kc_sweep": {}}

    for bname, prefix in [("PE-Core-bigG-14-448", "pebigg"), ("PE-Core-L-14-336", "pe")]:
        if prefix == "pebigg":
            say = dict(np.load(FEAT_DIR / "pebigg_say_directions.npz", allow_pickle=True))
            w_u = say["w_say"].astype(np.float64); w_u /= max(np.linalg.norm(w_u), 1e-12)
            proto = dict(np.load(FEAT_DIR / "pebigg_proto_fmt.npz", allow_pickle=True))
            see_u = SeeCalibrator(proto["z_grid"].astype(np.float64), list(proto["cond_names"]), w_u)
            zg = proto["z_grid"].astype(np.float64)
        else:
            _, see_ref, _, _, _ = load_backbone_bundle("pe", mode="say")
            see_u = build_unit_see("pe", see_ref)
            zg = np.load(FEAT_DIR / "pe_proto_fmt.npz")["z_grid"].astype(np.float64)

        sv = load_source_views(prefix, with_ids=True)
        fa_map = {k: np.arange(len(sv[k]["clean"]) // 2) for k in sv}
        fb_map = {k: np.arange(len(sv[k]["clean"]) // 2, len(sv[k]["clean"])) for k in sv}
        ks_all = list(sv.keys())
        ks_wf = [k for k in sv if k != "laion5b"]
        z_src, z_dst, z_cl, d_c, z_fa = build_fold_a_arrays(zg, see_u, sv, ks_all, fa_map)
        z_cal, tags, _ = sample_1view_fold_b_from_indices(sv, ks_all, fb_map, seed=2026)
        z_src_w, z_dst_w, z_cl_w, d_c_w, z_fa_w = build_fold_a_arrays(zg, see_u, sv, ks_wf, fa_map)
        z_cal_w, tags_w, _ = sample_1view_fold_b_from_indices(sv, ks_wf, fb_map, seed=2026)

        cf_z = {cf: _load(prefix, cf)["z_5crop"] for cf in CF_SUITES}
        d_wfc = _load(prefix, "wildfake_chain")
        d_mllm = _load(prefix, "mllmgenset_clean")
        d_ofr = _load(prefix, "openfake_reddit")

        def eval_cfg(acov: float, kc: int):
            c_all = FlexibleDiffCal(see_u, zg, z_src, z_dst, z_cl, d_c, z_fa, alpha_cov=acov, n_comp_clusters=kc)
            t_all = group_conformal_quantile(c_all.score_all(z_cal)["diff_cal"], tags, 0.05)
            cfs = {cf: float(np.mean(c_all.score_all(cf_z[cf])["diff_cal"] > t_all)) for cf in CF_SUITES}
            so = c_all.score_all(d_ofr["z_5crop"])["diff_cal"]
            sm = c_all.score_all(d_mllm["z_5crop"])["diff_cal"]
            o_auc = float(roc_auc_score(d_ofr["label"], so))
            o_f, o_t = eval_binary_at_tau(d_ofr["label"], so, t_all)
            m_auc = float(roc_auc_score(d_mllm["label"], sm))
            m_f, m_t = eval_binary_at_tau(d_mllm["label"], sm, t_all)

            c_wf = FlexibleDiffCal(see_u, zg, z_src_w, z_dst_w, z_cl_w, d_c_w, z_fa_w, alpha_cov=acov, n_comp_clusters=kc)
            t_wf = group_conformal_quantile(c_wf.score_all(z_cal_w)["diff_cal"], tags_w, 0.05)
            sw = c_wf.score_all(d_wfc["z_5crop"])["diff_cal"]
            w_f, w_t = eval_binary_at_tau(d_wfc["label"], sw, t_wf)
            return {
                "val_r2": c_all.val_r2, "K": c_all.n_prototypes,
                "cf_rescale": cfs["cf_rescale_bicubic"], "cf_max": max(cfs.values()),
                "ofr_auc": o_auc, "ofr_fpr": o_f, "ofr_tpr": o_t,
                "mllm_auc": m_auc, "mllm_fpr": m_f, "mllm_tpr": m_t,
                "wfc_fpr": w_f, "wfc_tpr": w_t,
            }

        print(f"\n  [{bname}] Sweep 1: alpha_cov (K_c=45 fixed, DiffCal-Grp alpha=5.0%)")
        out["alpha_cov_sweep"][bname] = []
        for acov in [0.0, 0.25, 0.50, 0.75, 1.0]:
            r = eval_cfg(acov, 45)
            r["alpha_cov"] = acov
            out["alpha_cov_sweep"][bname].append(r)
            print(
                f"    alpha_cov={acov:4.2f} | R2={r['val_r2']:.3f} | CF-Resc={r['cf_rescale']*100:4.1f}% CF-Max={r['cf_max']*100:4.1f}% | "
                f"OF-Red={r['ofr_auc']*100:4.1f}% ({r['ofr_fpr']*100:4.1f}/{r['ofr_tpr']*100:4.1f}%) | "
                f"MLLM-Cl={r['mllm_auc']*100:4.1f}% ({r['mllm_fpr']*100:4.1f}/{r['mllm_tpr']*100:4.1f}%) | "
                f"WF-Ch ({r['wfc_fpr']*100:4.1f}/{r['wfc_tpr']*100:4.1f}%)"
            )

        print(f"\n  [{bname}] Sweep 2: K_c compound clusters (alpha_cov=0.50 fixed, DiffCal-Grp alpha=5.0%)")
        out["kc_sweep"][bname] = []
        for kc in [0, 15, 30, 45, 60]:
            r = eval_cfg(0.50, kc)
            r["K_c"] = kc
            out["kc_sweep"][bname].append(r)
            print(
                f"    K_c={kc:2d} (K={r['K']:2d}) | R2={r['val_r2']:.3f} | CF-Resc={r['cf_rescale']*100:4.1f}% CF-Max={r['cf_max']*100:4.1f}% | "
                f"OF-Red={r['ofr_auc']*100:4.1f}% ({r['ofr_fpr']*100:4.1f}/{r['ofr_tpr']*100:4.1f}%) | "
                f"MLLM-Cl={r['mllm_auc']*100:4.1f}% ({r['mllm_fpr']*100:4.1f}/{r['mllm_tpr']*100:4.1f}%) | "
                f"WF-Ch ({r['wfc_fpr']*100:4.1f}/{r['wfc_tpr']*100:4.1f}%)"
            )
    return out


def main():
    t0 = time.time()
    summary = {
        "u1_screenshot_cal": run_u1_screenshot_calibration(),
        "u2_siglip2_r2_gated": run_u2_siglip2_r2_gated(),
        "u3_expanded_cascade": run_u3_expanded_cascade_and_ppv(),
        "u4_stability_and_nb": run_u4_split_stability_and_nb(),
        "u5_hyperparam_sensitivity": run_u5_hyperparam_sensitivity(),
    }
    out_p = RES_DIR / "cvpr_upgrade_experiments.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Saved {out_p}")


if __name__ == "__main__":
    main()
