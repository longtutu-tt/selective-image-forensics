"""
U1-B: Genuine Real-Only Non-Photographic Image-Type Prototype (Strictly w-Orthogonal GDA, ZERO Fakes, 10 Photo-Disjoint Splits).
Instead of zero-shot text pseudo-labeling (which misclassifies 29/50 Hybrid PNGs as 'photograph' in PE-Core-bigG),
directly adds the genuine unlabeled real Hybrid PNGs (n_scr in {25, 50}) as an explicit real-only Image-Type prototype
alongside Fold-A authentic photographs, strictly orthogonal to w (Omega_perp w = 0).
"""

from __future__ import annotations
import json
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
from scipy.special import softmax
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from run_kill_tests import _load, eval_binary_at_tau as _eb, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle, CF_SUITES
from eval_step1_continuous_cal import fit_loso_calibrators, load_source_views, group_conformal_quantile, tpr_at_exact_fpr
from eval_step2_pebigg_and_mllm import load_pebigg_bundle


def ft(y, s, tau):
    d = _eb(y, s, tau)
    return float(d["fpr"]), float(d["tpr"])


class OrthTwoTypeCal:
    """Strictly w-orthogonal real-only Image-Type GDA: Authentic Photos (ref=0) vs Genuine Real Screenshots/Web-PNGs."""

    def __init__(self, z_photos: np.ndarray, z_scr: np.ndarray, w_unit: np.ndarray):
        self.w = w_unit.astype(np.float64)
        self.w /= max(np.linalg.norm(self.w), 1e-12)
        d = len(self.w)
        P = np.eye(d) - np.outer(self.w, self.w)

        zp = z_photos.astype(np.float64)
        zs = z_scr.astype(np.float64)
        mu0, mu1 = zp.mean(axis=0), zs.mean(axis=0)
        self.mu = np.vstack([mu0, mu1])
        off1 = max(0.0, float((mu1 - mu0) @ self.w))
        self.offsets = np.array([0.0, off1], dtype=np.float64)

        res0 = (zp - mu0[None, :]) @ P
        res1 = (zs - mu1[None, :]) @ P
        cov0 = P @ LedoitWolf().fit(res0).covariance_ @ P
        cov1 = P @ LedoitWolf().fit(res1).covariance_ @ P
        # Balanced 50/50 within-type covariance strictly orthogonal to w
        cov = P @ (0.5 * cov0 + 0.5 * cov1) @ P
        prec = P @ np.linalg.pinv(cov + 1e-4 * np.eye(d), rcond=1e-5) @ P
        assert float(np.max(np.abs(prec @ self.w))) < 1e-6

        self.gA = self.mu @ prec
        self.gc = -0.5 * np.sum(self.gA * self.mu, axis=1)

        # Tune temperature lam strictly on balanced held-out real photos vs real screenshots (zero fakes!)
        rng = np.random.default_rng(17)
        i0 = rng.choice(len(zp), size=min(len(zp), max(40, len(zs))), replace=False)
        zv = np.vstack([zp[i0], zs])
        yv = np.array([0] * len(i0) + [1] * len(zs))
        logits = zv @ self.gA.T + self.gc[None, :]
        best_lam, best_nll = 0.05, 1e18
        for lam in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]:
            p = softmax(lam * logits, axis=-1)
            nll = float(-np.mean(np.log(np.clip(p[np.arange(len(yv)), yv], 1e-12, None))))
            if nll < best_nll:
                best_nll, best_lam = nll, lam
        self.lam = best_lam

    def offset(self, z: np.ndarray) -> np.ndarray:
        p = softmax(self.lam * (z.astype(np.float64) @ self.gA.T + self.gc[None, :]), axis=-1)
        return p @ self.offsets


def main():
    meta = dict(np.load(FEAT_DIR / "mllml_meta.npz", allow_pickle=True))
    y_all = meta["label"].astype(np.int64)
    src_all = meta["source"]
    cod_all = meta["codec"]
    hyb_png_real_idx = np.where((y_all == 0) & (cod_all == "PNG") & (src_all == "Real/Hybrid Images"))[0]
    hyb_fake_idx = np.where((y_all == 1) & (np.array([str(s).endswith("Hybrid Images") for s in src_all])))[0]
    tex_mask = np.array([str(s).endswith("Texture Images") for s in src_all])
    str_mask = np.array([str(s).endswith("Structure Images") for s in src_all])

    out = {}
    for bname, prefix in [("PE-Core-bigG-14-448", "pebigg"), ("PE-Core-L-14-336", "pe")]:
        if prefix == "pebigg":
            _, loso = load_pebigg_bundle()
        else:
            _, see_ref, _, _, _ = load_backbone_bundle("pe", mode="say")
            loso = fit_loso_calibrators("pe", see_ref)
        mp = loso[None]
        cal = mp["calibrator"]
        sv = load_source_views(prefix, with_ids=True)
        z_fa_clean = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in sv]).astype(np.float64)
        z_fa_all = np.vstack([sv[k][vn][: len(sv[k]["clean"]) // 2] for k in sv for vn in ["clean", "proc", "comp1", "comp2"]]).astype(np.float64)
        cf_z = {cf: _load(prefix, cf)["z_5crop"] for cf in CF_SUITES}

        out[bname] = {}
        for view_tag in ["mllml_clean", "mllml_matched768"]:
            z_ml = _load(prefix, view_tag)["z_5crop"].astype(np.float64)
            print(f"\n=== U1-B Genuine w-Orth Real-Screenshot Prototype: {bname} | {view_tag} (10 Disjoint Splits, 0 Fakes) ===")
            print(
                f"  {'Setting':32s} | {'All AUC':7s} {'All F/T':11s} {'All T@5':7s} | "
                f"{'HybPNG AUC':10s} {'HybPNG F/T':11s} {'Hyb T@5':7s} | {'Tex F/T':10s} {'Str F/T':10s} | {'CF-Max':6s}"
            )
            print("  " + "-" * 130)
            out[bname][view_tag] = {}

            for n_scr, label_cfg in [
                (0, "DiffCal-Grp (0 scr, baseline)"),
                (25, "+25 Real Scr (w-Orth Type Proto)"),
                (50, "+50 Real Scr (w-Orth Type Proto)"),
                (100, "+100 Real Scr (w-Orth Type Proto)"),
            ]:
                agg = {k: [] for k in ["all_auc", "all_fpr", "all_tpr", "all_t5", "hyb_auc", "hyb_fpr", "hyb_tpr", "hyb_t5", "tex_fpr", "tex_tpr", "str_fpr", "str_tpr", "cf_max"]}
                for sp in range(10):
                    rng = np.random.default_rng(1000 + sp)
                    perm = rng.permutation(hyb_png_real_idx)
                    scr_pool = perm[:100]
                    held_hyb_real = perm[100:]
                    keep_all = np.ones(len(y_all), dtype=bool)
                    keep_all[scr_pool] = False

                    if n_scr == 0:
                        score_fn = lambda z_in: cal.score_all(z_in)["diff_cal"]
                    else:
                        ot = OrthTwoTypeCal(z_fa_clean, z_ml[scr_pool[:n_scr]], cal.w)
                        res_fa = cal.score_all(z_fa_all)["diff_mean"] - ot.offset(z_fa_all)
                        mu0, sig0 = float(res_fa.mean()), float(max(np.std(res_fa), 1e-6))
                        score_fn = lambda z_in, _ot=ot, _m=mu0, _s=sig0: (cal.score_all(z_in)["diff_mean"] - _ot.offset(z_in) - _m) / _s

                    tau = group_conformal_quantile(score_fn(mp["Z_cal"]), mp["cal_src_tags"], 0.05)
                    s_ml = score_fn(z_ml)
                    ya, sa = y_all[keep_all], s_ml[keep_all]
                    agg["all_auc"].append(roc_auc_score(ya, sa))
                    fa_, ta_ = ft(ya, sa, tau); agg["all_fpr"].append(fa_); agg["all_tpr"].append(ta_)
                    agg["all_t5"].append(tpr_at_exact_fpr(ya, sa, 0.05))

                    hyb_idx = np.concatenate([held_hyb_real, hyb_fake_idx])
                    yh, sh = y_all[hyb_idx], s_ml[hyb_idx]
                    agg["hyb_auc"].append(roc_auc_score(yh, sh))
                    fh_, th_ = ft(yh, sh, tau); agg["hyb_fpr"].append(fh_); agg["hyb_tpr"].append(th_)
                    agg["hyb_t5"].append(tpr_at_exact_fpr(yh, sh, 0.05))

                    ft_, tt_ = ft(y_all[tex_mask], s_ml[tex_mask], tau)
                    fs_, ts_ = ft(y_all[str_mask], s_ml[str_mask], tau)
                    agg["tex_fpr"].append(ft_); agg["tex_tpr"].append(tt_)
                    agg["str_fpr"].append(fs_); agg["str_tpr"].append(ts_)
                    agg["cf_max"].append(max(float(np.mean(score_fn(cf_z[cf]) > tau)) for cf in CF_SUITES))

                summ = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in agg.items()}
                out[bname][view_tag][label_cfg] = summ
                print(
                    f"  {label_cfg:32s} | {summ['all_auc']['mean']*100:6.1f}% {summ['all_fpr']['mean']*100:4.1f}/{summ['all_tpr']['mean']*100:4.1f}%  {summ['all_t5']['mean']*100:5.1f}%  | "
                    f"{summ['hyb_auc']['mean']*100:8.1f}%  {summ['hyb_fpr']['mean']*100:4.1f}/{summ['hyb_tpr']['mean']*100:4.1f}%  {summ['hyb_t5']['mean']*100:5.1f}%  | "
                    f"{summ['tex_fpr']['mean']*100:4.1f}/{summ['tex_tpr']['mean']*100:4.1f}% {summ['str_fpr']['mean']*100:4.1f}/{summ['str_tpr']['mean']*100:4.1f}% | {summ['cf_max']['mean']*100:5.1f}%"
                )

    (RES_DIR / "u1_real_screenshot_proto.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved u1_real_screenshot_proto.json")


if __name__ == "__main__":
    main()
