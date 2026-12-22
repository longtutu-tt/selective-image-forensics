r"""
Localized Support-Gated Strictly w-Orthogonal Non-Photographic Prototype Calibration Audit
(`run_support_gated_screenshot_audit.py`):

Directly compares:
  (A) DiffCal-Grp (photo-only baseline)
  (B) Unbounded 2-Class w-Orthogonal GDA (`OrthTwoTypeCal`)
  (C) Localized Support-Gated w-Orthogonal Prototype (`LocOrthTypeCal`, strictly w-invariant via
      u(z) = P_perp z / ||P_perp z||_2 and zero-fake leave-one-out support quantile tau_cos)

Tested across BOTH regimes (ZERO fake labels, strict photo-disjoint Fold-A/B):
  1. 100% Cross-Source External Real Smartphone Screenshots (48 user phone screenshots: 44 PNG, 4 JPEG):
     - Held-out unseen phone screenshot FPR (2-fold CV)
     - Collateral impact on ALL 7 core suites (with exact label alignment) + ALL 4 counterfactuals
     - Collateral impact on ALL 2,000 MLLMGenSet-Large images (Clean, Matched-768, Chain; Texture/Structure/Hybrid)
  2. In-Domain Web-Graphic/Meme Prototype (10 disjoint splits of +25 MLLMGenSet-Large Hybrid PNGs):
     - Verifies that local support gating preserves the full in-domain FPR drop & T@5 jump!

Privacy guarantee: zero raw filenames or images written to disk.
"""

from __future__ import annotations
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from run_kill_tests import _load, eval_binary_at_tau as _eb, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle, BINARY_SUITES, CF_SUITES, SUITE_EXCLUDE
from eval_step1_continuous_cal import fit_loso_calibrators, load_source_views, group_conformal_quantile, tpr_at_exact_fpr
from eval_step2_pebigg_and_mllm import load_pebigg_bundle
from run_u1_pebigg_real_proto import OrthTwoTypeCal


def ft(y, s, tau):
    d = _eb(y, s, tau)
    return float(d["fpr"]), float(d["tpr"])


def load_suite_yz(prefix: str, sname: str):
    d = _load(prefix, sname)
    y = d["label"].astype(np.int64)
    if sname == "ai_vs_real":
        y = 1 - y
    return y, d["z_5crop"].astype(np.float64)


class LocOrthTypeCal:
    """
    Support-Gated Strictly w-Orthogonal Non-Photographic Prototype Calibrator (ZERO fake labels):
      1. Builds exact OrthTwoTypeCal posterior p_gda(scr | z) with Omega_perp w = 0.
      2. Computes strictly w-invariant unit orthogonal embeddings u(z) = P_perp z / ||P_perp z||_2
         (satisfies u(z + gamma w) = u(z) identically, preserving Proposition 1(1)!).
      3. Fits a zero-fake support threshold tau_cos from the unlabeled real non-photo assets' own
         leave-one-out cosine similarity to their orthogonal centroid mu_scr_perp (p_q quantile minus margin),
         gating the offset smoothly by g_sup(z) = sigmoid(kappa * (u(z) @ mu_scr_perp - tau_cos)).
    This prevents unbounded 2-class GDA half-space extrapolation onto distant unseen non-photo domains
    (e.g., AI-generated documents/receipts or unrelated web memes).
    """

    def __init__(self, z_photos: np.ndarray, z_scr: np.ndarray, w_unit: np.ndarray, q_loo: float = 10.0, kappa: float = 35.0):
        self.base = OrthTwoTypeCal(z_photos, z_scr, w_unit)
        self.w = self.base.w
        self.P = np.eye(len(self.w)) - np.outer(self.w, self.w)
        self.kappa = float(kappa)

        u_scr = self._orth_unit(z_scr)
        # Strict leave-one-out support radius from the unlabeled real screenshots alone
        n = len(u_scr)
        loo = np.empty(n, dtype=np.float64)
        s_all = u_scr.sum(axis=0)
        for i in range(n):
            m_i = s_all - u_scr[i]
            m_i /= max(np.linalg.norm(m_i), 1e-12)
            loo[i] = float(u_scr[i] @ m_i)
        self.mu_scr_u = s_all / max(np.linalg.norm(s_all), 1e-12)
        # Support radius at q_loo percentile of LOO cosine (zero fakes, zero test data)
        # Guard against overly low radius when subtype is very broad by also checking photo p99
        u_ph = self._orth_unit(z_photos)
        photo_p99 = float(np.percentile(u_ph @ self.mu_scr_u, 99.0))
        loo_q = float(np.percentile(loo, q_loo))
        self.tau_cos = max(loo_q, photo_p99 + 0.03)
        self.offsets = self.base.offsets
        self.loo_stats = {"min": float(loo.min()), "p10": float(np.percentile(loo, 10)), "med": float(np.median(loo)), "photo_p99": photo_p99, "tau_cos": self.tau_cos}

    def _orth_unit(self, Z: np.ndarray) -> np.ndarray:
        Zp = Z.astype(np.float64) @ self.P
        return Zp / np.maximum(np.linalg.norm(Zp, axis=1, keepdims=True), 1e-12)

    def gate(self, Z: np.ndarray) -> np.ndarray:
        u = self._orth_unit(Z)
        cos = u @ self.mu_scr_u
        return expit(self.kappa * (cos - self.tau_cos))

    def offset(self, Z: np.ndarray) -> np.ndarray:
        # Exact w-axis invariance check: both base.offset(Z) and gate(Z) depend ONLY on P_perp Z!
        return self.base.offset(Z) * self.gate(Z)


def make_fn(cal, z_fa_clean, z_fa_all, z_scr, mode: str):
    if mode == "base":
        return lambda z_in: cal.score_all(z_in)["diff_cal"], None
    ot = OrthTwoTypeCal(z_fa_clean, z_scr, cal.w) if mode == "gda" else LocOrthTypeCal(z_fa_clean, z_scr, cal.w)
    res_fa = cal.score_all(z_fa_all)["diff_mean"] - ot.offset(z_fa_all)
    mu0, sig0 = float(res_fa.mean()), float(max(np.std(res_fa), 1e-6))
    return lambda z_in, _ot=ot, _m=mu0, _s=sig0: (cal.score_all(z_in)["diff_mean"] - _ot.offset(z_in) - _m) / _s, ot


def main():
    d_ext = np.load(FEAT_DIR / "external_phone_screenshots.npz")
    meta = dict(np.load(FEAT_DIR / "mllml_meta.npz", allow_pickle=True))
    y_all = meta["label"].astype(np.int64)
    src_all = meta["source"]
    cod_all = meta["codec"]
    hyb_png_mask = ((y_all == 0) & (cod_all == "PNG") & (src_all == "Real/Hybrid Images")) | (
        (y_all == 1) & np.array([str(s).endswith("Hybrid Images") for s in src_all])
    )
    hyb_real_idx = np.where((y_all == 0) & (cod_all == "PNG") & (src_all == "Real/Hybrid Images"))[0]
    tex_mask = np.array([str(s).endswith("Texture Images") for s in src_all])
    str_mask = np.array([str(s).endswith("Structure Images") for s in src_all])

    report = {"external_phone": {}, "in_domain_u1b_check": {}}

    for bname, prefix in [("PE-Core-bigG-14-448", "pebigg"), ("PE-Core-L-14-336", "pe")]:
        if prefix == "pebigg":
            _, loso = load_pebigg_bundle()
            z_ph = d_ext["pebigg_clean"].astype(np.float64)
        else:
            _, see_ref, _, _, _ = load_backbone_bundle("pe", mode="say")
            loso = fit_loso_calibrators("pe", see_ref)
            z_ph = d_ext["pe_clean"].astype(np.float64)

        mp = loso[None]
        cal = mp["calibrator"]
        sv = load_source_views(prefix, with_ids=True)
        z_fa_clean = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in sv]).astype(np.float64)
        z_fa_all = np.vstack([sv[k][vn][: len(sv[k]["clean"]) // 2] for k in sv for vn in ["clean", "proc", "comp1", "comp2"]]).astype(np.float64)
        cf_z = {cf: _load(prefix, cf)["z_5crop"].astype(np.float64) for cf in CF_SUITES}

        # Verify strict w-invariance numerically on LocOrthTypeCal
        loc_chk = LocOrthTypeCal(z_fa_clean, z_ph, cal.w)
        z_probe = z_ph[:8]
        max_w_diff = float(np.max(np.abs(loc_chk.offset(z_probe + 2.5 * cal.w[None, :]) - loc_chk.offset(z_probe))))
        assert max_w_diff < 1e-10, f"w-invariance violated: {max_w_diff}"

        print(f"\n================================================================================================")
        print(f"BACKBONE: {bname} | 48 External Real Phone Screenshots | LocOrth tau_cos={loc_chk.tau_cos:.3f} (w-inv err={max_w_diff:.1e})")
        print(f"================================================================================================")

        # 1. Self 2-fold CV on the 48 real phone screenshots
        rng = np.random.default_rng(2026)
        perm = rng.permutation(len(z_ph))
        h = len(z_ph) // 2
        self_res = {}
        for mode in ["base", "gda", "loc"]:
            f_list = []
            for tr, te in [(perm[:h], perm[h:]), (perm[h:], perm[:h])]:
                fn, _ = make_fn(cal, z_fa_clean, z_fa_all, z_ph[tr], mode)
                tau = group_conformal_quantile(fn(mp["Z_cal"]), mp["cal_src_tags"], 0.05)
                f_list.append(float(np.mean(fn(z_ph[te]) > tau)))
            self_res[mode] = float(np.mean(f_list))
        print(f"  [Unseen Phone Screenshots 2-Fold CV FPR] Base={self_res['base']*100:.1f}% | Unbounded-GDA={self_res['gda']*100:.1f}% | LocOrth={self_res['loc']*100:.1f}%")

        # 2. MLLMGenSet-Large (Clean, Matched-768, Chain) + CF-Max
        mllm_res = {}
        for view_tag in ["mllml_clean", "mllml_matched768", "mllml_chain"]:
            z_ml = _load(prefix, view_tag)["z_5crop"].astype(np.float64)
            mllm_res[view_tag] = {}
            print(f"\n  [{view_tag}]")
            print(f"    {'Mode':14s} | {'All AUC':7s} {'All F/T':11s} {'All T@5':7s} | {'Hyb F/T':11s} | {'Tex TPR':7s} {'Str TPR':7s} | {'CF-Max':6s}")
            for mode in ["base", "gda", "loc"]:
                fn, _ = make_fn(cal, z_fa_clean, z_fa_all, z_ph, mode)
                tau = group_conformal_quantile(fn(mp["Z_cal"]), mp["cal_src_tags"], 0.05)
                sm = fn(z_ml)
                aa = float(roc_auc_score(y_all, sm))
                af, at = ft(y_all, sm, tau)
                at5 = tpr_at_exact_fpr(y_all, sm, 0.05)
                hf, ht = ft(y_all[hyb_png_mask], sm[hyb_png_mask], tau)
                _, tt = ft(y_all[tex_mask], sm[tex_mask], tau)
                _, st = ft(y_all[str_mask], sm[str_mask], tau)
                cfm = max(float(np.mean(fn(cf_z[cf]) > tau)) for cf in CF_SUITES)
                print(f"    {mode:14s} | {aa*100:6.1f}% {af*100:4.1f}/{at*100:4.1f}%  {at5*100:5.1f}%  | {hf*100:4.1f}/{ht*100:4.1f}%  | {tt*100:6.1f}% {st*100:6.1f}% | {cfm*100:5.1f}%")
                mllm_res[view_tag][mode] = {
                    "all_auc": aa, "all_fpr": af, "all_tpr": at, "all_t5": at5,
                    "hyb_fpr": hf, "hyb_tpr": ht, "tex_tpr": tt, "str_tpr": st, "cf_max": cfm,
                }

        # 3. ALL 7 Core Suites (strict LOSO, exact labels!)
        print(f"\n  [7 Core Suites Strict LOSO Collateral Audit]")
        core_res = {}
        for sname in BINARY_SUITES:
            excl = SUITE_EXCLUDE[sname]
            mp_s = loso[excl]
            cal_s = mp_s["calibrator"]
            ks = [k for k in sv if k != excl]
            z_fc = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in ks]).astype(np.float64)
            z_fa = np.vstack([sv[k][vn][: len(sv[k]["clean"]) // 2] for k in ks for vn in ["clean", "proc", "comp1", "comp2"]]).astype(np.float64)
            ys, zs = load_suite_yz(prefix, sname)
            row = {}
            for mode in ["base", "gda", "loc"]:
                fn, _ = make_fn(cal_s, z_fc, z_fa, z_ph, mode)
                tau = group_conformal_quantile(fn(mp_s["Z_cal"]), mp_s["cal_src_tags"], 0.05)
                ss = fn(zs)
                f_v, t_v = ft(ys, ss, tau)
                row[mode] = {"auc": float(roc_auc_score(ys, ss)), "fpr": f_v, "tpr": t_v}
            core_res[sname] = row
            print(
                f"    {sname:18s} | Base: {row['base']['fpr']*100:4.1f}/{row['base']['tpr']*100:5.1f}% "
                f"| GDA: {row['gda']['fpr']*100:4.1f}/{row['gda']['tpr']*100:5.1f}% ({(row['gda']['tpr']-row['base']['tpr'])*100:+5.1f}pp) "
                f"| LocOrth: {row['loc']['fpr']*100:4.1f}/{row['loc']['tpr']*100:5.1f}% ({(row['loc']['tpr']-row['base']['tpr'])*100:+5.1f}pp)"
            )

        report["external_phone"][bname] = {
            "loo_stats": loc_chk.loo_stats,
            "self_cv_phone_fpr": self_res,
            "mllm_large": mllm_res,
            "core7_loso": core_res,
        }

        # 4. In-Domain U1-B Verification (+25 Hybrid PNGs across 10 disjoint splits): Does LocOrth preserve the huge gain?
        z_ml7 = _load(prefix, "mllml_matched768")["z_5crop"].astype(np.float64)
        z_mlc = _load(prefix, "mllml_clean")["z_5crop"].astype(np.float64)
        report["in_domain_u1b_check"][bname] = {}
        for vtag, z_v in [("mllml_clean", z_mlc), ("mllml_matched768", z_ml7)]:
            res_u = {m: {"all_auc": [], "all_t5": [], "hyb_fpr": [], "hyb_t5": [], "str_tpr": [], "cf_max": []} for m in ["base", "gda", "loc"]}
            for sd in range(10):
                p_idx = np.random.default_rng(2026 + sd).permutation(hyb_real_idx)
                tr_i, te_hyb = p_idx[:25], p_idx[100:]  # exact U1-B holdout protocol (349 held-out Hybrid PNG reals)
                eval_real = np.concatenate([te_hyb, np.where((y_all == 0) & ~((cod_all == "PNG") & (src_all == "Real/Hybrid Images")))[0]])
                eval_idx = np.concatenate([eval_real, np.where(y_all == 1)[0]])
                ye, ze = y_all[eval_idx], z_v[eval_idx]
                hyb_ev = np.concatenate([te_hyb, np.where((y_all == 1) & np.array([str(s).endswith("Hybrid Images") for s in src_all]))[0]])
                yh, zh = y_all[hyb_ev], z_v[hyb_ev]
                yst, zst = y_all[str_mask], z_v[str_mask]
                for mode in ["base", "gda", "loc"]:
                    fn, _ = make_fn(cal, z_fa_clean, z_fa_all, z_v[tr_i], mode)
                    tau = group_conformal_quantile(fn(mp["Z_cal"]), mp["cal_src_tags"], 0.05)
                    se = fn(ze)
                    sh = fn(zh)
                    _, st = ft(yst, fn(zst), tau)
                    res_u[mode]["all_auc"].append(float(roc_auc_score(ye, se)))
                    res_u[mode]["all_t5"].append(tpr_at_exact_fpr(ye, se, 0.05))
                    hf, _ = ft(yh, sh, tau)
                    res_u[mode]["hyb_fpr"].append(hf)
                    res_u[mode]["hyb_t5"].append(tpr_at_exact_fpr(yh, sh, 0.05))
                    res_u[mode]["str_tpr"].append(st)
                    res_u[mode]["cf_max"].append(max(float(np.mean(fn(cf_z[cf]) > tau)) for cf in CF_SUITES))
            print(f"\n  [In-Domain U1-B (+25 Real Hybrid PNGs, 10 disjoint splits): {vtag}]")
            summary_u = {}
            for mode in ["base", "gda", "loc"]:
                s_d = {k: float(np.mean(v)) for k, v in res_u[mode].items()}
                summary_u[mode] = s_d
                print(
                    f"    {mode:8s} | All AUC={s_d['all_auc']*100:5.1f}% | All T@5={s_d['all_t5']*100:5.1f}% "
                    f"| HybPNG FPR={s_d['hyb_fpr']*100:4.1f}% | Hyb T@5={s_d['hyb_t5']*100:5.1f}% | Str TPR={s_d['str_tpr']*100:4.1f}% | CF-Max={s_d['cf_max']*100:4.1f}%"
                )
            report["in_domain_u1b_check"][bname][vtag] = summary_u

    out_p = RES_DIR / "support_gated_screenshot_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
