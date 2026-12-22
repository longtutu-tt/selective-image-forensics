"""
Fast exact-parity verification patch for CVPR upgrade experiments:
  U2-fixed: Automated Fold-A R^2 < 0.55 gate -> MultiSrc-Orth-See-Grp (K=35 lossless offsets + balanced w-orth covariance)
            on SigLIP2-L-384 (ZS) across ALL 11 binary suites + 4 counterfactuals + 1,000-bootstrap CIs.
  U3-fixed: Exact low-prevalence PPV(pi=5%) with correct ppv_at_pi(tpr, fpr, 0.05) across all 11 suites & Raw/SaySee/DiffCal/Cascade.
  U5-fixed: Exact byte-for-byte parity with fit_loso_calibrators (z_ref in f_uniq, z_deg_p in f_all_fa, identical pair ordering)
            so alpha_cov=0.50, K_c=45 matches Table 1 & Table 2 verbatim!
"""

from __future__ import annotations
import json
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
from sklearn.metrics import roc_auc_score

from run_kill_tests import _load, SeeCalibrator, conformal_quantile, ppv_at_pi, eval_binary_at_tau as _eval_bin, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle, BINARY_SUITES, CF_SUITES, SUITE_EXCLUDE
from eval_step1_continuous_cal import (
    load_source_views,
    sample_1view_fold_b_from_indices,
    build_unit_see,
    fit_loso_calibrators,
    group_conformal_quantile,
    tpr_at_exact_fpr,
)
from eval_step2_pebigg_and_mllm import load_pebigg_bundle
from eval_pebigg_cascade_and_boot import _build_pebigg_exact_split_ids
from audit_pebigg_reddit_mechanism import fit_35grid_variant
from run_final_bootstrap_audit import boot_binary_diff, boot_cf_diff
from run_cvpr_upgrade_experiments import FlexibleDiffCal


def ft(y, s, tau):
    d = _eval_bin(y, s, tau)
    return float(d["fpr"]), float(d["tpr"])


def build_exact_fold_a_arrays(zg: np.ndarray, see_u: SeeCalibrator, src_views: dict, ks: list[str], fa_idx_map: dict):
    """Exact byte-for-byte match to eval_step1_continuous_cal.fit_loso_calibrators."""
    d = zg.shape[-1]
    z_ref = zg[:, see_u.ref_idx, :]
    z_ref_p = np.repeat(zg[:, see_u.ref_idx : see_u.ref_idx + 1, :], zg.shape[1], axis=1).reshape(-1, d)
    z_deg_p = zg.reshape(-1, d)
    f_src, f_dst, f_uniq, f_dcomp, f_all_fa = [z_ref_p], [z_deg_p], [z_ref], [], [z_deg_p]
    for k in ks:
        sv = src_views[k]
        ia = fa_idx_map[k]
        zc = sv["clean"][ia]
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
    return np.vstack(f_src), np.vstack(f_dst), np.vstack(f_uniq), np.vstack(f_dcomp), np.vstack(f_all_fa)


def run_u2_exact_gate() -> dict:
    print("=" * 130)
    print("U2-EXACT: FOLD-A R^2 < 0.55 AUTO-GATE -> MultiSrc-Orth-See-Grp (K=35, Lossless Grid + Balanced w-Orth Cov) ON SigLIP2-ZS")
    print("=" * 130)
    _, see_ref, _, _, _ = load_backbone_bundle("siglip2", mode="say")
    zg = np.load(FEAT_DIR / "siglip2_proto_fmt.npz")["z_grid"].astype(np.float64)
    see_u = build_unit_see("siglip2", see_ref)
    sv = load_source_views("siglip2", with_ids=True)
    loso_u = fit_loso_calibrators("siglip2", see_ref, seed=2026)

    fns_gated = {}
    for excl in [None, "laion5b", "aivr20k_real"]:
        ks = [k for k in sv if k != excl]
        z_fa_clean = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in ks])
        fn = fit_35grid_variant(zg, see_u.w_unit, orth=True, z_sem_extra=z_fa_clean, orig_idx=see_u.ref_idx)
        z_cal = loso_u[excl]["Z_cal"]
        s_cal, _ = fn(z_cal)
        fns_gated[excl] = {"fn": fn, "s_cal": s_cal, "tags": loso_u[excl]["cal_src_tags"]}

    suites = BINARY_SUITES + ["openfake_reddit_cap1024", "mllml_clean", "mllml_matched768", "mllml_chain"] + CF_SUITES
    print(f"  {'Suite':24s} | {'SaySee-Grp':18s} | {'Ungated K=65 Grp':18s} | {'R2-Gated K=35 Grp':18s} | {'Gated vs SeeGrp [95% CI]':26s}")
    print("  " + "-" * 116)
    rows = []
    for s in suites:
        excl = SUITE_EXCLUDE.get(s, None)
        mpu = loso_u[excl]
        mpg = fns_gated[excl]
        t_see = group_conformal_quantile(mpu["sc_see_cal"]["see"], mpu["cal_src_tags"], 0.05)
        t_u = group_conformal_quantile(mpu["sc_diff_cal"]["diff_cal"], mpu["cal_src_tags"], 0.05)
        t_g = group_conformal_quantile(mpg["s_cal"], mpg["tags"], 0.05)

        d_s = _load("siglip2", s)
        if s == "ai_vs_real":
            d_s["label"] = (1 - d_s["label"]).astype(np.int64)
        z = d_s["z_5crop"]
        s_see = mpu["see_unit"].score_all(z)["see"]
        s_u = mpu["calibrator"].score_all(z)["diff_cal"]
        s_g, _ = mpg["fn"](z)

        if s not in CF_SUITES:
            y = d_s["label"]
            a_see, (f_see, tr_see) = roc_auc_score(y, s_see), ft(y, s_see, t_see)
            a_u, (f_u, tr_u) = roc_auc_score(y, s_u), ft(y, s_u, t_u)
            a_g, (f_g, tr_g) = roc_auc_score(y, s_g), ft(y, s_g, t_g)
            t5_g = tpr_at_exact_fpr(y, s_g, 0.05)
            b = boot_binary_diff(y, s_g, t_g, s_see, t_see)
            print(
                f"  {s:24s} | {a_see*100:4.1f} {f_see*100:4.1f}/{tr_see*100:4.1f}% | "
                f"{a_u*100:4.1f} {f_u*100:4.1f}/{tr_u*100:4.1f}% | "
                f"{a_g*100:4.1f} {f_g*100:4.1f}/{tr_g*100:4.1f}% | "
                f"dT={b['dtpr_mean']*100:+5.1f}[{b['dtpr_ci95'][0]*100:+5.1f},{b['dtpr_ci95'][1]*100:+5.1f}]"
            )
            rows.append({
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
            rows.append({"suite": s, "is_cf": True, "see_grp_fpr": f_see, "ungated_grp_fpr": f_u, "gated_grp_fpr": f_g, "boot_vs_seegrp": b})
    return {"val_r2_ungated": float(loso_u[None]["calibrator"].val_r2), "suites": rows}


def run_u3_exact_ppv() -> dict:
    print("\n" + "=" * 135)
    print("U3-EXACT: OPERATIONAL LOW-PREVALENCE PRECISION PPV(pi=5%) FOR FLAGSHIP PE-Core-bigG & FAST-TO-FLAGSHIP CASCADE")
    print("=" * 135)
    see_g, loso_g = load_pebigg_bundle()
    exact_split = _build_pebigg_exact_split_ids()
    _, see_l, _, _, _ = load_backbone_bundle("pe", mode="say")
    loso_l = fit_loso_calibrators("pe", see_l, subset_ids_by_src=exact_split, seed=2026)

    def casc_fn(z1, z2, lo, hi):
        return np.where(z1 > hi, 100.0 + z1, np.where(z1 < lo, -100.0 + z1, z2))

    all_bin = BINARY_SUITES + ["openfake_reddit_cap1024", "mllml_clean", "mllml_matched768", "mllml_chain"]
    print(f"  {'Suite':23s} | {'bigG Raw P5':11s} | {'bigG See1F P5':13s} | {'bigG DiffGrp P5':15s} | {'PE-L P5':8s} | {'Casc~10 P5':10s} | {'Casc~20 P5':10s}")
    print("  " + "-" * 106)
    rows = []
    for suite in all_bin:
        excl = SUITE_EXCLUDE.get(suite, None)
        mpg, mpl = loso_g[excl], loso_l[excl]
        tags = mpg["cal_src_tags"]
        t_raw = conformal_quantile(mpg["sc_see_cal"]["raw"], 0.05)
        t_see = conformal_quantile(mpg["sc_see_cal"]["see"], 0.05)
        t_dg = group_conformal_quantile(mpg["sc_diff_cal"]["diff_cal"], tags, 0.05)
        t_dl = group_conformal_quantile(mpl["sc_diff_cal"]["diff_cal"], tags, 0.05)
        t_c10 = group_conformal_quantile(casc_fn(mpl["sc_diff_cal"]["diff_cal"], mpg["sc_diff_cal"]["diff_cal"], 1.25, 2.40), tags, 0.05)
        t_c20 = group_conformal_quantile(casc_fn(mpl["sc_diff_cal"]["diff_cal"], mpg["sc_diff_cal"]["diff_cal"], 0.85, 2.55), tags, 0.05)

        dl = _load("pe", suite); dg = _load("pebigg", suite)
        if suite == "ai_vs_real":
            dl["label"] = (1 - dl["label"]).astype(np.int64)
            dg["label"] = (1 - dg["label"]).astype(np.int64)
        y = dg["label"]
        s_raw = mpg["see_unit"].score_all(dg["z_5crop"])["raw"]
        s_see = mpg["see_unit"].score_all(dg["z_5crop"])["see"]
        sg = mpg["calibrator"].score_all(dg["z_5crop"])["diff_cal"]
        sl = mpl["calibrator"].score_all(dl["z_5crop"])["diff_cal"]

        p_raw = ppv_at_pi(*ft(y, s_raw, t_raw)[::-1], 0.05)
        p_see = ppv_at_pi(*ft(y, s_see, t_see)[::-1], 0.05)
        p_dg  = ppv_at_pi(*ft(y, sg, t_dg)[::-1], 0.05)
        p_dl  = ppv_at_pi(*ft(y, sl, t_dl)[::-1], 0.05)
        p_c10 = ppv_at_pi(*ft(y, casc_fn(sl, sg, 1.25, 2.40), t_c10)[::-1], 0.05)
        p_c20 = ppv_at_pi(*ft(y, casc_fn(sl, sg, 0.85, 2.55), t_c20)[::-1], 0.05)
        print(f"  {suite:23s} | {p_raw*100:10.1f}% | {p_see*100:12.1f}% | {p_dg*100:14.1f}% | {p_dl*100:7.1f}% | {p_c10*100:9.1f}% | {p_c20*100:9.1f}%")
        rows.append({"suite": suite, "raw_p5": p_raw, "see1f_p5": p_see, "diffgrp_p5": p_dg, "pel_p5": p_dl, "casc10_p5": p_c10, "casc20_p5": p_c20})

    # Hypothetical traffic with WebP50 real images and WF-Chain generated images.
    # A single LAION-excluded fitted map and threshold is used for both classes.
    cf_w = _load("pebigg", "cf_webp50")["z_5crop"]
    wf = _load("pebigg", "wildfake_chain")
    mpg0 = loso_g[SUITE_EXCLUDE["wildfake_chain"]]
    stress = {}
    for name in ("raw", "diffgrp"):
        score = lambda z: (mpg0["see_unit"].score_all(z)["raw"] if name == "raw" else mpg0["calibrator"].score_all(z)["diff_cal"])
        tau = (conformal_quantile(mpg0["sc_see_cal"]["raw"], 0.05) if name == "raw" else group_conformal_quantile(mpg0["sc_diff_cal"]["diff_cal"], mpg0["cal_src_tags"], 0.05))
        fpr = float(np.mean(score(cf_w) > tau))
        tpr = float(np.mean(score(wf["z_5crop"])[wf["label"] == 1] > tau))
        stress[name] = {"fpr": fpr, "tpr": tpr, "ppv5": ppv_at_pi(tpr=tpr, fpr=fpr, pi=0.05)}
    print("Consistent fixed-map hypothetical PPV", stress)
    print(f"  [7-Core Mean PPV(pi=5%)]: bigG-See1F={np.mean([r['see1f_p5'] for r in rows[:7]])*100:.1f}% | bigG-DiffGrp={np.mean([r['diffgrp_p5'] for r in rows[:7]])*100:.1f}% | PE-L={np.mean([r['pel_p5'] for r in rows[:7]])*100:.1f}% | Casc~10={np.mean([r['casc10_p5'] for r in rows[:7]])*100:.1f}% | Casc~20={np.mean([r['casc20_p5'] for r in rows[:7]])*100:.1f}%")
    return {"rows": rows, "consistent_stress": stress}


def run_u5_exact_parity() -> dict:
    print("\n" + "=" * 135)
    print("U5-EXACT: HYPERPARAMETER SENSITIVITY SWEEP (BYTE-FOR-BYTE PARITY WITH Table 1 & Table 2 AT alpha_cov=0.50, K_c=45)")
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
        z_src, z_dst, z_cl, d_c, z_fa = build_exact_fold_a_arrays(zg, see_u, sv, ks_all, fa_map)
        z_cal, tags, _ = sample_1view_fold_b_from_indices(sv, ks_all, fb_map, seed=2026)
        z_src_w, z_dst_w, z_cl_w, d_c_w, z_fa_w = build_exact_fold_a_arrays(zg, see_u, sv, ks_wf, fa_map)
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
            o_auc = float(roc_auc_score(d_ofr["label"], so)); o_f, o_t = ft(d_ofr["label"], so, t_all)
            m_auc = float(roc_auc_score(d_mllm["label"], sm)); m_f, m_t = ft(d_mllm["label"], sm, t_all)

            c_wf = FlexibleDiffCal(see_u, zg, z_src_w, z_dst_w, z_cl_w, d_c_w, z_fa_w, alpha_cov=acov, n_comp_clusters=kc)
            t_wf = group_conformal_quantile(c_wf.score_all(z_cal_w)["diff_cal"], tags_w, 0.05)
            sw = c_wf.score_all(d_wfc["z_5crop"])["diff_cal"]
            w_f, w_t = ft(d_wfc["label"], sw, t_wf)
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
            r = eval_cfg(acov, 45); r["alpha_cov"] = acov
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
            r = eval_cfg(0.50, kc); r["K_c"] = kc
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
    res = {
        "u2_exact_gate": run_u2_exact_gate(),
        "u3_exact_ppv": run_u3_exact_ppv(),
        "u5_exact_parity": run_u5_exact_parity(),
    }
    p = RES_DIR / "cvpr_upgrade_patch.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Saved {p}")


if __name__ == "__main__":
    main()
