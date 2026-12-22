"""
Flagship PE-Core-bigG-14-448 Deep Audits (v3 — 100% Zero-Leakage 1-View-Per-Photo Split Conformal):
1. 1,000-Bootstrap 95% CIs for DiffCal vs SaySee-1F, DiffCal-3F vs SaySee-3F, and DiffCal-Grp vs SaySee-Grp
   on flagship PE-Core-bigG-14-448 at alpha in {5%, 1%}.
2. Strictly Zero-Fake Fast-to-Flagship Split-Conformal Cascade (100% photo-disjoint Fold-A/Fold-B!):
     Stage 1: PE-Core-L-14-336 (101.8 ms/img, 0 fakes) -> Stage 2: PE-Core-bigG-14-448 (1,002 ms/img, 0 fakes)
   BOTH backbones are fitted strictly on PE-Core-bigG's exact Fold-A unique photo IDs and calibrated strictly
   on the exact photo-disjoint 1-view Fold-B unique photo IDs (hard disjointness assertions enforced!).
   Uses direct Stage-2 handoff z_2 inside [q_lo, q_hi] (since bigG strictly dominates L within the same family).
3. Flagship Orthogonal Peer Cascade (100% photo-disjoint Fold-A/Fold-B!):
     Stage 1: PE-Core-bigG-14-448 (1,002 ms/img) -> Stage 2: DINOv3-L-Full (42.6 ms/img) using T_LSE.
"""

from __future__ import annotations
import json
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
from sklearn.metrics import roc_auc_score

from run_kill_tests import _load, conformal_quantile, ppv_at_pi, eval_binary_at_tau, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle, BINARY_SUITES, CF_SUITES, SUITE_EXCLUDE
from eval_step1_continuous_cal import (
    fit_loso_calibrators,
    load_source_views,
    group_conformal_quantile,
    tpr_at_exact_fpr,
)
from eval_step2_pebigg_and_mllm import load_pebigg_bundle
from run_final_bootstrap_audit import boot_binary_diff, boot_cf_diff


def _build_pebigg_exact_split_ids() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract PE-Core-bigG's EXACT Fold-A and Fold-B unique photo sample_ids per source."""
    sv_g = load_source_views("pebigg", with_ids=True)
    split_ids = {}
    for k, sv in sv_g.items():
        sids = sv["sample_id"]
        h = len(sids) // 2
        fa, fb = sids[:h], sids[h:]
        assert set(fa).isdisjoint(set(fb)), f"Overlap in pebigg {k}!"
        split_ids[k] = (fa, fb)
    return split_ids


def main():
    see_g, loso_g = load_pebigg_bundle()
    exact_split = _build_pebigg_exact_split_ids()

    # CRITICAL P0-1 FIX: Fit PE-Core-L and DINOv3-L on PE-Core-bigG's EXACT SAME Fold-A photo IDs
    # and calibrate on the EXACT SAME photo-disjoint 1-view Fold-B photo IDs!
    _, see_l, _, _, _ = load_backbone_bundle("pe", mode="say")
    loso_l = fit_loso_calibrators("pe", see_l, subset_ids_by_src=exact_split, seed=2026)
    _, see_d, _, _, _ = load_backbone_bundle("dino", mode="openfake_full")
    loso_d = fit_loso_calibrators("dino", see_d, subset_ids_by_src=exact_split, seed=2026)

    # Hard verification of 100% photo-level disjointness & exact Fold-B ID alignment across all 3 backbones!
    for excl in [None, "laion5b", "aivr20k_real"]:
        g_fa, g_fb = loso_g[excl]["fold_a_photo_ids"], loso_g[excl]["cal_photo_ids"]
        l_fa, l_fb = loso_l[excl]["fold_a_photo_ids"], loso_l[excl]["cal_photo_ids"]
        d_fa, d_fb = loso_d[excl]["fold_a_photo_ids"], loso_d[excl]["cal_photo_ids"]
        assert np.array_equal(g_fa, l_fa) and np.array_equal(g_fa, d_fa), "Fold-A IDs mismatch!"
        assert np.array_equal(g_fb, l_fb) and np.array_equal(g_fb, d_fb), "Fold-B IDs mismatch!"
        assert set(g_fa).isdisjoint(set(g_fb)), "CRITICAL: Fold-A & Fold-B overlap!"
        assert len(np.unique(g_fb)) == len(g_fb), "CRITICAL: Duplicate photos in Fold-B!"

    out = {"pebigg_bootstrap": [], "fast_to_flagship_cascade": [], "flagship_to_dino_cascade": []}

    # 1. 1,000-Bootstrap 95% CIs on Flagship PE-Core-bigG-14-448
    print("=" * 138)
    print("1. FLAGSHIP PE-Core-bigG-14-448 1,000-BOOTSTRAP 95% CIs (Strict 1-View Theorem-1 Split Conformal, alpha=5% & 1%)")
    print("=" * 138)
    for alpha in (0.05, 0.01):
        print(f"\n--- PE-Core-bigG-14-448 (alpha={alpha*100:.1f}%, n_B={loso_g[None]['n_cal']} unique photos) ---")
        for suite in BINARY_SUITES + CF_SUITES:
            excl = SUITE_EXCLUDE.get(suite, None)
            mp = loso_g[excl]
            cal = mp["calibrator"]
            see_u = mp["see_unit"]
            tags = mp["cal_src_tags"]
            t_s1 = conformal_quantile(mp["sc_see_cal"]["see"], alpha)
            t_s3 = conformal_quantile(mp["sc_see3f_cal"], alpha)
            t_sg = group_conformal_quantile(mp["sc_see_cal"]["see"], tags, alpha)
            t_d1 = conformal_quantile(mp["sc_diff_cal"]["diff_cal"], alpha)
            t_d3 = conformal_quantile(mp["sc_diff3f_cal"], alpha)
            t_dg = group_conformal_quantile(mp["sc_diff_cal"]["diff_cal"], tags, alpha)

            d_s = _load("pebigg", suite)
            if suite == "ai_vs_real":
                d_s["label"] = (1 - d_s["label"]).astype(np.int64)
            z = d_s["z_5crop"]
            s_see = see_u.score_all(z)["see"]
            b_sem = mp["f_type"].offset(z) + mp["f_cont"].offset(z)
            sd = cal.score_all(z)
            s_d3 = (sd["diff_mean"] - b_sem - mp["mu0_3f"]) / mp["sigma0_3f"]

            if suite not in CF_SUITES:
                y = d_s["label"]
                b1 = boot_binary_diff(y, sd["diff_cal"], t_d1, s_see, t_s1)
                b3 = boot_binary_diff(y, s_d3, t_d3, s_see - b_sem, t_s3)
                bg = boot_binary_diff(y, sd["diff_cal"], t_dg, s_see, t_sg)
                out["pebigg_bootstrap"].append({
                    "alpha": alpha, "suite": suite, "is_cf": False,
                    "vs_see1f": b1, "vs_see3f": b3, "grp_vs_seegrp": bg,
                })
                print(
                    f"  {suite:18s} | DiffCal vs SaySee1F: dFPR={b1['dfpr_mean']*100:+5.1f}[{b1['dfpr_ci95'][0]*100:+5.1f},{b1['dfpr_ci95'][1]*100:+5.1f}] "
                    f"dTPR={b1['dtpr_mean']*100:+5.1f}[{b1['dtpr_ci95'][0]*100:+5.1f},{b1['dtpr_ci95'][1]*100:+5.1f}] "
                    f"| Grp vs SeeGrp: dTPR={bg['dtpr_mean']*100:+5.1f}[{bg['dtpr_ci95'][0]*100:+5.1f},{bg['dtpr_ci95'][1]*100:+5.1f}] "
                    f"| Diff3F vs See3F: dTPR={b3['dtpr_mean']*100:+5.1f}[{b3['dtpr_ci95'][0]*100:+5.1f},{b3['dtpr_ci95'][1]*100:+5.1f}]"
                )
            else:
                b1 = boot_cf_diff(sd["diff_cal"], t_d1, s_see, t_s1)
                b3 = boot_cf_diff(s_d3, t_d3, s_see - b_sem, t_s3)
                bg = boot_cf_diff(sd["diff_cal"], t_dg, s_see, t_sg)
                out["pebigg_bootstrap"].append({
                    "alpha": alpha, "suite": suite, "is_cf": True,
                    "vs_see1f": b1, "vs_see3f": b3, "grp_vs_seegrp": bg,
                })
                print(
                    f"  {suite:18s} | CF dFPR DiffCal vs SaySee1F={b1['dfpr_mean']*100:+5.1f}[{b1['dfpr_ci95'][0]*100:+5.1f},{b1['dfpr_ci95'][1]*100:+5.1f}] "
                    f"| Grp vs SeeGrp={bg['dfpr_mean']*100:+5.1f}[{bg['dfpr_ci95'][0]*100:+5.1f},{bg['dfpr_ci95'][1]*100:+5.1f}] "
                    f"| Diff3F vs See3F={b3['dfpr_mean']*100:+5.1f}[{b3['dfpr_ci95'][0]*100:+5.1f},{b3['dfpr_ci95'][1]*100:+5.1f}]"
                )

    # 2. Strictly Zero-Fake Fast-to-Flagship Cascade: PE-Core-L (101.8ms) -> PE-Core-bigG-14-448 (1,001.4ms)
    # Uses direct Stage-2 handoff z_2 inside [q_lo, q_hi], calibrated via Group-Conditional & Pooled 1-View Split Conformal
    print("\n" + "=" * 140)
    print("2. STRICTLY ZERO-FAKE FAST-TO-FLAGSHIP CASCADE (100% Disjoint 1-View Fold-B): PE-Core-L (101.8ms) -> PE-Core-bigG-14-448 (1,001.4ms)")
    print("   Rule: Direct Stage-2 handoff z_2 inside Fold-A boundary band [q_lo, q_hi]; Group-Conditional (Worst-Source) Split Conformal alpha=5.0%")
    print("=" * 140)
    print(
        f"{'Suite':18s} | {'PE-L Only F/T (ms)':18s} | {'bigG Only F/T (ms)':18s} | "
        f"{'Casc~10% F/T (Call/ms)':23s} | {'Casc~20% F/T (Call/ms)':23s} | {'Speedup':8s}"
    )
    print("-" * 140)
    lat_l, lat_g, lat_d = 101.83, 1001.4, 42.62
    gamma = 2.0

    def casc_fn(z1, z2_comb, lo, hi):
        return np.where(z1 > hi, 100.0 + z1, np.where(z1 < lo, -100.0 + z1, z2_comb))

    for suite in BINARY_SUITES:
        excl = SUITE_EXCLUDE.get(suite, None)
        sl_cal = loso_l[excl]["sc_diff_cal"]["diff_cal"]
        sg_cal = loso_g[excl]["sc_diff_cal"]["diff_cal"]
        tags = loso_g[excl]["cal_src_tags"]
        assert len(sl_cal) == len(sg_cal)

        # Group-Conditional Worst-Source Split Conformal (default risk-control layer!)
        # Note: Fold-A fixed escalation bands ensure q_hi >= 2.40 so worst-source group quantile
        # never crosses the +100 sentinel boundary on small per-source subsets (n_{B,g}=125).
        # Note: ~25% of Fold-B unique photos draw the `proc` view (independent random format draws
        # between extract_features_fast and extract_step2_pebigg; zero Fold-A photo overlap).
        tl = group_conformal_quantile(sl_cal, tags, 0.05)
        tg = group_conformal_quantile(sg_cal, tags, 0.05)
        tc10 = group_conformal_quantile(casc_fn(sl_cal, sg_cal, 1.25, 2.40), tags, 0.05)
        tc20 = group_conformal_quantile(casc_fn(sl_cal, sg_cal, 0.85, 2.55), tags, 0.05)
        # Also record pooled thresholds
        tl_p = conformal_quantile(sl_cal, 0.05)
        tg_p = conformal_quantile(sg_cal, 0.05)
        tc10_p = conformal_quantile(casc_fn(sl_cal, sg_cal, 1.25, 2.40), 0.05)
        tc20_p = conformal_quantile(casc_fn(sl_cal, sg_cal, 0.85, 2.55), 0.05)

        dl = _load("pe", suite); dg = _load("pebigg", suite)
        assert np.array_equal(dl["sample_id"], dg["sample_id"])
        y = (1 - dl["label"]).astype(np.int64) if suite == "ai_vs_real" else dl["label"]
        zl = loso_l[excl]["calibrator"].score_all(dl["z_5crop"])["diff_cal"]
        zg = loso_g[excl]["calibrator"].score_all(dg["z_5crop"])["diff_cal"]

        el = eval_binary_at_tau(y, zl, tl)
        eg = eval_binary_at_tau(y, zg, tg)
        ec10 = eval_binary_at_tau(y, casc_fn(zl, zg, 1.25, 2.40), tc10)
        ec20 = eval_binary_at_tau(y, casc_fn(zl, zg, 0.85, 2.55), tc20)
        ec10_p = eval_binary_at_tau(y, casc_fn(zl, zg, 1.25, 2.40), tc10_p)
        ec20_p = eval_binary_at_tau(y, casc_fn(zl, zg, 0.85, 2.55), tc20_p)
        c10 = float(np.mean((zl >= 1.25) & (zl <= 2.40)))
        c20 = float(np.mean((zl >= 0.85) & (zl <= 2.55)))
        ms10 = lat_l + c10 * lat_g
        ms20 = lat_l + c20 * lat_g
        sp10 = lat_g / ms10
        print(
            f"{suite:18s} | {el['fpr']*100:4.1f}/{el['tpr']*100:4.1f} (102ms) | "
            f"{eg['fpr']*100:4.1f}/{eg['tpr']*100:4.1f} (1001m) | "
            f"{ec10['fpr']*100:4.1f}/{ec10['tpr']*100:4.1f} ({c10*100:4.1f}%/{ms10:4.0f}ms) | "
            f"{ec20['fpr']*100:4.1f}/{ec20['tpr']*100:4.1f} ({c20*100:4.1f}%/{ms20:4.0f}ms) | {sp10:5.1f}x"
        )
        out["fast_to_flagship_cascade"].append({
            "suite": suite,
            "pe_l_fpr": el["fpr"], "pe_l_tpr": el["tpr"], "pe_l_auc": float(roc_auc_score(y, zl)),
            "bigg_fpr": eg["fpr"], "bigg_tpr": eg["tpr"], "bigg_auc": float(roc_auc_score(y, zg)),
            "c10_fpr": ec10["fpr"], "c10_tpr": ec10["tpr"], "c10_call": c10, "c10_ms": ms10, "c10_speedup": sp10,
            "c20_fpr": ec20["fpr"], "c20_tpr": ec20["tpr"], "c20_call": c20, "c20_ms": ms20, "c20_speedup": lat_g / ms20,
            "c10_pooled_fpr": ec10_p["fpr"], "c10_pooled_tpr": ec10_p["tpr"],
            "c20_pooled_fpr": ec20_p["fpr"], "c20_pooled_tpr": ec20_p["tpr"],
        })

    # 3. Flagship Orthogonal Peer Cascade: PE-Core-bigG-14-448 (1,001.4ms) -> DINOv3-L-Full (42.6ms) using T_LSE
    print("\n" + "=" * 124)
    print("3. FLAGSHIP ORTHOGONAL PEER CASCADE (100% Disjoint 1-View Fold-B): PE-Core-bigG (1,001ms) -> DINOv3-L-Full (42.6ms) | T_LSE Grp")
    print("=" * 124)
    print(f"{'Suite':18s} | {'bigG Only F/T':14s} | {'DINOv3 Only F/T':15s} | {'LSE-Full F/T':14s} | {'Casc~10% F/T (Call/ms)':24s}")
    print("-" * 124)
    for suite in BINARY_SUITES:
        excl = SUITE_EXCLUDE.get(suite, None)
        sg_cal = loso_g[excl]["sc_diff_cal"]["diff_cal"]
        sd_cal = loso_d[excl]["sc_diff_cal"]["diff_cal"]
        tags = loso_g[excl]["cal_src_tags"]
        lse_cal = np.logaddexp(gamma * sg_cal, gamma * sd_cal) / gamma - np.log(2.0) / gamma

        tg = group_conformal_quantile(sg_cal, tags, 0.05)
        td = group_conformal_quantile(sd_cal, tags, 0.05)
        tlse = group_conformal_quantile(lse_cal, tags, 0.05)
        tc = group_conformal_quantile(casc_fn(sg_cal, lse_cal, 1.10, 2.10), tags, 0.05)

        dg = _load("pebigg", suite); dd = _load("dino", suite)
        assert np.array_equal(dg["sample_id"], dd["sample_id"])
        y = (1 - dg["label"]).astype(np.int64) if suite == "ai_vs_real" else dg["label"]
        zg = loso_g[excl]["calibrator"].score_all(dg["z_5crop"])["diff_cal"]
        zd = loso_d[excl]["calibrator"].score_all(dd["z_5crop"])["diff_cal"]
        zlse = np.logaddexp(gamma * zg, gamma * zd) / gamma - np.log(2.0) / gamma

        eg = eval_binary_at_tau(y, zg, tg)
        ed = eval_binary_at_tau(y, zd, td)
        el = eval_binary_at_tau(y, zlse, tlse)
        ec = eval_binary_at_tau(y, casc_fn(zg, zlse, 1.10, 2.10), tc)
        call_r = float(np.mean((zg >= 1.10) & (zg <= 2.10)))
        ms_c = lat_g + call_r * lat_d
        tag_s = suite + ("*" if suite.startswith("openfake") else "")
        print(
            f"{tag_s:18s} | {eg['fpr']*100:4.1f}/{eg['tpr']*100:4.1f}     | {ed['fpr']*100:4.1f}/{ed['tpr']*100:4.1f}      | "
            f"{el['fpr']*100:4.1f}/{el['tpr']*100:4.1f}     | {ec['fpr']*100:4.1f}/{ec['tpr']*100:4.1f} ({call_r*100:4.1f}%/{ms_c:6.1f}ms)"
        )
        out["flagship_to_dino_cascade"].append({
            "suite": suite,
            "bigg_fpr": eg["fpr"], "bigg_tpr": eg["tpr"],
            "dino_fpr": ed["fpr"], "dino_tpr": ed["tpr"],
            "lse_fpr": el["fpr"], "lse_tpr": el["tpr"],
            "casc_fpr": ec["fpr"], "casc_tpr": ec["tpr"], "casc_call": call_r, "casc_ms": ms_c,
        })

    out_p = RES_DIR / "pebigg_cascade_and_boot.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
