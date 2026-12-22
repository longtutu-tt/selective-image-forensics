"""
Final Reviewer-Proof Statistical Audit (v3 — 100% Strict 1-View Theorem-1 + Leak-Free Single-Variable Ablation):
1. 1,000-Bootstrap 95% CIs for DiffCal vs SaySee, DiffCal-Grp vs SaySee-Grp, and DiffCal vs CtrZ
   across all 4 models (PE-Core-L, SigLIP2-ZS, SigLIP2-Probe, DINOv3-L-Full) at BOTH alpha=5% AND alpha=1%,
   printing EVERY line cleanly for both alpha levels!
2. STRICTLY SINGLE-VARIABLE, ZERO-LOSO-LEAK Semantic Covariance Diversity Ablation:
   - FREEZES `pair_sources` = ["coco", "aivr20k_real"] and FREEZES 1-view Fold-B `Z_cal` = ["coco", "aivr20k_real"]
     across ALL THREE settings! ONLY the unlabeled real sources inside Sigma_sem vary:
       (a) 1-Src (COCO-only Sigma_f)
       (b) 2-Src (COCO + AIVR Sigma_sem)
       (c) 3-Src (+LAION Reals Sigma_sem)
   - Evaluates strictly on 100% NON-OVERLAPPING held-out suites:
       * `cf_rescale_bicubic`, `openfake_core`, `mllmgenset_clean` across ALL 3 settings (ZERO overlap with COCO/AIVR/LAION!)
       * `wildfake_chain` ONLY across 1-Src vs 2-Src LOSO (explicitly masked N/A for 3-Src so zero LAION overlap!).
3. Exact CPU wall-clock latency (ms/img) of DiffCal scoring.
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
from sklearn.covariance import LedoitWolf
from sklearn.cluster import MiniBatchKMeans
from scipy.special import softmax

from run_kill_tests import conformal_quantile, ppv_at_pi, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle, BINARY_SUITES, CF_SUITES, SUITE_EXCLUDE
from eval_step1_continuous_cal import (
    fit_loso_calibrators,
    load_source_views,
    sample_1view_fold_b_from_indices,
    group_conformal_quantile,
)


def boot_binary_diff(y, s_new, t_new, s_ref, t_ref, n_boot=1000, seed=2026):
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    p_new = (s_new > t_new).astype(np.float64)
    p_ref = (s_ref > t_ref).astype(np.float64)
    dfpr, dtpr, dppv5 = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        b0 = rng.choice(i0, len(i0), replace=True)
        b1 = rng.choice(i1, len(i1), replace=True)
        fn, tn = float(p_new[b0].mean()), float(p_new[b1].mean())
        fr, tr = float(p_ref[b0].mean()), float(p_ref[b1].mean())
        dfpr[b] = fn - fr
        dtpr[b] = tn - tr
        dppv5[b] = ppv_at_pi(tn, fn, 0.05) - ppv_at_pi(tr, fr, 0.05)
    return {
        "dfpr_mean": float(dfpr.mean()), "dfpr_ci95": [float(np.percentile(dfpr, 2.5)), float(np.percentile(dfpr, 97.5))],
        "dtpr_mean": float(dtpr.mean()), "dtpr_ci95": [float(np.percentile(dtpr, 2.5)), float(np.percentile(dtpr, 97.5))],
        "dppv5_mean": float(dppv5.mean()), "dppv5_ci95": [float(np.percentile(dppv5, 2.5)), float(np.percentile(dppv5, 97.5))],
    }


def boot_cf_diff(s_new, t_new, s_ref, t_ref, n_boot=1000, seed=2026):
    rng = np.random.default_rng(seed)
    p_new = (s_new > t_new).astype(np.float64)
    p_ref = (s_ref > t_ref).astype(np.float64)
    n = len(p_new)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = float(p_new[idx].mean() - p_ref[idx].mean())
    return {
        "dfpr_mean": float(diffs.mean()),
        "dfpr_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
    }


def semantic_cov_ablation(prefix: str, mode: str, label: str) -> list[dict]:
    """
    100% Single-Variable Leak-Free Semantic Covariance Ablation:
    FREEZES pair_sources = [coco, aivr20k_real] AND FREEZES 1-view Fold-B Z_cal = [coco, aivr20k_real]
    identically across ALL 3 covariance levels! Only `cov_sources` changes.
    """
    data, see, _, _, _ = load_backbone_bundle(prefix, mode=mode)
    w = see.w_unit.astype(np.float64)
    d = len(w)
    P = np.eye(d) - np.outer(w, w)
    zg = np.load(FEAT_DIR / f"{prefix}_proto_fmt.npz")["z_grid"].astype(np.float64)
    z_ref = zg[:, see.ref_idx, :]
    z_ref_mean = z_ref.mean(0)
    z_ref_p = np.repeat(zg[:, see.ref_idx:see.ref_idx + 1, :], zg.shape[1], axis=1).reshape(-1, d)
    z_deg_p = zg.reshape(-1, d)
    res_p = (zg - see.mu[None, :, :]).reshape(-1, d)
    cov_f = P @ LedoitWolf().fit(res_p @ P).covariance_ @ P
    ev_f, U_f = np.linalg.eigh(cov_f + 1e-4 * np.eye(d))
    inv_sqrt_f = (U_f / np.sqrt(np.clip(ev_f, 1e-6, None))) @ U_f.T

    sv = load_source_views(prefix, with_ids=True)
    # FROZEN pairs & FROZEN 1-view Fold-B calibration set across ALL 3 settings!
    frozen_sources = ["coco", "aivr20k_real"]
    f_src, f_dst, f_dcomp, f_fa = [z_ref_p], [z_deg_p], [], [z_deg_p]
    fb_idx_map = {}
    for k in frozen_sources:
        h = len(sv[k]["clean"]) // 2
        zc = sv[k]["clean"][:h]
        f_fa.append(zc)
        for vn in ["proc", "comp1", "comp2"]:
            zv = sv[k][vn][:h]
            f_src.append(zc); f_dst.append(zv); f_fa.append(zv)
            if vn != "proc":
                f_dcomp.append(zv - zc)
        f_src.append(sv[k]["comp1"][:h]); f_dst.append(sv[k]["comp2"][:h])
        fb_idx_map[k] = np.arange(h, len(sv[k]["clean"]), dtype=np.int64)

    Z_src, Z_dst = np.vstack(f_src), np.vstack(f_dst)
    ds = (Z_dst - Z_src) @ w
    D_comp = np.vstack(f_dcomp)
    Z_fa = np.vstack(f_fa)
    Z_cal, tags_cal, _ = sample_1view_fold_b_from_indices(sv, frozen_sources, fb_idx_map, seed=2026)

    # Frozen compound prototype bank (identical across all 3 covariance levels!)
    km = MiniBatchKMeans(n_clusters=45, random_state=42, batch_size=512, n_init=8).fit((D_comp @ P) @ inv_sqrt_f)
    mu_c, o_c = [], []
    for ci in range(45):
        m = (km.labels_ == ci)
        if np.sum(m) >= 8:
            db = D_comp[m].mean(0)
            mu_c.append(z_ref_mean + db); o_c.append(float(db @ w))
    mu_bank = np.vstack([see.mu, np.vstack(mu_c)])
    o_prior = np.concatenate([see.offsets / max(np.linalg.norm(see.w), 1e-12), np.array(o_c)])

    rows = []
    for setting_name, cov_sources, allow_wf in [
        ("1-Src (COCO-only Sigma_f)", [], True),
        ("2-Src LOSO (COCO+AIVR Sigma_sem)", ["coco", "aivr20k_real"], True),
        ("3-Src Diverse (+LAION Reals Sigma_sem)", ["coco", "aivr20k_real", "laion5b"], False),
    ]:
        if not cov_sources:
            cov_use = cov_f
        else:
            z_u = np.vstack([z_ref] + [sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in cov_sources])
            cov_sem = P @ LedoitWolf().fit((z_u - z_u.mean(0)) @ P).covariance_ @ P
            cov_use = P @ (0.5 * cov_f + 0.5 * cov_sem) @ P
        prec = P @ np.linalg.pinv(cov_use + 1e-4 * np.eye(d), rcond=1e-5) @ P

        gA = mu_bank @ prec
        gc = -0.5 * np.sum(gA * mu_bank, axis=1)
        L_src, L_dst, L_ref = Z_src @ gA.T + gc[None, :], Z_dst @ gA.T + gc[None, :], z_ref @ gA.T + gc[None, :]

        rng = np.random.default_rng(7); perm = rng.permutation(len(ds)); iv, it = perm[:len(ds)//5], perm[len(ds)//5:]
        Ik = np.eye(len(mu_bank))
        best_r2, best_lg, best_eg = -1e9, 0.1, 5e-3
        for lg in [0.02, 0.05, 0.1, 0.2, 0.5]:
            dp = softmax(lg * L_dst, axis=-1) - softmax(lg * L_src, axis=-1)
            rds = ds - dp @ o_prior
            Gt, rt = (dp[it].T @ dp[it]) / len(it), (dp[it].T @ rds[it]) / len(it)
            for eg in [1e-3, 5e-3, 2e-2, 0.08]:
                oc = o_prior + np.linalg.solve(Gt + eg * Ik, rt)
                r2 = 1.0 - float(np.mean((dp[iv] @ oc - ds[iv])**2)) / max(float(np.var(ds[iv])), 1e-12)
                if r2 > best_r2:
                    best_r2, best_lg, best_eg = r2, lg, eg
        dp_f = softmax(best_lg * L_dst, axis=-1) - softmax(best_lg * L_src, axis=-1)
        o = o_prior + np.linalg.solve((dp_f.T @ dp_f) / len(dp_f) + best_eg * Ik, (dp_f.T @ (ds - dp_f @ o_prior)) / len(dp_f))
        o -= float(softmax(best_lg * L_ref, axis=-1).mean(0) @ o)
        p_fa = softmax(best_lg * (Z_fa @ gA.T + gc[None, :]), axis=-1)
        res_fa = (Z_fa @ w) - (p_fa @ o)
        mu0, sig0 = float(res_fa.mean()), float(max(np.std(res_fa), 1e-6))

        def score(z):
            p = softmax(best_lg * (z @ gA.T + gc[None, :]), axis=-1)
            return ((z @ w) - (p @ o) - mu0) / sig0

        tau_p = conformal_quantile(score(Z_cal), 0.05)
        tau_g = group_conformal_quantile(score(Z_cal), tags_cal, 0.05)
        rec = {"backbone": label, "setting": setting_name, "r2": best_r2, "allow_wf": allow_wf}
        # Evaluate strictly non-overlapping suites (+ wildfake ONLY when allow_wf=True!)
        eval_list = ["cf_orig", "cf_rescale_bicubic", "openfake_core", "mllmgenset_clean"]
        if allow_wf:
            eval_list += ["wildfake_clean", "wildfake_chain"]
        for sn in eval_list:
            ds_t = data[sn]
            sc_t = score(ds_t["z_5crop"])
            if sn.startswith("cf_"):
                rec[f"{sn}_fpr"] = float(np.mean(sc_t > tau_p))
                rec[f"{sn}_grp_fpr"] = float(np.mean(sc_t > tau_g))
            else:
                yt = ds_t["label"]
                rec[f"{sn}_auc"] = float(roc_auc_score(yt, sc_t))
                rec[f"{sn}_fpr"] = float(np.mean(sc_t[yt == 0] > tau_p))
                rec[f"{sn}_tpr"] = float(np.mean(sc_t[yt == 1] > tau_p))
                rec[f"{sn}_grp_fpr"] = float(np.mean(sc_t[yt == 0] > tau_g))
                rec[f"{sn}_grp_tpr"] = float(np.mean(sc_t[yt == 1] > tau_g))

        wf_str = (
            f"WF-Ch {rec['wildfake_chain_auc']*100:4.1f}% F={rec['wildfake_chain_fpr']*100:4.1f}% (Grp={rec['wildfake_chain_grp_fpr']*100:4.1f}%)"
            if allow_wf else "WF-Ch [MASKED: LAION-in-Cov]"
        )
        print(
            f"  [{label:24s}] {setting_name:38s} | {wf_str:32s} "
            f"| MLLM-Cl {rec['mllmgenset_clean_auc']*100:4.1f}% T={rec['mllmgenset_clean_tpr']*100:4.1f}% "
            f"| CF-Resc F={rec['cf_rescale_bicubic_fpr']*100:4.1f}% (Grp={rec['cf_rescale_bicubic_grp_fpr']*100:4.1f}%)",
            flush=True,
        )
        rows.append(rec)
    return rows


def main():
    out = {"bootstrap_vs_saysee": [], "bootstrap_grp_vs_seegrp": [], "bootstrap_vs_ctrz": [], "sem_cov_ablation": [], "cpu_latency": {}}

    print("=" * 136)
    print("1. 1,000-BOOTSTRAP 95% CIs (Strict 1-View-Per-Photo Theorem-1 Split Conformal, BOTH alpha=5.0% & 1.0%)")
    print("=" * 136)
    for prefix, mode, label in [
        ("pe", "say", "PE-Core-L (Zero-Shot)"),
        ("siglip2", "say", "SigLIP2-L-384 (Zero-Shot)"),
        ("siglip2", "openfake_clean", "SigLIP2-L-384 (Linear Probe)"),
        ("dino", "openfake_full", "DINOv3-L-Full (Linear Probe)"),
    ]:
        data, see, _, _, _ = load_backbone_bundle(prefix, mode=mode)
        loso = fit_loso_calibrators(prefix, see)

        if prefix == "pe":
            cal0 = loso[None]["calibrator"]
            z_bench = data["wildfake_clean"]["z_5crop"]
            for _ in range(5):
                _ = cal0.score_all(z_bench)
            t0 = time.perf_counter()
            for _ in range(100):
                _ = cal0.score_all(z_bench)
            dt_ms = (time.perf_counter() - t0) * 1000.0 / (100 * len(z_bench))
            out["cpu_latency"]["diffcal_ms_per_img"] = dt_ms
            print(f"[CPU TIMING] DiffCal score_all (D=1024, K={cal0.n_prototypes}): {dt_ms:.4f} ms/img\n", flush=True)

        for alpha in (0.05, 0.01):
            print(f"\n--- {label} (alpha={alpha*100:.1f}%, n_B={loso[None]['n_cal']} unique photos) ---")
            for suite in BINARY_SUITES + CF_SUITES:
                excl = SUITE_EXCLUDE.get(suite, None)
                mp = loso[excl]
                cal = mp["calibrator"]
                see_u = mp["see_unit"]
                mu_ref = mp["mu_ref"]
                tags = mp["cal_src_tags"]

                t_see = conformal_quantile(mp["sc_see_cal"]["see"], alpha)
                t_sg = group_conformal_quantile(mp["sc_see_cal"]["see"], tags, alpha)
                t_cz = conformal_quantile(mp["sc_see_cal"]["ctrz"], alpha)
                t_dc = conformal_quantile(mp["sc_diff_cal"]["diff_cal"], alpha)
                t_dg = group_conformal_quantile(mp["sc_diff_cal"]["diff_cal"], tags, alpha)

                d_s = data[suite]
                s_see = see_u.score_all(d_s["z_5crop"])
                s_cz = (s_see["see"] - mu_ref) / s_see["cond_std"]
                s_dc = cal.score_all(d_s["z_5crop"])["diff_cal"]

                if suite in BINARY_SUITES:
                    y = d_s["label"]
                    b_see = boot_binary_diff(y, s_dc, t_dc, s_see["see"], t_see)
                    b_grp = boot_binary_diff(y, s_dc, t_dg, s_see["see"], t_sg)
                    b_cz = boot_binary_diff(y, s_dc, t_dc, s_cz, t_cz)
                    out["bootstrap_vs_saysee"].append({"backbone": label, "alpha": alpha, "suite": suite, "is_cf": False, **b_see})
                    out["bootstrap_grp_vs_seegrp"].append({"backbone": label, "alpha": alpha, "suite": suite, "is_cf": False, **b_grp})
                    out["bootstrap_vs_ctrz"].append({"backbone": label, "alpha": alpha, "suite": suite, "is_cf": False, **b_cz})
                    print(
                        f"  {suite:18s} | Pool vs SaySee: dFPR={b_see['dfpr_mean']*100:+5.1f}[{b_see['dfpr_ci95'][0]*100:+5.1f},{b_see['dfpr_ci95'][1]*100:+5.1f}] "
                        f"dTPR={b_see['dtpr_mean']*100:+5.1f}[{b_see['dtpr_ci95'][0]*100:+5.1f},{b_see['dtpr_ci95'][1]*100:+5.1f}] "
                        f"| Grp vs SeeGrp: dFPR={b_grp['dfpr_mean']*100:+5.1f}[{b_grp['dfpr_ci95'][0]*100:+5.1f},{b_grp['dfpr_ci95'][1]*100:+5.1f}] "
                        f"dTPR={b_grp['dtpr_mean']*100:+5.1f}[{b_grp['dtpr_ci95'][0]*100:+5.1f},{b_grp['dtpr_ci95'][1]*100:+5.1f}]"
                    )
                else:
                    b_see = boot_cf_diff(s_dc, t_dc, s_see["see"], t_see)
                    b_grp = boot_cf_diff(s_dc, t_dg, s_see["see"], t_sg)
                    b_cz = boot_cf_diff(s_dc, t_dc, s_cz, t_cz)
                    out["bootstrap_vs_saysee"].append({"backbone": label, "alpha": alpha, "suite": suite, "is_cf": True, **b_see})
                    out["bootstrap_grp_vs_seegrp"].append({"backbone": label, "alpha": alpha, "suite": suite, "is_cf": True, **b_grp})
                    out["bootstrap_vs_ctrz"].append({"backbone": label, "alpha": alpha, "suite": suite, "is_cf": True, **b_cz})
                    print(
                        f"  {suite:18s} | CF Pool vs SaySee={b_see['dfpr_mean']*100:+5.1f}[{b_see['dfpr_ci95'][0]*100:+5.1f},{b_see['dfpr_ci95'][1]*100:+5.1f}] "
                        f"| Grp vs SeeGrp={b_grp['dfpr_mean']*100:+5.1f}[{b_grp['dfpr_ci95'][0]*100:+5.1f},{b_grp['dfpr_ci95'][1]*100:+5.1f}] "
                        f"| vs CtrZ={b_cz['dfpr_mean']*100:+5.1f}[{b_cz['dfpr_ci95'][0]*100:+5.1f},{b_cz['dfpr_ci95'][1]*100:+5.1f}]"
                    )

    print("\n" + "=" * 136)
    print("2. STRICTLY SINGLE-VARIABLE, ZERO-LOSO-LEAK SEMANTIC COVARIANCE ABLATION (Frozen Pairs + Frozen 1-View Z_cal)")
    print("=" * 136)
    out["sem_cov_ablation"].extend(semantic_cov_ablation("pe", "say", "PE-Core-L (Zero-Shot)"))
    out["sem_cov_ablation"].extend(semantic_cov_ablation("siglip2", "say", "SigLIP2-L-384 (Zero-Shot)"))

    out_p = RES_DIR / "final_bootstrap_and_ablation.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
