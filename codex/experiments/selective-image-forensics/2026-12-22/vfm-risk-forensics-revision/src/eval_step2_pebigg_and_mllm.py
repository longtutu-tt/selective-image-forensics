"""
Step 2 Reviewer-Proof Evaluation (v3 — Strict 1-View Theorem-1 + Balanced Covariance + Unit-Norm 3F + Matched-5%FPR):
1. Flagship PE-Core-bigG-14-448 (exact SaySee backbone!):
   - Compares Raw Say vs SaySee (1-Family & 3-Family, unit-norm!) vs CtrZ-See vs DiffCal (Ours, Pooled & Grp)
     vs DiffCal-3F (Ours, properly re-centered on Fold A) at alpha in {5%, 1%} under strict 1-view-per-unique-photo
     Split Conformal (Theorem 1).
2. Fixed Unit-Norm 3-Family Apples-to-Apples on PE-Core-L (`pe_3family_comparison.json`).
3. Expanded 2,000-image MLLMGenSet-Large Confound-Free Audit across ALL available models:
   - Reports BOTH Strictly Matched-5%FPR TPR (`T@5`) AND Deployed Split-Conformal `(FPR/TPR)` for Raw, SaySee,
     DiffCal, and DiffCal-Grp, eliminating any unaligned-FPR cross-backbone comparison!
   - Evaluates ALL, PNG-ONLY (451R/1000F), Hybrid PNG-ONLY (449R/345F), Texture (181R/349F), Structure (217R/306F),
     min_side>=700 (114R/999F), and per-generator (FLUX.2, GPT Image 2, Nano Banana 2, Qwen Image 2.1).
"""

from __future__ import annotations
import json
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from scipy.special import softmax

from run_kill_tests import _load, SeeCalibrator, conformal_quantile, eval_binary_at_tau, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle, BINARY_SUITES, CF_SUITES, SUITE_EXCLUDE
from eval_step1_continuous_cal import (
    fit_loso_calibrators,
    load_source_views,
    group_conformal_quantile,
    cdr_metrics,
    tpr_at_exact_fpr,
)


class SemanticFamilySee:
    """
    Faithful real-only Image-Type / Content family calibrator following SaySee Sec. 4.3 (Eq. 7-8):
    uses unit-norm w_unit, assigns real-only Fold-A images to zero-shot text prototypes,
    fits Ledoit-Wolf shared within-class GDA, and applies one-sided positive offset clipping max(o, 0).
    """

    def __init__(self, z_real: np.ndarray, text_embs: np.ndarray, w_unit: np.ndarray, ref_idx: int | None = 0, min_count: int = 12):
        self.w = w_unit.astype(np.float64)
        self.w /= max(np.linalg.norm(self.w), 1e-12)
        self.active = False
        z64 = z_real.astype(np.float64)
        te = text_embs.astype(np.float64)
        te /= np.clip(np.linalg.norm(te, axis=-1, keepdims=True), 1e-12, None)
        assign = np.argmax(z64 @ te.T, axis=-1)

        s_all = z64 @ self.w
        if ref_idx is not None and np.sum(assign == ref_idx) >= min_count:
            ref_score = float(s_all[assign == ref_idx].mean())
        else:
            ref_score = float(s_all.mean())

        mus, offs, res_list, valid_ids = [], [], [], []
        for k in range(len(te)):
            m = (assign == k)
            if np.sum(m) >= min_count:
                mk = z64[m].mean(axis=0)
                mus.append(mk)
                offs.append(max(0.0, float(s_all[m].mean() - ref_score)))
                res_list.append(z64[m] - mk[None, :])
                valid_ids.append(k)

        if len(mus) < 2:
            return

        self.active = True
        self.mu = np.vstack(mus)
        self.offsets = np.array(offs, dtype=np.float64)
        res = np.vstack(res_list)
        cov = LedoitWolf().fit(res).covariance_
        prec = np.linalg.pinv(cov + 1e-4 * np.eye(z64.shape[1]), rcond=1e-5)
        self.gA = self.mu @ prec
        self.gc = -0.5 * np.sum(self.gA * self.mu, axis=1)

        mask_v = np.isin(assign, valid_ids)
        zv = z64[mask_v]
        yv = np.array([valid_ids.index(a) for a in assign[mask_v]])
        logits = zv @ self.gA.T + self.gc[None, :]
        rng = np.random.default_rng(11)
        perm = rng.permutation(len(yv))
        iv = perm[: max(1, len(yv) // 4)]
        best_lam, best_nll = 0.05, 1e18
        for lam in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]:
            p = softmax(lam * logits[iv], axis=-1)
            nll = float(-np.mean(np.log(np.clip(p[np.arange(len(iv)), yv[iv]], 1e-12, None))))
            if nll < best_nll:
                best_nll, best_lam = nll, lam
        self.lam = best_lam

    def offset(self, z: np.ndarray) -> np.ndarray:
        if not self.active:
            return np.zeros(len(z), dtype=np.float64)
        p = softmax(self.lam * (z.astype(np.float64) @ self.gA.T + self.gc[None, :]), axis=-1)
        return p @ self.offsets


def attach_3family_to_loso(prefix: str, loso: dict, type_embs: np.ndarray, content_embs: np.ndarray):
    """Attach unit-norm faithful 3-family (Type + Content) calibrators strictly fitted on Fold A."""
    sv = load_source_views(prefix, with_ids=True)
    for excl, mp in loso.items():
        ks = [k for k in sv if k != excl]
        cal = mp["calibrator"]
        w_unit = cal.w
        z_fa_clean = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in ks])
        z_fa_all = np.vstack([sv[k][vn][: len(sv[k]["clean"]) // 2] for k in ks for vn in ["clean", "proc", "comp1", "comp2"]])
        f_type = SemanticFamilySee(z_fa_clean, type_embs, w_unit, ref_idx=0)
        f_cont = SemanticFamilySee(z_fa_clean, content_embs, w_unit, ref_idx=None)

        # Properly re-center and scale DiffCal-3F on Fold A AFTER subtracting b_sem!
        b_sem_fa = f_type.offset(z_fa_all) + f_cont.offset(z_fa_all)
        res_3f_fa = cal.score_all(z_fa_all)["diff_mean"] - b_sem_fa
        mu0_3f = float(res_3f_fa.mean())
        sig0_3f = float(max(np.std(res_3f_fa), 1e-6))

        # Evaluate on strict 1-view-per-unique-photo Fold B!
        z_cal = mp["Z_cal"]
        b_sem_cal = f_type.offset(z_cal) + f_cont.offset(z_cal)
        mp["f_type"] = f_type
        mp["f_cont"] = f_cont
        mp["mu0_3f"] = mu0_3f
        mp["sigma0_3f"] = sig0_3f
        mp["sc_see3f_cal"] = mp["sc_see_cal"]["see"] - b_sem_cal
        mp["sc_diff3f_cal"] = (mp["sc_diff_cal"]["diff_mean"] - b_sem_cal - mu0_3f) / sig0_3f


def load_pebigg_bundle():
    say = dict(np.load(FEAT_DIR / "pebigg_say_directions.npz", allow_pickle=True))
    w_unit = say["w_say"].astype(np.float64)
    w_unit /= max(np.linalg.norm(w_unit), 1e-12)
    proto = dict(np.load(FEAT_DIR / "pebigg_proto_fmt.npz", allow_pickle=True))
    see = SeeCalibrator(proto["z_grid"].astype(np.float64), list(proto["cond_names"]), w_unit)
    loso = fit_loso_calibrators("pebigg", see)
    attach_3family_to_loso("pebigg", loso, say["type_embs"], say["content_embs"])
    return see, loso


def eval_pebigg_full(alphas=(0.05, 0.01)) -> list[dict]:
    if not (FEAT_DIR / "pebigg_cf_webp50.npz").exists():
        print("[WAIT] pebigg features not complete yet; skipping PE-Core-bigG section.")
        return []

    see, loso = load_pebigg_bundle()
    suites_bin = BINARY_SUITES + ["openfake_reddit_cap1024", "mllml_clean", "mllml_chain", "mllml_matched768"]
    suites_all = [s for s in suites_bin if (FEAT_DIR / f"pebigg_{s}.npz").exists()] + CF_SUITES

    rows = []
    for alpha in alphas:
        c0 = loso[None]["calibrator"]
        n_b0 = loso[None]["n_cal"]
        print("\n" + "=" * 172)
        print(
            f"FLAGSHIP PE-Core-bigG-14-448 (EXACT SAYSEE BACKBONE): alpha={alpha*100:.1f}% | K={c0.n_prototypes} "
            f"| diff-R2={c0.val_r2:.3f} | Strict 1-View Theorem-1 Split Conformal (n_B={n_b0} unique photos)"
        )
        print("=" * 172)
        print(
            f"{'Suite':23s} | {'Raw AUC F/T':15s} | {'SaySee1F F/T':15s} | {'SaySee3F F/T':15s} | "
            f"{'CtrZ AUC F/T':15s} | {'DiffCal F/T':15s} | {'Diff3F F/T':15s} | {'DiffCal-Grp':15s} | {'Diff3F-Grp':15s}"
        )
        print("-" * 172)

        for suite in suites_all:
            excl = SUITE_EXCLUDE.get(suite, None)
            mp = loso[excl]
            cal = mp["calibrator"]
            see_u = mp["see_unit"]
            mu_ref = mp["mu_ref"]
            tags_cal = mp["cal_src_tags"]

            taus = {
                "raw": conformal_quantile(mp["sc_see_cal"]["raw"], alpha),
                "see1f": conformal_quantile(mp["sc_see_cal"]["see"], alpha),
                "see3f": conformal_quantile(mp["sc_see3f_cal"], alpha),
                "see1f_grp": group_conformal_quantile(mp["sc_see_cal"]["see"], tags_cal, alpha),
                "ctrz": conformal_quantile(mp["sc_see_cal"]["ctrz"], alpha),
                "diff_cal": conformal_quantile(mp["sc_diff_cal"]["diff_cal"], alpha),
                "diff_grp": group_conformal_quantile(mp["sc_diff_cal"]["diff_cal"], tags_cal, alpha),
                "diff3f": conformal_quantile(mp["sc_diff3f_cal"], alpha),
                "diff3f_grp": group_conformal_quantile(mp["sc_diff3f_cal"], tags_cal, alpha),
            }

            d_s = _load("pebigg", suite)
            if suite == "ai_vs_real":
                d_s["label"] = (1 - d_s["label"]).astype(np.int64)
            z_t = d_s["z_5crop"]
            s_see = see_u.score_all(z_t)
            b_sem = mp["f_type"].offset(z_t) + mp["f_cont"].offset(z_t)
            s_diff = cal.score_all(z_t)
            s_d3 = (s_diff["diff_mean"] - b_sem - mp["mu0_3f"]) / mp["sigma0_3f"]
            s_map = {
                "raw": s_see["raw"],
                "see1f": s_see["see"],
                "see3f": s_see["see"] - b_sem,
                "see1f_grp": s_see["see"],
                "ctrz": (s_see["see"] - mu_ref) / s_see["cond_std"],
                "diff_cal": s_diff["diff_cal"],
                "diff_grp": s_diff["diff_cal"],
                "diff3f": s_d3,
                "diff3f_grp": s_d3,
            }
            cdr_v, br_v = cdr_metrics(s_diff["raw"], s_diff["diff_cal"], s_diff["offset_b"])
            is_cf = suite in CF_SUITES
            rec = {"backbone": "PE-Core-bigG-14-448", "alpha": alpha, "suite": suite, "is_cf": is_cf, "cdr": cdr_v, "b_std_ratio": br_v}
            cols = []
            show_keys = ["raw", "see1f", "see3f", "ctrz", "diff_cal", "diff3f", "diff_grp", "diff3f_grp"]
            if not is_cf:
                y = d_s["label"]
                for m in show_keys + ["see1f_grp"]:
                    auc = float(roc_auc_score(y, s_map[m]))
                    ev = eval_binary_at_tau(y, s_map[m], taus[m])
                    rec[f"{m}_auc"], rec[f"{m}_fpr"], rec[f"{m}_tpr"], rec[f"{m}_ppv5"] = auc, ev["fpr"], ev["tpr"], ev["ppv_pi5"]
                    rec[f"{m}_t5_exact"] = tpr_at_exact_fpr(y, s_map[m], 0.05)
                    if m in show_keys:
                        cols.append(f"{auc*100:4.1f} {ev['fpr']*100:4.1f}/{ev['tpr']*100:4.1f}")
                # Backward-compatible aliases for plotting
                rec["diff_het_auc"], rec["diff_het_fpr"], rec["diff_het_tpr"] = rec["diff_cal_auc"], rec["diff_cal_fpr"], rec["diff_cal_tpr"]
                print(f"{suite:23s} | " + " | ".join(f"{c:15s}" for c in cols))
            else:
                for m in show_keys + ["see1f_grp"]:
                    fpr = float(np.mean(s_map[m] > taus[m]))
                    rec[f"{m}_fpr"] = fpr
                    if m in show_keys:
                        cols.append(f"  CF FPR={fpr*100:4.1f}%")
                rec["diff_het_fpr"] = rec["diff_cal_fpr"]
                print(f"{suite:23s} | " + " | ".join(f"{c:15s}" for c in cols))
            rows.append(rec)
    return rows


def eval_pe_l_3family() -> list[dict]:
    """Fixed unit-norm 3-family comparison on PE-Core-L under strict 1-view Theorem-1 Split Conformal."""
    tc_p = FEAT_DIR / "pe_type_content_embs.npz"
    if not tc_p.exists():
        return []
    tc = dict(np.load(tc_p, allow_pickle=True))
    _, see, _, _, _ = load_backbone_bundle("pe", mode="say")
    loso = fit_loso_calibrators("pe", see)
    attach_3family_to_loso("pe", loso, tc["type_embs"], tc["content_embs"])

    suites = BINARY_SUITES + ["mllml_clean", "mllml_matched768"] + CF_SUITES
    rows = []
    for alpha in (0.05, 0.01):
        for suite in suites:
            excl = SUITE_EXCLUDE.get(suite, None)
            mp = loso[excl]
            cal = mp["calibrator"]
            see_u = mp["see_unit"]
            tags = mp["cal_src_tags"]
            t_s1 = conformal_quantile(mp["sc_see_cal"]["see"], alpha)
            t_s3 = conformal_quantile(mp["sc_see3f_cal"], alpha)
            t_d1 = conformal_quantile(mp["sc_diff_cal"]["diff_cal"], alpha)
            t_d3 = conformal_quantile(mp["sc_diff3f_cal"], alpha)
            t_d1g = group_conformal_quantile(mp["sc_diff_cal"]["diff_cal"], tags, alpha)
            t_d3g = group_conformal_quantile(mp["sc_diff3f_cal"], tags, alpha)

            d_s = _load("pe", suite)
            if suite == "ai_vs_real":
                d_s["label"] = (1 - d_s["label"]).astype(np.int64)
            z = d_s["z_5crop"]
            s1 = see_u.score_all(z)["see"]
            b_sem = mp["f_type"].offset(z) + mp["f_cont"].offset(z)
            s3 = s1 - b_sem
            sd = cal.score_all(z)
            d1 = sd["diff_cal"]
            d3 = (sd["diff_mean"] - b_sem - mp["mu0_3f"]) / mp["sigma0_3f"]

            is_cf = suite in CF_SUITES
            rec = {"backbone": "PE-Core-L", "alpha": alpha, "suite": suite, "is_cf": is_cf}
            if is_cf:
                rec.update({
                    "see1f_fpr": float((s1 > t_s1).mean()), "see3f_fpr": float((s3 > t_s3).mean()),
                    "diff1f_fpr": float((d1 > t_d1).mean()), "diff3f_fpr": float((d3 > t_d3).mean()),
                    "diff1f_grp_fpr": float((d1 > t_d1g).mean()), "diff3f_grp_fpr": float((d3 > t_d3g).mean()),
                })
            else:
                y = d_s["label"]
                for nm, sc, tv in [("see1f", s1, t_s1), ("see3f", s3, t_s3), ("diff1f", d1, t_d1), ("diff3f", d3, t_d3), ("diff1f_grp", d1, t_d1g), ("diff3f_grp", d3, t_d3g)]:
                    ev = eval_binary_at_tau(y, sc, tv)
                    rec[f"{nm}_auc"] = float(roc_auc_score(y, sc))
                    rec[f"{nm}_fpr"] = ev["fpr"]
                    rec[f"{nm}_tpr"] = ev["tpr"]
            rows.append(rec)
    with open(RES_DIR / "pe_3family_comparison.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return rows


def eval_mllm_large_confound_free() -> list[dict]:
    meta = dict(np.load(FEAT_DIR / "mllml_meta.npz", allow_pickle=True))
    y = meta["label"]; src = meta["source"]; codec = meta["codec"]; ms = meta["min_side"]
    cat = np.array([str(s).split("/")[1] for s in src])
    gen = np.array([str(s).split("/")[0] for s in src])

    models_spec = [
        ("PE-Core-bigG-14-448 (ZS)", "pebigg", "say"),
        ("PE-Core-L-14-336 (ZS)", "pe", "say"),
        ("SigLIP2-L-384 (ZS)", "siglip2", "say"),
        ("SigLIP2-L-384 (Probe)", "siglip2", "openfake_clean"),
        ("DINOv3-L-Full (Probe)", "dino", "openfake_full"),
    ]

    subsets = [
        ("ALL (1000R/1000F)", np.ones(len(y), dtype=bool)),
        ("PNG-ONLY (451R/1000F)", codec == "PNG"),
        ("Hybrid PNG-ONLY (449R/345F)", (cat == "Hybrid Images") & (codec == "PNG")),
        ("Texture (181R/349F)", cat == "Texture Images"),
        ("Structure (217R/306F)", cat == "Structure Images"),
        ("min_side>=700 (114R/999F)", ms >= 700),
    ]

    rows = []
    print("\n" + "=" * 156)
    print("EXPANDED MLLMGenSet-Large (n=2,000, 451 Real PNGs) CONFOUND-FREE AUDIT (Strict 1-View Split Conformal + EXACT Matched-5%FPR TPR [T@5])")
    print("=" * 156)

    for label, prefix, mode in models_spec:
        if not (FEAT_DIR / f"{prefix}_mllml_clean.npz").exists():
            continue
        if prefix == "pebigg":
            see, loso = load_pebigg_bundle()
        else:
            _, see, _, _, _ = load_backbone_bundle(prefix, mode=mode)
            loso = fit_loso_calibrators(prefix, see)

        mp = loso[None]
        cal = mp["calibrator"]
        see_u = mp["see_unit"]
        mu_ref = mp["mu_ref"]
        tags = mp["cal_src_tags"]
        t_raw = conformal_quantile(mp["sc_see_cal"]["raw"], 0.05)
        t_see = conformal_quantile(mp["sc_see_cal"]["see"], 0.05)
        t_dc = conformal_quantile(mp["sc_diff_cal"]["diff_cal"], 0.05)
        t_dg = group_conformal_quantile(mp["sc_diff_cal"]["diff_cal"], tags, 0.05)

        print(f"\n--- {label} ---")
        for cond in ["mllml_clean", "mllml_chain", "mllml_matched768"]:
            if not (FEAT_DIR / f"{prefix}_{cond}.npz").exists():
                continue
            d = _load(prefix, cond)
            z = d["z_5crop"]
            ss = see_u.score_all(z)
            sd = cal.score_all(z)
            scores_m = {
                "raw": (ss["raw"], t_raw),
                "see": (ss["see"], t_see),
                "diff_cal": (sd["diff_cal"], t_dc),
                "diff_grp": (sd["diff_cal"], t_dg),
            }
            for sname, mask in subsets:
                if cond == "mllml_chain" and sname not in ("ALL (1000R/1000F)", "PNG-ONLY (451R/1000F)", "Hybrid PNG-ONLY (449R/345F)"):
                    continue
                ys = y[mask]
                rec = {"model": label, "cond": cond, "subset": sname, "n_real": int((ys == 0).sum()), "n_fake": int((ys == 1).sum())}
                parts = []
                for m, (sc, tv) in scores_m.items():
                    sm = sc[mask]
                    auc = float(roc_auc_score(ys, sm))
                    ev = eval_binary_at_tau(ys, sm, tv)
                    t5 = tpr_at_exact_fpr(ys, sm, 0.05)
                    rec[f"{m}_auc"], rec[f"{m}_fpr"], rec[f"{m}_tpr"], rec[f"{m}_t5_exact"] = auc, ev["fpr"], ev["tpr"], t5
                    parts.append(f"{m}={auc*100:4.1f}%({ev['fpr']*100:4.1f}/{ev['tpr']*100:4.1f} [T@5={t5*100:4.1f}])")
                # Backward-compatible aliases
                rec["diff_het_auc"], rec["diff_het_fpr"], rec["diff_het_tpr"], rec["diff_het_t5_exact"] = (
                    rec["diff_cal_auc"], rec["diff_cal_fpr"], rec["diff_cal_tpr"], rec["diff_cal_t5_exact"]
                )
                rows.append(rec)
                print(f"  {cond:17s} | {sname:28s} | " + " | ".join(parts))

            # Per-generator breakdown (clean & matched768)
            if cond in ("mllml_clean", "mllml_matched768"):
                sc_dc = sd["diff_cal"]
                g_parts = []
                for gname in ["FLUX.2", "GPT Image 2", "Nano Banana 2", "Qwen Image 2.1"]:
                    mg = (y == 0) | (gen == gname)
                    yg = (gen[mg] == gname).astype(int)
                    auc_g = float(roc_auc_score(yg, sc_dc[mg]))
                    t5_g = tpr_at_exact_fpr(yg, sc_dc[mg], 0.05)
                    tpr_g = float(np.mean(sc_dc[gen == gname] > t_dg))
                    g_parts.append(f"{gname}:{auc_g*100:4.1f}%/T@5={t5_g*100:4.1f}%/Grp={tpr_g*100:4.1f}%")
                print(f"    Per-Gen (DiffCal) [{cond}]: " + " | ".join(g_parts))

        # OpenFake-Reddit vs OpenFake-Reddit-Cap1024
        for rcond in ["openfake_reddit", "openfake_reddit_cap1024"]:
            if not (FEAT_DIR / f"{prefix}_{rcond}.npz").exists():
                continue
            dr = _load(prefix, rcond)
            zr, yr = dr["z_5crop"], dr["label"]
            ss = see_u.score_all(zr)
            sd = cal.score_all(zr)
            er_raw = eval_binary_at_tau(yr, ss["raw"], t_raw)
            er_dc = eval_binary_at_tau(yr, sd["diff_cal"], t_dc)
            er_dg = eval_binary_at_tau(yr, sd["diff_cal"], t_dg)
            print(
                f"  {rcond:24s} | Raw={roc_auc_score(yr, ss['raw'])*100:4.1f}%({er_raw['fpr']*100:4.1f}/{er_raw['tpr']*100:4.1f}) "
                f"| See={roc_auc_score(yr, ss['see'])*100:4.1f}% "
                f"| DiffCal={roc_auc_score(yr, sd['diff_cal'])*100:4.1f}%({er_dc['fpr']*100:4.1f}/{er_dc['tpr']*100:4.1f}) "
                f"| DiffGrp=({er_dg['fpr']*100:4.1f}/{er_dg['tpr']*100:4.1f})"
            )
    return rows


def main():
    out = {}
    out["pebigg_full"] = eval_pebigg_full(alphas=(0.05, 0.01))
    out["pe_l_3family"] = eval_pe_l_3family()
    out["mllm_large"] = eval_mllm_large_confound_free()
    out_p = RES_DIR / "step2_pebigg_and_mllm_summary.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
