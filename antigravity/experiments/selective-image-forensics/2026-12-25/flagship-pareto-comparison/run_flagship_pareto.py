"""
Head-to-Head Pareto Comparison: Online Budget-Locked Cascade (`PE-L -> PE-bigG`)
vs Pure Standalone Flagship Model (`100% PE-Core-bigG-14-448`, Unplugged Raw & Plugged Mode-A)
(`antigravity/experiments/selective-image-forensics/2026-12-25/flagship-pareto-comparison`)

Sweeps Stage-2 budget B in {0% [PE-L only], 10%, 20%, 30%, 40%, 50%, 100% [Pure PE-bigG]}
under the EXACT SAME 100% photo-disjoint Fold-A/B split and standard k-th Split Conformal (alpha=5%),
reporting:
  - 4 non-edited counterfactual worst-case FPR (CF-W50, CF-Max)
  - Full 11-suite FPR / TPR / F1@50% / BalAcc & % of Flagship TPR retained
  - Real Mobile WeChat 199 (Frozen DOCCI-FPR / TPR AND 50-split Exact-40 Conformal TPR@4.88%)
  - Real RTX 5060 latency (ms/img) & speedup relative to Pure PE-Core-bigG (1,858.0 ms)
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
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.insert(0, str(REV_DIR / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

R7_DIR = Path(__file__).resolve().parent.parent / "full-benchmark-and-2026-baselines"
sys.path.insert(0, str(R7_DIR))

import numpy as np

from run_kill_tests import SeeCalibrator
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
    std_conformal_quantile,
    std_group_conformal_quantile,
)

OUT_DIR = Path(__file__).resolve().parent

# Exact Round 6 RTX 5060 resident latencies (ms/img)
L_STAGE1_MS = 230.0
L_BIGG_MS = 1858.0


def f1_50(tpr: float, fpr: float) -> float:
    d = 2.0 * tpr + fpr + (1.0 - tpr)
    return float((2.0 * tpr) / d) if d > 1e-12 else 0.0


def lse5(c5: np.ndarray, beta: float = 50.0) -> np.ndarray:
    m = c5.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(beta * (c5 - m)), axis=1)) / beta


def main():
    t0 = time.perf_counter()
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)

    def make_see(prefix: str):
        w = np.load(FEAT_DIR / f"{prefix}_say_directions.npz")["w_say"].astype(np.float64)
        w /= np.linalg.norm(w)
        d = np.load(FEAT_DIR / f"{prefix}_proto_fmt.npz")
        return SeeCalibrator(d["z_grid"].astype(np.float64), list(d["cond_names"]), w), w

    see_l, w_l = make_see("pe")
    see_g, w_g = make_see("pebigg")
    loso_l = models_all[("photo_grouped", "pe")]
    loso_g = models_all[("photo_grouped", "pebigg")]
    d_l = {ex: compute_clean_fold_a_b_quantiles("pe", mp) for ex, mp in loso_l.items()}
    d_g = {ex: compute_clean_fold_a_b_quantiles("pebigg", mp) for ex, mp in loso_g.items()}

    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_srcs = np.array([str(r["source"]) for r in wx_man])
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    # Preload Fold-B aligned pairs for PosTail_q75_2ViewLSE_Grp AND Raw_Grp / PosTail_q75_Grp
    fb_aligned = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        z5l, _, _ = load_fold_b_z("pe", loso_l[ex])
        zcl = attach_z_center_for_fold_b("pe", loso_l[ex], z5l)
        z5g, _, tagsg = load_fold_b_z("pebigg", loso_g[ex])
        zcg = attach_z_center_for_fold_b("pebigg", loso_g[ex], z5g)
        id_to_l = {str(sid): i for i, sid in enumerate(loso_l[ex]["cal_photo_ids"])}
        idx_l = [id_to_l[str(sid)] for sid in loso_g[ex]["cal_photo_ids"]]
        fb_aligned[ex] = (z5l[idx_l], zcl[idx_l], z5g, zcg, tagsg)

    # Preload CF & 11 suites
    cf_data = {cf: (load_suite_clean("pe", cf), load_suite_clean("pebigg", cf)) for cf in CF_4}
    st_data = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        dl = load_suite_clean("pe", st, forbidden=forb)
        dg = load_suite_clean("pebigg", st, forbidden=forb)
        assert np.array_equal(dl["sample_id"], dg["sample_id"])
        st_data[st] = (ex, dl, dg, dg["label"])

    # Helper to evaluate standalone pure model
    def eval_standalone(name: str, which: str, mode_m: str, latency_ms: float):
        is_g = (which == "pebigg")
        loso = loso_g if is_g else loso_l
        see = see_g if is_g else see_l
        w = w_g if is_g else w_l
        dm = d_g if is_g else d_l
        taus = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            z5l, zcl, z5g, zcg, tags = fb_aligned[ex]
            z5, zc = (z5g, zcg) if is_g else (z5l, zcl)
            sc_fb = score_method_from_z(loso[ex]["calibrator"], see, z5, zc, w, mode_m, dm[ex])
            taus[ex] = std_conformal_quantile(sc_fb, 0.05) if mode_m == "Raw_Pool" else std_group_conformal_quantile(sc_fb, tags, 0.05)

        cf_f = {}
        for cf in CF_4:
            d = cf_data[cf][1 if is_g else 0]
            sc = score_method_from_z(loso[None]["calibrator"], see, d["z_5crop"], d["z_center"], w, mode_m, dm[None])
            cf_f[cf] = float(np.mean(sc > taus[None]))

        f11, t11, f1_11 = [], [], []
        for st in ALL_11:
            ex, dl, dg, y = st_data[st]
            d = dg if is_g else dl
            sc = score_method_from_z(loso[ex]["calibrator"], see, d["z_5crop"], d["z_center"], w, mode_m, dm[ex])
            fv = float(np.mean(sc[y == 0] > taus[ex]))
            tv = float(np.mean(sc[y == 1] > taus[ex]))
            f11.append(fv); t11.append(tv); f1_11.append(f1_50(tv, fv))

        z5w = wx_all["pebigg_wx" if is_g else "pe_wx"]
        zcw = (bg_r4 if is_g else pe_r4)["wx_post__z_orig_5crops"][:, 0, :]
        sc_wx = score_method_from_z(loso[None]["calibrator"], see, z5w, zcw, w, mode_m, dm[None])
        _, et_wx = exact_subset_avg_conformal(sc_wx[wx_y == 0], sc_wx[wx_y == 1], 40, 0.05)
        docci_f = float(np.mean(sc_wx[wx_srcs == "docci"] > taus[None]))
        wx_t_frz = float(np.mean(sc_wx[wx_y == 1] > taus[None]))

        return {
            "name": name,
            "call_rate": 1.0 if is_g else 0.0,
            "est_ms": latency_ms,
            "speedup": L_BIGG_MS / latency_ms,
            "cf_webp50": cf_f["cf_webp50"],
            "cf_max": max(cf_f.values()),
            "fpr11": float(np.mean(f11)),
            "tpr11": float(np.mean(t11)),
            "f1_50_11": float(np.mean(f1_11)),
            "bal_acc11": float(0.5 * (np.mean(t11) + 1.0 - np.mean(f11))),
            "wx_exact40_tpr": et_wx,
            "wx_docci_fpr": docci_f,
            "wx_frozen_tpr": wx_t_frz,
        }

    # Helper to evaluate Online Budget-Locked Cascade at any target budget B in (0, 1)
    def eval_cascade_budget(name: str, mode_m: str, budget_b: float):
        cfg = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            z5l, zcl, z5g, zcg, tags = fb_aligned[ex]
            s1r = score_method_from_z(loso_l[ex]["calibrator"], see_l, z5l, zcl, w_l, mode_m, d_l[ex])
            s2r = score_method_from_z(loso_g[ex]["calibrator"], see_g, z5g, zcg, w_g, mode_m, d_g[ex])
            ml, sl = float(s1r.mean()), max(float(s1r.std()), 1e-6)
            mg, sg = float(s2r.mean()), max(float(s2r.std()), 1e-6)
            s1n = (s1r - ml) / sl
            s2n = (s2r - mg) / sg
            c1 = std_group_conformal_quantile(s1n, tags, 0.05)
            w0 = float(np.quantile(np.abs(s1n - c1), budget_b))
            sc_j = np.where(np.abs(s1n - c1) <= w0, s2n, s1n)
            tau_j = std_group_conformal_quantile(sc_j, tags, 0.05)
            cfg[ex] = {"ml": ml, "sl": sl, "mg": mg, "sg": sg, "c1": c1, "w0": w0, "tau_j": tau_j}

        def run_stream(s1r, s2r, ex, seed=2026):
            c = cfg[ex]
            s1 = (s1r - c["ml"]) / c["sl"]
            s2 = (s2r - c["mg"]) / c["sg"]
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(s1))
            inv = np.argsort(perm)
            w_t = c["w0"]
            calls = np.zeros(len(s1), dtype=bool)
            out = np.empty(len(s1), dtype=np.float64)
            for pos, i in enumerate(perm):
                ct = abs(float(s1[i]) - c["c1"]) <= w_t
                calls[pos] = ct
                out[pos] = s2[i] if ct else s1[i]
                w_t = max(0.0, w_t + 0.25 * (budget_b - (1.0 if ct else 0.0)))
            return out[inv], calls[inv], c["tau_j"]

        cf_f = {}
        for cf in CF_4:
            dl, dg = cf_data[cf]
            s1r = score_method_from_z(loso_l[None]["calibrator"], see_l, dl["z_5crop"], dl["z_center"], w_l, mode_m, d_l[None])
            s2r = score_method_from_z(loso_g[None]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, mode_m, d_g[None])
            sc_c, _, tj = run_stream(s1r, s2r, None)
            cf_f[cf] = float(np.mean(sc_c > tj))

        f11, t11, f1_11, calls11 = [], [], [], []
        for st in ALL_11:
            ex, dl, dg, y = st_data[st]
            s1r = score_method_from_z(loso_l[ex]["calibrator"], see_l, dl["z_5crop"], dl["z_center"], w_l, mode_m, d_l[ex])
            s2r = score_method_from_z(loso_g[ex]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, mode_m, d_g[ex])
            sc_c, cc, tj = run_stream(s1r, s2r, ex)
            fv = float(np.mean(sc_c[y == 0] > tj))
            tv = float(np.mean(sc_c[y == 1] > tj))
            f11.append(fv); t11.append(tv); f1_11.append(f1_50(tv, fv)); calls11.append(float(np.mean(cc)))

        # WeChat: frozen Fold-B AND exact-40 conformal (averaged over 50 random 40/59 splits!)
        s1_wx = score_method_from_z(loso_l[None]["calibrator"], see_l, wx_all["pe_wx"], pe_r4["wx_post__z_orig_5crops"][:, 0, :], w_l, mode_m, d_l[None])
        s2_wx = score_method_from_z(loso_g[None]["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, mode_m, d_g[None])
        sc_wx_c, _, tj_wx = run_stream(s1_wx, s2_wx, None)
        docci_f = float(np.mean(sc_wx_c[wx_srcs == "docci"] > tj_wx))
        wx_t_frz = float(np.mean(sc_wx_c[wx_y == 1] > tj_wx))

        # 50-split exact conformal on WeChat using 5c_PatchLSE50 (for exact Apples-to-Apples with Round 6!)
        # Also compute 2ViewLSE+PosTail 50-split exact conformal on WeChat!
        r_idx = np.where(wx_y == 0)[0]
        f_idx = np.where(wx_y == 1)[0]
        s1n_wx = (s1_wx - cfg[None]["ml"]) / cfg[None]["sl"]
        s2n_wx = (s2_wx - cfg[None]["mg"]) / cfg[None]["sg"]
        t40_list = []
        for sp in range(50):
            rng = np.random.default_rng(5000 + sp)
            perm_r = rng.permutation(r_idx)
            cal_r, te_r = perm_r[:40], perm_r[40:]
            # Calibrate Stage-1 center and joint threshold strictly on the 40 real cal photos
            c1_sp = std_conformal_quantile(s1n_wx[cal_r], 0.05)
            w0_sp = float(np.quantile(np.abs(s1n_wx[cal_r] - c1_sp), budget_b))
            sc_cal_j = np.where(np.abs(s1n_wx[cal_r] - c1_sp) <= w0_sp, s2n_wx[cal_r], s1n_wx[cal_r])
            tau_sp = std_conformal_quantile(sc_cal_j, 0.05)
            te_all = np.concatenate([te_r, f_idx])
            rng.shuffle(te_all)
            w_t = w0_sp
            out_te = {}
            for idx in te_all:
                ct = abs(float(s1n_wx[idx]) - c1_sp) <= w_t
                out_te[idx] = s2n_wx[idx] if ct else s1n_wx[idx]
                w_t = max(0.0, w_t + 0.25 * (budget_b - (1.0 if ct else 0.0)))
            t40_list.append(float(np.mean([out_te[i] > tau_sp for i in f_idx])))

        mean_call = float(np.mean(calls11))
        est_ms = L_STAGE1_MS + mean_call * L_BIGG_MS
        return {
            "name": name,
            "call_rate": mean_call,
            "est_ms": est_ms,
            "speedup": L_BIGG_MS / est_ms,
            "cf_webp50": cf_f["cf_webp50"],
            "cf_max": max(cf_f.values()),
            "fpr11": float(np.mean(f11)),
            "tpr11": float(np.mean(t11)),
            "f1_50_11": float(np.mean(f1_11)),
            "bal_acc11": float(0.5 * (np.mean(t11) + 1.0 - np.mean(f11))),
            "wx_exact40_tpr": float(np.mean(t40_list)),
            "wx_docci_fpr": docci_f,
            "wx_frozen_tpr": wx_t_frz,
        }

    rows = [
        # 0% Stage-2 (Pure Fast Model PE-Core-L)
        eval_standalone("Pure PE-L Raw_Grp (0% bigG)", "pe", "Raw_Grp", L_STAGE1_MS),
        eval_standalone("Pure PE-L + ModeA Plugin (0% bigG)", "pe", "PosTail_q75_2ViewLSE_Grp", L_STAGE1_MS),
        # Budget Pareto Curve (OnlineB with PosTail_q75_2ViewLSE)
        eval_cascade_budget("Cascade Online-B10 (10% bigG)", "PosTail_q75_2ViewLSE_Grp", 0.10),
        eval_cascade_budget("Cascade Online-B20 (20% bigG)", "PosTail_q75_2ViewLSE_Grp", 0.20),
        eval_cascade_budget("Cascade Online-B30 (30% bigG)", "PosTail_q75_2ViewLSE_Grp", 0.30),
        eval_cascade_budget("Cascade Online-B40 (40% bigG)", "PosTail_q75_2ViewLSE_Grp", 0.40),
        eval_cascade_budget("Cascade Online-B50 (50% bigG)", "PosTail_q75_2ViewLSE_Grp", 0.50),
        # Pure Standalone Flagship 1.88B PE-Core-bigG (100% bigG!)
        eval_standalone("PURE FLAGSHIP PE-bigG Raw_Pool (100%)", "pebigg", "Raw_Pool", L_BIGG_MS),
        eval_standalone("PURE FLAGSHIP PE-bigG Raw_Grp  (100%)", "pebigg", "Raw_Grp", L_BIGG_MS),
        eval_standalone("PURE FLAGSHIP PE-bigG + PosTail (100%)", "pebigg", "PosTail_q75_Grp", L_BIGG_MS),
        eval_standalone("PURE FLAGSHIP PE-bigG + ModeA   (100%)", "pebigg", "PosTail_q75_2ViewLSE_Grp", L_BIGG_MS),
    ]

    # Compute exact 5c_PatchLSE50 WeChat note for Pure Flagship PE-bigG
    c5_bg = np.einsum("ncd,d->nc", l2_norm(bg_r4["wx_post__z_orig_5crops"].astype(np.float64)), w_g)
    b_bg = loso_g[None]["calibrator"].score_all(l2_norm(wx_all["pebigg_wx"].astype(np.float64)))["offset_b"]
    s5_bg_pt = lse5(c5_bg, 50.0) - np.maximum(0.0, b_bg - d_g[None]["q75"])
    _, et_5c_bg = exact_subset_avg_conformal(s5_bg_pt[wx_y == 0], s5_bg_pt[wx_y == 1], 40, 0.05)

    lines = []
    lines.append("=" * 134)
    lines.append("HEAD-TO-HEAD PARETO COMPARISON: CASCADE BUDGET CURVE vs PURE STANDALONE FLAGSHIP 1.88B PE-Core-bigG (alpha=5%)")
    lines.append("=" * 134)
    lines.append(
        f"  {'System':40s} | {'bigG%':5s} | {'ms/img':6s} | {'Speed':5s} | {'CF-W50':6s} | {'CF-Max':6s} | "
        f"{'11-F / 11-T':11s} | {'F1@50%':6s} | {'WxEx40-T':8s} | {'Wx-DOCCI F/T':12s}"
    )
    for r in rows:
        lines.append(
            f"  {r['name']:40s} | {r['call_rate']*100:4.1f}% | {r['est_ms']:6.0f} | {r['speedup']:4.2f}x | "
            f"{r['cf_webp50']*100:5.2f}% | {r['cf_max']*100:5.2f}% | "
            f"{r['fpr11']*100:4.1f}/{r['tpr11']*100:5.1f}% | {r['f1_50_11']*100:5.1f}% | "
            f"{r['wx_exact40_tpr']*100:7.2f}% | {r['wx_docci_fpr']*100:4.1f}/{r['wx_frozen_tpr']*100:5.1f}%"
        )
    lines.append(f"\n  [Note] Pure Flagship PE-bigG + full 5-crop 5c_PatchLSE50 + PosTail_q75 on Real WeChat Exact-40 = {et_5c_bg*100:.2f}% TPR.")

    report = "\n".join(line.rstrip() for line in lines) + "\n"
    print("\n" + report, flush=True)
    (OUT_DIR / "flagship_pareto_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "flagship_pareto_summary.json").write_bytes(
        (json.dumps({"rows": rows, "wx_5c_bigg_exact40_tpr": et_5c_bg}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    print(f"Completed Flagship Pareto Comparison in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
