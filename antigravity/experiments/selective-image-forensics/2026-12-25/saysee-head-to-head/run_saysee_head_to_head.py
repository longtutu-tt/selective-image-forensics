"""
Complete Head-to-Head Comparison vs SaySee (Xu et al., 2026, Eq. 4-8)
Across ALL 6 VFM Hosts + High-Recall Alpha Sweep + Full 11-Suite Cascade
(`antigravity/experiments/selective-image-forensics/2026-12-25/saysee-head-to-head`)

Tests faithful SaySee (`SeeCalibrator`: 35-format GDA posterior offset `s_see = raw - b_see`
and heteroscedastic `s_zsee`) under BOTH Pool-CP and Grp-CP (exact standard k-th Split Conformal),
directly head-to-head against our proposed zero-fake plugin (`PosTail_q75` + `2ViewLSE`/`5c_PatchLSE50`
+ `OnlineB20` cascade) across:
  Part 1: All 6 VFM hosts (3 zero-shot Say detectors: PE-bigG, PE-L, SigLIP2-L;
          3 supervised OpenFake probes: DINOv3-L, PE-L-Sup, SigLIP2-L-Sup) on 11 suites + 4 CF + WeChat 199.
  Part 2: High-recall operating-point sweep alpha in {5%, 10%, 15%} on PE-Core-bigG.
  Part 3: Full 11-suite + WeChat cascade comparison (`SaySee-Static-M20` & `SaySee-OnlineB20`
          vs `PosTail_q75-OnlineB20` & `PosTail_q75_2ViewLSE-OnlineB20`).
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
from sklearn.metrics import roc_auc_score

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
    pauc_1to5,
    std_conformal_quantile,
    std_group_conformal_quantile,
)
from run_kill_tests import SeeCalibrator

OUT_DIR = Path(__file__).resolve().parent


def f1_50(tpr: float, fpr: float) -> float:
    d = 2.0 * tpr + fpr + (1.0 - tpr)
    return float((2.0 * tpr) / d) if d > 1e-12 else 0.0


def lse2(raw: np.ndarray, sc: np.ndarray, beta: float = 50.0) -> np.ndarray:
    arr = np.column_stack([raw, sc])
    m = arr.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(beta * (arr - m)), axis=1)) / beta


def score_variant(cal, see, z5, zc, w_u, variant: str, d_q75: float) -> np.ndarray:
    z5n = l2_norm(z5.astype(np.float64))
    sc_cal = cal.score_all(z5n)
    raw = sc_cal["raw"]
    b = sc_cal["offset_b"]
    if variant in ("Raw_Grp",):
        return raw
    if variant in ("SaySee_Pool", "SaySee_Grp"):
        return see.score_all(z5n)["see"]
    if variant == "ZSaySee_Grp":
        return see.score_all(z5n)["zsee"]
    if variant == "SaySee_2ViewLSE_Grp":
        assert zc is not None
        s_see_5 = see.score_all(z5n)["see"]
        s_see_c = see.score_all(l2_norm(zc.astype(np.float64)))["see"]
        return lse2(s_see_5, s_see_c, 50.0)
    if variant == "PosTail_q75_Grp":
        return raw - np.maximum(0.0, b - d_q75)
    if variant == "2ViewLSE_Only_Grp":
        assert zc is not None
        return lse2(raw, l2_norm(zc.astype(np.float64)) @ w_u, 50.0)
    if variant == "PosTail_q75_2ViewLSE_Grp":
        assert zc is not None
        return lse2(raw, l2_norm(zc.astype(np.float64)) @ w_u, 50.0) - np.maximum(0.0, b - d_q75)
    raise ValueError(variant)


def main():
    t0 = time.perf_counter()
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    with (SCRATCH_DIR / "multihost_calibrators_v1.pkl").open("rb") as f:
        cc = pickle.load(f)

    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_srcs = np.array([str(r["source"]) for r in wx_man])
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    def get_say_w(pfx: str):
        w = np.load(FEAT_DIR / f"{pfx}_say_directions.npz")["w_say"].astype(np.float64)
        return w / np.linalg.norm(w)

    def make_see_for_w(pfx: str, w_u: np.ndarray):
        g = np.load(FEAT_DIR / f"{pfx}_proto_fmt.npz")
        return SeeCalibrator(g["z_grid"].astype(np.float64), list(g["cond_names"]), w_u)

    loso_sig_say, w_sig_say = cc["sig_say"]
    loso_dino_p, w_dino_p, _, _ = cc["dino_p"]
    loso_pe_p, w_pe_p, _, _ = cc["pe_p"]
    loso_sig_p, w_sig_p, _, _ = cc["sig_p"]

    hosts = [
        ("1. PE-Core-bigG (Say Zero-Shot)", "pebigg", models_all[("photo_grouped", "pebigg")], get_say_w("pebigg"), wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], True),
        ("2. PE-Core-L (Say Zero-Shot)", "pe", models_all[("photo_grouped", "pe")], get_say_w("pe"), wx_all["pe_wx"], pe_r4["wx_post__z_orig_5crops"][:, 0, :], True),
        ("3. SigLIP2-L (Say Zero-Shot)", "siglip2", loso_sig_say, w_sig_say, wx_all["siglip2_wx"], None, True),
        ("4. DINOv3-L (Sup. OpenFake)", "dino", loso_dino_p, w_dino_p, wx_all["dino_wx"], None, False),
        ("5. PE-Core-L (Sup. OpenFake)", "pe", loso_pe_p, w_pe_p, wx_all["pe_wx"], pe_r4["wx_post__z_orig_5crops"][:, 0, :], False),
        ("6. SigLIP2-L (Sup. OpenFake)", "siglip2", loso_sig_p, w_sig_p, wx_all["siglip2_wx"], None, False),
    ]

    lines = []
    lines.append("=" * 136)
    lines.append("COMPLETE HEAD-TO-HEAD COMPARISON vs SAYSEE (XU ET AL., 2026) ACROSS 6 HOSTS, ALPHA SWEEP & 11-SUITE CASCADE")
    lines.append("=" * 136)
    summary = {"part1_6hosts": {}, "part2_alpha_bigG": {}, "part3_cascade": {}}

    # PART 1: ALL 6 HOSTS
    lines.append("\n### PART 1: 6-HOST HEAD-TO-HEAD — SAYSEE (Pool/Grp/Z-See/+2ViewLSE) vs OUR PLUGIN (alpha=5%, Photo-Grouped Fold-A/B)")
    variants_p1 = ["Raw_Grp", "SaySee_Pool", "SaySee_Grp", "ZSaySee_Grp", "SaySee_2ViewLSE_Grp", "PosTail_q75_Grp", "2ViewLSE_Only_Grp", "PosTail_q75_2ViewLSE_Grp"]

    for hname, pfx, loso, w_u, wz5, wzc, is_zs in hosts:
        see = make_see_for_w(pfx, w_u)
        deltas = {ex: compute_clean_fold_a_b_quantiles(pfx, mp)["q75"] for ex, mp in loso.items()}
        fb_c = {}
        for ex, mp in loso.items():
            z5, _, tags = load_fold_b_z(pfx, mp)
            zc = attach_z_center_for_fold_b(pfx, mp, z5)
            fb_c[ex] = (z5, zc, tags)
        d_cf = {cf: load_suite_clean(pfx, cf) for cf in CF_4}
        d_st = {}
        for st in ALL_11:
            ex = SUITE_EXCLUDE.get(st, None)
            forb = set(str(x) for x in loso[ex]["cal_photo_ids"]) | set(str(x) for x in loso[ex]["fold_a_photo_ids"])
            d_st[st] = load_suite_clean(pfx, st, forbidden=forb)

        lines.append(f"\n  [{hname}]")
        lines.append(
            f"    {'Method':25s} | {'CF-W50':6s} | {'CF-Max':6s} | {'11-AUC':6s} | {'11-pAUC':7s} | "
            f"{'11-F / 11-T':11s} | {'F1@50%':6s} | {'OF-Red pAUC':11s} | {'WxEx40-T':8s}"
        )
        h_out = {}
        for v in variants_p1:
            taus = {}
            for ex, mp in loso.items():
                z5, zc, tags = fb_c[ex]
                sc_fb = score_variant(mp["calibrator"], see, z5, zc, w_u, v, deltas[ex])
                taus[ex] = std_conformal_quantile(sc_fb, 0.05) if v == "SaySee_Pool" else std_group_conformal_quantile(sc_fb, tags, 0.05)
            cf_f = {cf: float(np.mean(score_variant(loso[None]["calibrator"], see, d_cf[cf]["z_5crop"], d_cf[cf]["z_center"], w_u, v, deltas[None]) > taus[None])) for cf in CF_4}
            aucs, paucs, fprs, tprs, f1s = [], [], [], [], []
            ofr_p = 0.0
            for st in ALL_11:
                ex = SUITE_EXCLUDE.get(st, None)
                d = d_st[st]; y = d["label"]
                sc = score_variant(loso[ex]["calibrator"], see, d["z_5crop"], d["z_center"], w_u, v, deltas[ex])
                fv = float(np.mean(sc[y == 0] > taus[ex])); tv = float(np.mean(sc[y == 1] > taus[ex]))
                pa = pauc_1to5(y, sc)
                if st == "openfake_reddit":
                    ofr_p = pa
                aucs.append(float(roc_auc_score(y, sc))); paucs.append(pa); fprs.append(fv); tprs.append(tv); f1s.append(f1_50(tv, fv))

            if ("2ViewLSE" in v) and (wzc is None):
                wx_t_s = "   (n/a)"
                et_wx = None
            else:
                sc_wx = score_variant(loso[None]["calibrator"], see, wz5, wzc, w_u, v, deltas[None])
                _, et_wx = exact_subset_avg_conformal(sc_wx[wx_y == 0], sc_wx[wx_y == 1], 40, 0.05)
                wx_t_s = f"{et_wx*100:7.2f}%"

            h_out[v] = {
                "cf_w50": cf_f["cf_webp50"], "cf_max": max(cf_f.values()),
                "auc11": float(np.mean(aucs)), "pauc11": float(np.mean(paucs)),
                "fpr11": float(np.mean(fprs)), "tpr11": float(np.mean(tprs)),
                "f1_50": float(np.mean(f1s)), "ofr_pauc": ofr_p, "wx_ex40_tpr": et_wx,
            }
            lines.append(
                f"    {v:25s} | {cf_f['cf_webp50']*100:5.2f}% | {max(cf_f.values())*100:5.2f}% | "
                f"{np.mean(aucs)*100:5.2f}% | {np.mean(paucs)*100:6.2f}% | "
                f"{np.mean(fprs)*100:4.1f}/{np.mean(tprs)*100:5.1f}% | {np.mean(f1s)*100:5.1f}% | "
                f"{ofr_p*100:10.2f}% | {wx_t_s:8s}"
            )
        summary["part1_6hosts"][hname] = h_out

    # PART 2: HIGH-RECALL ALPHA SWEEP ON PE-Core-bigG (SaySee_Grp vs PosTail_q75_Grp vs PosTail_q75_2ViewLSE_Grp)
    lines.append("\n### PART 2: HIGH-RECALL ALPHA SWEEP (alpha in {5%, 10%, 15%}) ON PE-Core-bigG — SAYSEE vs OURS")
    loso_g = models_all[("photo_grouped", "pebigg")]
    w_g = get_say_w("pebigg")
    see_g = make_see_for_w("pebigg", w_g)
    dg_q75 = {ex: compute_clean_fold_a_b_quantiles("pebigg", mp)["q75"] for ex, mp in loso_g.items()}
    fb_g = {}
    for ex, mp in loso_g.items():
        z5, _, tags = load_fold_b_z("pebigg", mp)
        fb_g[ex] = (z5, attach_z_center_for_fold_b("pebigg", mp, z5), tags)
    cf_g = {cf: load_suite_clean("pebigg", cf) for cf in CF_4}
    st_g = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        st_g[st] = load_suite_clean("pebigg", st, forbidden=forb)

    for alpha in [0.05, 0.10, 0.15]:
        ak = f"alpha_{int(alpha*100)}"
        summary["part2_alpha_bigG"][ak] = {}
        lines.append(f"\n  [alpha = {int(alpha*100)}%] {'Method':25s} | {'CF-W50':6s} | {'CF-Max':6s} | {'11-F / 11-T':11s} | {'11-F1@50%':9s} | {'WxEx40-T':8s}")
        for v in ["SaySee_Grp", "SaySee_2ViewLSE_Grp", "PosTail_q75_Grp", "PosTail_q75_2ViewLSE_Grp"]:
            taus = {ex: std_group_conformal_quantile(score_variant(loso_g[ex]["calibrator"], see_g, fb_g[ex][0], fb_g[ex][1], w_g, v, dg_q75[ex]), fb_g[ex][2], alpha) for ex in loso_g}
            cf_f = {cf: float(np.mean(score_variant(loso_g[None]["calibrator"], see_g, cf_g[cf]["z_5crop"], cf_g[cf]["z_center"], w_g, v, dg_q75[None]) > taus[None])) for cf in CF_4}
            fs, ts_, f1s = [], [], []
            for st in ALL_11:
                ex = SUITE_EXCLUDE.get(st, None); d = st_g[st]; y = d["label"]
                sc = score_variant(loso_g[ex]["calibrator"], see_g, d["z_5crop"], d["z_center"], w_g, v, dg_q75[ex])
                fv = float(np.mean(sc[y == 0] > taus[ex])); tv = float(np.mean(sc[y == 1] > taus[ex]))
                fs.append(fv); ts_.append(tv); f1s.append(f1_50(tv, fv))
            sc_wx = score_variant(loso_g[None]["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, v, dg_q75[None])
            _, et_wx = exact_subset_avg_conformal(sc_wx[wx_y == 0], sc_wx[wx_y == 1], 40, alpha)
            summary["part2_alpha_bigG"][ak][v] = {"cf_w50": cf_f["cf_webp50"], "cf_max": max(cf_f.values()), "fpr11": float(np.mean(fs)), "tpr11": float(np.mean(ts_)), "f1_50": float(np.mean(f1s)), "wx_ex40_tpr": et_wx}
            lines.append(
                f"  {'':14s} {v:25s} | {cf_f['cf_webp50']*100:5.2f}% | {max(cf_f.values())*100:5.2f}% | "
                f"{np.mean(fs)*100:4.1f}/{np.mean(ts_)*100:5.1f}% | {np.mean(f1s)*100:8.2f}% | {et_wx*100:7.2f}%"
            )

    # PART 3: CASCADE COMPARISON (SaySee-Static / SaySee-OnlineB20 vs PosTail_q75-OnlineB20 / PosTail_q75_2ViewLSE-OnlineB20)
    lines.append("\n### PART 3: FULL 11-SUITE + WECHAT CASCADE COMPARISON (PE-Core-L -> PE-Core-bigG, Target B=20%, alpha=5%)")
    lines.append(
        f"  {'Cascade Config':32s} | {'11-Call (min..max)':18s} | {'CF-Max':6s} | {'11-F / 11-T':11s} | {'11-F1@50%':9s} | {'Wx-Call / DOCCI-F / T':22s}"
    )
    loso_l = models_all[("photo_grouped", "pe")]
    w_l = get_say_w("pe")
    see_l = make_see_for_w("pe", w_l)
    dl_q75 = {ex: compute_clean_fold_a_b_quantiles("pe", mp)["q75"] for ex, mp in loso_l.items()}
    fb_l = {}
    for ex, mp in loso_l.items():
        z5, _, tags = load_fold_b_z("pe", mp)
        fb_l[ex] = (z5, attach_z_center_for_fold_b("pe", mp, z5), tags)
    cf_l = {cf: load_suite_clean("pe", cf) for cf in CF_4}
    st_l = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        st_l[st] = load_suite_clean("pe", st, forbidden=forb)

    for cname, v, is_on in [
        ("SaySee-Static-M20", "SaySee_Grp", False),
        ("SaySee-OnlineB20", "SaySee_Grp", True),
        ("SaySee_2ViewLSE-OnlineB20", "SaySee_2ViewLSE_Grp", True),
        ("PosTail_q75-OnlineB20", "PosTail_q75_Grp", True),
        ("PosTail_q75_2ViewLSE-OnlineB20", "PosTail_q75_2ViewLSE_Grp", True),
    ]:
        cfg = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            z5l, zcl, _ = fb_l[ex]; z5g, zcg, tagsg = fb_g[ex]
            id_to_l = {str(sid): i for i, sid in enumerate(loso_l[ex]["cal_photo_ids"])}
            idx_l = [id_to_l[str(sid)] for sid in loso_g[ex]["cal_photo_ids"]]
            s1r = score_variant(loso_l[ex]["calibrator"], see_l, z5l[idx_l], zcl[idx_l], w_l, v, dl_q75[ex])
            s2r = score_variant(loso_g[ex]["calibrator"], see_g, z5g, zcg, w_g, v, dg_q75[ex])
            ml, sl = float(s1r.mean()), max(float(s1r.std()), 1e-6)
            mg, sg = float(s2r.mean()), max(float(s2r.std()), 1e-6)
            s1n = (s1r - ml) / sl; s2n = (s2r - mg) / sg
            c1 = std_group_conformal_quantile(s1n, tagsg, 0.05)
            w0 = float(np.quantile(np.abs(s1n - c1), 0.20))
            tj = std_group_conformal_quantile(np.where(np.abs(s1n - c1) <= w0, s2n, s1n), tagsg, 0.05)
            cfg[ex] = {"ml": ml, "sl": sl, "mg": mg, "sg": sg, "c1": c1, "w0": w0, "tj": tj}

        def run_c(s1r, s2r, ex):
            c = cfg[ex]
            s1 = (s1r - c["ml"]) / c["sl"]; s2 = (s2r - c["mg"]) / c["sg"]
            rng = np.random.default_rng(2026); perm = rng.permutation(len(s1)); inv = np.argsort(perm)
            w_t = c["w0"]; calls = np.zeros(len(s1), dtype=bool); out = np.empty(len(s1), dtype=np.float64)
            for pos, i in enumerate(perm):
                ct = abs(float(s1[i]) - c["c1"]) <= w_t
                calls[pos] = ct; out[pos] = s2[i] if ct else s1[i]
                if is_on:
                    w_t = max(0.0, w_t + 0.25 * (0.20 - (1.0 if ct else 0.0)))
            return out[inv], calls[inv], c["tj"]

        cf_m = max(
            float(np.mean(run_c(
                score_variant(loso_l[None]["calibrator"], see_l, cf_l[cf]["z_5crop"], cf_l[cf]["z_center"], w_l, v, dl_q75[None]),
                score_variant(loso_g[None]["calibrator"], see_g, cf_g[cf]["z_5crop"], cf_g[cf]["z_center"], w_g, v, dg_q75[None]),
                None,
            )[0] > cfg[None]["tj"])) for cf in CF_4
        )
        cs, fs, ts_, f1s = [], [], [], []
        for st in ALL_11:
            ex = SUITE_EXCLUDE.get(st, None); y = st_g[st]["label"]
            sc, cc, tj = run_c(
                score_variant(loso_l[ex]["calibrator"], see_l, st_l[st]["z_5crop"], st_l[st]["z_center"], w_l, v, dl_q75[ex]),
                score_variant(loso_g[ex]["calibrator"], see_g, st_g[st]["z_5crop"], st_g[st]["z_center"], w_g, v, dg_q75[ex]),
                ex,
            )
            fv = float(np.mean(sc[y == 0] > tj)); tv = float(np.mean(sc[y == 1] > tj))
            cs.append(float(np.mean(cc))); fs.append(fv); ts_.append(tv); f1s.append(f1_50(tv, fv))

        sc_wx, cc_wx, tj_wx = run_c(
            score_variant(loso_l[None]["calibrator"], see_l, wx_all["pe_wx"], pe_r4["wx_post__z_orig_5crops"][:, 0, :], w_l, v, dl_q75[None]),
            score_variant(loso_g[None]["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, v, dg_q75[None]),
            None,
        )
        wx_c = float(np.mean(cc_wx)); wx_df = float(np.mean(sc_wx[wx_srcs == "docci"] > tj_wx)); wx_t = float(np.mean(sc_wx[wx_y == 1] > tj_wx))
        summary["part3_cascade"][cname] = {
            "cf_max": cf_m, "mean_call": float(np.mean(cs)), "min_call": float(np.min(cs)), "max_call": float(np.max(cs)),
            "fpr11": float(np.mean(fs)), "tpr11": float(np.mean(ts_)), "f1_50": float(np.mean(f1s)),
            "wx_call": wx_c, "wx_docci_f": wx_df, "wx_t": wx_t,
        }
        lines.append(
            f"  {cname:32s} | {np.mean(cs)*100:4.1f}% ({np.min(cs)*100:4.1f}..{np.max(cs)*100:4.1f}%) | "
            f"{cf_m*100:5.2f}% | {np.mean(fs)*100:4.1f}/{np.mean(ts_)*100:5.1f}% | {np.mean(f1s)*100:8.2f}% | "
            f"{wx_c*100:5.1f}% / {wx_df*100:4.1f}% / {wx_t*100:5.1f}%"
        )

    report = "\n".join(line.rstrip() for line in lines) + "\n"
    print("\n" + report, flush=True)
    (OUT_DIR / "saysee_head_to_head_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "saysee_head_to_head_summary.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    print(f"Completed SaySee Head-to-Head Benchmark in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
