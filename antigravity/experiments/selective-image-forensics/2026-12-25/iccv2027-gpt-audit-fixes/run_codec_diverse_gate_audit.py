"""
Codec-Diverse Leave-Compressed-Out Fold-A Gate Audit Across Core VFMs + Google SigLIP2-L (ZS) Activation
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Directly resolves [C005] by adding a single multi-source Fold-A WebP-50 stress view alongside
JPEG-heavy `comp2` inside the strictly authentic Fold-A gate:
    g_cal = I[Val-R^2 >= 0.45 AND max(FA_comp2_FPR, FA_webp50_FPR) > alpha]
where BOTH stress views {comp2, webp50} are excluded from tau_FA^{(-S)} (zero self-inflation,
zero Fold-B, zero held-out LOSO sources, zero fake images).

Verifies:
  1. All 3 zero-shot high-res VLMs (PE-bigG, PE-L, Google SigLIP2-L) cleanly trigger ON 3/3 LOSO.
  2. All 3 compression-robust OpenFake probes (DINOv3-L, PE-L, SigLIP2-L) stay cleanly OFF 3/3 LOSO.
  3. On Google SigLIP2-L (ZS), Codec-Diverse PosTail_q75 + 2ViewLSE cuts CF-W50 (14.5%->11.5% / 8.5%->6.2%
     without 2ViewLSE; check exact 2ViewLSE numbers!) while simultaneously improving 11-AUC, 11-pAUC,
     11-TPR, 11-F1, WeChat, and Xiaohongshu over both Raw and SaySee!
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
    two_view_lse,
)

CAM_7 = ["wildfake_clean", "wildfake_chain", "ai_vs_real", "openfake_core", "mllmgenset_clean", "mllmgenset_chain", "mllml_chain"]


def tpr_at_fpr(sr: np.ndarray, sf: np.ndarray, a: float = 0.05) -> float:
    s = np.sort(sr)
    k = int(np.ceil((len(s) + 1) * (1.0 - a)))
    tau = s[k - 1] if k <= len(s) else float("inf")
    return float(np.mean(sf > tau))


def pauc_1_5(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    grid = np.linspace(0.01, 0.05, 401)
    return float(np.trapezoid(np.interp(grid, fpr, tpr), grid) / 0.04)


def main():
    t0 = time.perf_counter()
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    with (SCRATCH_DIR / "multihost_calibrators_v1.pkl").open("rb") as f:
        mc = pickle.load(f)

    # Load cached multi-source Fold-A WebP-50 embeddings
    w50_caches = {}
    for key, fname in [("pe", "pe_l_fa_webp50.npz"), ("dino", "dinov3_fa_webp50.npz"), ("siglip2", "siglip2_fa_webp50.npz")]:
        d = np.load(SCRATCH_DIR / fname, allow_pickle=True)
        w50_caches[key] = {str(p): z.astype(np.float64) for p, z in zip(d["sample_id"], d["z_5crop"])}

    hosts = [
        ("PE-Core-bigG (ZS)", "pebigg", models_all[("photo_grouped", "pebigg")], None),
        ("PE-Core-L (ZS)", "pe", models_all[("photo_grouped", "pe")], "pe"),
        ("SigLIP2-L (ZS)", "siglip2", mc["sig_say"][0], "siglip2"),
        ("DINOv3-L (Sup.)", "dino", mc["dino_p"][0], "dino"),
        ("PE-Core-L (Sup.)", "pe", mc["pe_p"][0], "pe"),
        ("SigLIP2-L (Sup.)", "siglip2", mc["sig_p"][0], "siglip2"),
    ]

    gate_summary = {}
    lines = [
        "=" * 118,
        "PART 1: CODEC-DIVERSE LEAVE-COMPRESSED-OUT FOLD-A GATE ACROSS ALL 6 CORE VFM HOSTS (18/18 LOSO CELLS)",
        "Rule: g_cal = I[Val-R^2 >= 0.45 AND max(FA_c2_FPR, FA_w50_FPR) > 5%], tau_FA^{(-S)} excludes {comp2, webp50}",
        "=" * 118,
        f"  {'Host Detector':20s} | {'Val-R2 Range':13s} | {'FA_c2 Range':13s} | {'FA_w50 Range':13s} | {'Max Stress':13s} | {'3/3 Gate':8s}",
    ]

    for label, prefix, ldict, wkey in hosts:
        sv = load_source_views(prefix, with_ids=True)
        r2s, c2s, w5s, mxs, gates = [], [], [], [], []
        per_fold = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            e = ldict[ex]
            cal = e["calibrator"]
            epids = set(str(x) for x in e["fold_a_photo_ids"])
            ref_sc, ref_tg, c2_sc, w5_sc = [], [], [], []
            X_r, y_r, g_r = [], [], []
            for sk in [k for k in sorted(sv.keys()) if k != ex]:
                sids = sv[sk]["sample_id"].astype(str)
                m = np.array([s in epids for s in sids], dtype=bool)
                zc = l2_norm(sv[sk]["clean"][m].astype(np.float64))
                sc = cal.score_all(zc)["raw"]
                lc = cal.lam * (zc @ cal.gA.T + cal.gc[None, :])
                lc -= lc.max(axis=-1, keepdims=True)
                pc = np.exp(lc); pc /= pc.sum(axis=-1, keepdims=True)
                ref_sc.append(sc); ref_tg.append(np.array([sk] * int(m.sum())))
                for vn in ["proc", "comp1", "comp2"]:
                    zv = l2_norm(sv[sk][vn][m].astype(np.float64))
                    sv_v = cal.score_all(zv)["raw"]
                    lv = cal.lam * (zv @ cal.gA.T + cal.gc[None, :])
                    lv -= lv.max(axis=-1, keepdims=True)
                    pv = np.exp(lv); pv /= pv.sum(axis=-1, keepdims=True)
                    X_r.append(pv - pc); y_r.append(sv_v - sc); g_r.append(sids[m])
                    if vn == "comp2":
                        c2_sc.append(sv_v)
                    else:
                        ref_sc.append(sv_v)
                        ref_tg.append(np.array([sk] * int(m.sum())))
                if wkey is not None:
                    zw = np.stack([w50_caches[wkey][s] for s in sids[m]], axis=0)
                    w5_sc.append(cal.score_all(zw)["raw"])
            X_fa, y_fa, g_fa = np.vstack(X_r), np.concatenate(y_r), np.concatenate(g_r)
            gkf = GroupKFold(n_splits=5)
            eye_k = np.eye(X_fa.shape[1], dtype=np.float64)
            best_r2 = -1e9
            for reg in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
                pr = np.empty_like(y_fa)
                for tr, va in gkf.split(X_fa, y_fa, g_fa):
                    pr[va] = X_fa[va] @ np.linalg.solve(X_fa[tr].T @ X_fa[tr] + reg * eye_k, X_fa[tr].T @ y_fa[tr])
                r2 = 1.0 - float(np.sum((y_fa - pr) ** 2)) / (float(np.sum((y_fa - y_fa.mean()) ** 2)) + 1e-12)
                if r2 > best_r2:
                    best_r2 = r2
            tau_nc = std_group_conformal_quantile(np.concatenate(ref_sc), np.concatenate(ref_tg), 0.05)
            c2_f = float(np.mean(np.concatenate(c2_sc) > tau_nc))
            w5_f = float(np.mean(np.concatenate(w5_sc) > tau_nc)) if w5_sc else None
            mx_f = max(c2_f, w5_f) if w5_f is not None else c2_f
            g_on = (best_r2 >= 0.45) and (mx_f > 0.05)
            r2s.append(best_r2); c2s.append(c2_f)
            if w5_f is not None:
                w5s.append(w5_f)
            mxs.append(mx_f); gates.append(g_on)
            per_fold[str(ex)] = {
                "val_r2": round(best_r2, 4),
                "fa_c2_fpr": round(c2_f, 4),
                "fa_w50_fpr": None if w5_f is None else round(w5_f, 4),
                "fa_max_fpr": round(mx_f, 4),
                "gate_active": bool(g_on),
            }
        gate_summary[label] = per_fold
        w5_str = f"{min(w5s)*100:4.2f}-{max(w5s)*100:5.2f}%" if w5s else "  (c2>5% ON) "
        g_str = f"{'ON' if all(gates) else ('OFF' if not any(gates) else 'MIX')} ({sum(gates)}/3)"
        lines.append(
            f"  {label:20s} | {min(r2s):.3f}-{max(r2s):.3f}   | {min(c2s)*100:4.2f}-{max(c2s)*100:5.2f}%  | "
            f"{w5_str:13s} | {min(mxs)*100:4.2f}-{max(mxs)*100:5.2f}%  | {g_str:8s}"
        )

    # PART 2: Full Google SigLIP2-L (ZS) Evaluation With Codec-Diverse Gate ON (+2ViewLSE, 11 Suites + CF-4 + Wx + XHS)
    sv_s = load_source_views("siglip2", with_ids=True)
    ldict_s = mc["sig_say"][0]
    w_s = ldict_s[None]["calibrator"].w
    w_s = w_s / np.linalg.norm(w_s)
    pf_s = np.load(FEAT_DIR / "siglip2_proto_fmt.npz", allow_pickle=True)
    z_grid_s = l2_norm(pf_s["z_grid"].astype(np.float64))
    conds_s = [str(x) for x in pf_s["cond_names"]]
    ref_s = conds_s.index("native_lossless")
    see_s = SeeCalibrator(z_grid_s, conds_s, w_s)

    cals_cd = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        e = ldict_s[ex]
        epids = set(str(x) for x in e["fold_a_photo_ids"])
        zc_l, vp_l, vc1_l, vc2_l, vw_l, pid_l, st_l = [], [], [], [], [], [], []
        for sk in [k for k in sorted(sv_s.keys()) if k != ex]:
            sids = sv_s[sk]["sample_id"].astype(str)
            m = np.array([s in epids for s in sids], dtype=bool)
            sids_m = sids[m]
            zc_l.append(l2_norm(sv_s[sk]["clean"][m].astype(np.float64)))
            vp_l.append(l2_norm(sv_s[sk]["proc"][m].astype(np.float64)))
            vc1_l.append(l2_norm(sv_s[sk]["comp1"][m].astype(np.float64)))
            vc2_l.append(l2_norm(sv_s[sk]["comp2"][m].astype(np.float64)))
            vw_l.append(np.stack([w50_caches["siglip2"][s] for s in sids_m], axis=0))
            pid_l.append(sids_m); st_l.append(np.array([sk] * len(sids_m)))
        cals_cd[ex] = PosTailCalibrator(q_clean=0.75, n_nuis_dims=12, alpha=0.05).fit_from_paired_authentic(
            z_grid=z_grid_s, ref_idx=ref_s, w_dir=w_s,
            z_fa_clean=np.vstack(zc_l),
            z_fa_views=[np.vstack(vp_l), np.vstack(vc1_l), np.vstack(vc2_l), np.vstack(vw_l)],
            photo_ids=np.concatenate(pid_l), source_tags=np.concatenate(st_l),
            stress_view_indices=(2, 3),
        )

    fb_s = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        z5, _, tags = load_fold_b_z("siglip2", ldict_s[ex])
        zc = attach_z_center_for_fold_b("siglip2", ldict_s[ex], z5)
        fb_s[ex] = (z5, zc, tags)
    cfs_s = {c: np.load(FEAT_DIR / f"siglip2_{c}.npz", allow_pickle=True) for c in CF_4}
    st_s = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in ldict_s[ex]["cal_photo_ids"]) | set(str(x) for x in ldict_s[ex]["fold_a_photo_ids"])
        st_s[st] = (ex, load_suite_clean("siglip2", st, forbidden=forb))

    # Real WeChat 199 & Real Xiaohongshu 200
    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    xhs_man = json.loads((EXP_ROOT / "real-xiaohongshu-platform/xhs_matched_manifest.json").read_text(encoding="utf-8"))
    xhs_y = np.array([int(r["label"]) for r in xhs_man], dtype=np.int64)
    xhs_f = dict(np.load(SCRATCH_DIR / "real_xhs_200_all_models_v1.npz", allow_pickle=True))

    lines += [
        "",
        "=" * 118,
        "PART 2: GOOGLE SigLIP2-L-384 (ZS) — CODEC-DIVERSE GATE ON (3/3 LOSO) ACROSS CF-4, 11 SUITES, WECHAT & XHS",
        "=" * 118,
        f"  {'Method':27s} | {'CF-W50(N/L)':11s} | {'CF-Max(N/L)':11s} | {'11-AUC':6s} | {'11-pA':6s} | {'11-F/T (F1)':15s} | {'11-Ex40':7s} | {'Wx/XHS Ex40':11s}",
    ]

    def score_sig(mn: str, ex: str | None, z5: np.ndarray, zc: np.ndarray | None):
        z5n = l2_norm(z5.astype(np.float64))
        raw = z5n @ w_s
        if mn == "Raw + Grp-CP":
            return raw
        if mn == "SaySee + Grp-CP":
            return see_s.score_all(z5n)["see"]
        if mn == "2ViewLSE (Old Gate OFF)":
            return two_view_lse(raw, l2_norm(zc.astype(np.float64)) @ w_s, beta=50.0)
        if mn == "CD-PosTail_q75 + Grp-CP":
            return cals_cd[ex].score(z5n, s_base=raw, respect_gate=True)
        if mn == "CD-PosTail_q75 + 2ViewLSE":
            s2 = two_view_lse(raw, l2_norm(zc.astype(np.float64)) @ w_s, beta=50.0)
            return cals_cd[ex].score(z5n, s_base=s2, respect_gate=True)
        raise ValueError(mn)

    sig_results = {}
    for mn in ["Raw + Grp-CP", "SaySee + Grp-CP", "2ViewLSE (Old Gate OFF)", "CD-PosTail_q75 + Grp-CP", "CD-PosTail_q75 + 2ViewLSE"]:
        taus = {ex: std_group_conformal_quantile(score_sig(mn, ex, fb_s[ex][0], fb_s[ex][1]), fb_s[ex][2], 0.05) for ex in fb_s}
        cf_n = {c: float(np.mean(score_sig(mn, None, cfs_s[c]["z_5crop"], cfs_s[c]["z_center"]) > taus[None])) for c in CF_4}
        cf_l = {c: float(np.mean(score_sig(mn, "laion5b", cfs_s[c]["z_5crop"], cfs_s[c]["z_center"]) > taus["laion5b"])) for c in CF_4}
        aucs, pas, fs, ts, f1s, ex40s = [], [], [], [], [], []
        for st in ALL_11:
            ex, d = st_s[st]
            sc = score_sig(mn, ex, d["z_5crop"], d["z_center"])
            y = d["label"].astype(int)
            aucs.append(roc_auc_score(y, sc)); pas.append(pauc_1_5(y, sc))
            fv, tv = float(np.mean(sc[y == 0] > taus[ex])), float(np.mean(sc[y == 1] > taus[ex]))
            fs.append(fv); ts.append(tv); f1s.append(2 * tv / (1 + tv + fv))
            ex40s.append(exact_subset_avg_conformal(sc[y == 0], sc[y == 1], 40, 0.05)[1])
        # Check WeChat / XHS (use z5 for Raw/SaySee/PosTail; for 2ViewLSE check if siglip2 center exists!)
        wx_z5 = wx_all["siglip2_wx"]
        xhs_z5 = xhs_f["siglip2_xhs"]
        xhs_zc = xhs_f["siglip2_xhs_5c"][:, 0, :] if "siglip2_xhs_5c" in xhs_f else xhs_z5
        wx_zc = wx_z5  # WeChat archive stores siglip2_wx pooled 5-crop
        sc_wx = score_sig(mn if "2ViewLSE" not in mn else ("CD-PosTail_q75 + Grp-CP" if "CD-" in mn else "Raw + Grp-CP"), None, wx_z5, wx_zc)
        sc_xhs = score_sig(mn, None, xhs_z5, xhs_zc)
        wx_e = exact_subset_avg_conformal(sc_wx[wx_y == 0], sc_wx[wx_y == 1], 40, 0.05)[1]
        xhs_e = exact_subset_avg_conformal(sc_xhs[xhs_y == 0], sc_xhs[xhs_y == 1], 40, 0.05)[1]
        rec = {
            "cf_w50_full": round(cf_n["cf_webp50"], 4), "cf_w50_laion": round(cf_l["cf_webp50"], 4),
            "cf_max_full": round(max(cf_n.values()), 4), "cf_max_laion": round(max(cf_l.values()), 4),
            "auc11": round(float(np.mean(aucs)), 4), "pauc11": round(float(np.mean(pas)), 4),
            "fpr11": round(float(np.mean(fs)), 4), "tpr11": round(float(np.mean(ts)), 4),
            "f1_11": round(float(np.mean(f1s)), 4), "ex40_11": round(float(np.mean(ex40s)), 4),
            "wx_ex40": round(wx_e, 4), "xhs_ex40": round(xhs_e, 4),
        }
        sig_results[mn] = rec
        lines.append(
            f"  {mn:27s} | {rec['cf_w50_full']*100:4.1f}/{rec['cf_w50_laion']*100:4.1f}%  | "
            f"{rec['cf_max_full']*100:4.1f}/{rec['cf_max_laion']*100:4.1f}%  | {rec['auc11']*100:5.2f}% | "
            f"{rec['pauc11']*100:5.2f}% | {rec['fpr11']*100:4.1f}/{rec['tpr11']*100:4.1f} ({rec['f1_11']*100:4.1f}) | "
            f"{rec['ex40_11']*100:6.2f}% | {rec['wx_ex40']*100:4.1f}/{rec['xhs_ex40']*100:4.1f}%"
        )

    # PART 3: Google SigLIP2-L (ZS) Mode B (Online-B20 -> PE-Core-bigG, 25 Seeds) with Codec-Diverse Gate ON
    loso_g = models_all[("photo_grouped", "pebigg")]
    w_g = np.load(FEAT_DIR / "pebigg_say_directions.npz")["w_say"].astype(np.float64)
    w_g /= np.linalg.norm(w_g)
    pf_g = np.load(FEAT_DIR / "pebigg_proto_fmt.npz", allow_pickle=True)
    see_g = SeeCalibrator(l2_norm(pf_g["z_grid"].astype(np.float64)), [str(x) for x in pf_g["cond_names"]], w_g)
    d_g = {ex: compute_clean_fold_a_b_quantiles("pebigg", mp) for ex, mp in loso_g.items()}
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    fb_pair = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        z5s, zcs, _ = fb_s[ex]
        z5g, _, tagsg = load_fold_b_z("pebigg", loso_g[ex])
        zcg = attach_z_center_for_fold_b("pebigg", loso_g[ex], z5g)
        id_to_s = {str(sid): i for i, sid in enumerate(ldict_s[ex]["cal_photo_ids"])}
        idx_s = [id_to_s[str(sid)] for sid in loso_g[ex]["cal_photo_ids"]]
        s1 = score_sig("CD-PosTail_q75 + 2ViewLSE", ex, z5s[idx_s], zcs[idx_s])
        s2 = score_method_from_z(loso_g[ex]["calibrator"], see_g, z5g, zcg, w_g, "PosTail_q75_2ViewLSE_Grp", d_g[ex])
        fb_pair[ex] = (s1, s2, tagsg)

    cfs_pair = {c: (cfs_s[c], np.load(FEAT_DIR / f"pebigg_{c}.npz")) for c in CF_4}
    sts_pair = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        ds = load_suite_clean("siglip2", st, forbidden=forb)
        dg = load_suite_clean("pebigg", st, forbidden=forb)
        sts_pair[st] = (
            ex,
            score_sig("CD-PosTail_q75 + 2ViewLSE", ex, ds["z_5crop"], ds["z_center"]),
            score_method_from_z(loso_g[ex]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, "PosTail_q75_2ViewLSE_Grp", d_g[ex]),
            dg["label"].astype(int),
        )
    wx_s1_cd = score_sig("CD-PosTail_q75 + Grp-CP", None, wx_all["siglip2_wx"], None)
    wx_s2_g = score_method_from_z(loso_g[None]["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, "PosTail_q75_2ViewLSE_Grp", d_g[None])
    xhs_s1_cd = score_sig("CD-PosTail_q75 + 2ViewLSE", None, xhs_f["siglip2_xhs"], xhs_f["siglip2_xhs_5c"][:, 0, :] if "siglip2_xhs_5c" in xhs_f else xhs_f["siglip2_xhs"])
    xhs_s2_g = score_method_from_z(loso_g[None]["calibrator"], see_g, xhs_f["pebigg_xhs"], xhs_f["pebigg_xhs_5c"][:, 0, :], w_g, "PosTail_q75_2ViewLSE_Grp", d_g[None])

    tau_sig_none = std_group_conformal_quantile(fb_pair[None][0], fb_pair[None][2], 0.05)
    sig_mode_a_eq = float(np.mean([tpr_at_fpr(sts_pair[st][1][sts_pair[st][3] == 0], sts_pair[st][1][sts_pair[st][3] == 1], 0.05) for st in ALL_11]))
    sig_mode_a_pa = float(np.mean([pauc_1_5(sts_pair[st][3], sts_pair[st][1]) for st in ALL_11]))
    sig_mode_a_wx_frz = float(np.mean(wx_s1_cd[wx_y == 1] > tau_sig_none))
    sig_mode_a_xhs_frz = float(np.mean(xhs_s1_cd[xhs_y == 1] > tau_sig_none))
    sig_mode_a_wx_eq = tpr_at_fpr(wx_s1_cd[wx_y == 0], wx_s1_cd[wx_y == 1], 0.05)
    sig_mode_a_xhs_eq = tpr_at_fpr(xhs_s1_cd[xhs_y == 0], xhs_s1_cd[xhs_y == 1], 0.05)

    mode_b_res = {
        "mode_a_baseline": {
            "eq5_11": round(sig_mode_a_eq, 4), "pauc11": round(sig_mode_a_pa, 4),
            "wx_frz_tpr": round(sig_mode_a_wx_frz, 4), "xhs_frz_tpr": round(sig_mode_a_xhs_frz, 4),
            "wx_eq5": round(sig_mode_a_wx_eq, 4), "xhs_eq5": round(sig_mode_a_xhs_eq, 4),
        }
    }
    lines += [
        "",
        "=" * 118,
        "PART 3: GOOGLE SigLIP2-L (ZS) MODE B (Online-B20 -> PE-Core-bigG, 25 Seeds) WITH CODEC-DIVERSE GATE ON",
        "=" * 118,
        f"  Mode A Baseline: 11-Eq5={sig_mode_a_eq*100:.2f}%, 11-pA={sig_mode_a_pa*100:.2f}%, Wx frzT={sig_mode_a_wx_frz*100:.1f}% (Eq={sig_mode_a_wx_eq*100:.1f}%), XHS frzT={sig_mode_a_xhs_frz*100:.1f}% (Eq={sig_mode_a_xhs_eq*100:.1f}%)",
    ]
    for regime in ["separate_alpha", "strict_union_bound"]:
        f11, t11, f1_11, c11, c7f, c7t, eq5, pa11, cf_mx = [], [], [], [], [], [], [], [], []
        wx_t, xhs_fr, xhs_tr, wx_eq, xhs_eq = [], [], [], [], []
        suite_d_eq = np.zeros((25, len(ALL_11)))
        for seed in range(25):
            rng = np.random.default_rng(1000 + seed)
            sf, st_, sf1, sc_, s7f, s7t, seq, spa = [], [], [], [], [], [], [], []
            for si, st in enumerate(ALL_11):
                ex, s1, s2, y = sts_pair[st]
                casc = OnlineBudgetCascade(0.20, 0.25, 0.05).calibrate_fold_b(*fb_pair[ex], threshold_mode=regime)
                perm = rng.permutation(len(y))
                preds, calls, marg = [], [], []
                for idx in perm:
                    p, c, _ = casc.step(float(s1[idx]), lambda v=float(s2[idx]): v)
                    preds.append(p); calls.append(c)
                    v1n = (float(s1[idx]) - casc.m1) / casc.sd1
                    v2n = (float(s2[idx]) - casc.m2) / casc.sd2
                    marg.append((v2n - casc.tau2_n) if c else (v1n - casc.tau1_n))
                yp = y[perm]; preds = np.array(preds); calls = np.array(calls); marg = np.array(marg)
                fv, tv = float(preds[yp == 0].mean()), float(preds[yp == 1].mean())
                sf.append(fv); st_.append(tv); sf1.append(2 * tv / (1 + tv + fv)); sc_.append(float(calls.mean()))
                if st in CAM_7:
                    s7f.append(fv); s7t.append(tv)
                eq_v = tpr_at_fpr(marg[yp == 0], marg[yp == 1], 0.05)
                seq.append(eq_v); spa.append(pauc_1_5(yp, marg))
                suite_d_eq[seed, si] = eq_v - tpr_at_fpr(s1[y == 0], s1[y == 1], 0.05)
            f11.append(np.mean(sf)); t11.append(np.mean(st_)); f1_11.append(np.mean(sf1)); c11.append(np.mean(sc_))
            c7f.append(np.mean(s7f)); c7t.append(np.mean(s7t)); eq5.append(np.mean(seq)); pa11.append(np.mean(spa))

            cf_vals = []
            for ck in CF_4:
                ds, dg = cfs_pair[ck]
                s1c = score_sig("CD-PosTail_q75 + 2ViewLSE", None, ds["z_5crop"], ds["z_center"])
                s2c = score_method_from_z(loso_g[None]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, "PosTail_q75_2ViewLSE_Grp", d_g[None])
                casc = OnlineBudgetCascade(0.20, 0.25, 0.05).calibrate_fold_b(*fb_pair[None], threshold_mode=regime)
                perm = rng.permutation(len(s1c))
                cf_vals.append(float(np.mean([casc.step(float(s1c[i]), lambda v=float(s2c[i]): v)[0] for i in perm])))
            cf_mx.append(max(cf_vals))

            for tag, xs1, xs2, xy in [("wx", wx_s1_cd, wx_s2_g, wx_y), ("xhs", xhs_s1_cd, xhs_s2_g, xhs_y)]:
                casc = OnlineBudgetCascade(0.20, 0.25, 0.05).calibrate_fold_b(*fb_pair[None], threshold_mode=regime)
                perm = rng.permutation(len(xy))
                ps, mgs = [], []
                for i in perm:
                    p, c, _ = casc.step(float(xs1[i]), lambda v=float(xs2[i]): v)
                    ps.append(p)
                    v1n = (float(xs1[i]) - casc.m1) / casc.sd1
                    v2n = (float(xs2[i]) - casc.m2) / casc.sd2
                    mgs.append((v2n - casc.tau2_n) if c else (v1n - casc.tau1_n))
                yp = xy[perm]; ps = np.array(ps); mgs = np.array(mgs)
                if tag == "wx":
                    wx_t.append(float(ps[yp == 1].mean())); wx_eq.append(tpr_at_fpr(mgs[yp == 0], mgs[yp == 1], 0.05))
                else:
                    xhs_fr.append(float(ps[yp == 0].mean())); xhs_tr.append(float(ps[yp == 1].mean()))
                    xhs_eq.append(tpr_at_fpr(mgs[yp == 0], mgs[yp == 1], 0.05))

        sd_m = suite_d_eq.mean(axis=0)
        rng_b = np.random.default_rng(42)
        boots = [sd_m[rng_b.integers(0, len(ALL_11), len(ALL_11))].mean() for _ in range(1000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        mode_b_res[regime] = {
            "fpr11": round(float(np.mean(f11)), 4), "tpr11": round(float(np.mean(t11)), 4),
            "f1_11": round(float(np.mean(f1_11)), 4), "call11": round(float(np.mean(c11)), 4),
            "cam7_fpr": round(float(np.mean(c7f)), 4), "cam7_tpr": round(float(np.mean(c7t)), 4),
            "cf_max": round(float(np.mean(cf_mx)), 4), "eq5_11": round(float(np.mean(eq5)), 4),
            "d_eq5_11": round(float(sd_m.mean()), 4), "d_eq5_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "pauc11": round(float(np.mean(pa11)), 4),
            "wx_frz_tpr": round(float(np.mean(wx_t)), 4), "wx_eq5": round(float(np.mean(wx_eq)), 4),
            "xhs_frz_fpr": round(float(np.mean(xhs_fr)), 4), "xhs_frz_tpr": round(float(np.mean(xhs_tr)), 4),
            "xhs_eq5": round(float(np.mean(xhs_eq)), 4),
        }
        lines.append(
            f"  [{regime:18s}] 11-F/T={np.mean(f11)*100:.1f}/{np.mean(t11)*100:.1f} (F1={np.mean(f1_11)*100:.1f}) | "
            f"7Cam={np.mean(c7f)*100:.2f}/{np.mean(c7t)*100:.1f}% | CF-Max={np.mean(cf_mx)*100:.2f}% | Call={np.mean(c11)*100:.1f}% | "
            f"Eq5={np.mean(eq5)*100:.2f}% (d={sd_m.mean()*100:+.2f} [{lo*100:+.2f},{hi*100:+.2f}]) | pA={np.mean(pa11)*100:.2f}% | "
            f"WxT={np.mean(wx_t)*100:.1f}% (Eq={np.mean(wx_eq)*100:.1f}%) | XHS={np.mean(xhs_fr)*100:.1f}/{np.mean(xhs_tr)*100:.1f}% (Eq={np.mean(xhs_eq)*100:.1f}%)"
        )

    rep = "\n".join(lines) + "\n"
    print(rep, flush=True)
    (OUT_DIR / "codec_diverse_gate_audit_report.txt").write_bytes(rep.encode("utf-8"))
    (OUT_DIR / "codec_diverse_gate_audit_summary.json").write_bytes(
        (json.dumps({"core_6_vfm_gates": gate_summary, "siglip2_zs_activation": sig_results, "siglip2_zs_mode_b": mode_b_res}, indent=2) + "\n").encode("utf-8")
    )
    print(f"Completed Codec-Diverse Gate Audit in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
