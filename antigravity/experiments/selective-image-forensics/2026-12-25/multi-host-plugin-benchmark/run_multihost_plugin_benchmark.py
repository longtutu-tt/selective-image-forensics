"""
Comprehensive 8-Host Forensic Plugin Benchmark (Before Plugin vs After Plugin)
(`antigravity/experiments/selective-image-forensics/2026-12-25/multi-host-plugin-benchmark`)

Directly answers: "How well does our zero-fake plugin work when officially plugged into
diverse forensic detectors, and how much does the detection rate actually improve?"

Evaluates ALL 8 heterogeneous host detectors under the EXACT SAME 100% photo-disjoint
Fold-A/Fold-B split and EXACT standard k-th Split Conformal order statistic (alpha=5%):
  [Zero-Shot VLM Forensics Detectors]
    1. PE-Core-bigG-14-448 (Zero-Shot VLM, 1.88B)
    2. PE-Core-L-14-336    (Zero-Shot VLM, 316M)
    3. SigLIP2-L-384       (Zero-Shot VLM, Google)
  [Supervised Linear-Probe Forensics Detectors (trained on OpenFake real+fake)]
    4. DINOv2-Large        (Supervised OpenFake Clean+Aug Probe)
    5. PE-Core-L-14-336    (Supervised OpenFake Clean Probe)
    6. SigLIP2-L-384       (Supervised OpenFake Sub Probe)
  [End-to-End Supervised SOTA Forensics Detectors (Black-Box Logits)]
    7. B-Free (CVPR'25, DINOv2-reg4 5-crop)
    8. DDA    (NeurIPS'25, DINOv2-ViT-L LoRA)

Tests TWO official plugin deployment modes across ALL 11 binary suites + 4 non-edited
counterfactuals + Real Mobile WeChat 199 (plus full 5-crop Patch_LSE50 where cached):
  Mode A — Zero-Extra-Compute In-Host Plugin:
    * Before Plugin:
        - Supervised hosts: Official Native Threshold (logit > 0) AND Raw + Pool-CP@5%
        - Zero-shot hosts:  Raw + Pool-CP@5% AND Raw + Grp-CP@5%
    * After Plugin (Zero-Fake, Zero-Retraining, Zero Extra Forward Pass):
        - + Grp-CP@5% (worst-source conformal risk control)
        - + PosTail_q75 + Grp-CP@5% (one-sided positive-tail drift calibration)
        - + PosTail_q75 + 2ViewLSE + Grp-CP@5% (adding sparse-artifact view pooling)
        - + 5c_PatchLSE50 (on 7 core suites + 4 CF + WeChat where 5-crop scores exist)
        - Also checks automatic Val-R2 safety gate (only activates PosTail when Fold-A photo-grouped R2 >= 0.45!)
  Mode B — Selective Gray-Zone Cascade Plugin (`Host -> PE-bigG + PosTail_2ViewLSE`, OnlineB20):
    * Plugs our label-free Online-B20 gray-zone escalation module (only 20% Stage-2 budget!)
      behind lightweight / legacy hosts (PE-L, SigLIP2-Say, DINOv2-Probe, B-Free, DDA)
      and measures exact detection-rate & F1@50% lift across all 11 suites + Real WeChat!
"""

from __future__ import annotations

import json
import math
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from eval_step1_continuous_cal import fit_loso_calibrators, load_source_views
from eval_sota_bfree_dda import build_exact_fold_b_specs
from run_kill_tests import SeeCalibrator, _load
from run_full_11suite_2026_benchmark import (
    ALL_11,
    BINARY_7,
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
    ppv_at_pi,
    score_method_from_z,
    std_conformal_quantile,
    std_group_conformal_quantile,
)

OUT_DIR = Path(__file__).resolve().parent


def f1_at_pi(tpr: float, fpr: float, pi: float = 0.50) -> float:
    tp = pi * tpr
    fp = (1.0 - pi) * fpr
    fn = pi * (1.0 - tpr)
    denom = 2.0 * tp + fp + fn
    return float((2.0 * tp) / denom) if denom > 1e-12 else 0.0


def lse_pool(arr_2d: np.ndarray, beta: float = 50.0) -> np.ndarray:
    m = arr_2d.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(beta * (arr_2d - m)), axis=1)) / beta


def score_vfm_variant(
    cal,
    z5: np.ndarray,
    zc: np.ndarray | None,
    w_unit: np.ndarray,
    variant: str,
    delta_q75: float,
    logit_scale: float = 1.0,
    logit_bias: float = 0.0,
) -> np.ndarray:
    z5n = l2_norm(z5.astype(np.float64))
    sc_all = cal.score_all(z5n)
    raw = sc_all["raw"]
    b = sc_all["offset_b"]

    if variant == "Native":
        return raw * logit_scale + logit_bias
    if variant in ("Raw_Pool", "Raw_Grp"):
        return raw
    if variant == "DiffCal_Grp":
        return raw - b
    if variant == "PosTail_q75_Grp":
        return raw - np.maximum(0.0, b - delta_q75)
    if variant == "2ViewLSE_Only_Grp":
        assert zc is not None
        s_c = l2_norm(zc.astype(np.float64)) @ w_unit
        return lse_pool(np.column_stack([raw, s_c]), 50.0)
    if variant == "PosTail_q75_2ViewLSE_Grp":
        assert zc is not None
        s_c = l2_norm(zc.astype(np.float64)) @ w_unit
        s_2lse = lse_pool(np.column_stack([raw, s_c]), 50.0)
        return s_2lse - np.maximum(0.0, b - delta_q75)
    raise ValueError(variant)


def eval_vfm_host(
    host_name: str,
    prefix: str,
    loso: dict,
    w_unit: np.ndarray,
    is_supervised: bool,
    logit_scale: float,
    logit_bias: float,
    wx_z5: np.ndarray,
    wx_zc: np.ndarray | None,
    wx_y: np.ndarray,
    wx_srcs: np.ndarray,
) -> dict:
    deltas = {ex: compute_clean_fold_a_b_quantiles(prefix, mp) for ex, mp in loso.items()}
    val_r2_none = float(loso[None]["calibrator"].val_r2)

    # Zero-fake Fold-A upward compression-drift diagnostic: check if degraded Fold-A authentic photos
    # actually exceed the clean Fold-A 95th percentile at rate > 7.5% (zero test peeking!)
    fa_ids = set(str(x) for x in loso[None]["fold_a_photo_ids"])
    sv_host = load_source_views(prefix, with_ids=True)
    fa_clean_s, fa_deg_s = [], []
    for g, v in sv_host.items():
        m_fa = np.isin(v["sample_id"].astype(str), list(fa_ids))
        if np.any(m_fa):
            fa_clean_s.append(l2_norm(v["clean"][m_fa].astype(np.float64)) @ w_unit)
            for vk in ["proc", "comp1", "comp2"]:
                fa_deg_s.append(l2_norm(v[vk][m_fa].astype(np.float64)) @ w_unit)
    fa_clean_s = np.concatenate(fa_clean_s)
    fa_deg_s = np.concatenate(fa_deg_s)
    tau_fa_clean = std_conformal_quantile(fa_clean_s, 0.05)
    fa_deg_fpr_at_clean_tau = float(np.mean(fa_deg_s > tau_fa_clean))
    fa_mean_upward_drift = float(fa_deg_s.mean() - fa_clean_s.mean())
    postail_gate_on = (val_r2_none >= 0.45) and (fa_deg_fpr_at_clean_tau > 0.075)

    fb_cache = {}
    for ex, mp in loso.items():
        z5_fb, _, tags_fb = load_fold_b_z(prefix, mp)
        zc_fb = attach_z_center_for_fold_b(prefix, mp, z5_fb)
        fb_cache[ex] = (z5_fb, zc_fb, tags_fb)

    d_cf = {cf: load_suite_clean(prefix, cf) for cf in CF_4}
    d_st = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso[ex]["cal_photo_ids"]) | set(str(x) for x in loso[ex]["fold_a_photo_ids"])
        d_st[st] = load_suite_clean(prefix, st, forbidden=forb)

    variants = []
    if is_supervised:
        variants.append("Native")
    variants.extend([
        "Raw_Pool",
        "Raw_Grp",
        "DiffCal_Grp",
        "PosTail_q75_Grp",
        "2ViewLSE_Only_Grp",
        "PosTail_q75_2ViewLSE_Grp",
    ])

    res = {
        "host": host_name,
        "prefix": prefix,
        "is_supervised": is_supervised,
        "val_r2_none": val_r2_none,
        "fa_deg_fpr_at_clean_tau": fa_deg_fpr_at_clean_tau,
        "fa_mean_upward_drift": fa_mean_upward_drift,
        "postail_gate_on": postail_gate_on,
        "variants": {},
    }
    # Also store per-suite scores of Raw_Grp and best plugin for Mode B cascade
    for v in variants:
        taus = {}
        for ex, mp in loso.items():
            if v == "Native":
                taus[ex] = 0.0
            else:
                z5_fb, zc_fb, tags_fb = fb_cache[ex]
                sc_fb = score_vfm_variant(
                    mp["calibrator"], z5_fb, zc_fb, w_unit, v, deltas[ex]["q75"], logit_scale, logit_bias
                )
                if v == "Raw_Pool":
                    taus[ex] = std_conformal_quantile(sc_fb, 0.05)
                else:
                    taus[ex] = std_group_conformal_quantile(sc_fb, tags_fb, 0.05)

        cf_fprs = {}
        for cf in CF_4:
            dc = d_cf[cf]
            sc = score_vfm_variant(
                loso[None]["calibrator"], dc["z_5crop"], dc["z_center"], w_unit, v, deltas[None]["q75"], logit_scale, logit_bias
            )
            cf_fprs[cf] = float(np.mean(sc > taus[None]))
        cf_max = max(cf_fprs.values())

        aucs, paucs, fprs, tprs, f1s50 = [], [], [], [], []
        per_suite = {}
        for st in ALL_11:
            ex = SUITE_EXCLUDE.get(st, None)
            d = d_st[st]
            y = d["label"]
            sc = score_vfm_variant(
                loso[ex]["calibrator"], d["z_5crop"], d["z_center"], w_unit, v, deltas[ex]["q75"], logit_scale, logit_bias
            )
            fpr = float(np.mean(sc[y == 0] > taus[ex]))
            tpr = float(np.mean(sc[y == 1] > taus[ex]))
            auc = float(roc_auc_score(y, sc))
            pa = pauc_1to5(y, sc)
            f150 = f1_at_pi(tpr, fpr, 0.50)
            aucs.append(auc); paucs.append(pa); fprs.append(fpr); tprs.append(tpr); f1s50.append(f150)
            per_suite[st] = {"auc": auc, "pauc": pa, "fpr": fpr, "tpr": tpr, "f1_50": f150}

        # Real WeChat 199 (if wx_zc is None, 2ViewLSE falls back to wx_z5 -> mark explicitly)
        if ("2ViewLSE" in v) and (wx_zc is None):
            wx_info = {"available": False}
        else:
            sc_wx = score_vfm_variant(
                loso[None]["calibrator"], wx_z5, wx_zc, w_unit, v, deltas[None]["q75"], logit_scale, logit_bias
            )
            ef_wx, et_wx = exact_subset_avg_conformal(sc_wx[wx_y == 0], sc_wx[wx_y == 1], 40, 0.05)
            wx_info = {
                "available": True,
                "wx_auc": float(roc_auc_score(wx_y, sc_wx)),
                "wx_pauc": pauc_1to5(wx_y, sc_wx),
                "wx_exact40_tpr": et_wx,
                "wx_frozen_docci_fpr": float(np.mean(sc_wx[wx_srcs == "docci"] > taus[None])),
                "wx_frozen_allr_fpr": float(np.mean(sc_wx[wx_y == 0] > taus[None])),
                "wx_frozen_tpr": float(np.mean(sc_wx[wx_y == 1] > taus[None])),
            }

        res["variants"][v] = {
            "cf_webp50": cf_fprs["cf_webp50"],
            "cf_max": cf_max,
            "auc11": float(np.mean(aucs)),
            "pauc11": float(np.mean(paucs)),
            "fpr11": float(np.mean(fprs)),
            "tpr11": float(np.mean(tprs)),
            "f1_50_11": float(np.mean(f1s50)),
            "bal_acc11": float(0.5 * (np.mean(tprs) + 1.0 - np.mean(fprs))),
            "wechat": wx_info,
            "per_suite": per_suite,
        }

    return res


def eval_5crop_bonus(prefix: str, host_name: str, loso: dict) -> dict:
    """For hosts with cached 5-crop `crop_say` across 7 core suites (PE-L-Say & SigLIP2-Say), evaluate exact 5c_PatchLSE50 on unit-w scale!"""
    w_raw = np.load(FEAT_DIR / f"{prefix}_say_directions.npz")["w_say"].astype(np.float64)
    w_norm = float(np.linalg.norm(w_raw))
    deltas = {ex: compute_clean_fold_a_b_quantiles(prefix, mp) for ex, mp in loso.items()}
    out = {}
    for st in BINARY_7:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso[ex]["cal_photo_ids"]) | set(str(x) for x in loso[ex]["fold_a_photo_ids"])
        d = load_suite_clean(prefix, st, forbidden=forb)
        y = d["label"]
        z5n = l2_norm(d["z_5crop"].astype(np.float64))
        sc_all = loso[ex]["calibrator"].score_all(z5n)
        raw = sc_all["raw"]
        b = sc_all["offset_b"]
        # Normalize cached crop_say (which used unnormalized w_say) to exact unit-w scale matching raw & offset_b!
        c5 = d["crop_say"].astype(np.float64) / w_norm
        lse5 = lse_pool(c5, 50.0)
        lse5_pt = lse5 - np.maximum(0.0, b - deltas[ex]["q75"])
        out[st] = {
            "raw_auc": float(roc_auc_score(y, raw)),
            "raw_pauc": pauc_1to5(y, raw),
            "lse5_auc": float(roc_auc_score(y, lse5)),
            "lse5_pauc": pauc_1to5(y, lse5),
            "lse5_pt_auc": float(roc_auc_score(y, lse5_pt)),
            "lse5_pt_pauc": pauc_1to5(y, lse5_pt),
        }
    return {
        "host": host_name,
        "w_norm_corrected": w_norm,
        "mean_raw_auc7": float(np.mean([v["raw_auc"] for v in out.values()])),
        "mean_raw_pauc7": float(np.mean([v["raw_pauc"] for v in out.values()])),
        "mean_lse5_auc7": float(np.mean([v["lse5_auc"] for v in out.values()])),
        "mean_lse5_pauc7": float(np.mean([v["lse5_pauc"] for v in out.values()])),
        "mean_lse5_pt_auc7": float(np.mean([v["lse5_pt_auc"] for v in out.values()])),
        "mean_lse5_pt_pauc7": float(np.mean([v["lse5_pt_pauc"] for v in out.values()])),
        "per_suite": out,
    }


def main():
    t0 = time.perf_counter()
    print("Loading audited photo-grouped models & fitting photo-grouped calibrators for all VFM hosts...", flush=True)
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)

    # Exact canonical photo-disjoint Fold-A/Fold-B ID split from pebigg (identical to Codex run_other_backbones.py!)
    common = load_source_views("pebigg", with_ids=True)
    canon_ids = {g: (x["sample_id"][: len(x["sample_id"]) // 2], x["sample_id"][len(x["sample_id"]) // 2 :]) for g, x in common.items()}

    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_srcs = np.array([str(r["source"]) for r in wx_man])
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    def get_say_w(prefix: str) -> np.ndarray:
        w = np.load(FEAT_DIR / f"{prefix}_say_directions.npz")["w_say"].astype(np.float64)
        return w / np.linalg.norm(w)

    def fit_probe_and_loso(prefix: str, train_suites: list[str]):
        xs, ys = [], []
        for ts in train_suites:
            d = _load(prefix, ts)
            xs.append(l2_norm(d["z_5crop"].astype(np.float64)))
            ys.append(d["label"].astype(np.int64))
        X_tr = np.vstack(xs)
        y_tr = np.concatenate(ys)
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(X_tr, y_tr)
        w_raw = clf.coef_[0].astype(np.float64)
        scale = float(np.linalg.norm(w_raw))
        w_unit = w_raw / scale
        bias = float(clf.intercept_[0])
        grid = np.load(FEAT_DIR / f"{prefix}_proto_fmt.npz")
        see_u = SeeCalibrator(grid["z_grid"].astype(np.float64), list(grid["cond_names"]), w_unit)
        loso = fit_loso_calibrators(prefix, see_u, subset_ids_by_src=canon_ids, photo_group_cv=True)
        return loso, w_unit, scale, bias

    def fit_say_loso(prefix: str):
        w_unit = get_say_w(prefix)
        grid = np.load(FEAT_DIR / f"{prefix}_proto_fmt.npz")
        see_u = SeeCalibrator(grid["z_grid"].astype(np.float64), list(grid["cond_names"]), w_unit)
        loso = fit_loso_calibrators(prefix, see_u, subset_ids_by_src=canon_ids, photo_group_cv=True)
        return loso, w_unit

    # Build all 6 VFM hosts (cache the 4 newly fitted photo-grouped calibrators in scratch for instant reuse)
    hosts_spec = []
    cal_cache_p = SCRATCH_DIR / "multihost_calibrators_v1.pkl"
    if cal_cache_p.exists():
        print("  Loading cached photo-grouped calibrators for SigLIP2 / DINOv2 / PE-Probe...", flush=True)
        with cal_cache_p.open("rb") as f:
            cc = pickle.load(f)
        loso_sig_say, w_sig_say = cc["sig_say"]
        loso_dino_p, w_dino_p, sc_dino_p, b_dino_p = cc["dino_p"]
        loso_pe_p, w_pe_p, sc_pe_p, b_pe_p = cc["pe_p"]
        loso_sig_p, w_sig_p, sc_sig_p, b_sig_p = cc["sig_p"]
    else:
        print("  Fitting photo-grouped calibrator for SigLIP2-L (Zero-Shot)...", flush=True)
        loso_sig_say, w_sig_say = fit_say_loso("siglip2")
        print("  Fitting photo-grouped calibrator for DINOv2-Large (Supervised Probe)...", flush=True)
        loso_dino_p, w_dino_p, sc_dino_p, b_dino_p = fit_probe_and_loso("dino", ["openfake_train_clean", "openfake_train_aug"])
        print("  Fitting photo-grouped calibrator for PE-Core-L (Supervised Probe)...", flush=True)
        loso_pe_p, w_pe_p, sc_pe_p, b_pe_p = fit_probe_and_loso("pe", ["openfake_train_clean"])
        print("  Fitting photo-grouped calibrator for SigLIP2-L (Supervised Probe)...", flush=True)
        loso_sig_p, w_sig_p, sc_sig_p, b_sig_p = fit_probe_and_loso("siglip2", ["openfake_train_sub"])
        with cal_cache_p.open("wb") as f:
            pickle.dump({
                "sig_say": (loso_sig_say, w_sig_say),
                "dino_p": (loso_dino_p, w_dino_p, sc_dino_p, b_dino_p),
                "pe_p": (loso_pe_p, w_pe_p, sc_pe_p, b_pe_p),
                "sig_p": (loso_sig_p, w_sig_p, sc_sig_p, b_sig_p),
            }, f)

    # 1. PE-Core-bigG (Zero-Shot) — exact pre-audited photo-grouped models.pkl
    hosts_spec.append((
        "1. PE-Core-bigG (Zero-Shot)", "pebigg", models_all[("photo_grouped", "pebigg")],
        get_say_w("pebigg"), False, 1.0, 0.0,
        wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :],
    ))

    # 2. PE-Core-L (Zero-Shot) — exact pre-audited photo-grouped models.pkl
    hosts_spec.append((
        "2. PE-Core-L (Zero-Shot)", "pe", models_all[("photo_grouped", "pe")],
        get_say_w("pe"), False, 1.0, 0.0,
        wx_all["pe_wx"], pe_r4["wx_post__z_orig_5crops"][:, 0, :],
    ))

    # 3. SigLIP2-L (Zero-Shot)
    hosts_spec.append((
        "3. SigLIP2-L (Zero-Shot)", "siglip2", loso_sig_say,
        w_sig_say, False, 1.0, 0.0,
        wx_all["siglip2_wx"], None,
    ))

    # 4. DINOv2-Large (Supervised OpenFake Clean+Aug Probe)
    hosts_spec.append((
        "4. DINOv2-L (Sup. OpenFake)", "dino", loso_dino_p,
        w_dino_p, True, sc_dino_p, b_dino_p,
        wx_all["dino_wx"], None,
    ))

    # 5. PE-Core-L (Supervised OpenFake Clean Probe)
    hosts_spec.append((
        "5. PE-Core-L (Sup. OpenFake)", "pe", loso_pe_p,
        w_pe_p, True, sc_pe_p, b_pe_p,
        wx_all["pe_wx"], pe_r4["wx_post__z_orig_5crops"][:, 0, :],
    ))

    # 6. SigLIP2-L (Supervised OpenFake Sub Probe)
    hosts_spec.append((
        "6. SigLIP2-L (Sup. OpenFake)", "siglip2", loso_sig_p,
        w_sig_p, True, sc_sig_p, b_sig_p,
        wx_all["siglip2_wx"], None,
    ))

    summary = {"mode_a_vfm_hosts": {}, "mode_a_5crop_bonus": {}, "mode_a_e2e_sota": {}, "mode_b_cascade_plugin": {}}
    lines = []
    lines.append("=" * 138)
    lines.append("8-HOST FORENSIC PLUGIN BENCHMARK: BEFORE PLUGIN vs AFTER PLUGIN (100% PHOTO-DISJOINT, EXACT STANDARD k-TH SPLIT CONFORMAL, alpha=5%)")
    lines.append("=" * 138)

    lines.append("\n### PART A1: MODE A — ZERO-EXTRA-COMPUTE IN-HOST PLUGIN ON 6 VFM DETECTORS (3 ZERO-SHOT + 3 SUPERVISED PROBES)")
    for hname, pfx, loso, w_u, is_sup, lsc, lb, wz5, wzc in hosts_spec:
        print(f"  Evaluating {hname}...", flush=True)
        hres = eval_vfm_host(hname, pfx, loso, w_u, is_sup, lsc, lb, wz5, wzc, wx_y, wx_srcs)
        summary["mode_a_vfm_hosts"][hname] = hres
        r2 = hres["val_r2_none"]
        dfpr = hres["fa_deg_fpr_at_clean_tau"]
        gon = hres["postail_gate_on"]
        gate_note = (
            f"GATE ON (R2={r2:.3f}>=0.45 & FoldA-DegFPR={dfpr*100:.1f}%>7.5% -> PosTail+2ViewLSE)"
            if gon
            else f"GATE OFF (R2={r2:.3f}, FoldA-DegFPR={dfpr*100:.1f}% -> No upward drift! Keep 2ViewLSE+Grp-CP only)"
        )
        lines.append(f"\n  [{hname}] {gate_note}")
        lines.append(
            f"    {'Variant':26s} | {'CF-W50':6s} | {'CF-Max':6s} | {'11-AUC':6s} | {'11-pAUC':7s} | "
            f"{'11-F / 11-T':11s} | {'11-F1@50%':9s} | {'Wx-AUC':6s} | {'WxEx40-T':8s}"
        )
        for v, vd in hres["variants"].items():
            wx = vd["wechat"]
            wx_auc_s = f"{wx['wx_auc']*100:5.2f}%" if wx.get("available") else "  (n/a)"
            wx_t_s = f"{wx['wx_exact40_tpr']*100:7.2f}%" if wx.get("available") else "   (n/a)"
            lines.append(
                f"    {v:26s} | {vd['cf_webp50']*100:5.2f}% | {vd['cf_max']*100:5.2f}% | {vd['auc11']*100:5.2f}% | "
                f"{vd['pauc11']*100:6.2f}% | {vd['fpr11']*100:4.1f}/{vd['tpr11']*100:5.1f}% | "
                f"{vd['f1_50_11']*100:8.2f}% | {wx_auc_s:6s} | {wx_t_s:8s}"
            )

    # 5-crop Patch_LSE50 bonus on PE-L-Say & SigLIP2-Say (7 core suites where full 5-crop scores exist)
    lines.append("\n### PART A2: FULL 5-CROP `Patch_LSE50` BONUS ON 7 CORE SUITES (WHERE ALL 5 CROP SCORES ARE CACHED)")
    for pfx, hname, loso in [
        ("pe", "PE-Core-L (Zero-Shot)", models_all[("photo_grouped", "pe")]),
        ("siglip2", "SigLIP2-L (Zero-Shot)", loso_sig_say),
    ]:
        b5 = eval_5crop_bonus(pfx, hname, loso)
        summary["mode_a_5crop_bonus"][hname] = b5
        lines.append(
            f"  {hname:24s} | Raw 7-AUC/pAUC = {b5['mean_raw_auc7']*100:5.2f}% / {b5['mean_raw_pauc7']*100:5.2f}% "
            f"-> +5c_PatchLSE50 = {b5['mean_lse5_auc7']*100:5.2f}% / {b5['mean_lse5_pauc7']*100:5.2f}% "
            f"(dpAUC = {(b5['mean_lse5_pauc7']-b5['mean_raw_pauc7'])*100:+5.2f} pp) "
            f"| +5c_PatchLSE50+PosTail = {b5['mean_lse5_pt_auc7']*100:5.2f}% / {b5['mean_lse5_pt_pauc7']*100:5.2f}%"
        )

    # Part A3: End-to-End Black-Box Supervised SOTA Detectors (B-Free CVPR'25 & DDA NeurIPS'25): Native t=0 vs Pool-CP vs Grp-CP
    lines.append("\n### PART A3: END-TO-END SUPERVISED SOTA BLACK-BOX DETECTORS — NATIVE (t=0) vs +POOL-CP vs +GRP-CP (alpha=5%)")
    _, loso_plan_sota = build_exact_fold_b_specs()
    sota_scores_bank = {}
    for sname, sfile, wkey in [
        ("7. B-Free (CVPR'25)", "sota_bfree_scores.npz", "bfree_wx"),
        ("8. DDA (NeurIPS'25)", "sota_dda_scores.npz", "dda_wx"),
    ]:
        sd = dict(np.load(FEAT_DIR / sfile, allow_pickle=True))
        sota_scores_bank[sname] = (sd, wkey)
        km = {str(k): float(v) for k, v in zip(sd["fold_b_unique_keys"], sd["fold_b_unique_scores"])}
        fb_sc_by_ex = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            kl, ts = loso_plan_sota[ex]
            fb_sc_by_ex[ex] = (np.array([km["|".join(map(str, k))] for k in kl], dtype=np.float64), ts)

        lines.append(f"\n  [{sname}]")
        lines.append(
            f"    {'Variant':26s} | {'CF-W50':6s} | {'CF-Max':6s} | {'11-AUC':6s} | {'11-pAUC':7s} | "
            f"{'11-F / 11-T':11s} | {'11-F1@50%':9s} | {'Wx-AUC':6s} | {'Wx-F/T (frz)':12s} | {'WxEx40-T':8s}"
        )
        s_res = {}
        wx_sc = wx_all[wkey].astype(np.float64)
        _, et_wx = exact_subset_avg_conformal(wx_sc[wx_y == 0], wx_sc[wx_y == 1], 40, 0.05)
        for v in ["Native (t=0)", "+Pool-CP@5%", "+Grp-CP@5%"]:
            taus = {}
            for ex in [None, "laion5b", "aivr20k_real"]:
                sc_fb, ts = fb_sc_by_ex[ex]
                if v == "Native (t=0)":
                    taus[ex] = 0.0
                elif v == "+Pool-CP@5%":
                    taus[ex] = std_conformal_quantile(sc_fb, 0.05)
                else:
                    taus[ex] = std_group_conformal_quantile(sc_fb, ts, 0.05)
            cf_f = {cf: float(np.mean(sd[f"score_{cf}"] > taus[None])) for cf in CF_4}
            aucs, paucs, fprs, tprs, f1s50 = [], [], [], [], []
            for st in ALL_11:
                ex = SUITE_EXCLUDE.get(st, None)
                sc = sd[f"score_{st}"].astype(np.float64)
                y = sd[f"label_{st}"].astype(np.int64)
                fpr = float(np.mean(sc[y == 0] > taus[ex]))
                tpr = float(np.mean(sc[y == 1] > taus[ex]))
                aucs.append(float(roc_auc_score(y, sc)))
                paucs.append(pauc_1to5(y, sc))
                fprs.append(fpr); tprs.append(tpr); f1s50.append(f1_at_pi(tpr, fpr, 0.50))
            wx_f_frz = float(np.mean(wx_sc[wx_y == 0] > taus[None]))
            wx_t_frz = float(np.mean(wx_sc[wx_y == 1] > taus[None]))
            s_res[v] = {
                "cf_webp50": cf_f["cf_webp50"], "cf_max": max(cf_f.values()),
                "auc11": float(np.mean(aucs)), "pauc11": float(np.mean(paucs)),
                "fpr11": float(np.mean(fprs)), "tpr11": float(np.mean(tprs)),
                "f1_50_11": float(np.mean(f1s50)),
                "wx_auc": float(roc_auc_score(wx_y, wx_sc)),
                "wx_frozen_fpr": wx_f_frz, "wx_frozen_tpr": wx_t_frz, "wx_exact40_tpr": et_wx,
            }
            lines.append(
                f"    {v:26s} | {cf_f['cf_webp50']*100:5.2f}% | {max(cf_f.values())*100:5.2f}% | {np.mean(aucs)*100:5.2f}% | "
                f"{np.mean(paucs)*100:6.2f}% | {np.mean(fprs)*100:4.1f}/{np.mean(tprs)*100:5.1f}% | "
                f"{np.mean(f1s50)*100:8.2f}% | {roc_auc_score(wx_y, wx_sc)*100:5.2f}% | "
                f"{wx_f_frz*100:4.1f}/{wx_t_frz*100:5.1f}% | {et_wx*100:7.2f}%"
            )
        summary["mode_a_e2e_sota"][sname] = s_res

    # =========================================================================
    # PART B: MODE B — SELECTIVE GRAY-ZONE CASCADE PLUGIN (`Any Host -> PE-bigG + PosTail_2ViewLSE`, OnlineB20)
    # =========================================================================
    lines.append("\n" + "=" * 138)
    lines.append("### PART B: MODE B — ONLINE-B20 GRAY-ZONE ESCALATION PLUGIN (`Host -> PE-bigG + PosTail_2ViewLSE`, ONLY 20% BIG-MODEL BUDGET!)")
    lines.append("    Shows what happens when ANY existing lightweight/legacy detector gets our 20%-budget gray-zone escalation plugin!")
    lines.append(
        f"    {'Stage-1 Host Detector':30s} | {'Host Alone 11-F/T (F1@50)':25s} | {'+OnlineB20 11-F/T (F1@50)':25s} | "
        f"{'dTPR / dF1':15s} | {'CF-Max':6s} | {'Call':5s} | {'Wx-T: Host->Plug':17s}"
    )

    # Precompute Stage-2 PE-Core-bigG PosTail_q75_2ViewLSE_Grp across Fold-B, 4 CF, 11 suites, WeChat
    loso_g = models_all[("photo_grouped", "pebigg")]
    w_g = get_say_w("pebigg")
    deltas_g = {ex: compute_clean_fold_a_b_quantiles("pebigg", mp) for ex, mp in loso_g.items()}
    s2_fb = {}
    for ex, mp in loso_g.items():
        z5g, _, tagsg = load_fold_b_z("pebigg", mp)
        zcg = attach_z_center_for_fold_b("pebigg", mp, z5g)
        s2_raw = score_vfm_variant(mp["calibrator"], z5g, zcg, w_g, "PosTail_q75_2ViewLSE_Grp", deltas_g[ex]["q75"])
        mg, sg = float(s2_raw.mean()), max(float(s2_raw.std()), 1e-6)
        s2_fb[ex] = {"raw": s2_raw, "norm": (s2_raw - mg) / sg, "m": mg, "s": sg, "tags": tagsg, "ids": loso_g[ex]["cal_photo_ids"]}

    s2_cf = {}
    for cf in CF_4:
        dg = load_suite_clean("pebigg", cf)
        s2_cf[cf] = score_vfm_variant(loso_g[None]["calibrator"], dg["z_5crop"], dg["z_center"], w_g, "PosTail_q75_2ViewLSE_Grp", deltas_g[None]["q75"])
    s2_st = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        dg = load_suite_clean("pebigg", st, forbidden=forb)
        s2_st[st] = (
            score_vfm_variant(loso_g[ex]["calibrator"], dg["z_5crop"], dg["z_center"], w_g, "PosTail_q75_2ViewLSE_Grp", deltas_g[ex]["q75"]),
            dg["label"],
            dg["sample_id"],
        )
    s2_wx = score_vfm_variant(
        loso_g[None]["calibrator"], wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, "PosTail_q75_2ViewLSE_Grp", deltas_g[None]["q75"]
    )

    def run_mode_b_for_host(
        label: str,
        s1_fb_by_ex: dict,
        s1_tags_by_ex: dict,
        s1_cf_dict: dict,
        s1_st_dict: dict,
        s1_wx_arr: np.ndarray,
        paired_fb: bool = True,
    ):
        cfg = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            s1r = s1_fb_by_ex[ex]
            tags1 = s1_tags_by_ex[ex]
            m1, sd1 = float(s1r.mean()), max(float(s1r.std()), 1e-6)
            s1n = (s1r - m1) / sd1
            s2n = s2_fb[ex]["norm"]
            tags2 = s2_fb[ex]["tags"]
            c1 = std_group_conformal_quantile(s1n, tags1, 0.05)
            w0 = float(np.quantile(np.abs(s1n - c1), 0.20))
            tau_alone = std_group_conformal_quantile(s1r, tags1, 0.05)
            tau2_n = std_group_conformal_quantile(s2n, tags2, 0.05)
            if paired_fb:
                sc_j = np.where(np.abs(s1n - c1) <= w0, s2n, s1n)
                tau_j = std_group_conformal_quantile(sc_j, tags2, 0.05)
                cfg[ex] = {"m1": m1, "sd1": sd1, "c1": c1, "w0": w0, "tau1_n": tau_j, "tau2_n": tau_j, "tau_alone": tau_alone}
            else:
                # Modular unpaired Fold-B decision rule: Stage-1 fast-exit uses its own Grp-CP@5%, Stage-2 escalated uses its own Grp-CP@5%!
                cfg[ex] = {"m1": m1, "sd1": sd1, "c1": c1, "w0": w0, "tau1_n": c1, "tau2_n": tau2_n, "tau_alone": tau_alone}

        def sim_stream(s1r, s2r, ex, seed=2026):
            c = cfg[ex]
            s1 = (s1r - c["m1"]) / c["sd1"]
            s2 = (s2r - s2_fb[ex]["m"]) / s2_fb[ex]["s"]
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(s1))
            inv = np.argsort(perm)
            w_t = c["w0"]
            calls = np.zeros(len(s1), dtype=bool)
            preds = np.zeros(len(s1), dtype=bool)
            for pos, i in enumerate(perm):
                ct = abs(float(s1[i]) - c["c1"]) <= w_t
                calls[pos] = ct
                preds[pos] = (s2[i] > c["tau2_n"]) if ct else (s1[i] > c["tau1_n"])
                w_t = max(0.0, w_t + 0.25 * (0.20 - (1.0 if ct else 0.0)))
            return preds[inv], calls[inv]

        # CF-Max
        cf_f = []
        for cf in CF_4:
            pr_c, _ = sim_stream(s1_cf_dict[cf], s2_cf[cf], None)
            cf_f.append(float(np.mean(pr_c)))
        cf_max_b = max(cf_f)

        # 11 suites
        af_a, at_a, af1_a = [], [], []
        bf_b, bt_b, bf1_b, calls_b = [], [], [], []
        for st in ALL_11:
            ex = SUITE_EXCLUDE.get(st, None)
            s2r, y, _ = s2_st[st]
            s1r = s1_st_dict[st]
            # Host alone (Grp-CP@5%)
            fa = float(np.mean(s1r[y == 0] > cfg[ex]["tau_alone"]))
            ta = float(np.mean(s1r[y == 1] > cfg[ex]["tau_alone"]))
            af_a.append(fa); at_a.append(ta); af1_a.append(f1_at_pi(ta, fa, 0.50))
            # + OnlineB20 cascade
            pr_c, cc = sim_stream(s1r, s2r, ex)
            fb = float(np.mean(pr_c[y == 0]))
            tb = float(np.mean(pr_c[y == 1]))
            bf_b.append(fb); bt_b.append(tb); bf1_b.append(f1_at_pi(tb, fb, 0.50)); calls_b.append(float(np.mean(cc)))

        # WeChat
        wx_t_alone = float(np.mean(s1_wx_arr[wx_y == 1] > cfg[None]["tau_alone"]))
        pr_wx_c, _ = sim_stream(s1_wx_arr, s2_wx, None)
        wx_t_casc = float(np.mean(pr_wx_c[wx_y == 1]))
        wx_docci_f = float(np.mean(pr_wx_c[wx_srcs == "docci"]))

        rec = {
            "host_fpr11": float(np.mean(af_a)), "host_tpr11": float(np.mean(at_a)), "host_f1_50": float(np.mean(af1_a)),
            "plug_fpr11": float(np.mean(bf_b)), "plug_tpr11": float(np.mean(bt_b)), "plug_f1_50": float(np.mean(bf1_b)),
            "dtpr11": float(np.mean(bt_b) - np.mean(at_a)), "df1_50": float(np.mean(bf1_b) - np.mean(af1_a)),
            "cf_max": cf_max_b, "mean_call": float(np.mean(calls_b)),
            "wx_t_alone": wx_t_alone, "wx_t_plug": wx_t_casc, "wx_docci_f": wx_docci_f,
        }
        summary["mode_b_cascade_plugin"][label] = rec
        lines.append(
            f"    {label:30s} | {rec['host_fpr11']*100:4.1f}/{rec['host_tpr11']*100:5.1f}% ({rec['host_f1_50']*100:5.1f}%) | "
            f"{rec['plug_fpr11']*100:4.1f}/{rec['plug_tpr11']*100:5.1f}% ({rec['plug_f1_50']*100:5.1f}%) | "
            f"{rec['dtpr11']*100:+5.1f} / {rec['df1_50']*100:+5.1f}pp | {cf_max_b*100:5.2f}% | {rec['mean_call']*100:4.1f}% | "
            f"{wx_t_alone*100:5.1f}% -> {wx_t_casc*100:5.1f}%"
        )

    # Helper to extract Mode B inputs for any VFM host (using the exact zero-fake Fold-A drift gate!)
    for hname, pfx, loso, w_u, _, _, _, wz5, wzc in hosts_spec[1:]:  # all 5 non-bigG VFM hosts!
        gon = summary["mode_a_vfm_hosts"][hname]["postail_gate_on"]
        v_use = "PosTail_q75_2ViewLSE_Grp" if gon else "2ViewLSE_Only_Grp"
        d_h = {ex: compute_clean_fold_a_b_quantiles(pfx, mp) for ex, mp in loso.items()}
        fb_map, tags_map = {}, {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            z5h, _, _ = load_fold_b_z(pfx, loso[ex])
            zch = attach_z_center_for_fold_b(pfx, loso[ex], z5h)
            id_to_h = {str(sid): i for i, sid in enumerate(loso[ex]["cal_photo_ids"])}
            idx_h = [id_to_h[str(sid)] for sid in s2_fb[ex]["ids"]]
            fb_map[ex] = score_vfm_variant(loso[ex]["calibrator"], z5h[idx_h], zch[idx_h], w_u, v_use, d_h[ex]["q75"])
            tags_map[ex] = s2_fb[ex]["tags"]
        cf_map = {}
        for cf in CF_4:
            dh = load_suite_clean(pfx, cf)
            cf_map[cf] = score_vfm_variant(loso[None]["calibrator"], dh["z_5crop"], dh["z_center"], w_u, v_use, d_h[None]["q75"])
        st_map = {}
        for st in ALL_11:
            ex = SUITE_EXCLUDE.get(st, None)
            forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
            dh = load_suite_clean(pfx, st, forbidden=forb)
            assert np.array_equal(dh["sample_id"], s2_st[st][2])
            st_map[st] = score_vfm_variant(loso[ex]["calibrator"], dh["z_5crop"], dh["z_center"], w_u, v_use, d_h[ex]["q75"])
        wx_v = v_use if wzc is not None else ("PosTail_q75_Grp" if gon else "Raw_Grp")
        s1_wx = score_vfm_variant(loso[None]["calibrator"], wz5, wzc, w_u, wx_v, d_h[None]["q75"])
        run_mode_b_for_host(hname, fb_map, tags_map, cf_map, st_map, s1_wx, paired_fb=True)

    # Mode B for B-Free & DDA (modular unpaired Fold-B decision rule + exact same forbidden/reddit-dedup mask on 11 suites!)
    for sname in ["7. B-Free (CVPR'25)", "8. DDA (NeurIPS'25)"]:
        sd, wkey = sota_scores_bank[sname]
        km = {str(k): float(v) for k, v in zip(sd["fold_b_unique_keys"], sd["fold_b_unique_scores"])}
        fb_map, tags_map = {}, {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            kl, ts = loso_plan_sota[ex]
            fb_map[ex] = np.array([km["|".join(map(str, k))] for k in kl], dtype=np.float64)
            tags_map[ex] = ts
        cf_map = {cf: sd[f"score_{cf}"].astype(np.float64) for cf in CF_4}
        st_map = {}
        for st in ALL_11:
            ex = SUITE_EXCLUDE.get(st, None)
            forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
            dp_raw = np.load(FEAT_DIR / f"pebigg_{st}.npz", allow_pickle=True)
            sids_raw = dp_raw["sample_id"].astype(str)
            keep = ~np.isin(sids_raw, list(forb))
            if "reddit" in st:
                _, ix = np.unique(dp_raw["z_5crop"], axis=0, return_index=True)
                dm = np.zeros(len(keep), dtype=bool)
                dm[ix] = True
                keep &= dm
            sc_kept = sd[f"score_{st}"].astype(np.float64)[keep]
            y_kept = sd[f"label_{st}"].astype(np.int64)[keep]
            assert np.array_equal(y_kept, s2_st[st][1]), f"SOTA aligned label mismatch on {st}"
            st_map[st] = sc_kept
        run_mode_b_for_host(sname, fb_map, tags_map, cf_map, st_map, wx_all[wkey].astype(np.float64), paired_fb=False)

    report = "\n".join(line.rstrip() for line in lines) + "\n"
    print("\n" + report, flush=True)
    (OUT_DIR / "multihost_plugin_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "multihost_plugin_summary.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    print(f"Completed 8-Host Forensic Plugin Benchmark in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
