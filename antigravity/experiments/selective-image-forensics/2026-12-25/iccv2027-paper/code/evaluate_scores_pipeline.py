"""
Reproducible Evaluation Pipeline for Mode A (PatchLSE + PosTailCal + Group-CP) and
Mode B (OnlineB20 Signed Three-Way Cascade + Optional Randomized Cooldown Audit).

Usage:
  1. Quick self-contained end-to-end synthetic check (CPU, <1s):
       python evaluate_scores_pipeline.py --demo-synthetic
  2. Evaluate pre-extracted photo-disjoint NPZ embeddings & scores:
       python evaluate_scores_pipeline.py --npz path/to/embeddings_bundle.npz --alpha 0.05 --budget 0.20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from zero_fake_plugin import (
    OnlineBudgetCascade,
    PosTailCalibrator,
    exact_subset_avg_conformal,
    l2_normalize,
    patch_lse,
    std_group_conformal_quantile,
)


def f1_at_prevalence(tpr: float, fpr: float, pi: float = 0.50) -> float:
    tp = pi * tpr
    fp = (1.0 - pi) * fpr
    fn = pi * (1.0 - tpr)
    return float(2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0


def evaluate_bundle(
    z_proto: np.ndarray,
    ref_idx: int,
    w_dir: np.ndarray,
    z_fa_clean: np.ndarray,
    z_fa_views: list[np.ndarray],
    fa_photo_ids: np.ndarray,
    fa_source_tags: np.ndarray,
    z_fb: np.ndarray,
    crop_scores_fb: np.ndarray,
    fb_photo_ids: np.ndarray,
    fb_source_tags: np.ndarray,
    z_test: np.ndarray,
    crop_scores_test: np.ndarray,
    y_test: np.ndarray,
    s2_fb: np.ndarray | None = None,
    s2_test: np.ndarray | None = None,
    alpha: float = 0.05,
    budget: float = 0.20,
    audit_prob: float = 0.0,
    stress_view_indices: tuple[int, ...] = (-2, -1),
) -> dict:
    """Run strictly photo-disjoint Mode A and optional Mode B evaluation."""
    overlap = set(map(str, fa_photo_ids)) & set(map(str, fb_photo_ids))
    if overlap:
        raise ValueError(f"Photo-identity leakage detected between Fold-A and Fold-B ({len(overlap)} shared IDs)")

    cal = PosTailCalibrator(q_clean=0.75, n_nuis_dims=min(12, z_proto.shape[1] - 1), alpha=alpha)
    cal.fit_from_paired_authentic(
        z_grid=z_proto,
        ref_idx=ref_idx,
        w_dir=w_dir,
        z_fa_clean=z_fa_clean,
        z_fa_views=z_fa_views,
        photo_ids=fa_photo_ids,
        source_tags=fa_source_tags,
        stress_view_indices=stress_view_indices,
    )

    s_fb_raw = crop_scores_fb.mean(axis=1)
    s_te_raw = crop_scores_test.mean(axis=1)
    s_fb_mode_a = cal.score(z_fb, patch_lse(crop_scores_fb, beta=50.0), respect_gate=True)
    s_te_mode_a = cal.score(z_test, patch_lse(crop_scores_test, beta=50.0), respect_gate=True)

    tau_raw = std_group_conformal_quantile(s_fb_raw, fb_source_tags, alpha=alpha)
    tau_a = std_group_conformal_quantile(s_fb_mode_a, fb_source_tags, alpha=alpha)

    y = np.asarray(y_test, dtype=int)
    raw_fpr = float(np.mean(s_te_raw[y == 0] > tau_raw))
    raw_tpr = float(np.mean(s_te_raw[y == 1] > tau_raw))
    ma_fpr = float(np.mean(s_te_mode_a[y == 0] > tau_a))
    ma_tpr = float(np.mean(s_te_mode_a[y == 1] > tau_a))
    ex40_fpr, ex40_tpr = exact_subset_avg_conformal(s_te_mode_a[y == 0], s_te_mode_a[y == 1], n_cal=min(40, int(np.sum(y == 0)) // 2), alpha=alpha)

    report: dict = {
        "fold_a_gate": {
            "active": bool(cal.gate_active),
            "val_r2": round(float(cal.val_r2), 4),
            "max_stress_fpr": round(float(cal.fa_comp2_fpr), 4),
            "gamma_gda": float(cal.gamma_gda),
        },
        "mode_a": {
            "raw_fpr": round(raw_fpr, 4),
            "raw_tpr": round(raw_tpr, 4),
            "raw_f1_50": round(f1_at_prevalence(raw_tpr, raw_fpr, 0.50), 4),
            "mode_a_fpr": round(ma_fpr, 4),
            "mode_a_tpr": round(ma_tpr, 4),
            "mode_a_f1_50": round(f1_at_prevalence(ma_tpr, ma_fpr, 0.50), 4),
            "exact_conformal_fpr": round(ex40_fpr, 4),
            "exact_conformal_tpr": round(ex40_tpr, 4),
        },
    }

    if s2_fb is not None and s2_test is not None:
        mode_b_out = {}
        for label, mode, f1 in [
            ("strict_bonf_2.5_2.5", "strict_union_bound", 0.5),
            ("strict_asym_2_3", "strict_union_bound", 0.4),
            ("separate_alpha", "separate_alpha", 0.5),
        ]:
            casc = OnlineBudgetCascade(target_budget=budget, eta=0.25, alpha=alpha, audit_prob=audit_prob, audit_seed=2027)
            casc.calibrate_fold_b(s_fb_mode_a, s2_fb, tags1=fb_source_tags, tags2=fb_source_tags, threshold_mode=mode, alpha1_frac=f1)
            preds, calls = [], []
            for i in range(len(y)):
                is_f, called, _ = casc.step(float(s_te_mode_a[i]), stage2_fn=lambda j=i: float(s2_test[j]))
                preds.append(is_f)
                calls.append(called)
            preds_arr = np.asarray(preds, dtype=int)
            fpr_b = float(np.mean(preds_arr[y == 0]))
            tpr_b = float(np.mean(preds_arr[y == 1]))
            mode_b_out[label] = {
                "call_rate": round(float(np.mean(calls)), 4),
                "fpr": round(fpr_b, 4),
                "tpr": round(tpr_b, 4),
                "f1_50": round(f1_at_prevalence(tpr_b, fpr_b, 0.50), 4),
            }
        report["mode_b"] = mode_b_out
    return report


def run_demo_synthetic(alpha: float = 0.05, budget: float = 0.20, audit_prob: float = 0.02) -> dict:
    rng = np.random.default_rng(2027)
    d, k_cond, n_proto, n_fa, n_fb, n_te = 64, 10, 48, 200, 240, 400
    w = rng.normal(size=d)
    w /= np.linalg.norm(w)
    u_fmt = rng.normal(size=(k_cond, d))
    u_fmt -= np.outer(u_fmt @ w, w)
    u_fmt = l2_normalize(u_fmt) * 0.85
    drift = np.linspace(0.0, 0.14, k_cond)

    def make_base(m: int):
        b = rng.normal(size=(m, d))
        b -= np.outer(b @ w, w)
        return l2_normalize(b) + rng.normal(0.0, 0.015, size=(m, 1)) * w[None, :]

    bp = make_base(n_proto)
    z_proto = np.stack([l2_normalize(bp + u_fmt[k] + drift[k] * w) for k in range(k_cond)], axis=1)
    bfa = make_base(n_fa)
    z_fa_clean = l2_normalize(bfa + u_fmt[0])
    z_fa_views = [l2_normalize(bfa + u_fmt[k] + drift[k] * w + rng.normal(0, 0.005, size=(n_fa, d))) for k in (3, 6, 8, 9)]
    fa_ids = np.array([f"fa_{i:04d}" for i in range(n_fa)])
    fa_tags = np.array(["src_a"] * (n_fa // 2) + ["src_b"] * (n_fa - n_fa // 2))

    bfb = make_base(n_fb)
    z_fb = l2_normalize(bfb + u_fmt[0])
    s_fb_base = z_fb @ w
    crop_fb = s_fb_base[:, None] + rng.normal(0.0, 0.012, size=(n_fb, 5))
    fb_ids = np.array([f"fb_{i:04d}" for i in range(n_fb)])
    fb_tags = np.array(["src_a"] * (n_fb // 2) + ["src_b"] * (n_fb - n_fb // 2))

    # Compressed real test images (strong upward codec drift) + sparse-artifact fakes
    n_r = n_te // 2
    n_f = n_te - n_r
    btr = make_base(n_r)
    z_te_r = l2_normalize(btr + u_fmt[9] + drift[9] * w)
    crop_te_r = (z_te_r @ w)[:, None] + rng.normal(0.0, 0.012, size=(n_r, 5))
    btf = make_base(n_f)
    z_te_f = l2_normalize(btf + u_fmt[0] + 0.03 * w)
    crop_te_f = (z_te_f @ w)[:, None] + rng.normal(0.0, 0.012, size=(n_f, 5))
    crop_te_f[np.arange(n_f), rng.integers(0, 5, size=n_f)] += 0.075

    z_test = np.vstack([z_te_r, z_te_f])
    crop_test = np.vstack([crop_te_r, crop_te_f])
    y_test = np.concatenate([np.zeros(n_r, dtype=int), np.ones(n_f, dtype=int)])
    s2_fb = rng.normal(0.0, 0.02, size=n_fb)
    s2_test = np.concatenate([rng.normal(0.0, 0.02, size=n_r), rng.normal(0.09, 0.02, size=n_f)])

    return evaluate_bundle(
        z_proto=z_proto,
        ref_idx=0,
        w_dir=w,
        z_fa_clean=z_fa_clean,
        z_fa_views=z_fa_views,
        fa_photo_ids=fa_ids,
        fa_source_tags=fa_tags,
        z_fb=z_fb,
        crop_scores_fb=crop_fb,
        fb_photo_ids=fb_ids,
        fb_source_tags=fb_tags,
        z_test=z_test,
        crop_scores_test=crop_test,
        y_test=y_test,
        s2_fb=s2_fb,
        s2_test=s2_test,
        alpha=alpha,
        budget=budget,
        audit_prob=audit_prob,
        stress_view_indices=(2, 3),
    )


def main():
    parser = argparse.ArgumentParser(description="Zero-Fake Forensic Plugin Reproducible Evaluation Pipeline")
    parser.add_argument("--demo-synthetic", action="store_true", help="Run self-contained synthetic end-to-end verification")
    parser.add_argument("--npz", type=str, default=None, help="Path to photo-disjoint NPZ feature bundle")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--budget", type=float, default=0.20)
    parser.add_argument("--audit-prob", type=float, default=0.0)
    args = parser.parse_args()

    if args.demo_synthetic or args.npz is None:
        out = run_demo_synthetic(alpha=args.alpha, budget=args.budget, audit_prob=args.audit_prob)
    else:
        d = np.load(Path(args.npz), allow_pickle=True)
        n_views = int(d["n_fa_views"])
        fa_views = [d[f"z_fa_view_{i}"] for i in range(n_views)]
        out = evaluate_bundle(
            z_proto=d["z_proto"],
            ref_idx=int(d["ref_idx"]),
            w_dir=d["w_dir"],
            z_fa_clean=d["z_fa_clean"],
            z_fa_views=fa_views,
            fa_photo_ids=d["fa_photo_ids"],
            fa_source_tags=d["fa_source_tags"],
            z_fb=d["z_fb"],
            crop_scores_fb=d["crop_scores_fb"],
            fb_photo_ids=d["fb_photo_ids"],
            fb_source_tags=d["fb_source_tags"],
            z_test=d["z_test"],
            crop_scores_test=d["crop_scores_test"],
            y_test=d["y_test"],
            s2_fb=d["s2_fb"] if "s2_fb" in d else None,
            s2_test=d["s2_test"] if "s2_test" in d else None,
            alpha=args.alpha,
            budget=args.budget,
            audit_prob=args.audit_prob,
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
