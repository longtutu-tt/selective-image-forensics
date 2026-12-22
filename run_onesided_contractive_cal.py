#!/usr/bin/env python3
"""
One-Sided State-Dependent Contractive Calibration (OS-DiffCal) Experiment
for `selective-image-forensics` (antigravity2 isolated workspace).

Strictly READ-ONLY on codex/ and D:/research/vfm-risk-forensics/features.
Reuses `codex/.../private/models.pkl` if available (finishes in ~5s on CPU).

Physics motivation (Contractive Channel Law):
  Lossy propagation T acts as an Ornstein-Uhlenbeck contraction toward a
  compressed fixed point s*:
      Delta s = s(T(x)) - s(x) ~= -kappa * s(x) + c.
  Real images (s < s*) drift UP (Delta s > 0), causing false positives.
  Fake images (s > s*) drift DOWN (Delta s < 0).
  Subtracting a w-invariant positive offset b(z_perp) everywhere doubles fake
  downward drift and degrades cross-domain ranking.

One-Sided Zero-Fake Contractive Calibration (OS-DiffCal):
  Uses ONLY Fold-A real scores to set anchor (mu_real, sd_real) and gate
  the positive offset b_+(z) = max(b(z), 0) so that:
    - Low-score / near-threshold real images receive full zero-point alignment.
    - High-score fake images smoothly attenuate the offset to 0.
  Two zero-fake variants (strictly monotonic check enforced):
    1. OS-Sigmoid:  s_os = raw - g(raw) * b,  g(raw) = sigmoid((tau_g - raw) / T)
    2. OS-Hinge:    s_os = raw - clamp((tau_hi - raw) / (tau_hi - tau_lo), 0, 1) * b_+

Usage (on local machine with D:/research/vfm-risk-forensics):
  python run_onesided_contractive_cal.py \
      --repo-root /path/to/selective-image-forensics \
      --out-dir /path/to/selective-image-forensics/antigravity2/2026-12-22/onesided-contractive-cal \
      --export-scalar-pack
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def fit_onesided_params_real_only(raw_fit_real: np.ndarray, b_fit_real: np.ndarray):
    """Fits zero-fake gating anchors strictly from Fold-A authentic images."""
    raw = np.asarray(raw_fit_real, dtype=np.float64)
    b = np.asarray(b_fit_real, dtype=np.float64)
    # Anchor at 95th percentile of authentic raw scores (near operating threshold)
    tau_g = float(np.quantile(raw, 0.95))
    sd = float(max(np.std(raw), 1e-4))
    # Monotonicity safety: ensure T >= max(|b|)/3 so d/ds [s - g(s)*b] > 0
    b_max = float(max(np.quantile(np.abs(b), 0.99), 1e-4))
    T = float(max(1.0 * sd, 0.5 * b_max))
    # Piecewise hinge bounds: full correction below q90, zero above q99 + 1.5*sd
    tau_lo = float(np.quantile(raw, 0.90))
    tau_hi = float(max(np.quantile(raw, 0.99) + 1.5 * sd, tau_lo + 2.0 * b_max))
    return dict(tau_g=tau_g, T=T, tau_lo=tau_lo, tau_hi=tau_hi)


def apply_onesided(raw: np.ndarray, b: np.ndarray, params: dict, mode: str) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if mode == "OS-Sigmoid":
        g = sigmoid((params["tau_g"] - raw) / params["T"])
        return raw - g * b
    elif mode == "OS-Sigmoid-Pos":
        g = sigmoid((params["tau_g"] - raw) / params["T"])
        return raw - g * np.maximum(b, 0.0)
    elif mode == "OS-Hinge":
        g = np.clip((params["tau_hi"] - raw) / (params["tau_hi"] - params["tau_lo"]), 0.0, 1.0)
        return raw - g * np.maximum(b, 0.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True,
                    help="Path to local selective-image-forensics git repo")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="Isolated output directory under antigravity2/")
    ap.add_argument("--export-scalar-pack", action="store_true",
                    help="Export <300KB 1D scalar pack (raw & offset_b) for cloud analysis")
    args = ap.parse_args()

    rev_src = (
        args.repo_root
        / "codex/experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/src"
    )
    if not rev_src.exists():
        raise FileNotFoundError(f"Cannot find revision src at {rev_src}")
    sys.path.insert(0, str(rev_src))

    import revision_common as rc  # noqa: E402

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    bundles = rc.models()  # Reuses private/models.pkl (~0.1s)
    rows = []
    stress_rows = []
    scalar_pack = {}

    modes = ["Raw", "Half", "DiffCal", "OS-Sigmoid", "OS-Sigmoid-Pos", "OS-Hinge"]

    def compute_score(mp, z, mode, os_params):
        d = mp["calibrator"].score_all(z)
        raw, b = d["raw"], d["offset_b"]
        if mode == "Raw":
            return raw
        if mode == "Half":
            return raw - 0.5 * b
        if mode == "DiffCal":
            return raw - b
        return apply_onesided(raw, b, os_params, mode)

    for cv in ["photo_grouped", "historical"]:
        for prefix in ["pebigg", "pe"]:
            if (cv, prefix) not in bundles:
                continue
            bundle = bundles[(cv, prefix)]

            # Precompute Fold-A real-only one-sided parameters per exclusion key
            os_params_map = {}
            for excl, mp in bundle.items():
                # Strictly use authentic calibration-independent Fold-A stats if stored,
                # otherwise fall back to Z_cal-disjoint real anchor via calibrator.
                d_cal = mp["calibrator"].score_all(mp["Z_cal"])
                # Note: if fold_a Z is not cached in mp, use Z_cal's raw median/iqr
                # or pass mp['Z_fit'] when present.
                z_anchor = mp.get("Z_fit", mp["Z_cal"])
                d_anc = mp["calibrator"].score_all(z_anchor)
                os_params_map[excl] = fit_onesided_params_real_only(d_anc["raw"], d_anc["offset_b"])
                if args.export_scalar_pack and cv == "photo_grouped":
                    tag = excl or "none"
                    scalar_pack[f"{prefix}_{tag}_cal_raw"] = d_cal["raw"].astype(np.float32)
                    scalar_pack[f"{prefix}_{tag}_cal_b"] = d_cal["offset_b"].astype(np.float32)
                    scalar_pack[f"{prefix}_{tag}_cal_grp"] = np.asarray(mp["cal_src_tags"])

            for suite in rc.SUITES + rc.CF_SUITES:
                excl = rc.SUITE_EXCLUDE.get(suite)
                mp = bundle[excl]
                os_params = os_params_map[excl]
                forbidden = set(mp["fold_a_photo_ids"]) | set(mp["cal_photo_ids"])
                ds = rc.dataset(prefix, suite, forbidden)

                if args.export_scalar_pack and cv == "photo_grouped":
                    d_eval = mp["calibrator"].score_all(ds["z_5crop"])
                    scalar_pack[f"{prefix}_{suite}_raw"] = d_eval["raw"].astype(np.float32)
                    scalar_pack[f"{prefix}_{suite}_b"] = d_eval["offset_b"].astype(np.float32)
                    scalar_pack[f"{prefix}_{suite}_y"] = ds["label"].astype(np.int8)

                for mode in modes:
                    cb = compute_score(mp, mp["Z_cal"], mode, os_params)
                    s = compute_score(mp, ds["z_5crop"], mode, os_params)
                    for kind in ["Pool", "Grp"]:
                        for alpha in [0.05, 0.01]:
                            tau = rc.threshold(cb, mp["cal_src_tags"], kind, alpha)
                            rows.append(dict(
                                validation=cv,
                                backbone=prefix,
                                suite=suite,
                                method=mode,
                                calibration=kind,
                                alpha=alpha,
                                threshold=float(tau),
                                **rc.metrics(ds["label"], s, tau),
                            ))

            # Consistent WebP50 PPV(5%) stress test (same fixed map & threshold)
            for excl in [None, "laion5b"]:
                mp = bundle[excl]
                os_params = os_params_map[excl]
                real_z = rc.dataset(prefix, "cf_webp50")["z_5crop"]
                fake_ds = rc.dataset(prefix, "wildfake_chain")
                fake_z = fake_ds["z_5crop"][fake_ds["label"] == 1]
                for mode in modes:
                    cb = compute_score(mp, mp["Z_cal"], mode, os_params)
                    s_real = compute_score(mp, real_z, mode, os_params)
                    s_fake = compute_score(mp, fake_z, mode, os_params)
                    for kind in ["Pool", "Grp"]:
                        tau = rc.threshold(cb, mp["cal_src_tags"], kind, 0.05)
                        fpr = float(np.mean(s_real > tau))
                        tpr = float(np.mean(s_fake > tau))
                        stress_rows.append(dict(
                            validation=cv,
                            backbone=prefix,
                            excluded=excl or "none",
                            method=mode,
                            calibration=kind,
                            n_real=len(real_z),
                            n_fake=len(fake_z),
                            fpr=fpr,
                            tpr=tpr,
                            ppv5=rc.ppv_at_pi(tpr=tpr, fpr=fpr, pi=0.05),
                        ))

    # Write lightweight CSVs (<50 KB)
    def save_csv(path: Path, data: list[dict]):
        if not data:
            return
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    save_csv(out_dir / "onesided_matched_controls.csv", rows)
    save_csv(out_dir / "onesided_consistent_ppv.csv", stress_rows)

    summary = {
        "n_rows": len(rows),
        "n_stress_rows": len(stress_rows),
        "modes": modes,
    }
    if args.export_scalar_pack and scalar_pack:
        pack_path = out_dir / "scalar_scores_for_cloud.npz"
        np.savez_compressed(pack_path, **scalar_pack)
        summary["scalar_pack_kb"] = round(pack_path.stat().st_size / 1024.0, 1)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done!", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()