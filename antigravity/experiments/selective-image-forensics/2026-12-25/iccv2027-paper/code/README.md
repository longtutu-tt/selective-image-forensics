# Zero-Fake Forensic Plugin — Anonymous Code Package (ICCV 2027 Submission #*****)

Clean, self-contained, zero-fake reference implementation accompanying the ICCV 2027 submission *"Zero-Fake Tail Calibration, Sparse Patch Pooling, and Online Budget-Locked Escalation for Unknown-Prevalence AI-Image Forensics"*.

## Package Layout

```text
code/
├── README.md
├── requirements.txt
├── verify_plugin_package.py        # Self-contained unit & theorem verification suite (6 checks)
├── preprocess_transcode_codecs.py  # Deterministic 5-crop & JPEG/WebP/AVIF/HEIC transcoding helper
├── evaluate_scores_pipeline.py     # Reproducible Mode A & Mode B evaluation pipeline CLI (with --demo-synthetic)
├── manifests/
│   └── benchmark_cohorts_manifest.json  # Anonymized 36-cohort public-source & transcoding specification manifest
└── zero_fake_plugin/
    ├── __init__.py
    ├── patch_pooling.py            # Sparse-artifact PatchLSE, PatchTopK, 2ViewLSE, 5-crop helper
    ├── postail_calibrator.py       # Orthogonalized drift b(z), One-Sided PosTailCal & Fold-A Gate
    └── conformal_and_cascade.py    # Exact standard k-th Group-CP, Exact-n subset avg, OnlineB20 tracker + cooldown audit
```

## Quick Start

```bash
pip install -r requirements.txt
python verify_plugin_package.py
python evaluate_scores_pipeline.py --demo-synthetic
```

Expected verification output (CPU-only, <2 seconds):
- `[PASS] Prop. 1 Sparse PatchLSE` (amplifies sparse local artifact patch vs. mean pooling)
- `[PASS] Prop. 2 PosTailCal` (axis invariance `~1e-16`, clean authentic preservation, strictly held-out 75/25 prototype split for GDA temperature $\gamma_{\mathrm{GDA}}$ tuning, and strictly Fold-A-only codec-diverse leave-compressed-out group-conformal drift gate `ON` on high-drift / codec-selective hosts and `OFF` on zero-drift hosts)
- `[PASS] Thm. 1 Exact Group-CP` (exact $k = \lceil (n+1)(1-\alpha) \rceil$ finite-sample edge check & worst-group FPR $\le 5\%$)
- `[PASS] Thm. 2A OnlineB20 Burst` (distribution-free $O(1/T)$ budget lock under non-stationary $5\% \to 50\% \to 30\% \to 5\%$ fake surge with three-way `Fast-Real` / `Escalated` / `Fast-Fake` routing)
- `[PASS] Thm. 2B Adversarial` (unclipped signed dual controller $w_{t+1} = w_t + \eta(B - c_t)$ with strict `<` escalation passes exact boundary $s_t^{(1)} = c_1$, near-boundary $|s_t^{(1)} - c_1| = 10^{-6}$, and alternating extreme streams within exact Theorem 2 deterministic bounds)
- `[PASS] Thm. 2C Cooldown Audit` (budget-preserving randomized audit `audit_prob=0.05` eliminates deterministic $w_t \le 0$ cooldown blind spots while holding expected total call rate at $B=20\%$)

### Mode A: Zero-Extra-Compute In-Host Plugin

```python
from zero_fake_plugin import (
    patch_lse,
    PosTailCalibrator,
    std_group_conformal_quantile,
)

# 1. Offline Fold-A fitting (ZERO fake images, ZERO Fold-B leakage!)
cal = PosTailCalibrator(q_clean=0.75, n_nuis_dims=12, alpha=0.05)
cal.fit_from_paired_authentic(
    z_grid=z_proto_35fmt,          # [N_proto, K_fmt, D] authentic format prototypes
    ref_idx=ref_cond_index,        # clean reference condition index
    w_dir=w_unit,                  # host unit scoring direction [D]
    z_fa_clean=z_fold_a_clean,     # Fold-A clean authentic embeddings
    z_fa_views=z_fold_a_degraded,  # Fold-A paired degraded views: [proc, comp1, comp2, webp50]
    photo_ids=fold_a_photo_ids,    # strictly photo-grouped CV
    source_tags=fold_a_src_tags,   # strictly Fold-A multi-view group-conformal gate
    stress_view_indices=(2, 3),    # codec-diverse leave-compressed-out stress views {comp2, webp50}
)

# 2. Offline Fold-B standard k-th group-conditional conformal threshold (any alpha in {0.05, 0.10, 0.15})
s_fb = cal.score(z_fold_b, patch_lse(crop_scores_fb, beta=50.0))
tau_5  = std_group_conformal_quantile(s_fb, fold_b_source_tags, alpha=0.05)
tau_10 = std_group_conformal_quantile(s_fb, fold_b_source_tags, alpha=0.10)  # zero retraining!

# 3. Online inference on test image x (zero extra forward passes)
s_cal = cal.score(z_test, patch_lse(crop_scores_test, beta=50.0))
is_fake = s_cal > tau_5
```

### Mode B: Label-Free Three-Way Online Budget-Locked Escalation (`OnlineB20`)

```python
from zero_fake_plugin import OnlineBudgetCascade

cascade = OnlineBudgetCascade(target_budget=0.20, eta=0.25, alpha=0.05, audit_prob=0.02)
# threshold_mode: "strict_union_bound" (<= alpha; alpha1_frac=0.5 symmetric, 0.4 balanced 2/3%, or 0.2 Stage-2-priority 1/4%), "separate_alpha" (<= 2*alpha), or "joint_empirical"
cascade.calibrate_fold_b(s1_fold_b, s2_fold_b, tags1=fb_tags, tags2=fb_tags, threshold_mode="strict_union_bound", alpha1_frac=0.4)

# Streaming online inference (arbitrary unknown/bursty prevalence pi_t; ZERO labels needed!)
for x in stream:
    s1 = run_stage1_host(x)
    decision, called_stage2, route = cascade.step(s1, stage2_fn=lambda: run_flagship_stage2(x))
```

## Mapping to Paper Sections & Tables

- **Prop. 1 & Table 4 / Fig. 4a (`PatchLSE`)**: `zero_fake_plugin/patch_pooling.py` (`patch_lse`, `two_view_lse`, `patch_top_k`, `extract_5crops_pil`).
- **Prop. 2 & Table 1 / Supp. Table 2 (`PosTailCal` & Fold-A Gate)**: `zero_fake_plugin/postail_calibrator.py` (`PosTailCalibrator`).
- **Thm. 1, Thm. 2 & Tables 2–3 / Figs. 2–3 (`Group-CP` & `OnlineB20`)**: `zero_fake_plugin/conformal_and_cascade.py` (`std_group_conformal_quantile`, `exact_subset_avg_conformal`, `OnlineBudgetCascade`).
- **Preprocessing, Manifests & End-to-End Pipeline**: `preprocess_transcode_codecs.py`, `evaluate_scores_pipeline.py`, `manifests/benchmark_cohorts_manifest.json`.
