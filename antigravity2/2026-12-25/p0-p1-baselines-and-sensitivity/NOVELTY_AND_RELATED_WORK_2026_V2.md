# 2026 Novelty & Related-Work Audit (v2 — InsightPro API + Live arXiv/OpenReview)

- **Audit Date**: 2026-12-25
- **Sources Queried**:
  1. `Einsia/InsightPro` public read-only API (`https://insightpro-api.einsia.ai`, snapshot `2026-12-01`, 256,227 papers, 856 domains, 105,159 insights/problems across `watermark-provenance`, `image-forensics`, `face-authenticity-detection`, `selective-prediction-defer`, `conformal-prediction`, `confidence-calibration`).
  2. Live 2026 arXiv / OpenReview / top-venue search covering late-Nov to Dec 2026 publications not yet indexed in InsightPro.

## 1. Executive Verdict

- **Exact End-to-End Collision**: **0 papers**.
- **Single-Component Overlap**: High-to-medium overlap now exists on individual ingredients (*real-only calibration*, *conformal authentic-quantile thresholding*, *post-hoc selective abstention*).
- **Defensible CVPR 2027 Moat**:
  1. **Zero-Fake, Do-No-Harm Nuisance Calibration (`AdaDZ-v4`)**: empirical-Bayes dead-zone shrinkage $\tau^*$ + $R^2$-based branch-aware `No-Op` gate that eliminates compression-induced FPR inflation on vulnerable hosts while guaranteeing zero degradation on strong probed hosts (`0.0037 ms/img` CPU).
  2. **Exchangeability Restoration $\rightarrow$ 100%-Coverage Heterogeneous Cascade**: restoring authentic exchangeability *before* split-conformal ternary routing, then escalating only the ~27% gray zone to an orthogonal pixel/frequency backend (`DDA` or patch inconsistency) rather than abstaining indefinitely.

## 2. Competitive Taxonomy (2025–2026)

| Paper | Venue / Date | Zero-Fake? | Training-Free? | Compression Nuisance Correction? | Do-No-Harm Gate? | Finite-Sample FPR Bound? | 100%-Cov Heterogeneous Cascade? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SaySee** (Xu et al., arXiv:2611.22650v2) | arXiv 2026.11 | Yes | Yes | Linear $b(z)$ (over-corrects clean) | No | No | No |
| **ReSIDe** (Zheng & Seidman, arXiv:2605.08574) | NeurIPS 2026 | No (val fakes) | Post-hoc | No | No | No (AURC only) | No (abstains) |
| **RACE** (Mu et al., arXiv:2611.27161v1) | arXiv 2026.11 | Yes | No (trains CFE/NP-RSR) | Implicit robustness | No | Yes (pooled split-CP) | No |
| **CARE** (Sheikh, OpenReview:XyPftvacVO) | BMVC-W 2026 | Yes (cal) | Post-hoc | No | No | Yes (case e-values) | Human triage (multi-image case) |
| **RealStats** (Zisman & Shaham, arXiv:2601.18900) | AISTATS 2026 Spotlight | Yes | Yes | No | No | Yes (real ECDF p-val) | No |
| **Yang et al.** (AAAI 2026) | AAAI 2026 | No (target set) | Post-hoc | Scalar logit shift | No | No | No |
| **Multiscaled CP-MGT** (arXiv:2505.05084) | ACL 2025 | Yes | Yes | N/A (text domain) | No | Yes (text FPR) | No |
| **SPC** / **PE-Mamba** / **B-Free** | 2025–2026 | No | No | Supervised aug/arch | No | No | No |
| **Ours (`AdaDZ-v4` + Conformal Cascade)** | CVPR 2027 (target) | **Yes** | **Yes** | **Yes (dead-zone shrinkage)** | **Yes ($R^2$ No-Op)** | **Yes (group split-CP)** | **Yes (26.9% gray-zone $\rightarrow$ 100% cov)** |

## 3. Anticipated Reviewer Attacks & Rebuttal Framing

1. **"Is AdaDZ just a minor shrinkage/gating patch on top of SaySee?"**
   - Frame `AdaDZ-v4` as solving a structural failure mode of unshrunk zero-fake calibration: on strong linear probes (`SigLIP2 Probe`, `DINOv3 Probe`) or clean photos, linear subtraction causes negative transfer and clean-image FPR drift. Empirical-Bayes dead-zone shrinkage + $R^2$ `No-Op` gating turns zero-fake calibration into a provably safe plug-in across heterogeneous frozen hosts.
2. **"RACE, RealStats, CARE, and ReSIDe already do real-only conformal thresholding or post-hoc abstention."**
   - Distinguish the *failure under compression shift* and the *system closure*:
     - Pooled authentic conformal thresholding (`RACE` Eq. 11) breaks exchangeability under WebP-50 / social-media recompression unless compression nuisance is removed first.
     - `ReSIDe` requires fake validation data to optimize abstention weights and leaves uncertain images unresolved (incomplete coverage).
     - `CARE` targets multi-image case-level human moderation queues, not single-image automated risk-coverage-compute cascades.
