# 2025–2026 Novelty & Related-Work Audit (`antigravity2`, 2026-12-23)

## Key Recent Works Checked
1. **Semantic Prototype Calibration (`SPC`, arXiv:2608.04935, Aug 2026)** — Uses text-derived forensic semantics to guide *supervised category prototype learning* on frozen VFMs (`PE`, `DINOv3`), citing `Simplicity Prevails` (Zhou et al., 2026), `SSAFE` (Lee et al., 2026), `TAP` (Abdullah et al., 2026), `FGTS` (Huang et al., 2025), and `STAL` (Li et al., 2026).
   - **Differentiation**: `SPC`, `SSAFE`, `TAP`, and `STAL` all train supervised heads/prototypes on labeled synthetic images and do not provide zero-fake compression-offset calibration or finite-sample group-conditional split conformal FPR guarantees.
2. **PE-Mamba (BMVC 2026)** — Bidirectional selective layer aggregation on Perception Encoder (`PE`).
   - **Differentiation**: Requires learned layer-fusion training on labeled fakes; orthogonal to our frozen post-hoc zero-fake calibration and dual-regime two-model cascade.
3. **B-Free (Guillaro et al., CVPR 2025, arXiv:2412.17671)** — Bias-free supervised training via self-conditioned reconstructions and content-based augmentation.
   - **Differentiation**: Already benchmarked in our repository; requires generative reconstruction training rather than frozen zero-fake post-hoc risk calibration.

## Novelty Verdict
No 2025–2026 collision found on our three core contributions:
1. Diagnosing **positive clean-photo baseline + synthetic offset leakage** in frozen VFM differential risk calibration.
2. **Zero-parameter offset-domain Deadzone (`DZ-DiffCal`)** with Fold-A clean quantile floor preserving exact Fold-B group-conditional split conformal guarantees (cutting 30-split full-refit exceedances on `PE-bigG` from `4/30` to `1/30` / `0/30`).
3. Identifying and solving **dual-regime cascade budget collapse** across heavy WebP-50 and real social-media (WeChat) traffic via `DZ95-margin20 -> DZ95`.
