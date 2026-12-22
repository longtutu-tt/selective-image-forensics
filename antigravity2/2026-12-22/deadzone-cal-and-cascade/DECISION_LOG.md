# Research Decision Log — 2026-12-22 (`antigravity2`)

## 1. Falsified Directions (Archived & Dropped)
- **Active Re-encoding Probe (`-Δs`) on Round 10 Real Sequential `native -> webp`**:
  - Apparent AUROC (`B-Free 88.97%`, `DDA 90.96%`) is driven by linear collinearity with `s_native`.
  - After removing linear Ornstein-Uhlenbeck contraction, orthogonal residual `r_OU` drops to `54.09%` (B-Free) / `52.50%` (DDA); `Raw + 0.25*r_OU` yields only `+0.49 pp` (B-Free), `+0.05 pp` (DDA, crosses 0), `-3.21 pp` (DRCT).
- **Raw-Gated One-Sided Damping (`OS-Sigmoid` / `OS-Hinge`)**:
  - Fails `cf_webp50` (`CF-Max = 15.25% / 11.50%`) because `cf_webp50` real images overlap Fold-A `raw` q95.

## 2. Verified Root Cause & Solution: Deadzone Differential Risk Calibration (`DZ-DiffCal`)
- **Root Cause (Offset Leakage on `PE-bigG`)**: Predicted offset `b(x)` is 1.9x–2.4x higher on AI fakes than real photos (`openfake_reddit`: `+0.0270` vs `+0.0111`; `ai_vs_real`: `+0.0247` vs `+0.0132`).
- **Zero-Parameter Fix**: `s_DZ(q)(x) = s_raw(x) - max(0, b(x) - tau_q)`, where `tau_q` is the Fold-A clean-real quantile of `b(x)` (`q95 = 0.0132`).

## 3. Verified Cloud Real-Data Results (`scalar_scores_for_cloud.npz`)
1. **1,000x Paired Bootstrap (`PE-bigG`, `DZ95 - DiffCal`)**:
   - 10/11 suites positive, 5 statistically significant (95% CI > 0), 0 significantly negative:
     - `wildfake_chain`: `+3.09 pp [+1.38, +5.08]*`
     - `openfake_reddit`: `+1.34 pp [+0.24, +3.04]*` (`ΔAUROC +1.74 pp*`)
     - `wildfake_clean`: `+1.02 pp [+0.20, +1.96]*`
     - `openfake_core`: `+0.61 pp [+0.05, +1.34]*`
     - `openfake_reddit_cap1024`: `+0.36 pp [+0.02, +0.90]*`
2. **Sensitivity Sweep (`q in [0.75, 0.98]`, `PE-bigG`, `Grp`, `alpha=0.05`)**:
   - Monotonic Pareto dominance over `DiffCal` (`lTPR11 60.62% -> 61.02%–61.52%`, `CF-Max 5.25% -> 4.00%–4.75%`, `PPV5* 62.96% -> 63.53%–63.63%`).
3. **50-Split Calibration & Deadzone Stability (`pool=none`, 75% stratified sub-calibration, fixed `b`)**:
   - `PE-bigG` (`CF-Max > 5%`): `Raw 50/50`, `Half 50/50`, `DiffCal 23/50 (p95=6.00%)`, **`DZ95 1/50 (mean=4.01%, p95=4.75%)`** with `WF-Chain TPR 82.17% -> 84.02%`.
   - `PE-L` (`CF-Max > 5%`): `DiffCal 0/50 (2.68%)`, `DZ90 0/50 (3.33%)`, `DZ95 2/50 (3.45%)`.
4. **Honest Boundary Conditions Discovered**:
   - **Backbone dependence**: `DZ95` helps strongly where offset leakage is severe (`PE-bigG`), while `PE-L` has minimal leakage (`0.21 pp`) so linear `DiffCal` already suffices.
   - **Clean calibration pool requirement**: On noisy web-scraped `laion5b`, Fold-A `tau_95` is inflated, degrading `WebP50` FPR (`5.25% -> 7.75%` on `PE-bigG`). `DZ-DiffCal` requires clean photographic Fold-A calibration (`none` / `aivr20k_real`).
5. **Real `PE-L -> PE-bigG` 20% Nominal Cascade**:
   - `Raw-margin20 -> DZ95`: Best discrimination (`lTPR11 56.93%`, `CF-Max 5.25%`), but `WebP50` call rate explodes to `60.8%`.
   - `DZ95-margin20 -> DZ95`: Stable `WebP50` call rate (`21.0%`), overall call `20.2%`, `3.19x` speedup, `CF-Max 5.25%` (beats `DiffCal -> DiffCal` `5.75%` & `2.97x`).

## 4. Pending Local-Only Verification (Requires `D:/research/vfm-risk-forensics/features/`)
- 80-image real WeChat stream call rate & latency for `DZ95-margin20 -> DZ95`.
- Full Ridge-refit 30-split stability for `DZ95`.
