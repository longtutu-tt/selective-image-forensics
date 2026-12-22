# Local Real-Feature Verification Log — DZ-DiffCal (`antigravity2`, 2026-12-22)

Executed locally on `D:/research/vfm-risk-forensics/features/` with exact Round-12 `photo_grouped` protocol and identical random seeds (`8000+trial`, `9000+trial`).

## 1. PE-bigG Full Per-Split Ridge-Refit 30-Split Stability (Exact Match to Round 12)
- `Raw`: `30/30` exceed 5% (`mean=16.81%`, `p95=26.12%`, `max=27.25%`)
- `Half`: `24/30` exceed 5% (`mean=7.69%`, `p95=11.94%`, `max=13.50%`)
- `DiffCal`: `4/30` exceed 5% (`mean=3.63%`, `p95=6.02%`, `max=6.75%`) — bit-exact match to Round 12 `stability_summary.csv`
- `DZ90`: `2/30` exceed 5% (`mean=3.28%`, `p95=5.14%`, `max=5.75%`)
- `DZ95`: **`1/30` exceed 5%** (`mean=3.22%`, **`p95=5.00%`**, `max=5.25%`)
- `DZ98`: **`0/30` exceed 5%** (`mean=3.08%`, **`p95=4.75%`**, **`max=5.00%`**)

## 2. Dual-Regime Cascade Budget Stability (Real 199-Image WeChat vs. CF-WebP50, 20% Nominal)
- `Raw-margin20 -> DZ95`: WeChat call `28.0%` (`2.55x`), **but WebP-50 call explodes to `60.8%`**.
- `DiffCal-margin20 -> DiffCal`: WebP-50 call `18.5%`, **but WeChat call explodes to `55.1%` (`1.51x`) and unadapted WeChat FPR spikes to `14.14%`**.
- `DiffCal-triage20 -> DZ95`: WebP-50 call `17.0%`, **but WeChat call explodes to `54.6%` (`1.52x`)**.
- **`DZ95-margin20 -> DZ95` (Sole Dual-Regime Winner)**:
  - **WebP-50 call**: `21.0%`
  - **Real WeChat call ($\pi=5\%$)**: **`28.0%`** (`26.3%` on real WeChat images) -> **`390.8 ms` (`2.55x` speedup)**, cutting WeChat invocation in half vs. `DiffCal` (`55.1%`)!
  - **Unadapted WeChat FPR**: **`8.08%`** (nearly half of `DiffCal`'s `14.14%`) with `54.0%` TPR (vs. `Raw`'s `45.0%`, `+9.0 pp`).

## 3. Legacy WeChat Exact Fair Control (99 Real / 100 Fake, `n=40, j=39`, Matched FPR `4.88%`)
- `Raw`: `48.93%` | `Half`: `50.14%` | `DiffCal`: `48.86%` | `DZ90`: `48.78%` | `DZ95`: `48.25%` | `DZ98`: `48.09%`.
- Honest interpretation: when 40 target-platform WeChat images are already available for platform-specific re-thresholding, all methods cluster within ~0.8 pp (with `Half` slightly higher); `DZ-DiffCal`'s decisive advantage lies in zero-shot counterfactual stability (`0/30`–`1/30` full-refit exceedances), 10/11 suite discrimination recovery over `DiffCal`, and dual-regime cascade budget stability across both WebP-50 and real WeChat.
