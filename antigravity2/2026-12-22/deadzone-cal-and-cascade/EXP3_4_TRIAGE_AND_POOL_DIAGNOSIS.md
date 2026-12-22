# Experiment 3 & 4 Log — Asymmetric Triage Cascade & Calibration Pool Diagnosis (2026-12-22)

## 1. Hypothesis Tested
Can replacing symmetric margin routing (`|s1 - t1| <= m`) with **One-Sided Upper-Tail Triage** (`s1 >= q_{1-B}`, Stage-1 never convicts Fake) on a heterogeneous cascade (`PE-L DiffCal -> PE-bigG DZ95`) simultaneously solve WebP-50 call-rate explosion and recover recall?

## 2. Real-Data Findings (`scalar_scores_for_cloud.npz`, 20% Nominal Budget)
- **Risk & WebP-50 Budget**: `DiffCal-triage20 -> DZ95` achieved the lowest worst-case counterfactual FPR (`CF-Max = 2.50%`, 50-split `0/50`, mean `2.41%`, p95 `2.75%`) and lowest WebP-50 call rate (`17.0%`).
- **Honest Trade-off (Self-Falsification of "All-Around Win")**: One-sided triage lost `5.80 pp` recall on `wildfake_chain` (`81.00%` vs `86.80%`) compared to symmetric margin `DZ95-margin20 -> DZ95` (`CF-Max = 2.75%`, 50-split `0/50`, p95 `3.14%`, `PPV5 = 67.00%`, `W50_call = 21.0%`, `call5 = 20.4%`, `3.17x` speedup).
  - **Mechanism**: Triage clears the bottom 80% of `PE-L` scores unconditionally, dropping mid-confidence fakes that `margin20` catches around the 95th-percentile boundary.
- **Root-Cause Quantitative Diagnosis of Backbone & Pool Boundary Conditions**:
  - `PE-bigG` Fold-A `b(x)` has a systematic positive baseline (`none`: `mean=0.0083, q95=0.0132`; `aivr20k_real`: `mean=0.0084, q95=0.0128`), which inflates by **+26%** on noisy web-scraped `laion5b` (`mean=0.0108, q95=0.0166`).
  - `PE-L` Fold-A `b(x)` is **zero-centered** (`none`: `mean=-0.0012, q95=0.0017`), explaining why linear `DiffCal` already suffices on `PE-L` without deadzone shrinkage.
