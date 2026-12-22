# Deadzone Differential Risk Calibration (`DZ-DiffCal`) & Cascade Audit

> Isolated workspace archive under `antigravity2/` per `AGENTS.md`. Original `codex/` and `antigravity/` directories are untouched.

## Contents
- `DECISION_LOG.md`: Full research reasoning chain, falsified directions (Active Probe `-Δs`, raw-gated `OS-Sigmoid`/`OS-Hinge`), and verified real-data findings.
- `code/run_deadzone_ci_and_cascade.py.txt`: Rename to `.py` to run locally (`python run_deadzone_ci_and_cascade.py`). Reproduces 1,000x stratified paired bootstrap 95% CIs, `Deadzone(q)` sensitivity sweep, and real `PE-L -> PE-bigG` 20% nominal cascade.
- `code/run_cloud_full_deadzone_audit.py.txt`: Rename to `.py` to run locally (`python run_cloud_full_deadzone_audit.py`). Reproduces Cross-Backbone (`PE-bigG`, `PE-L`) x Cross-Calibration-Pool (`none`, `aivr20k_real`, `laion5b`) audit and 50-split calibration+deadzone stability test.
- `results/*.json`: Exact numerical outputs from real `scalar_scores_for_cloud.npz`.
- `figures/*.png`: Publication-ready figures.

## GitHub Repo Hygiene Reminder
1. Move or remove `run_onesided_contractive_cal.py` and `run_onesided_contractive_cal_1.py` from the repository root into `antigravity2/` to comply with `AGENTS.md`.
2. Restore the empty 1-byte `antigravity2/2026-12-22/route2-decision-archive/code/run_route2_spherical_and_probe.py` from its `.py.txt` sibling if needed.
