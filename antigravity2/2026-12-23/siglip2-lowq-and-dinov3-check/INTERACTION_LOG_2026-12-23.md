# Interaction & Decision Log (2026-12-23, `antigravity2/`)

1. **Scheduled Monitor Setup & Pause**: Created hourly GitHub monitor schedule ("检查科研仓库并推进实验") per user request, then paused it at user's request.
2. **Local Action Prioritization**: Identified 3 prioritized local tasks (1: `DINOv3`/`SigLIP2` cross-backbone verification; 2: RTX 5060 live cascade latency; 3: independent fresh social-platform cohort).
3. **`SigLIP2` Initial Run (`other_backbones_dz95_summary.json/.csv`)**:
   - User executed `run_local_dz95_other_backbones.py`; only `siglip2` had `*_say_directions.npz`.
   - Observed critical divergence: `DZ95` recovered `lTPR` (`24.29% -> 25.06%`) but degraded `WebP-50` (`3.75% -> 8.00%`) and `CF-Max` (`6.50% -> 8.75%`), falsifying the naive `mean_b > 0` single-condition hypothesis.
4. **Low-Quantile Sweep & `DINOv3` Inventory (`siglip2_lowq_and_dinov3_check.json/.csv`)**:
   - Wrote `run_local_siglip2_lowq_and_dinov3_check.py` to scan `D:/research/vfm-risk-forensics/features/`, sweep `Raw/Half/DiffCal/DZ0/DZ_Mean/DZ25..DZ95`, and compute dimensionless `SNR_DZ`.
   - Confirmed `PE-bigG` (`SNR_DZ=11.68x`), `PE-L` (`13.20x`, zero-centered), `SigLIP2` (`4.15x`, wide clean tail, `DZ0` best compromise at `24.50%` lTPR / `6.50%` CF-Max / `4.75%` WebP-50).
   - Confirmed `dino` has 41 `.npz` files (`dino_proto_fmt.npz` present) and lacks only `dino_say_directions.npz`.
5. **Visualization, Manuscript Update & Sync**:
   - Generated `cross_backbone_snr_and_lowq_diagnostics.png`.
   - Updated `main_dz_diffcal_cvpr2027.tex` and recompiled zero-overflow 6-page `main_dz_diffcal_cvpr2027.pdf`.
   - Synced all outputs, source files, README, and this interaction log to `antigravity2/2026-12-23/siglip2-lowq-and-dinov3-check/`.
