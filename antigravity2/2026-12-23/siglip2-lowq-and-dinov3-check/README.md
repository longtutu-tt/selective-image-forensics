# 2026-12-23: Cross-Backbone SNR Diagnostic (`SigLIP2` / `PE-L` / `PE-bigG`), `DINOv3` Inventory & Updated CVPR 2027 Manuscript

Isolated workspace: `antigravity2/2026-12-23/siglip2-lowq-and-dinov3-check/` (strictly follows `AGENTS.md`; no edits to `codex/` or `antigravity/`).

## Key Findings
1. **Two-Condition Applicability Rule (`SNR_DZ`)**:
   - Defined dimensionless nuisance-to-clean-tail separation ratio: `SNR_DZ = (median(b_WebP50) - q50(b_clean)) / (q95(b_clean) - q50(b_clean))`.
   - **`PE-bigG`** (`mean_b=+8.3e-3`, `SNR_DZ=11.68x`, `80.3%` retained WebP-50 correction): `DZ95` Pareto-dominates (`lTPR 60.62% -> 61.29%`, `CF-Max 5.25% -> 4.25%`, `WebP-50 2.75%`).
   - **`PE-L`** (`mean_b=-1.2e-3`, `SNR_DZ=13.20x`): Zero-centered; linear `DiffCal` already optimal (`CF-Max 2.75%`).
   - **`SigLIP2`** (`mean_b=+1.9e-3`, `clean_std=4.1e-3`, `SNR_DZ=4.15x`, `66.9%` retained): Falsifies the naive `mean_b > 0` heuristic—`DZ95` degrades `CF-Max` to `8.75%` (`cf_orig`) and `WebP-50` to `8.00%`, whereas pure one-sided `DZ0` (`tau=0`) recovers `+0.21 pp` lTPR (`24.50%`), ties `DiffCal` `CF-Max` (`6.50%`), and keeps `WebP-50` at `4.75%`.
2. **Local `DINOv3` Inventory**: `dino` has 41 `.npz` files including `dino_proto_fmt.npz`, missing only `dino_say_directions.npz`.
3. **Updated Manuscript**: `main_dz_diffcal_cvpr2027.pdf` (6 pages, zero overflow) integrates Table 4 (`tab:cross_backbone_snr`), Figure 3 (`cross_backbone_snr_and_lowq_diagnostics.png`), and the refined two-condition applicability rule.

## Restoring `.txt`-Suffixed Files
GitHub web upload blocks `.py` and `.tex` extensions, so they are archived with `.txt`:
```bash
cp run_local_siglip2_lowq_and_dinov3_check.py.txt run_local_siglip2_lowq_and_dinov3_check.py
cp main_dz_diffcal_cvpr2027.tex.txt main_dz_diffcal_cvpr2027.tex
```
