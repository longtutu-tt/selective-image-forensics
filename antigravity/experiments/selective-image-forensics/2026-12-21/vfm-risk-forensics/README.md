# Real-Only Differential Risk Calibration & Budgeted Cascade for Frozen 2026 VFMs (`vfm-risk-forensics`)

Research codebase and reproducible experimental artifacts for **zero-fake false-positive-controlled deployment** of frozen 2026 Vision Foundation Models (`PE-Core-bigG-14-448`, `PE-Core-L-14-336`, `SigLIP2-ViT-L/16-384`, `DINOv3-ViT-L/16`) under multi-step social-media propagation chains and unseen 2026 multimodal generators.

## Core Contributions (Strictly Zero Fake Labels for Calibration & Risk Control)
1. **Balanced-Covariance Differential Continuous Calibration (`DiffCal`)**: Constructs a balanced 50/50 strictly $w$-orthogonal multi-source real precision matrix ($\Omega_\perp w = 0$, $\hat{\Sigma}_{\text{bal}} = 0.5\hat{\Sigma}_f + 0.5\hat{\Sigma}_{\text{sem}}$), augments the 35-format grid with semantic-free paired-displacement compound prototypes (generic 1–4 step benign propagation), solves the reference-invariant differential offset equation $(p(z_{\text{dst}}) - p(z_{\text{src}}))^\top o = (z_{\text{dst}} - z_{\text{src}})^\top w$, and applies global Fold-A affine standardization (`0.0072 ms/img` CPU overhead). Orthogonally composes with unit-norm 3-family Image-Type + Content calibration (`DiffCal-3F`).
2. **Exact Single-View Photo-Level Split Conformal & Group-Conditional Risk Control (`DiffCal-Grp`)**: Strictly partitions unique authentic photos 50/50 into Fitting Fold $\mathcal{D}_A$ and Calibration Fold $\mathcal{D}_B$, drawing **strictly one** independent benign view per unique Fold-B photo so Theorem 1's finite-sample exchangeability holds verbatim. Worst-source Group-Conditional Conformal (`DiffCal-Grp`) caps all four non-edited counterfactual FPRs $\le 5.0\%$ on `PE-Core-bigG-14-448`, `PE-Core-L-14-336`, and `DINOv3-L-Full`.
3. **Confound-Free Large-Scale 2026 MLLM Audit (`MLLMGenSet-Large`, $n=2,000$, 451 Real PNGs)**: Controlled resolution-matched (`768px`), codec-matched (`PNG-ONLY`), category-matched (`Hybrid PNG-ONLY`, `Texture`, `Structure`), and 6-step propagation-chain (`mllml_chain`) evaluation across `FLUX.2`, `GPT Image 2`, `Nano Banana 2`, and `Qwen Image 2.1`, reporting **strictly matched 5.0% FPR TPR (`T@5`)** alongside deployed Split-Conformal `(FPR, TPR)`. On `Matched-768`, zero-shot encoders sustain a `1.71×` same-backbone (`SigLIP2`) and `3.29×` cross-backbone (`PE-Core-L` vs. `DINOv3-L`) `T@5` advantage, while flagship `PE-Core-bigG-14-448` achieves `84.5%` AUROC (`95.1%` `T@5` on `Structure`) and retains `45.4%` `T@5` after 6-step propagation (`8.7×` `DINOv3-L`'s `5.2%`).
4. **FPR-Aligned Zero-Fake Selective Abstention & Budgeted Split-Conformal Cascades**: Under identical `DiffCal` scores and identical 1-view Split Conformal thresholds, zero-fake decision margin $|s - \hat{\tau}_\alpha|$ statistically outperforms supervised multi-layer `ReSIDe` (arXiv:2605.08574, trained on 2,000 labeled OpenFake samples) on unseen 2026 MLLMs. Budgeted 2-stage cascades provide exact joint finite-sample FPR control without Bonferroni inflation — both as a **strictly zero-fake fast-to-flagship cascade** (`PE-Core-L` 102 ms $\to$ `PE-Core-bigG-14-448` 1,001 ms using direct Stage-2 handoff) and across orthogonal peers (`PE-Core-L` $\to$ `SigLIP2-Probe / DINOv3-L` using asymmetric $T_{\text{LSE}}$).
5. **Honest Empirical Failure & Scope Analysis**: Explicitly documents why density-ratio WCP (`Fisher6-WCP`), unsupervised stream/sample OOD gates (`ESS6`, `g_ood`, `CDR`), per-prototype heteroscedastic division (`cond_std`), and unconditioned patch dispersion (`CropStd`) fail, why non-photographic PNG webpage screenshots require authentic screenshot calibration assets, and when compound prototypes should be gated on weaker encoders (`SigLIP2-ZS`, $R^2 < 0.55$).

## Directory Layout
- `src/` — Zero-leakage SHA-256-verified dataset builders, GPU feature extractors (`FP16`/`BF16` + zero-RAM streaming `PE-Core-bigG-14-448` vision loader), `eval_step1_continuous_cal.py`, `eval_step2_pebigg_and_mllm.py`, `eval_pebigg_cascade_and_boot.py`, `audit_pebigg_reddit_mechanism.py`, `eval_step3_risk_and_cascade.py`, `run_final_bootstrap_audit.py`, and `make_figures.py`.
- `data/` — Original-byte Parquet datasets (strictly SHA-256 disjoint across train, calibration, evaluation, and counterfactual splits).
- `features/` — Frozen 5-crop VFM embeddings, 80×35 format grids, 1–4 step compound real views, and 4-layer `ReSIDe` intermediates.
- `docs/theory_and_method.md` — Formal definitions, Proposition 1 (invariance, boundedness, reference cancellation), Theorem 1 (strict single-view photo-split & group-conditional conformal FPR control), Cascade Corollary, and Section 4 Honest Scope.
- `results/` — Verified TXT/JSON benchmark summaries and 300-DPI PNG + vector PDF figures in `results/figures/`.

## Reproduction Pipeline
```powershell
# Step 1: Balanced-Covariance DiffCal + Strict 1-View Photo-Split Conformal (alpha=5% & 1%)
python src/eval_step1_continuous_cal.py
python src/run_final_bootstrap_audit.py

# Step 2: Expanded MLLMGenSet-Large Confound-Free Audit & Flagship PE-Core-bigG-14-448
python src/extract_step2_mllm_large.py
python src/extract_step2_pebigg.py
python src/eval_step2_pebigg_and_mllm.py
python src/eval_pebigg_cascade_and_boot.py
python src/audit_pebigg_reddit_mechanism.py

# Step 3: FPR-Aligned ReSIDe Comparison, Budgeted Cascades, & Publication Figures
python src/eval_step3_risk_and_cascade.py
python src/make_figures.py
```
