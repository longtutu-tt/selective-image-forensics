# CCFA-Skills Official Manuscript Review Report — ICCV 2027 Submission

- **Template:** `ccfa-review-1`
- **Mode:** `full`
- **Detail:** `detailed`
- **Rubric:** `generic-7`
- **Source Version:** `iccv2027-paper` (`main.pdf` 10 pages = 8.00-page body + 2 pages references; `suppl.pdf` 5 pages; `code/` package; Git HEAD `b2336727faaf7a15fa328d04be8780c57f0c7de1`)
- **Contribution Type:** Empirical forensic framework, zero-fake statistical calibration & selective cascade system with finite-sample theoretical guarantees

## 1. 评审信息与范围 / Review Information

- **Title:** Zero-Fake Tail Calibration, Sparse Patch Pooling, and Online Budget-Locked Escalation for Unknown-Prevalence AI-Image Forensics
- **Target Venue / Year / Track:** ICCV 2027 (Main Conference, double-blind review; local venue guide `ccf-paper-writer/references/venue-guides/iccv.md` verified as legacy 2026 baseline; official ICCV 2027 CFP rules must be re-verified once published).
- **Review Mode & Scope:** `full` (`scientific` + `writing`/format/submission checks) using CCFA-Skills canonical `generic-7` rubric (`calibration-and-rank.md`), `venue-review-styles.md` (CVPR/ICCV/ECCV lens), `desk-checks.md`, and `check_prose_quality.py`.
- **Materials Inspected:** Complete rendered pages of `main.pdf` (pp. 1–10), complete rendered pages of `suppl.pdf` (pp. 1–5), all LaTeX source files (`main.tex`, `preamble.tex`, `main.bib`, `sec/0_abstract.tex`–`sec/5_conclusion.tex`, `suppl_main.tex`), all 4 vector figures (`figures/fig1`–`fig4`), anonymous code package (`code/zero_fake_plugin/*.py`, `code/verify_plugin_package.py`, `code/README.md`), and backing 2026-12-25 JSON/report experiment logs.
- **Unavailable / Unverified Scope:** (1) Official ICCV 2027 CFP policy page is not yet published as of review date (2026-12-26), so year-specific disclosure policies (e.g., any new LLM disclosure form) are `not assessed` against official 2027 text; (2) no external live web literature search was run in this pass (`SaySee`, `ReSIDe`, `SimplicityPrevails`, `MLLMGenSet`, `OpenFake`, `B-Free`, `DDA`, `DRCT`, `RINE`, `FatFormer` were verified against supplied `main.bib` and local audit logs); (3) independent multi-model review (`plain-expert-review.md` fresh GPT-6 pass) was not executed—perspectives in Section 11 are explicitly role-based perspectives within a single review pass.

## 2. 总体结论与关键理由 / Expected Review Outcome

- **Calibrated Stance:** **Lean Accept (`7 / 10`, `weak-accept` at upper band, one concrete milestone from `8 / 10` Clear Accept)** | **Scholarly Confidence:** `4 / 5`.
- **Decisive Positive Value:** The submission delivers a disciplined, photo-disjoint, zero-fake plug-and-play forensic framework spanning 12 heterogeneous detectors (6 published 2024–2025 top-venue SOTAs + 6 VFM hosts) and 31 evaluation cohorts, backed by honest causal falsification of an initially enticing active re-compression probe, broad hyperparameter stability ($q, \beta, \eta$), real interleaved RTX 5060 resident latency (`3.21x` speedup, `36.7 us` CPU plugin overhead), and a verified anonymous code package passing 4/4 automated tests.
- **Decisive Unresolved Limitations Holding Back `8 / 10`:** (1) Real-world mobile social-platform evaluation is currently restricted to a single platform (`WeChat`, $N=199$ pairs) `[C001]`; (2) on the 11-suite matched-FPR `Exact-40` average, `Ours+2ViewLSE` (`66.24%`) slightly trails uncalibrated `Raw` (`67.05%`) due to the `wildfake_chain` trade-off, making the core gain conditional on compression FPR control and real mobile WeChat rather than a universal matched-FPR ranking win `[C002]`; (3) default Mode B results rely on the non-exchangeable joint Fold-B threshold $\hat\tau_j$, whereas the strictly distribution-free Bonferroni $\alpha/2$ routing-agnostic bound sacrifices `-7.89 pp` 11-suite TPR (`61.55% -> 53.66%`) `[C003]`; and (4) the paper omits qualitative visual crop/failure-case galleries valued by ICCV reviewers `[C004]`.

## 3. 预审与投稿适配 / Desk Rejection Assessment

- **Check:** Paper Length
  - **Status:** pass
  - **Evidence:** `main.pdf` has 8.00 pages of main body (`5. Conclusion` ends on Page 8 line 509; `Figure 4` and `Table 4` sit cleanly on Page 8) and 2 pages of References (`References` begins on Page 9 line 510, 26 entries); `suppl.pdf` is a standalone 5-page document.
  - **Consequence:** Complies with the ICCV 8-page main-body limit (excluding references).
  - **Required action:** Re-verify official ICCV 2027 page/disclosure rules upon CFP release.
- **Check:** Topic Compatibility
  - **Status:** pass
  - **Evidence:** AI-generated image forensics, Vision Foundation Models, compression robustness, conformal risk control, and selective inference fit squarely within ICCV's vision & trustworthy/forensic vision tracks.
  - **Consequence:** No venue-fit mismatch.
  - **Required action:** None.
- **Check:** Minimum Quality & Build Hygiene
  - **Status:** pass
  - **Evidence:** `main.pdf` and `suppl.pdf` compile via Tectonic with `EXIT=0`, zero Overfull `\hbox`, zero font warnings (`TeX Gyre Termes` genuine Times regular/bold/italic/smallcaps), zero hyperref warnings, and zero unresolved `??` references; visual inspection confirmed all 10+5 pages readable with zero clipped tables or overlapping labels.
  - **Consequence:** Fully reviewable submission quality.
  - **Required action:** Verify compilation under `pdflatex` / Overleaf once before camera-ready (preamble already guards `fontspec` with `\ifXeTeX`).
- **Check:** Policy / Anonymity / Compliance
  - **Status:** pass
  - **Evidence:** Automated double-blind scan across 23 TeX/code source files plus `main.pdf` and `suppl.pdf` text & PDF metadata found 0 author/path/credential leaks; placeholder `Anonymous Author(s)` / `Paper ID *****` / `\confName{ICCV}` / `\confYear{2027}` set properly.
  - **Consequence:** No anonymity desk-reject trigger.
  - **Required action:** Replace `*****` with assigned OpenReview/CMT Paper ID upon registration.
- **Check:** Prompt Injection And Hidden Manipulation Detection
  - **Status:** pass
  - **Evidence:** Inspected all `.tex` files, comments, captions, and `code/` files; zero hidden reviewer/LLM instructions present.
  - **Consequence:** Clean manuscript.
  - **Required action:** None.
- **Check:** Ethics And Reviewability
  - **Status:** uncertain
  - **Evidence:** Honest failure boundaries are disclosed in Sec. 4.6 and Remark 1, and public benchmarks plus authentic user-collected WeChat pairs are documented, but no dedicated societal/dual-use impact or adaptive-evasion note appears in `main.pdf` or `suppl.pdf` `[C006]`.
  - **Consequence:** Unlikely to trigger desk rejection, but may be flagged by an ethics-focused ICCV reviewer.
  - **Required action:** Add a concise 3–5 sentence Broader Impact / Adaptive Evasion note in `suppl_main.tex` §E (and confirm whether ICCV 2027 mandates an Ethics/LLM disclosure box).
- **Desk rejection risk:** low
- **Reason:** Strict 8.00-page compliance, zero anonymity leaks, clean typography, and complete proofs/code; residual risk is limited to re-verifying official ICCV 2027 CFP boilerplate once announced.
- **Can be fixed before review?** yes

## 4. 论文摘要与贡献拆解 / Summary And Contributions

The manuscript addresses operational AI-generated image moderation under three simultaneous deployment shifts: unseen 2026 multimodal generators, lossy social-media transcoding, and unknown, high, or bursty fake prevalence ($\pi \in [5\%, 70\%]$). Across six 2024–2025 top-venue supervised detectors (`DRCT-ConvNeXt`, `DRCT-CLIP`, `RINE`, `FatFormer`, `B-Free`, `DDA`), the paper documents near-chance collapse on 199 real mobile WeChat images (`42.0%–54.8%` AUROC; `1.36%–4.51%` matched-FPR recall), while uncalibrated frozen VFMs suffer severe WebP-50 false-alarm spikes (`21.0%` at $\alpha=5\%$, exploding to `35.8%`/`52.5%` at $\alpha=10\%/15\%$) and static cascade margins blow past compute budgets (`45%–65%` flagship calls) during fake surges.

To resolve these failures without synthetic training images or host weight updates, the paper proposes a modular zero-fake plugin framework comprising:
1. **Sparse-Artifact Patch Pooling (`PatchLSE`, Sec. 3.2):** Zero-extra-compute LogSumExp aggregation ($\beta=50$) motivated by a sparse single-crop Gaussian log-likelihood ratio (Prop. 1), rescuing localized forgery signals diluted by multi-crop averaging.
2. **One-Sided Positive-Tail Calibration (`PosTailCal`, Sec. 3.3):** Orthogonalized 35-format authentic drift estimation $b(z)$ fitted via photo-grouped CV on Fold-A authentic pairs, clamped one-sidedly above the clean Fold-A 75th percentile ($s - [b(z)-\delta_{0.75}]_+$) and guarded by an automated zero-fake Fold-A drift gate, preserving clean sharp photos (Prop. 2).
3. **Group-Conditional Split Conformal Control + Three-Way Online Budget-Locked Escalation (`OnlineB20`, Sec. 3.4):** Exact standard $k$-th group-conditional split conformal thresholding across $\alpha \in \{5\%, 10\%, 15\%\}$ (Thm. 1) paired with a label-free three-way gate (`Fast-Real`, `Fast-Fake`, `Gray-Zone`) updating $w_{t+1}=\max(0, w_t+\eta(B-c_t))$ with $O(1/T)$ convergence under arbitrary prevalence streams (Thm. 2) and an optional routing-agnostic Bonferroni $\alpha/2$ union bound.

Supporting contributions include a 12-cohort causal kill-test falsifying active JPEG-50 re-compression probes (Sec. 4.6, Supp. Table 1), zero-confound $768^2$ square-crop verification (Table 4), a 12-host Mode A/B benchmark (Table 2), a head-to-head comparison against `SaySee (2026)` across 6 VFM hosts (Table 1, Supp. Table 2), and real RTX 5060 resident latency measurements (Table 3).

## 5. 主要优势 / Strengths

1. **Rigorous Causal Falsification & Zero-Leakage Protocol (Sec. 3.1, Sec. 4.6, Supp. Table 1):** Rather than burying shortcuts, the authors audit pre-history file headers, run a 12-cohort $2\times 2$ kill-test that falsifies active JPEG re-compression ($-9.72\pp$ pAUC inversion on native-JPEG OpenFake-Reddit), and verify `PatchLSE` on strictly geometry- and format-matched $768^2$ square cohorts (`+3.01` to `+6.57 pp`), while enforcing 100% photo-disjoint Fold-A/Fold-B splits with LOSO source exclusion.
2. **Comprehensive 12-Detector & 31-Cohort Empirical Breadth (Sec. 4.1–4.5, Tables 1–3, Supp. Tables 2–6):** Evaluating 6 published 2024–2025 SOTAs + 6 VFM hosts across 11 public suites (`12,188` images), 4 counterfactuals, and 199 real mobile WeChat pairs clearly exposes both supervised SOTA collapse on 2026 generators and the broad plug-and-play value of Mode B (`+8.0` to `+22.1 pp` on 11/11 non-flagship hosts while simultaneously lowering 11-suite FPR on all 6 published SOTAs).
3. **Principled & Empirically Decisive Win Over Closest 2026 Work (`SaySee`, Table 1, Fig. 2a, Supp. Table 2):** The one-sided positive-tail mechanism directly explains why bidirectional subtraction (`SaySee`, full `DiffCal`) harms clean/rescaled photos (`CF-Max` violations `7.0%/14.8%/17.8%` across $\alpha \in \{5\%,10\%,15\%\}$) and outperforms `SaySee` across all 6 VFM hosts (`+4.6` to `+18.9 pp` 11-TPR) and in `OnlineB20` cascades (`+10.5 pp`).
4. **Operationally Grounded Prevalence & Systems Engineering (Fig. 2b, Fig. 3a, Table 3, Supp. Table 6):** Reframing high-prevalence moderation ($\pi \in [5\%,70\%]$, instant $\alpha$ switching, three-way `Fast-Fake` interception) plus real interleaved RTX 5060 timings (`3.21x` speedup, `4.71 GB` VRAM, $\min\cos=0.999999$, `36.7 us/img` CPU overhead, 50-seed stream variance `±0.05%` calls) and a verified anonymous `code/` package set a high bar for reproducibility.

## 6. 主要问题与严重程度 / Major Concerns

### C001: Real-World Mobile Evaluation Limited to a Single Platform (WeChat, N=199)
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Abstract (p.1), Sec. 4.1 (p.5, lines 335–338), Fig. 4b (p.8), Sec. 5 (p.8, lines 507–509)
Evidence / 证据: Real-device social-platform testing uses 199 paired images passed exclusively through mobile WeChat (50 DOCCI + 49 Reddit + 100 synthetic from 4 MLLM generators).
Countercheck / 反证复核: Checked Sec. 4.1, Sec. 4.6, Sec. 5, and Supp. §E. The authors accurately label the cohort "Real Mobile WeChat 199" and list Xiaohongshu/X/WhatsApp as future work in Sec. 5, avoiding false multi-platform claims; however, the framing ("open social platforms", "social-media transcoding") relies heavily on synthetic compound chains plus a single real mobile pipeline.
Judgment / 判断: Narrowed from an overclaim to a material empirical generalizability gap for ICCV—single-platform $N=199$ leaves open whether real-device platform pipelines with distinct chroma subsampling, sharpening, or resizing (e.g., Xiaohongshu, X, WhatsApp) exhibit similar VFM drift and SOTA collapse.
Criterion / 维度: Evidence
Resolution / 解决或改判条件: Collect and evaluate at least one additional real mobile social platform (e.g., ~200 matched Xiaohongshu pairs using the same pre-platform originals) under identical frozen Fold-B + Exact-40 protocols.
Status / 状态: unresolved

### C002: Matched-FPR 11-Suite Ranking Trade-Off vs. Uncalibrated Raw on Synthetic Chains
Type / 类型: confirmed_flaw
Severity / 严重程度: major
Location / 位置: Table 1 (p.6), Sec. 4.2 (p.5–6), Sec. 4.6 (p.8, lines 487–490), Supp. Table 5 (p.5)
Evidence / 证据: Under frozen Fold-B thresholds in Table 1, `PosTailCal_0.75 + 2ViewLSE` increases 11-suite TPR by `+6.8 pp` (`61.7% -> 68.5%`) while `11-F` rises from `2.6%` to `7.1%` and `11-pAUC` moves from `64.38%` to `63.18%`. In Supp. Table 5's matched-FPR `Exact-40` check (`FPR=4.88%`), `Ours+2ViewLSE` averages `66.24%` TPR across all 11 suites vs. `Raw`'s `67.05%` (`-0.81 pp`), driven specifically by `wildfake_chain` (`87.1%` vs. `96.2%`, pAUC `84.2%` vs. `95.6%`).
Countercheck / 反证复核: Checked Sec. 4.2, Remark 1 (p.4), Sec. 4.6 (p.8), and Supp. Table 5 (p.5). The authors already transparently decompose the 7 camera/chain suites (`3.77% <= 5%` FPR, `70.66%` vs. Raw `69.04%` TPR) from the 4 web-graphic suites (`13.01% -> 4.88%` via Exact-40) and explicitly disclose the `wildfake_chain` pAUC trade-off in Remark 1 and Sec. 4.6, while proving decisive gains on WebP-50 stress (`3.0%` vs. `21.0%` FPR), `mllmgenset_chain` (`62.4%` vs. `56.1%`), `mllml_clean` (`51.7%` vs. `49.1%`), and Real WeChat (`51.81%` vs. `48.93%`).
Judgment / 判断: Narrowed by strong transparency and clear mechanism diagnosis, but remains a real scientific trade-off: `PosTailCal` buys severe compression FPR safety (`-18 pp` WebP-50 FPR) at a non-trivial cost on heavily chained synthetic diffusion suites (`wildfake_chain`) where class-conditional drift diverges from authentic-only drift.
Criterion / 维度: Soundness
Resolution / 解决或改判条件: Fully acknowledged via Remark 1 and Supp. Table 5; only an improved generator-robust drift estimator (beyond authentic-only linear ridge) could eliminate the `wildfake_chain` trade-off without losing WebP-50 control.
Status / 状态: partially_resolved

### C003: Non-Exchangeable Default Mode B Threshold vs. Strict Bonferroni Union-Bound Recall Cost
Type / 类型: confirmed_flaw
Severity / 严重程度: major
Location / 位置: Sec. 3.4 (p.4–5, Thm. 2 proof sketch), Table 2 (p.7), Table 3 (p.7), Supp. §A.4 (p.2), Supp. Table 6b (p.5)
Evidence / 证据: Main-paper Mode B tables (`Table 2`, `Table 3`) report the joint Fold-B threshold $\hat\tau_j$ (`OnlineB20`: 11-TPR `61.55% ± 0.17%`, `CF-Max = 5.55%`, `11-FPR = 7.73%`), whose adaptive $w_t$ breaks strict Fold-B exchangeability required by Thm. 1. When enforcing the strictly routing-agnostic Bonferroni $\alpha/2$ union bound (`Supp. Table 6b`), `CF-Max` drops safely to `2.07%` (`11-FPR = 2.72%`), but 11-TPR drops by `-7.89 pp` to `53.66%`.
Countercheck / 反证复核: Checked Sec. 3.4 proof sketch, Supp. §A.4 Eq. (8), Supp. Table 6b, and `code/zero_fake_plugin/conformal_and_cascade.py`. The authors explicitly disclose the exchangeability caveat, prove the routing-agnostic union bound, implement `strict_union_bound=True` in code, and also report the practical separate-$\alpha$ rule (`CF-Max = 4.12%`, `11-FPR = 5.22%`, `11-TPR = 58.58%`).
Judgment / 判断: Properly bounded and transparently disclosed (no hidden theoretical bug), yet a strict conformal theorist may still note that the headline `61.7%` Mode B parity with unplugged `PE-bigG` is achieved under the empirical joint threshold rather than the strict $\le \alpha$ Bonferroni bound.
Criterion / 维度: Soundness
Resolution / 解决或改判条件: Already documented honestly in Sec. 3.4 and Supp. Table 6b; tighter distribution-free online-conformal risk bounds (e.g., adaptive $\alpha$-spending or data-dependent Stage-1/Stage-2 correlation bounds) could narrow the gap in future work.
Status / 状态: partially_resolved

### C004: Absence of Qualitative Visual Crop and Failure-Case Examples for ICCV Readership
Type / 类型: clarification
Severity / 严重程度: major
Location / 位置: Figs. 1–4 (`main.pdf` pp. 3, 6, 7, 8) and `suppl.pdf` (pp. 1–5)
Evidence / 证据: All four figures in `main.pdf` are architectural/quantitative plots (pipeline schematic, bar/line charts, Pareto frontier, dumbbell chart), and `suppl.pdf` contains only proofs and numerical tables—there are zero image-level qualitative examples showing authentic/synthetic crops or concrete WebP-50 / localized-artifact cases.
Countercheck / 反证复核: Inspected all 10 pages of `main.pdf` and all 5 pages of `suppl.pdf`; confirmed only one thumbnail icon appears inside Fig. 1's pipeline diagram.
Judgment / 判断: Under CVPR/ICCV review norms (`venue-review-styles.md`), qualitative visual inspection of actual crops where `PatchLSE` isolates localized artifacts and authentic WebP-50 photos rescued by `PosTailCal` (plus a concrete `Reddit`/meme failure example) materially strengthens reviewer trust and intuition.
Criterion / 维度: Evidence
Resolution / 解决或改判条件: Add a compact 1-page qualitative visual gallery (2–3 rows: localized synthetic crop rescued by `PatchLSE`, authentic WebP-50 photo rescued by `PosTailCal`, and non-photographic Reddit meme failure case) to `suppl.pdf`.
Status / 状态: unresolved

## 7. 次要问题与写作表达 / Minor And Presentation Concerns

### C005: Training-Free Baselines (`AEROBLADE`, `RIGID`) and Closed-Source MLLMs Cited But Not Tabulated
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: Sec. 2 (p.2, lines 121–124), Sec. 4.1 (p.5)
Evidence / 证据: `AEROBLADE` and `RIGID` are described as degrading under lossy social compression in Related Work, but empirical comparisons focus on `SaySee (2026)`, `DiffCal`, `Pool-CP`, and 6 published 2024–2025 supervised SOTAs.
Countercheck / 反证复核: Checked Table 1, Table 2, and Supp. Tables 1–6; neither `AEROBLADE` nor `RIGID` is numerically tabulated, though `SaySee` is the closest 2026 zero-fake VFM competitor.
Judgment / 判断: Minor scope gap; adding `RIGID` (or clarifying that `AEROBLADE` targets latent diffusion autoencoders rather than 2026 autoregressive/MLLM generators) would tighten completeness without altering the central verdict.
Criterion / 维度: Evidence
Resolution / 解决或改判条件: Clarify scope in one clause in Sec. 2 or add a `RIGID` row on WeChat 199 in supplementary if compute permits.
Status / 状态: unresolved

### C006: Missing Explicit Broader Impact / Adaptive Evasion Disclosure Paragraph
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: Sec. 4.6 (p.8), Sec. 5 (p.8), Supp. §E (p.2)
Evidence / 证据: Operational failure boundaries are candidly documented, but dual-use risks (e.g., adaptive adversaries attempting to trigger `PosTailCal` drift clamping or abuse `Fast-Real` exits, and moderation harm under uncalibrated non-photographic domains) are not explicitly addressed.
Countercheck / 反证复核: Checked `sec/5_conclusion.tex` and `suppl_main.tex` §E; confirmed absence of an ethics/adaptive-evasion subsection.
Judgment / 判断: Easy 1-paragraph addition to `suppl.pdf` §E that closes ethics/responsible-research expectations.
Criterion / 维度: Ethics / Limitations
Resolution / 解决或改判条件: Add a concise Broader Impact & Adaptive Threat Model paragraph in `suppl_main.tex` §E.
Status / 状态: unresolved

### C007: Minor Prose Rhythm, Table 1 Dash Asymmetry, and Prop. 1 Independence Assumption
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: Table 1 row 9 (p.6), Prop. 1 (p.3, lines 178–186), `sec/0_abstract.tex`–`sec/4_experiments.tex`
Evidence / 证据: (1) `check_prose_quality.py` flagged `formulaic_structure/three_labels` and elevated semicolon density (`17` em dashes across 4,332 words); (2) Table 1 row `PosTailCal_0.75 + 5c-PatchLSE` shows 8 `---` cells (explained in footnote); (3) Prop. 1 models crops as independent Gaussians while overlapping 5-crops have spatial correlation.
Countercheck / 反证复核: Checked `sec/3_method.tex` (Prop. 1 is explicitly titled "Sparse-Evidence Likelihood Ratio Motivation", not an exact correlated-crop theorem) and Table 1's footnote (clearly explains 2View vs. 5c cache coverage).
Judgment / 判断: Purely cosmetic/polish items; none undermine technical validity.
Criterion / 维度: Clarity
Resolution / 解决或改判条件: Light prose pass reducing repetitive em dashes/semicolons and noting spatial-correlation idealization in one phrase after Prop. 1.
Status / 状态: unresolved

## 8. 新颖性与相关工作 / Novelty And Positioning

*Coverage note:* Comparisons below rely on the supplied manuscript (`main.bib`, 26 citations) and verified local reproduction runs; no live external web search was conducted in this pass.

| Work / source | What it already establishes | Overlap and remaining difference | Consequence / concern ID |
| --- | --- | --- | --- |
| SaySee (Xu et al., 2026) [23] | Zero-fake VFM forensic direction ("Say") + 35-format orthogonalized GDA mean offset ("See") fitted on authentic photos | Direct ancestor of `PosTailCal`'s orthogonalized 35-format subspace; ours replaces bidirectional discrete subtraction with paired-view ridge + one-sided clean-quantile clamping (`PosTailCal`), adds a zero-fake Fold-A drift gate, adds `PatchLSE`, and outperforms SaySee on 6/6 VFM hosts (`+4.6` to `+18.9 pp`) and across $\alpha \in \{5\%,10\%,15\%\}$ | Substantiated incremental-to-moderate novelty (`4/5`) |
| B-Free (CVPR'25) [8], DDA (NeurIPS'25) [3], DRCT (ICML'24) [2], RINE (ECCV'24) [12], FatFormer (CVPR'24) [15] | End-to-end supervised generalizable AI-image detectors | Evaluated as external black-box hosts rather than competitors trained on the same setup; all 6 collapse on real WeChat (`42.0%–54.8%` AUROC), and Mode B `OnlineB20` boosts all 6 by `+8.0` to `+12.2 pp` while lowering 11-suite FPR | Strong empirical significance |
| Split Conformal [14, 22] & ACI (Gibbs & Candes, 2021) [6] | Exact finite-sample order-statistic risk control & online feedback update $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \mathrm{err}_t)$ | `OnlineB20` adapts the ACI-style telescoping feedback recursion to a *label-free* binary call budget indicator $c_t$ inside a three-way (`Fast-Real`/`Fast-Fake`/`Gray-Zone`) forensic cascade | Clean systems transfer; exchangeability gap addressed via union bound `[C003]` |
| ReSIDe (2026) [25] & Cascade Deferral [11] | Selective abstention and confidence cascades | Rely on supervised validation or static margins that explode (`45%–65%`) under prevalence surges; ours is zero-fake and budget-locked under non-stationary bursts | Clear operational differentiation |
| AEROBLADE (CVPR'24) [18], RIGID (2024) [9] | Training-free reconstruction/perturbation forensics | Cited as fragile under lossy compression, not directly tabulated on WeChat 199 | Minor completeness gap `[C005]` |

## 9. 方法正确性与主张支撑 / Soundness And Claim Support

| Claim / location | Inspected support | Judgment | Consequence / concern ID |
| --- | --- | --- | --- |
| Six 2024–2025 supervised SOTAs collapse on real WeChat (`42.0%–54.8%` AUROC, `1.4%–4.5%` recall) (Abstract, Sec. 1, Fig. 4b) | Table 2, Fig. 4b, local `sota-6detectors-plugin-benchmark` JSON | Supported | Strong motivational anchor |
| `PatchLSE` provides zero-compute sparse-artifact gains without geometry/format shortcuts (Sec. 1, Sec. 3.2, Table 4, Fig. 4a) | Prop. 1 proof (Supp. §A.1), zero-confound $768^2$ matched-format cohorts (`+3.01` to `+6.57 pp`, bootstrap CI > 0), $\beta$ sweep (Supp. Table 4b) | Supported | Core validated contribution (`[C007]` minor Gaussian idealization) |
| `PosTailCal` suppresses WebP-50 FPR (`21.0% -> 3.0%`), preserves clean photos, stays calibrated across $\alpha \in \{5\%,10\%,15\%\}$, and beats SaySee on 6/6 hosts (Sec. 1, Table 1, Fig. 2a) | Prop. 2 proof (Supp. §A.2), Table 1, Fig. 2a, Supp. Table 2 (6 hosts), Supp. Table 4a ($q$ sweep), Supp. Table 6a (6-host Fold-A gate) | Supported with disclosed trade-off | Strong overall; `wildfake_chain` pAUC & `SigLIP2` ZS residual drift noted `[C002]` |
| `OnlineB20` locks Stage-2 calls to `~20%` with $O(1/T)$ convergence, delivers `3.21x` RTX 5060 speedup matching unplugged `PE-bigG` (`61.7%`), and boosts 11/11 non-flagship hosts (Sec. 1, Sec. 3.4, Tables 2–3, Fig. 2b, Fig. 3) | Thm. 2 proof (Supp. §A.4), 50-seed stream variance (`20.13%±0.05%`, `61.55%±0.17%`), RTX 5060 interleaved timing (`578.9 ms`, `36.7 us` CPU), routing-agnostic union-bound table (Supp. Table 6b) | Supported with caveat | Joint $\hat\tau_j$ vs. strict Bonferroni $\alpha/2$ TPR gap explicitly disclosed `[C003]` |
| Generalization to real social-media transcoding (Abstract, Sec. 1, Sec. 4) | 11 public suites (including social chains) + 199 real mobile WeChat pairs | Partially supported | Single real mobile platform (`WeChat`) limits ecological breadth `[C001]` |

## 10. 实验、证明与可复核性 / Evaluation And Reproducibility

- **Protocol Rigor:** Photo-disjoint Fold-A/Fold-B partitioning with LOSO source exclusion (`laion5b`, `aivr20k_real`), exact standard $k$-th Split Conformal ($+\infty$ for $k>n$), exact combinatorial `Exact-40` WeChat averaging (all $\binom{99}{40}$ splits), 1,000-draw paired bootstrap 95% CIs on $768^2$ cohorts, and 50-seed stream permutation variance (`±0.05%` calls, `±0.17%` TPR) are exemplary for an empirical vision paper.
- **Ablation Completeness:** Post-red-team `suppl.pdf` (Appendix F) now covers full sensitivity grids for $q$, $\beta$, and $\eta$ (Tables 4 & 6), the complete 11-suite per-dataset breakdown + `Exact-40` target recalibration (Table 5), automated zero-fake Fold-A gate diagnostics across all 6 VFM hosts (Table 6a), `Random-20%` and `Static-M20` cascade baselines (Table 6b), and exact `36.7 us/img` CPU overhead.
- **Theoretical Proofs:** All four theoretical results (Prop. 1, Prop. 2, Thm. 1, Thm. 2 + routing-agnostic union bound Eq. 8) are complete, self-contained, and consistent with the implementation.
- **Artifact & Code Reproducibility:** The accompanying anonymous `code/` package (`zero_fake_plugin` + `verify_plugin_package.py`) runs cleanly on CPU in ~1 second and passes 4/4 automated verification tests (`axis_err=1.11e-16`, `clean_unchanged=100.0%`, `worst-group FPR=4.96%`, `burst call_rate=20.00%`, `union_FPR=0.20%`). Documentation bugs caught earlier in `code/README.md` are resolved.
- **Primary Remaining Gaps:** Second real mobile platform `[C001]` and qualitative visual crop examples `[C004]`.

## 11. 多视角评审与综合意见 / Reviewer Perspectives And Synthesis

*Note:* The three lenses below are role-based perspectives within a single review pass (no separate independent reviewer calls were executed).

- **Reviewer:** Statistical Calibration & Conformal Theorist (Role-Based Perspective)
  - **Lens:** Proof validity, exchangeability, finite-sample risk guarantees, hyperparameter sensitivity
  - **Score / score tendency:** 7/10 (Lean Accept)
  - **Confidence:** 4/5
  - **Main positive signal:** Exact photo-disjoint Fold-A/B discipline, honest Remark 1, clean $O(1/T)$ proof, automated 6/6 Fold-A gate, and broad $q/\beta/\eta$ plateaus (Supp. Tables 4 & 6).
  - **Main negative signal:** Default Mode B `61.7%` parity uses non-exchangeable joint $\hat\tau_j$, while strict routing-agnostic Bonferroni $\alpha/2$ drops 11-TPR to `53.66%` `[C003]`; `wildfake_chain` pAUC drops under authentic-only drift subtraction `[C002]`.
  - **Evidence basis:** Sec. 3.1–3.4, Supp. §A, Supp. Tables 4–6.
  - **Score-change condition:** Tighter correlation-aware online conformal bound or showing separate-$\alpha$ (`CF-Max=4.12%`) as default could raise soundness toward 5/5.

- **Reviewer:** AI-Image Forensics & Real-World Robustness Specialist (Role-Based Perspective)
  - **Lens:** Dataset breadth, shortcut elimination, SOTA baselines, visual evidence, real platform validity
  - **Score / score tendency:** 7/10 (Lean Accept)
  - **Confidence:** 4/5
  - **Main positive signal:** Decisive falsification of active re-JPEG probes (`-9.72 pp`), zero-confound $768^2$ validation, 12-detector coverage, and 6/6 VFM wins over `SaySee (2026)`.
  - **Main negative signal:** Only one real mobile platform (`WeChat 199`) `[C001]` and zero qualitative visual crop/failure-case examples `[C004]`.
  - **Evidence basis:** Sec. 4.1–4.6, Tables 1–4, Figs. 2–4, Supp. Tables 1–5.
  - **Score-change condition:** Adding a second real mobile platform (e.g., Xiaohongshu ~200 matched pairs) plus a qualitative visual gallery in `suppl.pdf` would plausibly move this perspective to 8/10 (Clear Accept).

- **Reviewer:** Efficient Systems & Reproducibility Specialist (Role-Based Perspective)
  - **Lens:** Latency measurement fidelity, streaming robustness, CPU overhead, artifact quality
  - **Score / score tendency:** 8/10 (Accept)
  - **Confidence:** 5/5
  - **Main positive signal:** Interleaved RTX 5060 resident timings (`3.21x`, `4.71 GB` VRAM, $\min\cos=0.999999$), `36.7 us/img` CPU overhead, 50-seed variance `±0.05%`, 11/11 Mode B host lifts, and verified anonymous `code/` suite.
  - **Main negative signal:** Minor prose density and missing adaptive-evasion threat note `[C006]`, `[C007]`.
  - **Evidence basis:** Sec. 4.4–4.5, Table 2–3, Supp. §E–F, `code/`.
  - **Score-change condition:** Already at Accept; no systems blocker remains.

- **Panel Synthesis:**
  - **Agreement:** All three perspectives confirm zero fatal flaws, strong experimental/reproducibility discipline, honest falsification, and clear practical value over `SaySee (2026)` and static cascades.
  - **Disagreement:** The systems lens leans `8/10` (Accept) while the forensics and theory lenses hold at `7/10` (Lean Accept) due to single-platform real-mobile scope `[C001]`, missing qualitative crop visuals `[C004]`, and the Mode B Bonferroni vs. joint-threshold trade-off `[C003]`.
  - **Decisive accept axis:** Clean zero-fake 12-detector plug-and-play gains + causal shortcut falsification + verified `3.21x` real latency + complete reproducibility package.
  - **Decisive reject axis:** Skepticism over single-platform WeChat ($N=199$) ecological breadth `[C001]` and the matched-FPR `wildfake_chain` trade-off `[C002]`.
  - **Unresolved evidence:** Cross-platform mobile transfer (Xiaohongshu/X/WhatsApp) `[C001]` and official ICCV 2027 CFP policy text.
  - **Final calibrated stance:** **Lean Accept (`7 / 10`, upper band; one high-ROI milestone from `8 / 10` Clear Accept).**

## 12. 维度评分与置信度 / Critical Reviewer Ratings

### Scorecard

| Dimension | Score (1-5) | Confidence (1-5) | Evidence basis | Deduction / score-change condition |
|:---|:---:|:---:|:---|:---|
| Novelty / 新颖性 | 4 | 4 | Sec. 1, Sec. 3.2–3.4, Table 1, Supp. Table 2 (clean synthesis of `PatchLSE`, one-sided `PosTailCal` + zero-fake Fold-A gate, and three-way `OnlineB20`, decisively beating `SaySee`) | Deducted 1 pt: individual mathematical primitives adapt established LLR/orthogonal-GDA/split-conformal/ACI mechanisms rather than introducing a fundamentally new representation; unlikely to reach 5 without a new learning-theoretic paradigm |
| Soundness / 正确性 | 4 | 4 | Sec. 3.1–3.4, Props. 1–2, Thms. 1–2, Remark 1, Supp. §A, Supp. Table 5–6 (photo-disjoint LOSO protocol, exact $k$-th conformal, complete proofs, honest caveats) | Deducted 1 pt: `[C002]` authentic-only drift subtraction trades `-11.3 pp` pAUC on `wildfake_chain`, and `[C003]` Mode B default `61.7%` parity uses non-exchangeable joint $\hat\tau_j$ whereas strict Bonferroni $\alpha/2$ drops TPR `-7.89 pp` |
| Evidence / 证据 | 4 | 4 | Sec. 4.1–4.6, Tables 1–4, Figs. 2–4, Supp. Tables 1–6 (12 detectors, 31 cohorts, causal kill-test, $768^2$ controls, 50-seed variance, $q/\beta/\eta$ sweeps, real RTX 5060 latency) | Deducted 1 pt: `[C001]` real smartphone testing is limited to a single platform (`WeChat`, $N=199$) and `[C004]` omits qualitative visual crop/failure-case examples; adding Xiaohongshu ~200 pairs + visual gallery could raise to 5 |
| Significance / 意义 | 4 | 4 | Abstract, Sec. 1, Sec. 4.3–4.5, Tables 2–3, Figs. 2–3 (exposes 6-SOTA WeChat collapse, reframes unknown/high/bursty $\pi$, boosts 11/11 non-flagship hosts at `3.21x` speedup) | Deducted 1 pt: Stage-2 ceiling still relies on a large frozen open VFM (`PE-Core-bigG`, 1.88B) and requires 40 unlabeled authentic target images under non-photographic web shifts; multi-platform real mobile proof `[C001]` would raise practical impact toward 5 |
| Clarity / 清晰度 | 4 | 5 | `main.pdf` pp. 1–8, `suppl.pdf` pp. 1–5, Figs. 1–4, `check_prose_quality.py` (strict 8.00-page balance, genuine Times typography, zero warnings, clean visual hierarchy) | Deducted 1 pt: `[C007]` dense Sec. 4.4–4.6 compression, 8 `---` cells in Table 1 row 9, and mild prose-checker warnings (`formulaic_structure/three_labels`, `17` em dashes); light editing pass could raise to 5 |
| Reproducibility / 可复核性 | 5 | 5 | `code/zero_fake_plugin/*.py`, `code/verify_plugin_package.py` (4/4 passing tests), Supp. §A–F, exact sample counts, hyperparameters, seeds, and RTX 5060 protocol | Clear strength; maintain exact script/data hashes through camera-ready |
| Ethics / Limitations / 伦理与局限 | 4 | 4 | Remark 1, Sec. 4.6 (`Honest failure boundaries`), Supp. §B (full 12-cohort falsification), Supp. §E (WeChat DOCCI vs. Reddit autopsy) | Deducted 1 pt: `[C006]` omits an explicit Broader Impact / Adaptive Evasion threat paragraph; adding a concise paragraph in Supp. §E could raise to 5 |

**Overall:** 7/10 | **Scholarly Confidence:** 4/5

**Recommendation:** weak-accept
**Verdict:** Solid Lean Accept (`7/10`, upper edge) with zero fatal flaws and unusually strong experimental/reproducibility discipline; adding a second real smartphone platform (e.g., Xiaohongshu ~200 matched pairs) `[C001]` plus a qualitative visual crop/failure gallery `[C004]` and a brief adaptive-evasion/impact note `[C006]` would plausibly elevate the submission to `8/10` (Clear Accept) for ICCV 2027.

| Change | Condition | Likely affected dimensions | Expected movement |
| --- | --- | --- | --- |
| Raise score | Add matched real-device Xiaohongshu (~200 pairs) cross-platform evaluation `[C001]`, a 1-page qualitative crop/failure visual gallery in `suppl.pdf` `[C004]`, and a concise Broader Impact / Adaptive Evasion note `[C006]` | Evidence, Significance, Ethics / Limitations | Could move from `7/10` (Lean Accept) to `8/10` (Clear Accept); not guaranteed |
| Lower score | Second real mobile platform reveals severe uncalibrated drift or collapse not seen on WeChat, or an official ICCV 2027 CFP rule introduces a mandatory disclosure omitted from submission | Evidence, Soundness | Could move from `7/10` to `5–6/10` (Borderline) |
| No quick change | Eliminating the `wildfake_chain` matched-FPR trade-off `[C002]` or tightening the Bonferroni $\alpha/2$ dynamic-cascade recall gap `[C003]` without losing distribution-free guarantees | Soundness, Novelty | Unlikely before March 2027 without a new calibration/conformal algorithm |

## 13. 作者关键问题与改判条件 / Questions And Decision Conditions

1. **Cross-Platform Real Mobile Transfer (`[C001]`, substantive evidence addition):** Does the severe 6-SOTA collapse (`42%–55%` AUROC) and our zero-fake plugin's lead over `Raw` and `SaySee` replicate on a second independent real smartphone social platform (e.g., Xiaohongshu) with different resizing/sharpening/compression pipelines? *Decision impact:* Positive replication directly resolves `[C001]` and strengthens Evidence/Significance toward `8/10`.
2. **Qualitative Visual Forensics Intuition (`[C004]`, presentation/evidence addition):** What do the specific spatial crops amplified by `PatchLSE` and the authentic WebP-50 / Reddit meme cases rescued (or missed) by `PosTailCal` look like visually? *Decision impact:* Adding 2–3 representative visual rows in `suppl.pdf` closes an ICCV-specific visual-evidence gap.
3. **Default Operating Choice in Mode B (`[C003]`, clarification):** In deployment when strict adversarial-stream FPR control matters more than maximizing recall, should practitioners default to separate-$\alpha$ (`CF-Max = 4.12%`, `11-TPR = 58.58%`) or Bonferroni $\alpha/2$ (`CF-Max = 2.07%`, `11-TPR = 53.66%`) rather than joint $\hat\tau_j$? *Decision impact:* Clarifying the recommended risk-tier mapping cleanly handles theory-reviewer questions during rebuttal.
4. **Adaptive Adversaries & Web-Domain Detection (`[C006]`, clarification):** How vulnerable is `PosTailCal` to an attacker intentionally adding WebP-50 noise to synthetic images so $b(z) > \delta_{0.75}$ lowers the synthetic score, and how should a moderation pipeline detect non-photographic web shifts automatically? *Decision impact:* A brief threat-model note in Supp. §E resolves ethics/robustness scrutiny.

## 14. 修改优先级与复审记录 / Action Priorities And Re-Review

| ID | Priority / severity | Required change | Why it matters | Status / version |
| --- | --- | --- | --- | --- |
| C001 | P1 / major | Collect & evaluate ~200 matched real-device Xiaohongshu pairs (same pre-platform source pack as WeChat) across all 12 detectors + `SaySee`, and integrate into Fig. 4b / Table 1 | Eliminates single-platform (`WeChat`-only) generalization critique—highest-ROI upgrade from `7/10` to `8/10` | unresolved (source zip handed off in Round 18) |
| C004 | P1 / major | Add a 1-page qualitative visual gallery in `suppl.pdf` showing `PatchLSE` localized synthetic crops, `PosTailCal` rescued WebP-50 authentic photos, and a `Reddit` non-photographic failure case | Satisfies ICCV visual-evidence expectations (`venue-review-styles.md`) | unresolved |
| C006 | P2 / minor | Add a concise Broader Impact & Adaptive Evasion Threat Model paragraph in `suppl_main.tex` §E | Closes ethics & adversarial-robustness disclosure | unresolved |
| C007 | P2 / minor | Light prose polish trimming excess em dashes/semicolons flagged by `check_prose_quality.py` and noting crop-correlation idealization in Prop. 1 | Polishes readability toward `5/5` Clarity without altering 8.00-page fit | unresolved |
| C005 | P3 / minor | Clarify `AEROBLADE`/`RIGID` architectural scope in Sec. 2 (or add optional `RIGID` row on WeChat/Xiaohongshu) | Closes training-free baseline comparison completeness | unresolved |
| C002 | Tracked / major | Retain transparent Remark 1 + Supp. Table 5 disclosure of `wildfake_chain` matched-FPR trade-off | Prevents reviewer ambush; honest scientific boundary | partially_resolved (patched in Round 17) |
| C003 | Tracked / major | Retain routing-agnostic union-bound proof (Supp. §A.4), Supp. Table 6b, and `strict_union_bound=True` in `code/` | Prevents conformal exchangeability kill-shot | partially_resolved (patched in Round 17) |
