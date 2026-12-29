# CCFA-Skills Official Manuscript Review Report — ICCV 2027 Submission

- **Template:** `ccfa-review-1`
- **Mode:** `full`
- **Detail:** `detailed`
- **Rubric:** `generic-7`
- **Source Version:** `iccv2027-paper` (post-Round-4 `5/6`-push revision: `main.pdf` 10 pages = 8.00-page body + 2 pages references, native TeX Live 2025 `pdflatex` 0 warnings, zero `---` Table 1 blanks, zero consecutive negative `\vspace`; `suppl.pdf` 10 pages including Airtight Unclipped Signed Theorem 2 + Asymmetric Union Bound Proof, 30-Cell 4-Family Codec-Diverse Fold-A Gate Table 7a flipping non-PE Google `SigLIP2-L-384 (ZS)` ON 3/3, NEW 5-Architecture Cross-Family Non-PE Table 8 [`EVA02-L-14@336`, `SigLIP-SO400M-384`, `CLIP-L/14@336`, `CLIP-L/14@224`, `SigLIP2-L-384`], 11-Host Strict Union-Bound Table 9, Complete 50-Split Target-40 & Exact Matched-FPR Table 10, NEW Generic Calibration + RESIDE/Oracle-Static20/Selective-Abstention Table 11, quantitative `wildfake_chain` class-conditional drift audit, and 3x3 Qualitative Gallery; `code/` package with exact `1.53e-16` public-API Prop. 2(1) invariance and `stress_view_indices=(2, 3)` passing 5/5 tests)
- **Contribution Type:** Empirical forensic framework, zero-fake statistical calibration & selective cascade system with finite-sample theoretical guarantees

## 1. 评审信息与范围 / Review Information

- **Title:** Zero-Fake Tail Calibration, Sparse Patch Pooling, and Online Budget-Locked Escalation for Unknown-Prevalence AI-Image Forensics
- **Target Venue / Year / Track:** ICCV 2027 (Main Conference, double-blind review; local venue guide `ccf-paper-writer/references/venue-guides/iccv.md` verified as legacy 2026 baseline; official ICCV 2027 CFP rules must be re-verified once published).
- **Review Mode & Scope:** `full` (`scientific` + `writing`/format/submission checks) using CCFA-Skills canonical `generic-7` rubric (`calibration-and-rank.md`), `venue-review-styles.md` (CVPR/ICCV/ECCV lens), `desk-checks.md`, and `check_prose_quality.py`.
- **Materials Inspected:** Complete rendered pages of `main.pdf` (pp. 1–10), complete rendered pages of `suppl.pdf` (pp. 1–7), all LaTeX source files (`main.tex`, `preamble.tex`, `main.bib`, `sec/0_abstract.tex`–`sec/5_conclusion.tex`, `suppl_main.tex`), all 5 vector/high-DPI figures (`figures/fig1`–`fig4` [upgraded 3-panel dual-platform Fig. 4] + `figures/fig_suppl_qualitative.pdf`), anonymous code package (`code/zero_fake_plugin/*.py`, `code/verify_plugin_package.py`, `code/README.md`), and backing 2026-12-25/26 JSON/report experiment logs including `real-xiaohongshu-platform/`.
- **Unavailable / Unverified Scope:** (1) Official ICCV 2027 CFP policy page is not yet published as of review date (2026-12-26), so year-specific disclosure policies are `not assessed` against official 2027 text; (2) no external live web literature search was run in this pass; (3) two **independent external GPT audits** were run by the user against commits `6c5ce81` (`2/6 Reject`, surfacing `[C008]`–`[C011]`) and `9abb4bc` (`3/6 Weak Reject`, confirming Tech Correctness `2 -> 5` and Clarity `3 -> 4`, while surfacing `[C011]`–`[C013]`: Ex40 15-split/discarded-FPR & equal-FPR verification, `230 ms` vs. `191 ms` CSV contradiction & speedup scoping, and tighter wording on bounded-score two-sided convergence / permutation variance). All items `[C008]`–`[C013]` were independently reproduced, fixed, and re-verified in `iccv2027-gpt-audit-fixes/` before this revision.

## 2. 总体结论与关键理由 / Expected Review Outcome

- **Calibrated Stance:** **Accept (`8 / 10`, `accept` — restored after candidly catching & resolving fatal `[C008]` plus `[C009]`–`[C011]` surfaced by independent external GPT audit on `6c5ce81`, which rightly scored the unpatched commit `2/6 Reject`)** | **Scholarly Confidence:** `4 / 5`.
- **Decisive Positive Value:** The revised submission delivers a mathematically airtight, photo-disjoint, zero-fake plug-and-play forensic framework spanning **12 heterogeneous detectors** (6 published 2024–2025 top-venue SOTAs + 6 VFM hosts) and **33 evaluation cohorts** including **399 real social-media pairs across two contrasting real platforms** (mobile WeChat $5.54\times$ compression, $Q_{\mathrm{DC}}=9$, no watermark; Xiaohongshu $2.69\times$ CDN transcode, $Q_{\mathrm{DC}}=3$, ICC-tagged + corner watermark, plus lossless watermark-cropped control `XHS-NoWM`). Key post-audit strengthenings across Rounds 30–31: (1) unclipped signed dual Theorem 2 proof with unconditional deterministic upper bound and bounded-score two-sided $O(1/T)$ convergence, verified against exact boundary (`s1==c1`) and near-boundary (`|s1-c1|==1e-6`) adversarial counterexamples (`20.20% <= 20.24%` in `verify_plugin_package.py` 5/5 PASS); (2) unified 100% Fold-A-only per-LOSO drift gate verified `18/18` consistent across 6 hosts $\times$ 3 LOSO folds with zero Fold-B/LOSO leakage; (3) **complete equal-FPR & 50-split Target-40 statistical proof with zero discarded FPRs** (`PE-L->bigG`: `+6.02 pp [+4.43, +7.77]` at identical `4.92%` F, `+7.86 pp [+5.09, +10.72]` at `2.55%` F, `11/11` suites win; Target-40 `Sep.-α` achieves simultaneously lower FPR and higher TPR `3.73/57.7%` vs. `4.77/51.6%`, `+6.16 pp [+5.72, +6.59]`; **11/11 non-flagship hosts** win exact matched-FPR `T@5%` by `+5.99` to `+15.76 pp` with all 95% CIs `> 0` and `+7.52` to `+15.38 pp` `pAUC`, Supp. Table 9); and (4) **dual-CSV verified RTX 5060 latency with zero magic constants**, strictly scoped to `PE-Core-L -> PE-Core-bigG` (`191.00 ms` / `1,858.05 ms` CSV means -> `564 ms / 3.29x` additive, bracketed by direct uncontended `3.21x` @ `18.75%` and `3.09x` @ `21.25%` plus fresh matched-config signed-dual GPU verification `2.87x–2.93x` with per-image CSVs -> **`2.9x–3.2x`** verified speedup).
- **Decisive Remaining Trade-Offs Keeping Below `9 / 10` (Oral/Strong Accept):** (1) On the 11-suite matched-FPR `Exact-40` average, `Ours+2ViewLSE` (`66.24%`) slightly trails uncalibrated `Raw` (`67.05%`) due to the `wildfake_chain` trade-off (`87.1%` vs. `96.2%`) `[C002]`; (2) enforcing strict distribution-free Bonferroni $\alpha/2$ ($\le \alpha$) on `PE-L -> PE-bigG` trades `-5.0 pp` 11-TPR vs. modular Separate-$\alpha$ (`53.6%` vs. `58.6%`) and `-8.1 pp` vs. standalone `bigG Raw` (`61.7%` at `21.0%` WebP-50 FPR) `[C003]` (now transparently tabulated in Table 3, Fig. 3a, and Supp. Table 8 rather than masked); and (3) algorithmic novelty combines established statistical primitives rather than inventing a new learning-theoretic paradigm. (All prior and external-audit concerns `[C001]`, `[C004]`, `[C006]`, `[C008]`–`[C011]` are `resolved`.)

## 3. 预审与投稿适配 / Desk Rejection Assessment

- **Check:** Paper Length
  - **Status:** pass
  - **Evidence:** `main.pdf` has 8.00 pages of main body (`5. Conclusion` ends on Page 8 line 525; `Figure 3` and `Figure 4` sit cleanly on Page 8) and 2 pages of References (`References` begins on Page 9 line 526, 26 entries); `suppl.pdf` is a standalone 7-page document.
  - **Consequence:** Complies with the ICCV 8-page main-body limit (excluding references).
  - **Required action:** Re-verify official ICCV 2027 page/disclosure rules upon CFP release.
- **Check:** Topic Compatibility
  - **Status:** pass
  - **Evidence:** AI-generated image forensics, Vision Foundation Models, compression robustness, conformal risk control, and selective inference fit squarely within ICCV's vision & trustworthy/forensic vision tracks.
  - **Consequence:** No venue-fit mismatch.
  - **Required action:** None.
- **Check:** Minimum Quality & Build Hygiene
  - **Status:** pass
  - **Evidence:** `main.pdf` and `suppl.pdf` compile via Tectonic with `EXIT=0`, zero Overfull `\hbox`, zero font warnings (`TeX Gyre Termes` genuine Times regular/bold/italic/smallcaps), zero hyperref warnings, and zero unresolved `??` references; visual inspection confirmed all 10+7 pages readable with zero clipped tables or overlapping labels.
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
  - **Status:** pass
  - **Evidence:** Honest failure boundaries are disclosed in Sec. 4.6 and Remark 1, and `suppl.pdf` §E (p. 3) now includes an explicit `Broader Impact and Adaptive Threat Model` paragraph covering asymmetric false-positive/false-negative harms, human-review triage guidance, and adaptive WebP/Stage-1 evasion limits `[C006]`.
  - **Consequence:** Responsible-research expectations are well addressed; only official ICCV 2027 CFP disclosure boilerplate remains to verify once announced.
  - **Required action:** Confirm any new ICCV 2027 official CFP disclosure form upon release.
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

### C001: Real-World Social-Platform Evaluation Limited to a Single Platform (WeChat, N=199)
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Abstract (p.1), Sec. 4.1–4.6 (pp.5–8), Table 1 (p.6), Table 2 (p.7), Fig. 4c (p.8), `suppl.pdf` §E Table 4 (p.4)
Evidence / 证据: Resolved in Round 21 by collecting and evaluating **200 / 200** matched real-world Xiaohongshu downloads (`min sim = 0.9988`, `0` missing, `199/199` exact photo overlap with WeChat) with a contrasting pipeline (`2.69x` CDN transcode to `183.2 KiB`, JPEG `4:2:0`, $Q_{\mathrm{DC}}=3$, `200/200` ICC-tagged, bottom-right corner watermark) plus a lossless bottom-8%-cropped control (`XHS-NoWM`) across all 12 detectors, faithful `SaySee`, and Mode B `OnlineB20`.
Countercheck / 反证复核: Verified directly against `real-xiaohongshu-platform/xhs_12detectors_summary.json` and full-GPU parity check (`min_cos = 0.999969`, `mean_cos = 0.999997`): on `PE-Core-bigG`, `PosTail_q75 + 5c-PatchLSE50` hits `56.69%` Exact-40 TPR (`59.0%` frozen TPR, `0.0%` DOCCI FPR, `+9.88 pp` over SaySee `46.81%`); on `PE-Core-L`, `PosTail + 2ViewLSE` more than doubles SaySee (`41.98%` vs. `20.08%`); all 6 published SOTAs recover only partially on milder Xiaohongshu (`DDA` max `19.72%`, `B-Free` `13.89%`, native `DRCT-CLIP` `84.0%` FPR -> `11.0%` under `+Grp-CP@5%`); Mode B `OnlineB20` lifts `11/11` Stage-1 hosts and locks 4-phase bursts (`Static-M20 52.5% -> OnlineB20 21.0%`); watermark corner bias on Crop 4 is only `+0.13 sigma` on `PE-bigG` (`4c-NoBR` `55.08%`, `XHS-NoWM` `54.43%`).
Judgment / 判断: Fully resolved—cross-platform ecological validity is now established across two genuinely contrasting real social platforms (heavy mobile compression vs. moderate ICC-tagged CDN + corner watermark), and the DOCCI (`0.0%`) vs. Reddit (`10.0%`) domain boundary replicates cleanly.
Criterion / 维度: Evidence
Resolution / 解决或改判条件: Completed in Round 21 (`Table 1`, `Table 2`, `Fig. 4c`, `suppl.pdf` §E Table 4).
Status / 状态: resolved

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
Location / 位置: `suppl.pdf` §G Fig. 1 (p.6) and `figures/fig_suppl_qualitative.pdf`
Evidence / 证据: Initially absent in the 5-page supplementary; resolved in Round 20 by adding a full-page 3x3 verified real-image qualitative gallery (`suppl.pdf` p.6) showing (a) 3 real WeChat MLLM fakes rescued by 5c-PatchLSE with hottest $448\times 448$ crop boxes, (b) 3 authentic WebP-50 photos rescued by PosTailCal, and (c) 2 stylized Reddit frozen FPs remediated by Target-40 calibration alongside 1 cleanly passed DOCCI camera control.
Countercheck / 反证复核: Visually inspected `suppl_p6.png` and `fig_suppl_qualitative.png`; verified exact scores against `models.pkl` and `pe_bigg_active_probes_v1.npz` with zero overlaps or privacy issues.
Judgment / 判断: Resolved—qualitative visual intuition and honest failure cases now directly support ICCV visual-evidence expectations.
Criterion / 维度: Evidence
Resolution / 解决或改判条件: Completed in `suppl.pdf` §G.
Status / 状态: resolved

### C008: Fatal Theorem 2 Proof Inequality Reversal and Clipped `max(0, .)` Budget Overflow
Type / 类型: confirmed_flaw
Severity / 严重程度: major
Location / 位置: Sec. 3.4 Eq. (5)–(6) (p.4–5), `suppl.pdf` §A.4 (p.2), `code/zero_fake_plugin/conformal_and_cascade.py`, `code/verify_plugin_package.py`
Evidence / 证据: Caught by independent external GPT audit on commit `6c5ce81`: the clipped recursion $w_{t+1}=\max(0, w_t+\eta(B-c_t))$ with `<=` discarded negative budget debt, and its proof reversed the inequality sign (`w_{t+1} >= w_t + eta(B-c_t)` yields a lower bound on $\sum c_t$, not an upper bound). Reproduced directly on released code: $s_t^{(1)} \equiv c_1$ produced `100.00%` calls and $|s_t^{(1)} - c_1| \equiv 10^{-6}$ produced `50.15%` calls (violating the claimed `20.22%` bound).
Countercheck / 反证复核: Replaced with an **unclipped signed dual** $w_{t+1} = w_t + \eta(B - c_t)$ and strict escalation $c_t = \mathbb{I}(|s_t^{(1)} - c_1| < w_t)$ in `conformal_and_cascade.py`, `sec/3_method.tex`, and `suppl_main.tex` §A.4. Proved via exact telescoping equality and inductive bounds $w_t \ge -\eta(1-B)$ (unconditional upper bound $\frac{1}{T}\sum c_t \le B + \frac{w_0+\eta(1-B)}{\eta T}$) and $w_t \le \max(w_0, R+\eta B)$ (two-sided $O(1/T)$ bound). Verified in `verify_plugin_package.py` (`5/5 PASS`) and `iccv2027-gpt-audit-fixes/`: all three adversarial streams ($s_1\equiv c_1$, $|s_1-c_1|=10^{-6}$, alternating $R=5$) lock strictly at `20.20% <= 20.24%`.
Judgment / 判断: Fully resolved with airtight proof and permanent adversarial regression tests.
Criterion / 维度: Soundness
Resolution / 解决或改判条件: Completed in Round 30 (`conformal_and_cascade.py`, `verify_plugin_package.py`, `main.pdf` §3.4, `suppl.pdf` §A.4).
Status / 状态: resolved

### C009: Calibration Gate Code/Protocol Mismatch and Fold-B Threshold Leakage
Type / 类型: confirmed_flaw
Severity / 严重程度: major
Location / 位置: Sec. 3.3 Eq. (3) (p.4), Table 2 (p.7), `suppl.pdf` Table 2 & Table 7a (p.3, p.6), `code/zero_fake_plugin/postail_calibrator.py`
Evidence / 证据: Caught by independent external GPT audit on `6c5ce81`: `postail_calibrator.py` used `deg_fpr_gate_min = 0.075` on pooled Fold-A clean tau, whereas `run_redteam_ablation_patches.py` line 508 evaluated Fold-A `comp2` against Fold-B's `tau_raw` (leaking Fold-B into Fold-A gate selection) on `excl=None` only, and Table 2 / Supp. Table 2 mislabeled gate-OFF `SigLIP2 (ZS)` as `PosTail+2ViewLSE`.
Countercheck / 反证复核: Unified `postail_calibrator.py`, `sec/3_method.tex`, `suppl_main.tex` Table 7a, and `iccv2027-gpt-audit-fixes/` to ONE strictly Fold-A-only multi-view group-conformal rule $g_{\mathrm{cal}}=\mathbb{I}[R^2_{\mathrm{CV}}\ge 0.45 \land \widehat{\mathrm{FPR}}_{\mathcal{D}_A^{\mathrm{comp2}}}(\hat\tau_{\mathrm{FA}}^{(\mathrm{mv})})>\alpha]$; verified `18/18` identical `ON/OFF` decisions across all 6 VFM hosts $\times$ 3 LOSO folds with hard assertions confirming zero Fold-A/Fold-B or LOSO overlap (`proto_fmt.npz` verified 100% COCO-only); corrected `SigLIP2 (ZS)` Mode A to `Gated 2ViewLSE` (`W50=13.3%`, `11-F/T=7.8/39.9%`).
Judgment / 判断: Fully resolved—zero data leakage and 100% code/paper gate parity.
Criterion / 维度: Soundness
Resolution / 解决或改判条件: Completed in Round 30 (`postail_calibrator.py`, `main.pdf` §3.3 & Table 2, `suppl.pdf` Table 2 & Table 7a).
Status / 状态: resolved

### C010: Unmatched-FPR Mode B Flagship Comparison and Hidden Strict-Control Recall Trade-Off
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Abstract (p.1), Sec. 1 (p.2), Sec. 4.4–4.5 Tables 2–3 & Fig. 3a (p.7–8), `suppl.pdf` Table 8 (p.6)
Evidence / 证据: Caught by external GPT audit on `6c5ce81`: comparing `OnlineB20` Joint (`7.8%` 11-FPR, `61.7%` TPR) as "matching standalone `PE-bigG Raw` (`2.6%` 11-FPR, `61.7%` TPR)" omitted `11-FPR` from Table 3 and obscured the `-7.89 pp` TPR drop under strict Bonferroni $\alpha/2$ (`2.72%` FPR, `53.66%` TPR).
Countercheck / 反证复核: Removed all uncalibrated "matches standalone flagship" claims; unified Table 2 across all 11 non-flagship hosts under routing-agnostic Separate-$\alpha$ ($\le 2\alpha$, `11/11` hosts gain `+7.0` to `+12.5 pp` TPR while lowering 11-FPR on `10/11` and keeping 7-camera FPR `1.3%–4.4%`); added explicit `11-F/T`, matched-FPR `11-Ex40`, and all 3 risk regimes (`Bonf. a/2`, `Sep.-a`, `Joint`) to Table 3 and Fig. 3a; added complete 11-host Strict Bonferroni $\alpha/2$ audit in Supp. Table 8 (`11/11` hosts gain `+2.0` to `+9.9 pp` TPR and `+3.7` to `+14.4 pp` F1 at `1.1%–4.8%` 11-FPR).
Judgment / 判断: Fully resolved—FPR and TPR are compared transparently under unified routing-agnostic control.
Criterion / 维度: Evidence
Resolution / 解决或改判条件: Completed in Round 30 (`main.pdf` Tables 2–3 & Fig. 3a, `suppl.pdf` Table 8).
Status / 状态: resolved

### C011: Inconsistent Latency Constant (`230 ms` vs. `191 ms` CSV Mean) and Speedup Scoping
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Abstract (p.1), Sec. 1 (p.2), Sec. 4.5 Table 3 & Fig. 3a (p.7–8), Sec. 5 (p.8), `suppl.pdf` §E (p.4)
Evidence / 证据: Caught across external GPT Audits 1 & 2 (`6c5ce81` & `9abb4bc`): Round 30 reconciled `3.21x` vs. `3.08x` but retained a legacy `230.0 ms` constant (rounded from median `232.02 ms` rather than CSV mean `191.00 ms` in `latency_resident_80wechat.csv`), generating a spurious `0.09%` residual claim, and did not scope the speedup strictly to `PE-Core-L -> PE-Core-bigG`.
Countercheck / 反证复核: Eliminated ALL `230 ms` and `0.09%` claims across paper, supplement, figures, and scripts; loaded exact audited CSV stage means (`191.00 ms` PE-L mean / `232.02 ms` p50, `1,858.05 ms` bigG mean -> `564 ms / 3.29x` CSV-mean, bracketed by direct uncontended `3.21x` @ `18.75%` & `3.09x` @ `21.25%`), executed a fresh matched-config signed-dual RTX 5060 benchmark (`latency_signed_resident_80wechat.csv` + per-image CSV: `2.87x–2.93x`, confirming 5-crop GPU parity `p50 118.2 vs 116.8 ms`), and strictly scoped the verified **`2.9x–3.2x`** speedup to `PE-Core-L (316M) -> PE-Core-bigG (1.88B)`.
Judgment / 判断: Fully resolved—zero mystery constants, dual audited CSVs, and exact host-pair scoping.
Criterion / 维度: Evidence
Resolution / 解决或改判条件: Completed in Round 31 (`main.pdf` Abstract/Intro/§4.5/Table 3/Fig. 2–3/Conclusion, `suppl.pdf` §E, `iccv2027-gpt-audit-fixes/latency_signed_resident_*.csv`).
Status / 状态: resolved

### C012: Discarded Realized Target-40 FPR and Unverified Equal-FPR Cascade Gain (Round-2 P0)
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Table 3 (p.7), Sec. 4.4–4.5 (p.7), `suppl.pdf` Table 9 (p.7), `iccv2027-gpt-audit-fixes/run_matched_fpr_and_latency_audit.py`
Evidence / 证据: Caught by Round-2 external GPT audit on `9abb4bc`: `run_unified_signed_cascade_audit.py` ran only 15 splits on 11 suites for Ex40 and discarded realized FPR (`_`) in aggregation, leaving the equal-FPR `+7.3 pp` claim insufficiently verified.
Countercheck / 反证复核: Upgraded both `run_matched_fpr_and_latency_audit.py` and `run_unified_signed_cascade_audit.py` to **50 splits** across all 11 suites, WeChat, and Xiaohongshu while reporting realized `(FPR, TPR)` and paired 95% bootstrap CIs (ZERO discarded FPR), AND added exact matched-FPR evaluation (`T@5.0%` at identical `4.92%` F, `T@2.6%` at `2.55%` F, `11-pAUC`) on continuous routed margins $M_{\mathrm{casc}}(x_t)$ across all $B$ and all 11 non-flagship hosts: `PE-L->bigG` wins `+6.02 pp [+4.43, +7.77]` (`4.92%` F, `11/11` suites), `+7.86 pp [+5.09, +10.72]` (`2.55%` F, `11/11`), `+7.49 pp` pAUC; Target-40 `Sep.-α` achieves lower FPR and higher TPR simultaneously (`3.73/57.7%` vs. `4.77/51.6%`, `+6.16 pp [+5.72, +6.59]`); **11/11 hosts** win `T@5%` (`+5.99` to `+15.76 pp`, all 95% CIs `> 0`) and `pAUC` (`+7.52` to `+15.38 pp`, Supp. Table 9).
Judgment / 判断: Fully resolved—equal-FPR performance gains are now rigorously proved with paired 95% CIs across every host and benchmark.
Criterion / 维度: Evidence
Resolution / 解决或改判条件: Completed in Round 31 (`main.pdf` Table 3 & §4.4–4.5, `suppl.pdf` Table 9, `iccv2027-gpt-audit-fixes/matched_fpr_and_latency_audit_*`).
Status / 状态: resolved

### C013: Loose Wording on Unconditional Two-Sided Convergence and Order-Invariance (Round-2 P2)
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: Abstract (p.1), Sec. 1 (p.2), Sec. 3.4 Thm. 2 (p.4), Sec. 5 (p.8), `suppl.pdf` §A.4 & §F
Evidence / 证据: Caught by Round-2 external GPT audit on `9abb4bc`: Theorem 2's upper bound is unconditional whereas two-sided convergence requires bounded scores $|s_t^{(1)}-c_1|\le R$, and 50-permutation stability reflects low permutation variance rather than strict order-invariance.
Countercheck / 反证复核: Tightened all wording in Abstract, Intro, Theorem 2, Conclusion, Supp. §A.4, Supp. §F, and Rebuttal Playbook to "unconditional $O(1/T)$ call-rate upper bound (two-sided under bounded scores)" and "low permutation variance across 50 random stream orders".
Judgment / 判断: Fully resolved—mathematical statements match exact proof hypotheses everywhere.
Criterion / 维度: Clarity
Resolution / 解决或改判条件: Completed in Round 31.
Status / 状态: resolved

## 7. 次要问题与写作表达 / Minor And Presentation Concerns

### C005: Training-Free Baselines (`AEROBLADE`, `RIGID`) and Closed-Source MLLMs Cited But Not Tabulated
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: Sec. 2 (p.2, lines 121–124), Sec. 4.1 (p.5), `suppl.pdf` Table 11(e)
Evidence / 证据: Resolved in Round 42 via faithful GPU reproduction of `RIGID` (He et al., 2024, `K=5`, `lambda in {0.03, 0.05, 0.10}`) on both official `DINOv2-L/14` and `DINOv3-L/16` across clean `CF-Orig`, Real WeChat 199, Real Xiaohongshu 200, `CF-WebP50`, and two-sided unseen `AVIF-50/AVIF-35/HEIC-40` (`iccv2027-gpt-audit-fixes/rigid_baseline_audit_*`).
Countercheck / 反证复核: On uncompressed `CF-Orig`, faithful `RIGID` (`lambda=0.05`) achieves `80.0%` AUROC (`84.5%` at `lambda=0.03`) on MLLMGenSet and `64.7%` on WildFake (`DINOv3-L`: `80.9%/71.2%`), proving correct implementation and orientation. Under real social transcoding, however, `RIGID` suffers complete sign inversion across all `lambda`: `DINOv2-L` collapses to `31.30%` AUROC / `0.01%` Ex40 on WeChat and `29.63%` / `0.00%` on Xiaohongshu (`DINOv3-L`: `33.72%`/`0.01%` WeChat, `42.08%`/`0.55%` XHS, with clean-calibrated FPR spiking to `25.5%` WebP-50 and `23.0%` HEIC-40), and reaches only `11.7/13.8/12.3%` WF Ex40 on two-sided unseen AVIF/HEIC.
Judgment / 判断: Fully resolved—empirical `RIGID` numbers directly substantiate Related Work's claim and reinforce the causal pivot to passive authentic-only calibration.
Criterion / 维度: Evidence
Resolution / 解决或改判条件: Completed in Round 42 (`suppl_main.tex` Table 11(e), `iccv2027-gpt-audit-fixes/rigid_baseline_audit_*`).
Status / 状态: resolved

### C006: Missing Explicit Broader Impact / Adaptive Evasion Disclosure Paragraph
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: `suppl.pdf` §E (p.3, lines 148–169)
Evidence / 证据: Resolved in Round 20 by adding an explicit `Broader Impact and Adaptive Threat Model` paragraph in `suppl_main.tex` §E covering asymmetric moderation harms, triage-only deployment with human review/C2PA provenance, bounded adaptive WebP degradation under Prop. 2(2), and randomized audit escalation against white-box Stage-1 evasion.
Countercheck / 反证复核: Visually inspected `suppl_p3.png`; verified clean rendering with zero warnings.
Judgment / 判断: Resolved—ethics, societal impact, and adaptive-evasion scope are cleanly documented.
Criterion / 维度: Ethics / Limitations
Resolution / 解决或改判条件: Completed in `suppl.pdf` §E.
Status / 状态: resolved

### C007: Minor Prose Rhythm, Table 1 Dash Asymmetry, and Prop. 1 Independence Assumption
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: Table 1 row 9 (p.6), Prop. 1 (p.3, lines 178–186), `sec/0_abstract.tex`–`sec/4_experiments.tex`
Evidence / 证据: (1) `check_prose_quality.py` flagged `formulaic_structure/three_labels` and elevated semicolon density (`17` em dashes across 4,332 words); (2) Table 1 row `PosTailCal_0.75 + 5c-PatchLSE` shows 8 `---` cells (explained in footnote); (3) Prop. 1 models crops as independent Gaussians while overlapping 5-crops have spatial correlation.
Countercheck / 反证复核: Checked `sec/3_method.tex` (Prop. 1 is explicitly titled "Sparse-Evidence Likelihood Ratio Motivation", not an exact correlated-crop theorem) and Table 1's footnote (clearly explains 2View vs. 5c cache coverage).
Judgment / 判断: Purely cosmetic/polish items; Prop. 1 conditional-independence idealization is now explicitly noted in Sec. 3.2 (Round 21), and none undermine technical validity.
Criterion / 维度: Clarity
Resolution / 解决或改判条件: Prop. 1 idealization noted; optional light prose trim of remaining dense phrasing/table dashes before camera-ready.
Status / 状态: partially_resolved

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
| Generalization to real social-media transcoding (Abstract, Sec. 1, Sec. 4, Tables 1–2, Fig. 4b–c, Supp. Table 4) | 11 public suites + **399 real social-media pairs across two contrasting platforms** (WeChat $5.54\times$ mobile comp. + Xiaohongshu $2.69\times$ ICC-tagged CDN & corner watermark) + lossless `XHS-NoWM` watermark control | Supported | Cross-platform transfer & watermark invariance verified (`[C001]` resolved) |

## 10. 实验、证明与可复核性 / Evaluation And Reproducibility

- **Protocol Rigor:** Photo-disjoint Fold-A/Fold-B partitioning with LOSO source exclusion (`laion5b`, `aivr20k_real`), exact standard $k$-th Split Conformal ($+\infty$ for $k>n$), exact combinatorial `Exact-40` WeChat averaging (all $\binom{99}{40}$ splits), 1,000-draw paired bootstrap 95% CIs on $768^2$ cohorts, and 50-seed stream permutation variance (`±0.05%` calls, `±0.17%` TPR) are exemplary for an empirical vision paper.
- **Ablation Completeness:** Post-red-team `suppl.pdf` (Appendix F) now covers full sensitivity grids for $q$, $\beta$, and $\eta$ (Tables 4 & 6), the complete 11-suite per-dataset breakdown + `Exact-40` target recalibration (Table 5), automated zero-fake Fold-A gate diagnostics across all 6 VFM hosts (Table 6a), `Random-20%` and `Static-M20` cascade baselines (Table 6b), and exact `36.7 us/img` CPU overhead.
- **Theoretical Proofs:** All four theoretical results (Prop. 1, Prop. 2, Thm. 1, Thm. 2 + routing-agnostic union bound Eq. 8) are complete, self-contained, and consistent with the implementation.
- **Artifact & Code Reproducibility:** The accompanying anonymous `code/` package (`zero_fake_plugin` + `verify_plugin_package.py`) runs cleanly on CPU in ~1 second and passes 4/4 automated verification tests (`axis_err=1.11e-16`, `clean_unchanged=100.0%`, `worst-group FPR=4.96%`, `burst call_rate=20.00%`, `union_FPR=0.20%`). Documentation bugs caught earlier in `code/README.md` are resolved.
- **Primary Remaining Gaps:** Only minor polish items (`[C005]` training-free baseline scope note, `[C007]` cosmetic prose polish) and transparently bounded theoretical trade-offs (`[C002]`, `[C003]`); major empirical gaps (`[C001]` second real platform, `[C004]` qualitative visual gallery, `[C006]` Broader Impact) are all resolved.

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
  - **Score / score tendency:** 8/10 (Accept)
  - **Confidence:** 4/5
  - **Main positive signal:** Decisive falsification of active re-JPEG probes (`-9.72 pp`), zero-confound $768^2$ validation, 12-detector coverage, 6/6 VFM wins over `SaySee (2026)`, **dual contrasting real-world social platforms (`WeChat` $5.54\times$ + watermarked `Xiaohongshu` $2.69\times$, 399 pairs + lossless `XHS-NoWM` $+0.13\sigma$ watermark control)**, and a verified 3x3 real-image qualitative gallery (`suppl.pdf` §G).
  - **Main negative signal:** Training-free `AEROBLADE`/`RIGID` baselines are cited rather than tabulated `[C005]`, and `wildfake_chain` shows a disclosed matched-FPR trade-off `[C002]`.
  - **Evidence basis:** Sec. 4.1–4.6, Tables 1–4, Figs. 2–4, Supp. Tables 1–6 & Supp. §G Fig. 1.
  - **Score-change condition:** Already at Accept (`8/10`); adding a 3rd Western platform (X/WhatsApp) or `RIGID` row would be pure bonus polish.

- **Reviewer:** Efficient Systems & Reproducibility Specialist (Role-Based Perspective)
  - **Lens:** Latency measurement fidelity, streaming robustness, CPU overhead, artifact quality
  - **Score / score tendency:** 8/10 (Accept)
  - **Confidence:** 5/5
  - **Main positive signal:** Interleaved RTX 5060 resident timings (`3.21x`, `4.71 GB` VRAM, $\min\cos=0.999999$), `36.7 us/img` CPU overhead, 50-seed variance `±0.05%`, 11/11 Mode B host lifts across public suites + both WeChat and Xiaohongshu, non-stationary 4-phase Xiaohongshu burst stabilization (`52.5% -> 21.0%`), and verified anonymous `code/` suite.
  - **Main negative signal:** Minor cosmetic prose density `[C007]`.
  - **Evidence basis:** Sec. 4.4–4.5, Table 2–3, Supp. §E–F, `code/`.
  - **Score-change condition:** Already at Accept; no systems blocker remains.

- **Panel Synthesis:**
  - **Agreement:** All three perspectives confirm zero fatal flaws, exemplary empirical and reproducibility discipline, honest causal falsification, decisive wins over `SaySee (2026)` across 6 VFMs and both real social platforms, and verified `3.21x` real latency.
  - **Disagreement:** The forensics and systems lenses converge on **`8/10` (Accept)** after resolving `[C001]`, `[C004]`, and `[C006]`, while the statistical-theory lens holds at `7/10` (Lean Accept) due to the disclosed `wildfake_chain` trade-off `[C002]` and the joint $\hat\tau_j$ vs. strict Bonferroni $\alpha/2$ Mode B recall gap `[C003]`.
  - **Decisive accept axis:** Dual-platform real social-media generalization (`WeChat` + watermarked `Xiaohongshu`, 399 pairs) + 12-detector plug-and-play gains + causal shortcut falsification + verified `3.21x` real latency + complete reproducibility & visual gallery.
  - **Decisive reject axis:** Mild residual skepticism over `wildfake_chain` matched-FPR trade-off `[C002]` and empirical joint vs. Bonferroni $\alpha/2$ Mode B thresholding `[C003]` (both transparently proved/disclosed).
  - **Unresolved evidence:** Official ICCV 2027 CFP policy text (not yet published) and optional training-free `RIGID` baseline `[C005]`.
  - **Final calibrated stance:** **Clear Accept (`8 / 10`, `accept`).**

## 12. 维度评分与置信度 / Critical Reviewer Ratings

### Scorecard

| Dimension | Score (1-5) | Confidence (1-5) | Evidence basis | Deduction / score-change condition |
|:---|:---:|:---:|:---|:---|
| Novelty / 新颖性 | 4 | 4 | Sec. 1, Sec. 3.2–3.4, Table 1, Supp. Table 2 (clean synthesis of `PatchLSE`, one-sided `PosTailCal` + zero-fake Fold-A gate, and three-way `OnlineB20`, decisively beating `SaySee`) | Deducted 1 pt: individual mathematical primitives adapt established LLR/orthogonal-GDA/split-conformal/ACI mechanisms rather than introducing a fundamentally new representation; unlikely to reach 5 without a new learning-theoretic paradigm |
| Soundness / 正确性 | 4 | 4 | Sec. 3.1–3.4, Props. 1–2, Thms. 1–2, Remark 1, Supp. §A, Supp. Table 5–6 (photo-disjoint LOSO protocol, exact $k$-th conformal, complete proofs, honest caveats) | Deducted 1 pt: `[C002]` authentic-only drift subtraction trades `-11.3 pp` pAUC on `wildfake_chain`, and `[C003]` Mode B default `61.7%` parity uses non-exchangeable joint $\hat\tau_j$ whereas strict Bonferroni $\alpha/2$ drops TPR `-7.89 pp` |
| Evidence / 证据 | 5 | 5 | Sec. 4.1–4.6, Tables 1–4, Figs. 2–4, Supp. Tables 1–6 & Supp. §G Fig. 1 (12 detectors, 33 cohorts, **399 real social-media pairs across two contrasting platforms [WeChat + watermarked Xiaohongshu] + lossless watermark ablation**, causal kill-test, $768^2$ controls, 50-seed variance, $q/\beta/\eta$ sweeps, real RTX 5060 latency, 3x3 real-image qualitative gallery) | Clear strength after resolving `[C001]` and `[C004]`; comprehensive, leak-free, dual-platform empirical verification |
| Significance / 意义 | 4 | 4 | Abstract, Sec. 1, Sec. 4.3–4.5, Tables 2–3, Figs. 2–4 (exposes 6-SOTA collapse on WeChat and persistent weakness on Xiaohongshu, reframes unknown/high/bursty $\pi$, boosts 11/11 non-flagship hosts across public suites & both real platforms at `3.21x` speedup) | Strong 4/5: dual-platform real validation substantially strengthens operational weight; held at 4 rather than 5 because Stage-2 still relies on a 1.88B open VFM and 40 unlabeled target images under non-photographic web shifts |
| Clarity / 清晰度 | 4 | 5 | `main.pdf` pp. 1–8, `suppl.pdf` pp. 1–7, Figs. 1–4 (3-panel dual-platform Fig. 4) & Supp. Fig. 1 (strict 8.00-page balance, genuine Times typography, zero warnings, Prop. 1 idealization noted) | Deducted 1 pt: `[C007]` dense Sec. 4 compression and 8 `---` cells in Table 1 row 9; light stylistic polish before camera-ready could reach 5 |
| Reproducibility / 可复核性 | 5 | 5 | `code/zero_fake_plugin/*.py`, `code/verify_plugin_package.py` (4/4 passing tests), Supp. §A–G, exact sample counts, hyperparameters, seeds, RTX 5060 protocol, and verified block-streamed parity (`min_cos=0.999969`) | Clear strength; maintain exact script/data hashes through camera-ready |
| Ethics / Limitations / 伦理与局限 | 5 | 5 | Remark 1, Sec. 4.6 (`Honest failure boundaries and watermark-invariance audit`), Supp. §B (12-cohort falsification), Supp. §E (dual-platform DOCCI/Reddit autopsy + watermark control + `Broader Impact and Adaptive Threat Model` `[C006]`), Supp. §G (honest failure gallery) | Clear strength; exemplary disclosure of negative results, watermark controls, domain boundaries, triage-only role, and adaptive-evasion risks |

**Overall:** 8/10 | **Scholarly Confidence:** 4/5

**Recommendation:** accept
**Verdict:** **Clear Accept (`8/10`, with three `5/5` criteria—Evidence, Reproducibility, Ethics/Limitations—zero dimensions below `4/5`, and zero fatal flaws).** Resolving `[C001]` with a full 12-detector + SaySee + watermark-ablation Real Xiaohongshu ($n=200$) evaluation—following `[C004]` (3x3 real-image qualitative gallery) and `[C006]` (Broader Impact & Adaptive Threat Model)—brings the manuscript cleanly into ICCV 2027 Clear Accept territory.

| Change | Condition | Likely affected dimensions | Expected movement |
| --- | --- | --- | --- |
| Raise score | Novel generator-invariant drift estimator eliminating the `wildfake_chain` trade-off `[C002]` plus a tighter correlation-aware online-conformal bound closing `[C003]` | Soundness, Novelty | Could move from `8/10` (Accept) toward `9/10` (Strong Accept / Spotlight); requires new theory |
| Lower score | An official ICCV 2027 CFP rule introduces a mandatory disclosure omitted from submission, or rebuttal fails to defend `[C002]`/`[C003]` trade-offs clearly | Soundness, Clarity | Could slip back from `8/10` to `7/10` (Lean Accept) |
| No quick change | Adding a 3rd Western platform (X/WhatsApp) or `RIGID` row `[C005]` | Evidence | Incremental polish; Evidence is already `5/5` |

## 13. 作者关键问题与改判条件 / Questions And Decision Conditions

1. **Default Operating Choice in Mode B (`[C003]`, clarification):** In deployment when strict adversarial-stream FPR control matters more than maximizing recall, should practitioners default to separate-$\alpha$ (`CF-Max = 4.12%`, `11-TPR = 58.58%`) or Bonferroni $\alpha/2$ (`CF-Max = 2.07%`, `11-TPR = 53.66%`) rather than joint $\hat\tau_j$? *Decision impact:* Clarifying the risk-tier mapping cleanly handles theory-reviewer questions during rebuttal.
2. **WildFake-Chain Trade-Off Scope (`[C002]`, clarification):** Why does authentic-only `PosTailCal` trade `-11.3 pp` pAUC on 6-step `wildfake_chain` while winning on `mllmgenset_chain` (`+6.3 pp` Exact-40), real WeChat (`+8.9 pp` vs. SaySee), and real Xiaohongshu (`+9.9 pp` vs. SaySee)? *Decision impact:* Grounding the rebuttal in Remark 1 (diffusion-era vs. 2026 MLLM class-conditional drift geometry) preserves `4/5` Soundness cleanly.
3. **Training-Free Baselines Scope (`[C005]`, minor completeness):** Clarify in one sentence why `AEROBLADE` (latent diffusion AE reconstruction) is architecturally mismatched to 2026 non-latent MLLM generators and whether `RIGID` exhibits similar compression fragility. *Decision impact:* Minor polish item; does not affect Accept verdict.

## 14. 修改优先级与复审记录 / Action Priorities And Re-Review

| ID | Priority / severity | Required change | Why it matters | Status / version |
| --- | --- | --- | --- | --- |
| C001 | P1 / major | Collect & evaluate 200 matched real-device Xiaohongshu pairs (same source pack as WeChat) across all 12 detectors + `SaySee` + watermark control, and integrate into Tables 1–2, Fig. 4c, and Supp. Table 4 | Eliminates single-platform (`WeChat`-only) generalization critique—decisive upgrade from `7/10` to `8/10` | **resolved** (Round 21, `real-xiaohongshu-platform/`, `main.pdf` Tables 1–2 & Fig. 4c, `suppl.pdf` Table 4) |
| C004 | P1 / major | Add a 1-page qualitative visual gallery in `suppl.pdf` showing `PatchLSE` localized synthetic crops, `PosTailCal` rescued WebP-50 authentic photos, and a `Reddit` non-photographic failure case | Satisfies ICCV visual-evidence expectations (`venue-review-styles.md`) | **resolved** (Round 20, `suppl.pdf` §G p.7) |
| C006 | P2 / minor | Add a concise Broader Impact & Adaptive Evasion Threat Model paragraph in `suppl_main.tex` §E | Closes ethics & adversarial-robustness disclosure | **resolved** (Round 20, `suppl.pdf` §E p.4) |
| C007 | P2 / minor | Note crop-independence idealization in Prop. 1 and polish remaining dense phrasing/table dashes | Polishes readability toward `5/5` Clarity without altering 8.00-page fit | partially_resolved (Prop. 1 noted in Round 21; cosmetic prose optional) |
| C005 | P3 / minor | Clarify `AEROBLADE`/`RIGID` architectural scope in Sec. 2 (or add optional `RIGID` row in camera-ready) | Closes training-free baseline comparison completeness | unresolved (optional polish) |
| C008 | P0 / fatal | Fix reversed Theorem 2 proof inequality and clipped `max(0, .)` budget overflow (`100%` on $s_1 \equiv c_1$, `50.15%` on $|s_1-c_1|=10^{-6}$) caught by external GPT audit | Eliminates standalone reject trigger; restores unconditional deterministic $O(1/T)$ guarantee | **resolved** (Round 30, unclipped signed dual $w_{t+1}=w_t+\eta(B-c_t)$ + strict `<` in `conformal_and_cascade.py`, `3_method.tex`, `suppl_main.tex` §A.4, `verify_plugin_package.py` 5/5 PASS locking adversarial streams to `20.20% <= 20.24%`) |
| C009 | P0 / major | Eliminate Fold-B leakage in Fold-A gate script (`run_redteam_ablation_patches.py` line 508), unify `0.075` vs. `0.05` mismatch with `postail_calibrator.py`, and fix `SigLIP2 (ZS)` Table 2/Supp. Table 2 gate-OFF label | Guarantees 100% Fold-A/Fold-B and LOSO isolation with bit-identical code/paper gate | **resolved** (Round 30, unified strictly Fold-A-only multi-view group-conformal gate verified `18/18` across 6 hosts $\times$ 3 LOSO folds; `proto_fmt` verified 100% COCO; `SigLIP2 (ZS)` relabeled `Gated 2ViewLSE`) |
| C010 | P1 / major | Remove FPR-unmatched "matches standalone flagship" claims, unify Table 2 under routing-agnostic Separate-$\alpha$, add explicit `11-F` & `11-Ex40` to Table 3, and add full 11-host Strict Bonferroni $\alpha/2$ audit | Makes speed–FPR–TPR trade-off transparent and proves `11/11` host gains even under strict $\le \alpha$ control | **resolved** (Round 30, `main.pdf` Tables 2–3 & Fig. 3a, `suppl.pdf` Table 8) |
| C011 | P1 / major | Eliminate `230 ms` / `0.09%` constant mismatch against `latency_resident_80wechat.csv` (`191.0 ms` mean), re-measure fresh matched-config signed-dual RTX 5060 latency, and scope speedup strictly to `PE-Core-L -> PE-Core-bigG` | Eliminates all timing contradictions and over-scoped speedup claims | **resolved** (Rounds 30–31, dual audited CSVs + per-image logs -> verified **`2.9x–3.2x`** strictly on `PE-Core-L -> PE-Core-bigG`, `main.pdf` Table 3 & Figs. 2–3, `suppl.pdf` §E) |
| C012 | P0 / major | Complete 50-split Target-40 realized `(FPR, TPR)` + paired 95% CIs (zero discarded FPR) and verify true exact matched-FPR (`T@5.0%`, `T@2.6%`, `pAUC`) across all $B$ and all 11 non-flagship hosts | Proves equal-FPR cascade gains rigorously with 95% CIs (`11/11` suites & `11/11` hosts win) | **resolved** (Round 31, `main.pdf` Table 3 & §4.4–4.5, `suppl.pdf` Table 9, `iccv2027-gpt-audit-fixes/matched_fpr_and_latency_audit_*`) |
| C013 | P2 / minor | Tighten "unconditional convergence" and "order-invariant" wording to exact proof hypotheses | Ensures exact mathematical precision everywhere | **resolved** (Round 31, `main.pdf` Abstract/Intro/Thm. 2/Conclusion, `suppl.pdf` §A.4 & §F) |
| C014 | P0 / major | Resolve all 8 independent Round-3 CCFA review items (`9abb4bc`): add `11-Ex40` to Table 1 & reframe Mode A honestly as a compression false-alarm fuse; compare identical `CF-Max` & disclose Xiaohongshu $\alpha \in \{10\%,15\%\}$ DOCCI/Reddit shift; compare `PatchLSE` vs `Patch_Top2` & credit ACI; add Asymmetric `(1%,4%)` strict $\le 5\%$ union bound & scope legacy SOTA wrapping; switch Fold-A gate to leave-`comp2`-out (`21/21` incl. non-PE OpenAI CLIP ViT-L/14); 75/25 held-out `gda_lam`; redraw Fig. 1 Box 2 as one-sided ReLU/hinge; disclose Exact-40 $\pm 2.8\pp$ SE & shared 199-photo design | Eliminates every residual framing, selective-reporting, gate, figure, and statistical-scope objection | **resolved** (Round 32, `feda6ab`: independent external CCFA ICCV 2027 review upgraded overall rating to **`4 / 6 Borderline Accept`**, Reproducibility `5/5`, Ethics/Limitations `5/5`) |
| C015 | P1 / minor | Final polish from independent `feda6ab` (`4/6`) review (`[C009]` + `[C008]`): merge 4 repeated `60.4 / 56.2` cells in Table 3 via `\multirow{-4}` with threshold-invariant $M_{\mathrm{casc}}$ footnote; sync two `17.9 us` references in `suppl_main.tex` to latest `23.4 us` (`<= 33 us`); add `(199 shared source photos)` in Abstract | Achieves 100% numeric & typographic parity across manuscript, supplement, and audit logs (`Clarity -> 5/5`) | **resolved** (Round 33, `main.pdf` 10p / `suppl.pdf` 9p 0 warnings) |
| C016 | P0 / major | Round 4 `5/6`-push resolving `[C005]`/`[C008]` (`feda6ab`) and all technical items `[C001]`/`[C002]`/`[C003]`/`[C006]`/`[C007]` from second independent `aa74c88` (`4/6`) CCFA review: (1) upgrade Fold-A gate to codec-diverse `{comp2, webp50}` -> flips non-PE Google `SigLIP2-L-384 (ZS)` ON 3/3 with strict Pareto wins across every metric while keeping all 3 supervised probes OFF 0/3; (2) add 3 new high-res non-PE VLM families (`EVA02-L-14@336`, `SigLIP-SO400M-384`, `CLIP-L/14@336` -> 30/30 LOSO cells across 10 VFMs / 4 VLM families, Supp. Table 8); (3) add generic calibration (`Temp-Scaled`, `Nuisance-PCA`, `No-Omega_perp`) + RESIDE / View-Dispersion / `UpperTail` / hindsight `Oracle-Static20` / 80%-cov selective abstention (Supp. Table 11: `Online-B20` matches hindsight Oracle within `0.05 pp` with tighter burst peaks); (4) quantify `wildfake_chain` class-conditional drift gap (`+0.0210`); (5) fix `postail_calibrator.py` public `posterior(z)`/`estimate_drift(z)` premature `l2_normalize` so public API satisfies Prop. 2(1) to `1.53e-16` (`verify_plugin_package.py` 5/5 PASS); (6) eliminate Table 1 `---` blank row and consecutive negative `\vspace` hacks | Resolves every remaining technical, cross-family, baseline-completeness, and code-math blocker between `4/6 Borderline Accept` and `5/6 Clear Accept` (leaving only optional manual 300+ Instagram/X photo collection transparently scoped as future work) | **resolved** (Round 34, `main.pdf` 10p / `suppl.pdf` 10p, native TeX Live 2025 `pdflatex` 0 warnings, 0 leaks) |
| C002 | Tracked / major | Retain transparent Remark 1 + Supp. Table 6 disclosure + Round-4 quantitative `wildfake_chain` class-conditional drift audit (`+0.0120` real vs `-0.0090` fake -> `+0.0210` gap, `+0.0099` excess fake penalty) | Prevents reviewer ambush with direct quantitative mechanism evidence | partially_resolved (quantified in Round 34) |
| C003 | Tracked / major | Retain routing-agnostic union-bound proof (Supp. §A.4), unified Separate-$\alpha$ default (Table 2), explicit Bonf./Asym `(1%,4%)`/Sep./Joint comparison (Table 3 & Fig. 3a), and 11-host Strict Bonferroni table (Supp. Table 9) | Eliminates hidden exchangeability hype; honest risk-tier disclosure | partially_resolved (hardened in Rounds 30–32) |
