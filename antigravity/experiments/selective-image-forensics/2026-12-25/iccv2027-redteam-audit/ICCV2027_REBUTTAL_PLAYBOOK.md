# ICCV 2027 Rebuttal Bulletproof Q&A Playbook

Ready-to-adapt OpenReview rebuttal responses for the six highest-probability reviewer questions on our ICCV 2027 submission (*Zero-Fake Tail Calibration, Sparse Patch Pooling, and Online Budget-Locked Escalation for Unknown-Prevalence AI-Image Forensics*). Every number below is verified directly against `main.pdf`, `suppl.pdf`, and our `2026-12-25/` JSON logs.

---

## Q1. `wildfake_chain` Matched-FPR Trade-Off vs. Uncalibrated Raw (`[C002]`)

**Typical Reviewer Critique:**
> *"In Supp. Table 5, on `wildfake_chain` `PosTailCal + 2ViewLSE` drops pAUC from 95.6% to 84.2% (and Exact-40 TPR from 96.2% to 87.1%), making the 11-suite Exact-40 average slightly lower than Raw (66.24% vs. 67.05%). Doesn't that weaken the case for `PosTailCal`?"*

**Ready-to-Use Response:**
> We appreciate the reviewer highlighting this exact trade-off, which we deliberately disclose in Remark 1, Sec. 4.6, and Supp. Table 5 rather than hiding behind aggregate averages. Three facts clarify why `PosTailCal` is operationally indispensable:
> 1. **Matched-FPR (`Exact-40`) assumes oracle target calibration on every shift, which fails under unseen compression.** Without `PosTailCal`, frozen `Raw + Grp-CP` suffers **21.0% WebP-50 FPR** at $\alpha=5\%$, exploding to **35.8%** ($\alpha=10\%$) and **52.5%** ($\alpha=15\%$) when operators raise sensitivity under high fake prevalence (Fig. 2a), cutting balanced WebP-50 F1@50% from **93.1% to 88.9%** (and $\pi=5\%$ PPV from 51.6% to 19.5%). `PosTailCal` holds WebP-50 FPR to **2.75%–3.00%** at $\alpha=5\%$ and remains calibrated across all three $\alpha$ tiers.
> 2. **The trade-off is isolated to one legacy 6-step diffusion chain (`wildfake_chain`), whereas `PosTailCal + PatchLSE` wins on modern 2026 chains and both real platforms.** Across the 7 camera/chain suites under frozen thresholds, `Ours + 2ViewLSE` maintains strict calibration (**3.77% $\le$ 5% FPR**) while beating Raw recall (**70.66%** vs. 69.04%). Even under oracle `Exact-40` matching, our plugin beats Raw on `mllmgenset_chain` (**62.4%** vs. 56.1%), `mllml_clean` (**51.7%** vs. 49.1%), Real Mobile WeChat (**51.81%** vs. 48.93%), and Real Xiaohongshu (**56.69%** vs. 56.42%, and **+9.88 pp** over SaySee's 46.81%).
> 3. **Mechanism (Remark 1):** Under extreme 6-step diffusion chains (`wildfake_chain`), synthetic diffusion artifacts also produce large positive $b(z)$, so authentic-only drift subtraction partially dampens fake scores alongside real ones. Developing generator-invariant drift estimators without synthetic supervision is an exciting open direction, but for practical moderation where authentic WebP/social-media false alarms are unacceptable, trading local recall on one legacy chain for an **18 pp** WebP-50 FPR reduction (and **37.5 pp** at $\alpha=15\%$) is a decisive operational win.

---

## Q2. Mode B Non-Exchangeability of Adaptive $w_t$, Unclipped Signed Budget Proof, and Strict Bonferroni Bound (`[C003]`, `[C008]`)

**Typical Reviewer Critique:**
> *"Because $w_t$ adapts online from past frames, the joint Fold-B threshold $\hat\tau_j$ breaks split-conformal exchangeability (Thm. 1), and enforcing the strict routing-agnostic Bonferroni $\alpha/2$ bound drops 11-suite TPR. Also, can adversarial inputs pinned right at $c_1$ overflow the escalation budget?"*

**Ready-to-Use Response:**
> Thank you for the careful theoretical scrutiny. Both issues are resolved rigorously in our method, proofs, and code package:
> 1. **Unconditional $O(1/T)$ budget upper bound (two-sided under bounded scores) even on adversarial boundary streams (Thm. 2, Supp. §A.4):** Our controller uses an **unclipped signed dual variable** $w_{t+1} = w_t + \eta(B - c_t)$ with **strict** escalation $c_t = \mathbb{I}(|s_t^{(1)} - c_1| < w_t)$. Whenever $w_t \le 0$ (budget-debt cooldown), $c_t = 0$ is guaranteed even if $s_t^{(1)} \equiv c_1$ identically, giving the exact telescoping equality $\frac{1}{T}\sum c_t - B = (w_0 - w_{T+1})/(\eta T)$ and inductive lower bound $w_t \ge -\eta(1-B)$, proving the **unconditional** deterministic upper bound $\frac{1}{T}\sum c_t \le B + \frac{w_0 + \eta(1-B)}{\eta T}$ for *any* adversarial stream (plus two-sided $O(1/T)$ convergence under bounded scores $|s_t^{(1)} - c_1| \le R$). Automated adversarial regression tests in `verify_plugin_package.py` confirm exact boundary ($s_t^{(1)} \equiv c_1$) and near-boundary ($|s_t^{(1)} - c_1| \equiv 10^{-6}$) streams stay locked at **20.20% $\le$ 20.24%** (unlike clipped $\max(0,\cdot)$ controllers which overflow to 100% / 50.15%).
> 2. **Exact Equal-FPR Proof + Three Transparent Risk Regimes (Tables 2–3, Supp. Tables 8–9):**
>    - **True Equal-FPR & 50-Split Target-40 Proof (ZERO discarded FPR):** On continuous routed margins $M_{\mathrm{casc}}(x_t)$ at *identical* empirical test FPR (`4.92%` and `2.55%`), `Online-B20` lifts `PE-Core-L` by **`+6.02 pp [+4.43, +7.77]`** at `4.92%` F (`54.4% -> 60.4%`, **11/11 suites win**), **`+7.86 pp [+5.09, +10.72]`** at `2.55%` F (`48.2% -> 56.1%`, **11/11 win**), and **`+7.49 pp` `11-pAUC`** (`48.7% -> 56.2%`, beating `SaySee-B20` by `+2.6 pp` and `+18.5 pp` on Xiaohongshu), and lifts **all 11/11 non-flagship hosts** by **`+5.99` to `+15.76 pp`** `T@5%` (every 95% CI strictly $>0$) and **`+7.52` to `+15.38 pp`** `pAUC` (Supp. Table 9b). On 50-split Target-40 with realized FPR always reported, `Sep.-α` achieves *simultaneously lower FPR and higher TPR* than `PE-L` on all three benchmarks (`3.73/57.7%` vs. `4.77/51.6%`, `+6.16 pp [+5.72, +6.59]`; `Wx +10.48 pp`; `XHS +7.02 pp`; `CalMargin 4.67/58.8% [+7.24 pp]`, Supp. Table 9a).
>    - **Strict distribution-free regime (`Bonferroni` $\alpha/2$, $\mathbb{P}(\mathrm{FP}_t) \le \alpha$ for any adaptive $w_t$):** Caps 11-suite FPR at **1.1%–4.8% $\le 5\%$** on **all 11/11** non-flagship hosts while still lifting **11/11 hosts** (`+2.0` to `+9.9 pp` TPR, `+3.7` to `+14.4 pp` F1; on `PE-L -> PE-bigG`: `2.7%` 11-FPR matching `Pure bigG Raw`'s `2.6%`, `CF-Max = 2.02%`, `53.6%` TPR at **`2.9x–3.2x`** verified speedup).
>    - **Unified modular regime (`Separate` $\alpha$, $\le 2\alpha$, default in Table 2 across all 11 hosts):** Lifts **11/11 hosts** by **`+7.0` to `+12.5 pp`** 11-TPR (`+6.9` to `+17.3 pp` F1) while *lowering* 11-suite FPR on **10/11 hosts** and keeping 7-camera-suite FPR `1.3%–4.4% <= 5%` on all 11/11 hosts (`PE-L -> PE-bigG`: `5.2%` 11-FPR, `3.00%` 7-Cam FPR, `CF-Max = 4.07% <= 5%`, `58.6%` 11-TPR).
>    - **Empirical paired regime (`Joint` $\hat\tau_j$, reference row in Table 3):** Reaches `61.6%` 11-TPR at `20.1%` calls by trading higher 11-FPR (`7.8%`, `4.02%` on 7 camera suites) without a routing-agnostic $\le \alpha$ bound, and is explicitly labeled empirical.

---

## Q3. Algorithmic Novelty ("Isn't This Just Combining Known Statistical Primitives?")

**Typical Reviewer Critique:**
> *"LogSumExp pooling, orthogonal GDA format projection, split conformal prediction, and ACI-style updates are individually known. What is genuinely novel here?"*

**Ready-to-Use Response:**
> Rather than claiming a new deep architecture, our contribution is a **causally vetted, zero-fake statistical system** whose value lies in four non-trivial findings and design departures from prior art:
> 1. **Causal falsification before method design (Sec. 4.6, Supp. Table 1):** Instead of shipping an initially appealing active JPEG-50 re-compression probe (which reached 85.6% AUROC on WeChat), we audited archive headers, ran a 12-cohort $2\times 2$ pre-history kill-test, and proved it flips to **-9.72 pp pAUC harm** on native-JPEG Reddit photos.
> 2. **Diagnosing and fixing bidirectional over-correction in SaySee (2026):** SaySee symmetrically subtracts discrete 35-format offsets, violating $\alpha$ on rescaled counterfactuals (`7.0%/14.8%/17.8%` across $\alpha \in \{5\%, 10\%, 15\%\}$) and degrading AUROC on 6/6 hosts. Our **one-sided clean-tail clamping (`PosTailCal`) + strictly Fold-A-only multi-view drift gate** preserves clean photos identically (Prop. 2), automatically turns off on already compression-robust probes and SigLIP2 across all 18 (6 hosts $\times$ 3 LOSO) cells with zero Fold-B leakage (Supp. Table 6a), and beats SaySee on **6/6 VFM hosts** (`+4.6` to `+17.4 pp`) plus both real platforms (`+8.9 pp` WeChat, `+9.9 pp` Xiaohongshu; `+21.9 pp` on `PE-L` Xiaohongshu).
> 3. **Label-free three-way unclipped escalation vs. label-dependent ACI:** Standard ACI (Gibbs & Candes, 2021) requires observing ground-truth error labels $y_t$ after every step—impossible in real-time social-media moderation. Our controller adapts the recursion to the **observed label-free binary call indicator** $c_t \in \{0,1\}$ with an unclipped signed dual update $w_{t+1}=w_t+\eta(B-c_t)$ inside a **three-way gate** (`Fast-Real`, `Fast-Fake`, `Gray-Zone`) that directly intercepts 16.8%–34.0% obvious fakes at Stage-1 during high-$\pi$ surges, preventing static-margin budget blow-ups (`42.5%–56.1%` -> `20.6%`) with an unconditional deterministic $O(1/T)$ call-rate upper bound (two-sided under bounded scores, Thm. 2) and $\le 33\,\mu$s/img CPU overhead.
> 4. **Broad empirical generality:** Across 12 heterogeneous hosts (including 6 published 2024–2025 SOTAs), 33 cohorts, and 399 real image pairs across two contrasting platforms, Mode B improves **11/11** non-flagship hosts on public suites, WeChat, and Xiaohongshu simultaneously.

---

## Q4. Training-Free Baselines (`AEROBLADE`, `RIGID`) and Closed-Source MLLMs (`[C005]`)

**Typical Reviewer Critique:**
> *"Related Work cites AEROBLADE and RIGID as fragile under compression, and commercial MLLMs (e.g., GPT-4o / Gemini) are not tabulated. Could you clarify?"*

**Ready-to-Use Response:**
> 1. **Closest 2026 zero-fake competitor:** Our head-to-head baseline is **SaySee (Xu et al., 2026)**—the closest state-of-the-art zero-fake VFM calibration framework—evaluated faithfully across all 6 VFM hosts, all 3 $\alpha$ tiers, 11 suites, 4 counterfactuals, and both real social platforms (Table 1, Supp. Tables 2 & 4).
> 2. **Scope of `AEROBLADE` / `RIGID`:** `AEROBLADE` (CVPR'24) relies on latent-diffusion VAE reconstruction error, which is architecturally mismatched to 2026 proprietary/autoregressive multimodal generators (GPT Image 2, Nano Banana 2, Qwen Image 2.1) that do not share open SD-style VAEs; `RIGID` (2024) measures single-image noise-perturbation sensitivity, which we intentionally audited via our broader active-perturbation/re-degradation falsification (`Sec. 4.6`, showing active pixel perturbations are severely confounded by platform compression history). We will add this crisp 1-sentence architectural clarification in Sec. 2.
> 3. **Commercial APIs:** Proprietary cloud MLLMs violate self-hosted latency, privacy, and reproducibility requirements for high-throughput moderation; importantly, because Mode B is **host-agnostic**, any future stronger open or commercial Stage-2 oracle can drop directly into our three-way `OnlineB20` slot without changing the calibration or budget-control math.

---

## Q5. Real-Platform Generalization, Xiaohongshu Watermarks, and Reddit Domain Shift

**Typical Reviewer Critique:**
> *"Xiaohongshu downloads carry a corner watermark—could detectors be exploiting the watermark? Also, why does frozen Reddit FPR remain elevated (24.5% on WeChat, 10.0% on Xiaohongshu)?"*

**Ready-to-Use Response:**
> 1. **Watermark invariance is explicitly verified via two controls (Sec. 4.6, Supp. §E Table 4):** First, Xiaohongshu stamps the identical bottom-right badge onto *both* authentic and synthetic downloads, so it carries zero class label information. Second, our crop-wise diagnostic confirms Crop 4 (bottom-right) experiences only a **`+0.13\sigma`** shift on `PE-Core-bigG` and **`+0.07\sigma`** on `PE-Core-L` (compared to `-0.57\sigma` on `DRCT-CLIP`). Third, both **4-crop watermark exclusion** (`4c-NoBR`, dropping Crop 4 with zero image cropping: **55.08%** Exact-40, **58.0%** frozen TPR at **0.0%** DOCCI FPR) and **lossless bottom-8% cropping** (`XHS-NoWM`: **54.43%** Exact-40) confirm that platform transcoding—not watermarks—governs performance.
> 2. **Contrasting dual-platform dynamics:** WeChat (`5.54x`, `Q_DC=9`, no watermark) collapses all 6 published 2024–2025 SOTAs to `1.4%–4.5%` recall; milder Xiaohongshu (`2.69x`, `Q_DC=3`, ICC-tagged + watermark) lets `DDA` (`19.7%`) and `B-Free` (`13.9%`) partially recover, yet native thresholds still trigger up to **84.0%** FPR (`DRCT-CLIP`) and the strongest SOTA stays nearly **3x behind** our zero-fake plugin (`56.7%`).
> 3. **Honest domain-boundary diagnosis (DOCCI vs. Reddit):** Camera-calibrated Fold-B thresholds achieve **0.0% frozen FPR on authentic DOCCI camera photos on BOTH WeChat and Xiaohongshu**. Elevated frozen FPR concentrates strictly on stylized/web-scraped Reddit splits (matching the total-variation shift term $\min_g \mathrm{TV}(Q_S, P_{g,S})$ in Thm. 1), and **40 unlabeled target-domain authentic images** immediately restore exact **4.88% FPR** across every web suite (Supp. Table 5) and both platforms (visualized in Supp. §G Fig. 1c).

---

## Q6. Hyperparameter Tuning, Stream-Order Dependence, and Adaptive Adversaries

**Typical Reviewer Critique:**
> *"Are $q=0.75$, $\beta=50$, $\eta=0.25$ brittle? Does `OnlineB20` depend on stream arrival order? What if an attacker adds WebP-50 noise to synthetic images to evade `PosTailCal`?"*

**Ready-to-Use Response:**
> 1. **Broad, non-fragile plateaus (Supp. Table 5):** Every constant is fixed globally across all 12 detectors and 33 cohorts without per-dataset tuning:
>    - $q \in [0.50, 0.95]$ holds identical `CF-W50 = 2.75%` and `CF-Max <= 4.75%`;
>    - $\beta \in [25, 100]$ consistently beats mean pooling (`\beta=0`) on all 11 suites, $768^2$ controls, and WeChat;
>    - $\eta \in [0.10, 0.50]$ tightly locks 11-suite calls to `20.1%–20.4%`.
> 2. **Low stream-order permutation variance & dual-CSV verified latency (Supp. Table 7b & §E):** Across 50 random permutations of all 11 suites, signed `OnlineB20` exhibits tiny variance (**`20.10% ± 0.04%` calls**, **`58.61% ± 0.22%` Sep.-$\alpha$ TPR**), decisively beats `Random-20%` (`CF-Max = 9.66%`) and `Static-M20` (`28.60%` calls; `52.9%` on Xiaohongshu bursts vs. our `20.6%`), and adds $\le 33\,\mu$s/img CPU overhead. Scoped strictly to `PE-Core-L (316M) -> PE-Core-bigG (1.88B)`, audited uncontended RTX 5060 CSV stage means (`191.0 ms` PE-L, `1,858.1 ms` bigG) yield `564 ms (3.29x)` additive at `20.1%` calls, bracketed by direct uncontended interleaved runs (`3.21x` @ `18.75%`, `3.09x` @ `21.25%` -> `3.14x` at `20.1%`), and verified by a fresh matched-config signed-dual GPU run (`2.87x`–`2.93x` end-to-end with per-image CSVs confirming 5-crop GPU parity), establishing **`2.9x–3.2x`** verified speedup.
> 3. **Adaptive adversary scope (Supp. §E):** Even if an attacker deliberately applies heavy WebP-50 compression to synthetic images to trigger $b(z) > \delta_{0.75}$, the subtraction is strictly bounded by Prop. 2(2) and maintains **90%–93% F1** on WebP-50 stress (Supp. Table 3). Against white-box Stage-1 evasion targeting `Fast-Real`, deployment naturally pairs gray-zone routing with a `2%–5%` randomized Stage-2 audit budget (disclosed in Supp. §E).
