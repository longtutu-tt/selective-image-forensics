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

## Q2. Mode B Non-Exchangeability of Adaptive $w_t$ vs. Strict Bonferroni Union Bound (`[C003]`)

**Typical Reviewer Critique:**
> *"Because $w_t$ adapts online from past frames, the joint Fold-B threshold $\hat\tau_j$ used in Tables 2–3 breaks split-conformal exchangeability (Thm. 1). When enforcing the strict routing-agnostic Bonferroni $\alpha/2$ bound (Supp. Table 6b), 11-suite TPR drops from 61.55% to 53.66%."*

**Ready-to-Use Response:**
> Thank you for the careful theoretical scrutiny. We explicitly acknowledge this exchangeability boundary in Sec. 3.4 (Proof sketch of Thm. 2) and provide **three nested operating modes** in Supp. §A.4, Supp. Table 6b, and `code/zero_fake_plugin/conformal_and_cascade.py` (`strict_union_bound=True`) so practitioners can select the exact guarantee level required:
> - **Strict distribution-free regime (`Bonferroni` $\alpha/2$, Eq. 8 in Supp. §A.4):** Using separate Fold-B thresholds $(\hat\tau^{(1)}_{\alpha/2}, \hat\tau^{(2)}_{\alpha/2})$ guarantees $\mathbb{P}(\hat y_t = 1 \mid Y_t = 0) \le \alpha$ for **any** adaptive or even adversarial routing policy $w_t$. Empirically it drives `CF-Max` down to **2.07%** and 11-FPR to **2.72%** (`53.66%` TPR).
> - **Practical modular regime (`Separate` $\alpha$, used for all 6 published SOTAs in Table 2):** Using unpaired $(\hat\tau^{(1)}_\alpha, \hat\tau^{(2)}_\alpha)$ yields a clean routing-agnostic upper bound $\le 2\alpha$, yet empirically holds `CF-Max = 4.12% <= 5%` and `11-FPR = 5.22%` while achieving **58.58%** TPR on `PE-L -> PE-bigG` (and simultaneously *reducing* 11-suite and Xiaohongshu FPR on **6/6** published 2024–2025 SOTAs).
> - **Paired high-recall regime (`Joint` $\hat\tau_j$):** On stationary/mildly shifting streams, $\hat\tau_j$ matches standalone unplugged `PE-Core-bigG` (`61.55% ± 0.17%` TPR across 50 stream permutations, `20.13% ± 0.05%` calls, `CF-Max = 5.55%`) at a real **3.21x** GPU speedup.
> We will highlight this three-tier risk mapping explicitly in the camera-ready text of Sec. 3.4.

---

## Q3. Algorithmic Novelty ("Isn't This Just Combining Known Statistical Primitives?")

**Typical Reviewer Critique:**
> *"LogSumExp pooling, orthogonal GDA format projection, split conformal prediction, and ACI-style updates are individually known. What is genuinely novel here?"*

**Ready-to-Use Response:**
> Rather than claiming a new deep architecture, our contribution is a **causally vetted, zero-fake statistical system** whose value lies in four non-trivial findings and design departures from prior art:
> 1. **Causal falsification before method design (Sec. 4.6, Supp. Table 1):** Instead of shipping an initially appealing active JPEG-50 re-compression probe (which reached 85.6% AUROC on WeChat), we audited archive headers, ran a 12-cohort $2\times 2$ pre-history kill-test, and proved it flips to **-9.72 pp pAUC harm** on native-JPEG Reddit photos.
> 2. **Diagnosing and fixing bidirectional over-correction in SaySee (2026):** SaySee symmetrically subtracts discrete 35-format offsets, violating $\alpha$ on rescaled counterfactuals (`7.0%/14.8%/17.8%` across $\alpha \in \{5\%, 10\%, 15\%\}$) and degrading AUROC on 6/6 hosts. Our **one-sided clean-tail clamping (`PosTailCal`) + authentic-only Fold-A drift gate** preserves clean photos identically (Prop. 2), automatically turns off on already compression-robust probes (6/6 accurate, Supp. Table 6a), and beats SaySee on **6/6 VFM hosts** (`+4.6` to `+18.9 pp`) plus both real platforms (`+8.9 pp` WeChat, `+9.9 pp` Xiaohongshu; `+21.9 pp` on `PE-L` Xiaohongshu).
> 3. **Label-free three-way escalation vs. label-dependent ACI:** Standard ACI (Gibbs & Candes, 2021) requires observing ground-truth error labels $y_t$ after every step—impossible in real-time social-media moderation. Our controller adapts the recursion to the **observed label-free binary call indicator** $c_t \in \{0,1\}$ inside a **three-way gate** (`Fast-Real`, `Fast-Fake`, `Gray-Zone`) that directly intercepts 17%–35% obvious fakes at Stage-1 during high-$\pi$ surges, preventing static-margin budget blow-ups (`45%–65%` -> `20.1%–21.0%`) with deterministic $O(1/T)$ convergence (Thm. 2) and only **36.7 $\mu$s/img** CPU overhead.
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
> 2. **Stream-order invariance & negligible overhead (Supp. Table 6b):** Across 50 random permutations of all 11 suites, `OnlineB20` exhibits tiny variance (**`20.13% ± 0.05%` calls**, **`61.55% ± 0.17%` TPR**), decisively beats `Random-20%` (`CF-Max = 9.90%`) and `Static-M20` (`28.60%` calls; `52.5%` on Xiaohongshu bursts vs. our `21.0%`), and adds only **36.7 $\mu$s/img** (`0.016%` of `PE-L` GPU latency).
> 3. **Adaptive adversary scope (Supp. §E):** Even if an attacker deliberately applies heavy WebP-50 compression to synthetic images to trigger $b(z) > \delta_{0.75}$, the subtraction is strictly bounded by Prop. 2(2) and maintains **90%–93% F1** on WebP-50 stress (Supp. Table 3). Against white-box Stage-1 evasion targeting `Fast-Real`, deployment naturally pairs gray-zone routing with a `2%–5%` randomized Stage-2 audit budget (disclosed in Supp. §E).
