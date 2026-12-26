# ICCV 2027 Rebuttal Bulletproof Q&A Playbook

Ready-to-adapt OpenReview rebuttal responses for the eight highest-probability reviewer questions on our ICCV 2027 submission (*Zero-Fake Tail Calibration, Sparse Patch Pooling, and Online Budget-Locked Escalation for Unknown-Prevalence AI-Image Forensics*). Every number below is verified directly against `main.pdf`, `suppl.pdf`, and our `2026-12-25/` JSON logs.

---

## Q1. Mode A Matched-FPR (`11-Ex40`) vs. Uncalibrated Raw and `wildfake_chain` Trade-Off (`[C001]`/`[C002]`)

**Typical Reviewer Critique:**
> *"In Table 1, on PE-Core-bigG `PosTailCal + 2ViewLSE` raises frozen 11-TPR to 68.5% at 7.1% FPR (vs. Raw 61.7% at 2.6% FPR), while at matched FPR (`11-Ex40`) it is 66.2% vs. Raw 67.1% (-0.8 pp), and on milder Xiaohongshu standalone `PosTail` trails Raw (53.5% vs. 56.4%). What is the net benefit of Mode A?"*

**Ready-to-Use Response:**
> We explicitly separate *frozen operating-point calibration* from *matched-FPR discrimination* directly in Table 1 (`11-Ex40` column), Abstract, Sec. 4.2, and Supp. Table 5. Mode A serves a clear, verified role:
> 1. **Zero-fake compression false-alarm fuse (without SaySee's accuracy collapse):** Uncalibrated `Raw + Grp-CP` suffers **21.0% WebP-50 FPR** at $\alpha=5\%$, exploding to **35.8%** ($\alpha=10\%$) and **52.5%** ($\alpha=15\%$) under high-prevalence sensitivity relaxation (Fig. 2a), cutting balanced WebP-50 F1@50% from **93.1% to 88.9%** (and $\pi=5\%$ PPV from 51.6% to 19.5%). Existing zero-fake calibration (`SaySee`, 2026) cuts WebP-50 FPR at the cost of a severe `-6.1 pp` `11-Ex40` drop (`60.9%` vs. `67.1%`), `-6.0 pp` on WeChat (`42.9%`), and `-9.6 pp` on Xiaohongshu (`46.8%`). In contrast, `PosTailCal_0.75 + 2ViewLSE` slashes WebP-50 FPR `21.0% -> 3.0%` and restores calibrated 7-camera-suite recall (`70.66%` vs. `69.04%` at `3.77% <= 5%` FPR) **while preserving matched-FPR discrimination** (`66.24%` vs. `67.05%` `11-Ex40`; `+5.33 pp` over SaySee).
> 2. **Real social platforms & fast VFM gains:** On milder Xiaohongshu, standalone `PosTail` trades `-2.9 pp` vs. Raw, and zero-compute `5c-PatchLSE` restores **`56.69%`** (vs. Raw `56.42%`, `+9.88 pp` over SaySee) while reaching **`51.81%`** on heavily compressed WeChat (`+2.9 pp` over Raw, `+8.89 pp` over SaySee). On fast `PE-Core-L`, `PosTail + 2ViewLSE` achieves genuine matched-FPR gains over *both* Raw (`+3.20 pp` `11-Ex40`: `51.62%` vs. `48.42%`; `+6.4 pp` Xiaohongshu) and SaySee (`+21.9 pp` Xiaohongshu: `42.0%` vs. `20.1%`).
> 3. **Exact mechanism of the `-0.8 pp` `wildfake_chain` gap (Remark 1):** The small `11-Ex40` gap on `PE-Core-bigG` isolates entirely to one legacy 6-step diffusion chain (`wildfake_chain`: `87.1%` vs. `96.2%`), whereas we beat Raw on modern 2026 `mllmgenset_chain` (`62.4%` vs. `56.1%`), `mllml_clean` (`51.7%` vs. `49.1%`), WeChat (`51.8%` vs. `48.9%`), and Xiaohongshu (`56.7%` vs. `56.4%`).

---

## Q2. Symmetric `CF-Max` Comparison & Xiaohongshu $\alpha \in \{10\%, 15\%\}$ Cross-Domain Behavior (`[C002]`)

**Typical Reviewer Critique:**
> *"At $\alpha \in \{10\%, 15\%\}$, how do SaySee and PosTail compare on identical `CF-Max` metrics, and why does frozen Xiaohongshu FPR rise to 18%–28% for `PosTail` while SaySee stays at 3%–6%?"*

**Ready-to-Use Response:**
> Both comparisons are now reported symmetrically in Sec. 4.3, Fig. 2a, and Supp. Table 4:
> 1. **Identical counterfactual metrics across $\alpha \in \{5\%, 10\%, 15\%\}$:** On worst-case `CF-Max`, `Raw` explodes (`21.0 / 35.8 / 52.5%`), `SaySee` reaches `7.0 / 14.8 / 17.8%` (`CF-W50`: `2.3 / 6.3 / 10.5%`), standalone `PosTail_q75` achieves the tightest calibration (`4.5 / 10.5 / 14.8%`; `CF-W50`: `2.8 / 9.3 / 14.8%`), and `PosTail_q75 + 2ViewLSE` gives `6.0 / 10.8 / 15.0%` (`CF-W50`: `3.0 / 8.3 / 15.0%`).
> 2. **Candid Xiaohongshu $\alpha \in \{10\%, 15\%\}$ domain-shift breakdown (Supp. Table 4):** On Real Xiaohongshu, relaxing $\alpha$ to `10% / 15%` keeps in-domain camera-photo `DOCCI` strictly calibrated (`8% / 12% <= 10% / 15%` for `2ViewLSE`, `4% / 10%` for `5c-PatchLSE`), whereas the non-photographic web-scraped `Reddit` subset jumps to `28%–36%` / `42%–46%` FPR—pushing overall frozen FPR to `18%–20%` / `27%–28%` vs. SaySee's `3% / 6%` (and SaySee+2ViewLSE edges Ex40 `66.0%` vs. `63.0%` at $\alpha=15\%$). This directly instantiates Theorem 1's $\alpha + \min_g \mathrm{TV}(Q_S, P_{g,S})$ term: SaySee's bidirectional over-subtraction lowers all scores uniformly (hurting $\alpha=5\%$ recall to `31%`), while high-$\alpha$ switching on shifted non-photographic streams requires 40-image unlabeled target recalibration.

---

## Q3. Mode B Strict Union Bound (`Sym` vs. `Asym 1%/4%`), Equal-FPR Verification, and Legacy SOTA Scope (`[C004]`/`[C008]`)

**Typical Reviewer Critique:**
> *"Under strict Bonferroni $\alpha/2$, why did `11-T40` look flat (`51.2%` vs. `51.6%`)? Can asymmetric $\alpha_1+\alpha_2=\alpha$ improve strict $\le\alpha$ recall, and why wrap weak legacy 2024–2025 SOTAs instead of switching Stage-1 to `PE-Core-L`?"*

**Ready-to-Use Response:**
> 1. **Exact Equal-FPR & realized Target-40 FPR (Table 3, Supp. Table 9):** `Bonf. \alpha/2` appeared near-flat on Target-40 TPR solely because it operates at **less than half the realized FPR** (`2.28%` vs. `PE-L` `4.77%`). On continuous routed margins $M_{\mathrm{casc}}(x_t)$ at *identical* FPR, `Online-B20` lifts `PE-Core-L` by **`+6.02 pp [+4.43, +7.77]`** at `4.92%` F (`11/11` suites win), **`+7.86 pp [+5.09, +10.72]`** at `2.55%` F (`11/11` win), and **`+7.49 pp` `11-pAUC`**; and lifts **all 11/11 hosts** by **`+5.99` to `+15.76 pp`** `T@5%` (every 95% CI $>0$). On 50-split Target-40, `Sep.-α` achieves simultaneously lower FPR and higher TPR (`3.73/57.7%` vs. `4.77/51.6%`, `+6.16 pp [+5.72, +6.59]`).
> 2. **Stage-2-Priority Asymmetric Strict Union Bound `(1%, 4%)` ($\mathbb{P}(\mathrm{FP}_t) \le \alpha_1+\alpha_2 = 5\%$ guaranteed, Table 3 & Supp. §F):** Allocating $\alpha_1=1\%$ to Stage-1 Fast-Fake and $\alpha_2=4\%$ to flagship Stage-2 preserves the unconditional routing-agnostic $\le 5\%$ bound while lifting `PE-L -> PE-bigG` frozen 7-camera recall from `59.0%` (`Sym. 2.5/2.5%`) to **`60.9%`** (`+1.9 pp` over Sym., `+3.5 pp` over PE-L at `2.61%` FPR, `CF-Max = 4.04% <= 5%`, `11-F/T = 4.29/54.30%`), and also lifts DDA (`37.7->39.3%`), RINE (`21.0->22.5%`), B-Free (`33.6->34.1%`), and DRCT-CLIP (`17.6->18.5%`). For small-sample Target-40 ($n_{\mathrm{cal}}=40$), any $\alpha_i < 1/41 \approx 2.44\%$ yields $k > 40 \Rightarrow +\infty$, explaining why symmetric $\alpha/2$ is mathematically unique at $n=40$.
> 3. **Unconditional $O(1/T)$ budget upper bound (Thm. 2, Supp. §A.4):** Unclipped signed dual $w_{t+1}=w_t+\eta(B-c_t)$ with strict `<` passes all three adversarial streams (`s1==c1`, `|s1-c1|==1e-6`, `R=5`) at `20.20% <= 20.24%` (`verify_plugin_package.py` 5/5 PASS).
> 4. **Legacy SOTA wrapper scope (Sec. 4.4):** Wrapping the 6 legacy 2024–2025 SOTAs is explicitly positioned as a **backward-compatibility stress test for non-replaceable legacy moderation pipelines**; whenever replacing Stage-1 is permitted, standalone `PE-Core-L + Mode A` (`51.7%` 11-TPR, `45%` WeChat, `191 ms`, `0%` bigG) outperforms wrapped legacy SOTAs.

---

## Q4. Why `PatchLSE` over Parameter-Free `Patch_Top2`, ACI Credit, and Fold-A Gate Boundary (`[C003]`/`[C005]`)

**Typical Reviewer Critique:**
> *"Why use `PatchLSE` when parameter-free `Patch_Top2` edges it on 4/5 $768^2$ cohorts? Why did `SigLIP2-ZS` stay gate-OFF despite 8.5%–14.5% WebP-50 FPR, and does `PosTailCal` generalize beyond Meta PE?"*

**Ready-to-Use Response:**
> 1. **`PatchLSE` vs. `Patch_Top2` (Sec. 4.6, Supp. §F):** We candidly report both: while `5c-Top2` slightly edges `5c-LSE50` on 4/5 $768^2$ controls and Xiaohongshu (`58.09%` vs. `56.69%`), `Top2` **degenerates identically to mean pooling (`0.0 pp` gain)** whenever $M=2$ views are used (`2ViewLSE` across all 11 public suites!) and trails `5c-LSE50` on heavily compressed WeChat (`50.58%` vs. `51.81%`, `-1.23 pp`). `PatchLSE` (`\beta=50`) thus provides one unified smooth rule across all $M \ge 2$, while `5c-Top2` is a viable parameter-free alternative specifically when $M \ge 5$.
> 2. **Grounded theory & ACI attribution (Sec. 3.4):** We explicitly credit ACI (Gibbs & Candès, 2021) for the online step-size tracking principle and highlight our operational departure: replacing label-dependent coverage errors with the *observed label-free call indicator* $c_t \in \{0,1\}$ inside a three-way (`Fast-Real`/`Fast-Fake`/`Gray-Zone`) cascade with an unclipped signed dual that cannot overflow on boundary ties.
> 3. **Leave-`comp2`-out Fold-A gate, OpenAI CLIP ViT-L/14 cross-family validation, and honest `SigLIP2-ZS` boundary (Sec. 3.3, Sec. 4.4, Supp. Table 7a):** Both `postail_calibrator.py` (which also uses a strict 75/25 held-out prototype split for `gda_lam`, zero in-sample tuning) and Supp. Table 7a exclude `comp2` from $\hat\tau_{\mathrm{FA}}^{(-c_2)}$ to prevent threshold self-inflation across **21/21 LOSO cells (`7 VFM hosts × 3 LOSO folds`)**. On our newly evaluated non-PE zero-shot VLM (**OpenAI CLIP ViT-L/14**, 224px, 3 LOSO folds, 4 counterfactuals, 6 public suites, WeChat 199, Xiaohongshu 200), Raw exhibits negligible WebP-50 drift (`CF-Max = 1.00%`); ungated `SaySee` and `DiffCal` degrade accuracy (`6-Ex40 23.10% -> 20.52% / 22.50%`, `pAUC 19.92% -> 16.75% / 19.17%`, `WeChat 7.70% -> 4.58% / 5.45%`), whereas our Fold-A gate correctly turns OFF (`Val-R² = 0.063–0.116`, `FA_c2 = 2.50%–4.00%`) and preserves Raw's `23.10%` 6-Ex40 (`1.00%` CF-Max). Candidly, `SigLIP2-ZS` remains OFF (`3.53%–4.00% < 5%`) because Fold-A's `comp2` chain is JPEG-dominated while SigLIP2-ZS drifts selectively on WebP-50 (forcing `PosTail` ON leaves `6.5%–9.0%` W50), so positive `PosTailCal` activation is currently verified on high-resolution zero-shot Meta PE hosts.

---

## Q5. Training-Free Baselines (`AEROBLADE`, `RIGID`) and Closed-Source MLLMs (`[C005]`)

**Typical Reviewer Critique:**
> *"Related Work cites AEROBLADE and RIGID as fragile under compression, and commercial MLLMs (e.g., GPT-4o / Gemini) are not tabulated. Could you clarify?"*

**Ready-to-Use Response:**
> 1. **Closest 2026 zero-fake competitor:** Our head-to-head baseline is **SaySee (Xu et al., 2026)**—the closest state-of-the-art zero-fake VFM calibration framework—evaluated faithfully across all 6 VFM hosts, all 3 $\alpha$ tiers, 11 suites, 4 counterfactuals, and both real social platforms (Table 1, Supp. Tables 2 & 4).
> 2. **Scope of `AEROBLADE` / `RIGID`:** `AEROBLADE` (CVPR'24) relies on latent-diffusion VAE reconstruction error, which is architecturally mismatched to 2026 proprietary/autoregressive multimodal generators (GPT Image 2, Nano Banana 2, Qwen Image 2.1) that do not share open SD-style VAEs; `RIGID` (2024) measures single-image noise-perturbation sensitivity, which we intentionally audited via our broader active-perturbation/re-degradation falsification (`Sec. 4.6`, showing active pixel perturbations are severely confounded by platform compression history). We will add this crisp 1-sentence architectural clarification in Sec. 2.
> 3. **Commercial APIs:** Proprietary cloud MLLMs violate self-hosted latency, privacy, and reproducibility requirements for high-throughput moderation; importantly, because Mode B is **host-agnostic**, any future stronger open or commercial Stage-2 oracle can drop directly into our three-way `OnlineB20` slot without changing the calibration or budget-control math.

---

## Q6. Real-Platform Generalization, Shared 199-Photo Design, Exact-40 SE, and Watermarks (`[C008]`)

**Typical Reviewer Critique:**
> *"Xiaohongshu downloads carry a corner watermark—could detectors be exploiting the watermark? Also, why does frozen Reddit FPR remain elevated (24.5% on WeChat, 10.0% on Xiaohongshu)?"*

**Ready-to-Use Response:**
> 1. **Watermark invariance is explicitly verified via two controls (Sec. 4.6, Supp. §E Table 4):** First, Xiaohongshu stamps the identical bottom-right badge onto *both* authentic and synthetic downloads, so it carries zero class label information. Second, our crop-wise diagnostic confirms Crop 4 (bottom-right) experiences only a **`+0.13\sigma`** shift on `PE-Core-bigG` and **`+0.07\sigma`** on `PE-Core-L` (compared to `-0.57\sigma` on `DRCT-CLIP`). Third, both **4-crop watermark exclusion** (`4c-NoBR`, dropping Crop 4 with zero image cropping: **55.08%** Exact-40, **58.0%** frozen TPR at **0.0%** DOCCI FPR) and **lossless bottom-8% cropping** (`XHS-NoWM`: **54.43%** Exact-40) confirm that platform transcoding—not watermarks—governs performance.
> 2. **Contrasting dual-platform dynamics:** WeChat (`5.54x`, `Q_DC=9`, no watermark) collapses all 6 published 2024–2025 SOTAs to `1.4%–4.5%` recall; milder Xiaohongshu (`2.69x`, `Q_DC=3`, ICC-tagged + watermark) lets `DDA` (`19.7%`) and `B-Free` (`13.9%`) partially recover, yet native thresholds still trigger up to **84.0%** FPR (`DRCT-CLIP`) and the strongest SOTA stays nearly **3x behind** our zero-fake plugin (`56.7%`).
> 3. **Honest domain-boundary diagnosis (DOCCI vs. Reddit):** Camera-calibrated Fold-B thresholds achieve **0.0% frozen FPR on authentic DOCCI camera photos on BOTH WeChat and Xiaohongshu**. Elevated frozen FPR concentrates strictly on stylized/web-scraped Reddit splits (matching the total-variation shift term $\min_g \mathrm{TV}(Q_S, P_{g,S})$ in Thm. 1), and **40 unlabeled target-domain authentic images** immediately restore exact **4.88% FPR** across every web suite (Supp. Table 5) and both platforms (visualized in Supp. §G Fig. 1c).

---

## Q7. Hyperparameter Tuning, Stream-Order Dependence, and Adaptive Adversaries

**Typical Reviewer Critique:**
> *"Are $q=0.75$, $\beta=50$, $\eta=0.25$ brittle? Does `OnlineB20` depend on stream arrival order? What if an attacker adds WebP-50 noise to synthetic images to evade `PosTailCal`?"*

**Ready-to-Use Response:**
> 1. **Broad, non-fragile plateaus (Supp. Table 5):** Every constant is fixed globally across all 12 detectors and 33 cohorts without per-dataset tuning:
>    - $q \in [0.50, 0.95]$ holds identical `CF-W50 = 2.75%` and `CF-Max <= 4.75%`;
>    - $\beta \in [25, 100]$ consistently beats mean pooling (`\beta=0`) on all 11 suites, $768^2$ controls, and WeChat;
>    - $\eta \in [0.10, 0.50]$ tightly locks 11-suite calls to `20.1%–20.4%`.
> 2. **Low stream-order permutation variance & dual-CSV verified latency (Supp. Table 7b & §E):** Across 50 random permutations of all 11 suites, signed `OnlineB20` exhibits tiny variance (**`20.10% ± 0.04%` calls**, **`58.61% ± 0.22%` Sep.-$\alpha$ TPR**), decisively beats `Random-20%` (`CF-Max = 9.66%`) and `Static-M20` (`28.60%` calls; `52.9%` on Xiaohongshu bursts vs. our `20.6%`), and adds $\le 33\,\mu$s/img CPU overhead. Scoped strictly to `PE-Core-L (316M) -> PE-Core-bigG (1.88B)`, audited uncontended RTX 5060 CSV stage means (`191.0 ms` PE-L, `1,858.1 ms` bigG) yield `564 ms (3.29x)` additive at `20.1%` calls, bracketed by direct uncontended interleaved runs (`3.21x` @ `18.75%`, `3.09x` @ `21.25%` -> `3.14x` at `20.1%`), and verified by a fresh matched-config signed-dual GPU run (`2.87x`–`2.93x` end-to-end with per-image CSVs confirming 5-crop GPU parity), establishing **`2.9x–3.2x`** verified speedup.
> 3. **Adaptive adversary scope (Supp. §E):** Even if an attacker deliberately applies heavy WebP-50 compression to synthetic images to trigger $b(z) > \delta_{0.75}$, the subtraction is strictly bounded by Prop. 2(2) and maintains **90%–93% F1** on WebP-50 stress (Supp. Table 3). Against white-box Stage-1 evasion targeting `Fast-Real`, deployment naturally pairs gray-zone routing with a `2%–5%` randomized Stage-2 audit budget (disclosed in Supp. §E).
