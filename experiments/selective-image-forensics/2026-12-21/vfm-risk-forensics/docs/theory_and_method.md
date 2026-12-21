# Formal Method & Theoretical Analysis: Real-Only Differential Risk Calibration and Budgeted Cascade for Frozen 2026 VFMs

## 1. Problem Formulation: From Discriminative AUROC to Low-Prevalence Risk-Controlled Deployment

Let $\phi: \mathcal{X} \to \mathbb{S}^{d-1}$ be a frozen 2026 Vision Foundation Model (VFM; e.g., `PE-Core-bigG-14-448`, `PE-Core-L-14-336`, `SigLIP2-ViT-L/16-384`, or `DINOv3-ViT-L/16`) and let $w \in \mathbb{S}^{d-1}$ ($\|w\|_2 = 1$) be a fixed unit-norm authenticity scoring direction (either a zero-shot paired-description direction constructed strictly from language without generated images, or a frozen linear probe).

In open-world content moderation and digital forensics, incoming image traffic follows a low-prevalence mixture:
$$P_{\text{test}} = (1 - \pi)\, P_0^{\text{test}} + \pi\, P_1^{\text{test}}, \qquad \pi \in [0.005, 0.10],$$
where $P_0^{\text{test}}$ is the distribution of authentic images after real-world multi-step social-media propagation chains (repeated resizing, bicubic/bilinear rescaling, JPEG/WebP transcoding, sharpening/contrast adjustments, and diverse camera/web sources), and $P_1^{\text{test}}$ is an unknown distribution of AI-generated images (including unseen frontier multimodal generators).

Under low base rate $\pi$, the positive predictive value (precision) of flagging an image as AI-generated obeys Bayes' rule:
$$\mathrm{PPV}(\pi) = \frac{\pi\,\mathrm{TPR}}{\pi\,\mathrm{TPR} + (1 - \pi)\,\mathrm{FPR}}.$$
Even a detector with high balanced AUROC suffers severe operational false-alarm collapse whenever benign post-processing inflates $\mathrm{FPR}$ above a tight target $\alpha \in \{1\%, 5\%\}$.

**Zero-Fake Calibration Assets.** We assume access strictly to authentic (real) images and zero target fake images:
1. A small single-step paired real-image format bank $\{z_{m,k}\}_{m=1,k=1}^{M,K_0}$ ($M=80$ real photos $\times$ $K_0=35$ resolution/codec conditions);
2. A multi-source real-only calibration pool $\mathcal{D}_{\text{real}} = \bigcup_{g \in \mathcal{G}} \mathcal{D}_{\text{real}}^{(g)}$ (strictly disjoint from evaluation sources under leave-one-source-out, LOSO, evaluation), partitioned strictly at the **unique-photo level** (50%/50%) into:
   - **Fitting Fold $\mathcal{D}_A$**: augmented with generic 1–4 step random benign propagation views $(z_i^{\text{src}}, z_i^{\text{dst}})$ (distinct from test chains and counterfactual transforms);
   - **Calibration Fold $\mathcal{D}_B$**: strictly held-out unique photos (zero photo-ID overlap with $\mathcal{D}_A$) where **exact single-view sampling** draws **one** independent benign view per unique photo ($n_B = |\mathcal{D}_B|$ strictly independent real images, enforcing exact exchangeability for Theorem 1).

**Deployment Goals.** Produce a risk-controlled decision $\hat{y}(x) \in \{0\text{ (Real)},\, 1\text{ (Fake)},\, \bot\text{ (Abstain / Escalate)}\}$ that:
1. Achieves exact finite-sample real-image false positive rate control $\mathrm{FPR} \le \alpha$ (both pooled and worst-source group-conditional) without fake labels;
2. Generalizes across unseen single-step degradations (e.g., $0.5\times \to 2\times$ bicubic rescaling) and unseen multi-step social-media propagation chains without collapsing on out-of-domain generated content;
3. Supports zero-fake selective abstention and budgeted 2-stage cascades (both strictly zero-fake fast-to-flagship `PE-Core-L` $\to$ `PE-Core-bigG-14-448` and cross-family orthogonal peers) under an exact joint finite-sample FPR bound.

---

## 2. Method

### 2.1 Balanced-Covariance Differential Continuous Calibration (`DiffCal`)

Prior zero-fake format calibration (`SaySee`, Xu et al., 2026) estimates offsets over a discrete grid of single-step degradations anchored at lossless reference photos, using non-orthogonal within-condition covariance $\hat{\Sigma}_f$ estimated from a single narrow dataset (80 COCO photos). This induces three structural failure modes in open-world deployment:
1. **Authenticity-Axis Leakage & Narrow-Domain Covariance**: Because $\hat{\Sigma}_f$ is neither orthogonal to $w$ nor estimated across diverse authentic sources, out-of-domain generated visual styles (e.g., AI video frames in `OpenFake-Reddit` or frontier MLLMs) and web-style real photos align with low-variance directions of $\hat{\Sigma}_f$, causing $\hat{\Sigma}_f^{-1}$ to misclassify semantic/generator shifts as heavy compression and subtract spurious format offsets (e.g., crashing `PE-Core-bigG-14-448` AUROC on `OpenFake-Reddit` from $85.5\% \to 74.0\%$).
2. **Discrete Single-Step Gap**: Unseen compound degradations (e.g., non-edited $0.5\times \to 2\times$ bicubic rescaling or 6-step social-media repost chains) lie outside the discrete single-step format grid, inflating counterfactual FPR above target $\alpha$.
3. **Reference-Origin Mismatch**: Authentic web photos in $\mathcal{D}_A$ already carry unknown pre-existing compression histories ($z_i^{\text{clean}} \neq z_{\text{lossless}}$), so naive regression against $(z_i^{\text{deg}} - z_i^{\text{clean}})^\top w$ conflicts with lossless-anchored offsets.

We resolve all three issues via **Balanced-Covariance Differential Continuous Calibration (`DiffCal`)** strictly orthogonal to $w$:

**Step 1: Balanced 50/50 Strictly $w$-Orthogonal Multi-Source Semantic Precision.**
Let $P_\perp = I - w w^\top$. We separately estimate the Ledoit–Wolf within-format covariance $\hat{\Sigma}_f$ from paired format-grid residuals $\{z_{m,k} - \mu_k\}$ and the multi-source clean real semantic covariance $\hat{\Sigma}_{\text{sem}}$ from centered unique Fold-A authentic embeddings $\{z_i - \bar{z}_{\text{clean}}\}_{i \in \mathcal{D}_A}$, and combine them with **equal 50/50 balance** (preventing the $80 \times 35 = 2{,}800$ single-source grid rows from drowning out multi-source semantic diversity):
$$\hat{\Sigma}_f = P_\perp\,\mathrm{LW}\!\big(\{z_{m,k} - \mu_k\} P_\perp\big) P_\perp, \qquad \hat{\Sigma}_{\text{sem}} = P_\perp\,\mathrm{LW}\!\big(\{z_i - \bar{z}_{\text{clean}}\}_{i \in \mathcal{D}_A} P_\perp\big) P_\perp,$$
$$\hat{\Sigma}_{\text{bal}} = P_\perp\!\left(\tfrac{1}{2}\hat{\Sigma}_f + \tfrac{1}{2}\hat{\Sigma}_{\text{sem}}\right) P_\perp, \qquad \Omega_\perp = P_\perp (\hat{\Sigma}_{\text{bal}} + \epsilon I)^{-1} P_\perp.$$
By construction, $\Omega_\perp w = 0$ identically (numerically verified $< 10^{-6}$ across all VFMs).

**Step 2: Semantic-Free Paired-Displacement Compound Prototype Bank.**
For each paired compound view $(z_i^{\text{clean}}, z_i^{\text{comp}})$ in $\mathcal{D}_A$, the displacement $\delta_i = z_i^{\text{comp}} - z_i^{\text{clean}}$ cancels scene semantics identically. We cluster whitened displacements $\tilde{\delta}_i = (\delta_i P_\perp) \hat{\Sigma}_f^{-1/2}$ into $K_c \le 45$ compound clusters (retaining clusters with $\ge 8$ pairs), anchor each centroid at the lossless reference mean $\mu_{K_0+c} = \bar{z}_{\text{ref}} + \bar{\delta}_c$, and concatenate with the $K_0=35$ single-step prototypes to form the augmented bank $\{\mu_k\}_{k=1}^{K_{\text{tot}}}$ with paired prior offsets
$$o_k^{\text{prior}} = \begin{cases} \mathbb{E}[(z_{m,k} - z_{m,k_0})^\top w], & k \le K_0, \\ \bar{\delta}_{k-K_0}^\top w, & k > K_0. \end{cases}$$
Given any test embedding $z$, its $w$-invariant soft prototype posterior is
$$p_\lambda(k \mid z) = \mathrm{softmax}_k\!\left(\lambda\!\left(\mu_k^\top \Omega_\perp z - \tfrac{1}{2}\mu_k^\top \Omega_\perp \mu_k\right)\right).$$

**Step 3: Reference-Invariant Differential Offset Solver & Global Fold-A Standardization.**
We parameterize the format bias field as the bounded convex mixture $b(z) = p_\lambda(z)^\top o$. Because ANY authentic image $z_{\text{src}}$ (even an already-compressed web photo) and its degraded view $z_{\text{dst}} = T(x)$ obey $b(z_{\text{dst}}) - b(z_{\text{src}}) \approx (z_{\text{dst}} - z_{\text{src}})^\top w$, the unknown initial bias of $z_{\text{src}}$ **cancels identically**:
$$\big(p_\lambda(z_{\text{dst}}) - p_\lambda(z_{\text{src}})\big)^\top o \;=\; (z_{\text{dst}} - z_{\text{src}})^\top w.$$
Let $\Delta P \in \mathbb{R}^{N_{\text{pair}} \times K_{\text{tot}}}$ stack $(p_\lambda(z_i^{\text{dst}}) - p_\lambda(z_i^{\text{src}}))^\top$ across all paired transitions in $\mathcal{D}_A$ (single-step grid pairs, clean$\to$compound pairs, and compound$_1\to$compound$_2$ pairs) and let $\Delta s_i = (z_i^{\text{dst}} - z_i^{\text{src}})^\top w$. We solve the prior-anchored ridge problem (selecting $(\lambda, \eta)$ by held-out pair MSE strictly within $\mathcal{D}_A$):
$$\hat{o} = o^{\text{prior}} + \left(\frac{1}{N_{\text{pair}}}\Delta P^\top \Delta P + \eta I\right)^{-1}\frac{1}{N_{\text{pair}}}\Delta P^\top\big(\Delta s - \Delta P\,o^{\text{prior}}\big),$$
anchor at the lossless reference $\hat{o} \leftarrow \hat{o} - \bar{p}_{\text{ref}}^\top \hat{o}$, and apply global Fold-A affine standardization (using Fold-A residual mean $\mu_0$ and global standard deviation $\sigma_0$):
$$s_{\text{DiffCal}}(z) = \frac{z^\top w - p_\lambda(z)^\top \hat{o} - \mu_0}{\sigma_0}.$$
Unlike per-prototype heteroscedastic division ($\sqrt{p_\lambda(z)^\top \hat{v}}$, which we empirically ablated and dropped because smaller estimated variance on crisp/uncompressed images amplifies right-tail scores without improving AUC or TPR), global affine standardization preserves exact score ordering while placing every frozen backbone on a unified mean-0, unit-std real-image scale (`0.0072 ms/img` CPU overhead). When composing with zero-shot Image-Type and Content families (`DiffCal-3F`), we subtract the one-sided semantic offset $b_{\text{sem}}(z)$ strictly in identical unit-norm coordinates and re-estimate $(\mu_0^{(3\text{F})}, \sigma_0^{(3\text{F})})$ on Fold $\mathcal{D}_A$.

### 2.2 Exact Single-View Photo-Level Split Conformal & Group-Conditional Risk Control (`DiffCal-Grp`)

All parameters of $s_{\text{DiffCal}}(\cdot)$ are frozen strictly after fitting on Fold $\mathcal{D}_A$. On the photo-disjoint Calibration Fold $\mathcal{D}_B = \{X_1, \dots, X_{n_B}\}$ — where **each unique Fold-B photo contributes strictly one randomly sampled benign view** (zero duplicate photos, zero within-photo view correlation) — we compute the pooled Split Conformal threshold:
$$\hat{\tau}_\alpha = \mathrm{Quantile}_{\lceil (1-\alpha)(n_B + 1)\rceil / n_B}\!\big(\{s_{\text{DiffCal}}(\phi(X_i))\}_{i=1}^{n_B}\big).$$
Because real-world authentic photography exhibits inter-source mean heterogeneity across domains $g \in \mathcal{G}$ (e.g., COCO vs. LAION vs. web photography), our **default risk-control layer** when per-source sample sizes satisfy $n_{B,g} \gg 1/\alpha$ (e.g., $\alpha = 5\%$) is **Group-Conditional (Worst-Source) Split Conformal (`DiffCal-Grp`)**:
$$\hat{\tau}_\alpha^{\text{grp}} = \max_{g \in \mathcal{G}}\; \mathrm{Quantile}_{\lceil (1-\alpha)(n_{B,g} + 1)\rceil / n_{B,g}}\!\big(\{s_{\text{DiffCal}}(\phi(X_i))\}_{i \in \mathcal{D}_B^{(g)}}\big).$$
*(Practical finite-sample remark: in extreme tail regimes such as $\alpha = 1\%$ when per-source $n_{B,g}$ is small, e.g., $n_{B,g} \le 300$, taking the maximum 99th percentile across groups can be dominated by single-source outliers and become overly conservative; in such small-$n_{B,g}$ extreme-tail settings, pooled Split Conformal $\hat{\tau}_\alpha$ provides a better FPR–TPR operating point.)*

### 2.3 Zero-Fake Selective Abstention and Budgeted Split-Conformal Cascades

1. **Threshold-Aligned Zero-Fake Selective Confidence.** Given $\hat{\tau}_\alpha$, the standardized decision margin
   $$m(x) = \frac{|s_{\text{DiffCal}}(\phi(x)) - \hat{\tau}_\alpha|}{\hat{\sigma}_{B,m}}$$
   requires **zero fake images** and **zero extra forward passes**, yet under identical `DiffCal` scores and identical conformal thresholds statistically outperforms supervised multi-layer `ReSIDe` (trained on 2,000 labeled OpenFake images) on unseen 2026 MLLMs.
2. **Budgeted Split-Conformal Cascades (Two Clean Regimes).** Given two frozen VFMs $(\phi_1, \phi_2)$ with Fold-A standardized scores $z_1(x) = s_{\text{DiffCal}}^{(1)}(\phi_1(x))$ and $z_2(x) = s_{\text{DiffCal}}^{(2)}(\phi_2(x))$ and fixed Fold-A boundary gates $q_{\text{lo}} < q_{\text{hi}}$ (zero Fold-B tuning), define the deterministic 2-stage cascade score:
   $$S_{\text{casc}}(x) = \begin{cases} 100 + z_1(x), & z_1(x) > q_{\text{hi}} \quad \text{(fast fake, Stage 1 only)}, \\ -100 + z_1(x), & z_1(x) < q_{\text{lo}} \quad \text{(fast real, Stage 1 only)}, \\ T_{\text{esc}}(z_1(x), z_2(x)), & q_{\text{lo}} \le z_1(x) \le q_{\text{hi}} \quad \text{(escalate to } \phi_2\text{)}, \end{cases}$$
   where the escalation combiner $T_{\text{esc}}$ matches the relationship between $\phi_1$ and $\phi_2$:
   - **Strictly Zero-Fake Fast-to-Flagship Cascade (`PE-Core-L` 102 ms $\to$ `PE-Core-bigG-14-448` 1,001 ms)**: Because the flagship 1.88B model strictly dominates the smaller 304M model within the same zero-shot VLM family, escalated boundary samples use **direct Stage-2 handoff** $T_{\text{esc}}(z_1, z_2) = z_2$.
   - **Cross-Family Orthogonal Peer Cascade (Zero-Shot VLM $\to$ Supervised SSL/Probe Peer)**: Because a supervised peer trained on older generators can be blind to unseen 2026 MLLMs while outperforming on its in-family domains, escalated boundary samples use smooth asymmetric log-sum-exp consensus $T_{\text{esc}}(z_1, z_2) = \frac{1}{\gamma}\log\!\left(\frac{e^{\gamma z_1} + e^{\gamma z_2}}{2}\right)$ ($\gamma = 2.0$), preventing a blind peer from vetoing a seeing Stage-1 VLM.

   In both regimes, BOTH $\phi_1$ and $\phi_2$ are fitted strictly on identical Fold-A photo IDs and calibrated jointly on the exact same photo-disjoint single-view Fold $\mathcal{D}_B$, yielding a single joint Split Conformal threshold $\hat{\tau}_\alpha^{\text{casc}}$ (pooled or group-conditional) without Bonferroni union-bound inflation.

---

## 3. Theoretical Properties

### Proposition 1 (Structural Invariance, Boundedness & Reference Cancellation of `DiffCal`)
Under the construction in Section 2.1:
1. **Exact Authenticity-Axis Invariance:** For every embedding $z \in \mathbb{R}^d$ and every scalar shift $\gamma \in \mathbb{R}$ along $w$,
   $$p_\lambda(k \mid z + \gamma w) = p_\lambda(k \mid z) \quad \forall k, \qquad b(z + \gamma w) = b(z).$$
   *Proof:* Since $\Omega_\perp = P_\perp (\hat{\Sigma}_{\text{bal}} + \epsilon I)^{-1} P_\perp$ satisfies $\Omega_\perp w = 0$, every GDA logit $\mu_k^\top \Omega_\perp (z + \gamma w) - \frac{1}{2}\mu_k^\top \Omega_\perp \mu_k$ is identically independent of $\gamma$. Hence moving a generated image along $w$ cannot alter its inferred format offset $b(z)$. $\square$
2. **Uniform Boundedness (No Linear Fake Extrapolation):** For every $z \in \mathbb{R}^d$, $b(z) \in [\min_k \hat{o}_k,\, \max_k \hat{o}_k]$. Unlike unbounded linear orthogonal regression $b_{\text{lin}}(z) = \beta_\perp^\top z$, `DiffCal` cannot produce unbounded score cancellation on off-manifold AI artifacts.
3. **Reference-Origin Cancellation:** If an authentic photo $z_i^{\text{src}}$ already underwent an unknown degradation with true offset $b^*(z_i^{\text{src}})$ relative to lossless, and a subsequent compound chain produces $z_i^{\text{dst}}$ with true offset $b^*(z_i^{\text{dst}})$, then $b^*(z_i^{\text{dst}}) - b^*(z_i^{\text{src}}) = \mathbb{E}[(z_i^{\text{dst}} - z_i^{\text{src}})^\top w \mid z_i^{\text{src}}, T]$ independently of the unknown initial state of $z_i^{\text{src}}$.

### Theorem 1 (Exact Finite-Sample FPR Control under Single-View Photo-Level Split Conformal Calibration)
Let $\mathcal{D}_A$ and $\mathcal{D}_B = \{X_1, \dots, X_{n_B}\}$ be photo-disjoint real-image folds where each unique photo in $\mathcal{D}_B$ contributes **strictly one** independently sampled view, and all parameters of $S(\cdot) \in \{s_{\text{DiffCal}}, S_{\text{casc}}\}$ are fitted strictly on $\mathcal{D}_A$. Let $X_{\text{test}} \sim P_0^{\text{test}}$ be a fresh authentic test image independent of $\mathcal{D}_A \cup \mathcal{D}_B$.
1. **Exchangeable Regime ($P_0^{\text{test}} = P_0^{\mathcal{D}_B}$):** Conditional on $\mathcal{D}_A$, the scores $\{S(X_1), \dots, S(X_{n_B}), S(X_{\text{test}})\}$ are strictly exchangeable (independent draws from the same law), and the Split Conformal threshold $\hat{\tau}_\alpha$ satisfies the exact finite-sample guarantee (Vovk et al., 2005; Lei et al., 2018):
   $$\alpha - \frac{1}{n_B + 1} \;\le\; \mathbb{P}_{P_0^{\text{test}}}\!\left(S(X_{\text{test}}) > \hat{\tau}_\alpha \;\middle|\; \mathcal{D}_A\right) \;\le\; \alpha$$
   (with the lower bound holding under continuous scores / tie-free distributions).
2. **Residual Distribution Shift Bound ($P_0^{\text{test}} \neq P_0^{\mathcal{D}_B}$):** For any shifted authentic test distribution $P_0^{\text{test}}$, letting $\mathcal{L}(S \mid P_0)$ denote the induced score law,
   $$\mathbb{P}_{P_0^{\text{test}}}\!\left(S(X_{\text{test}}) > \hat{\tau}_\alpha \;\middle|\; \mathcal{D}_A\right) \;\le\; \alpha \;+\; \mathrm{TV}\!\left(\mathcal{L}(S \mid P_0^{\text{test}}),\; \mathcal{L}(S \mid P_0^{\mathcal{D}_B})\right).$$
3. **Group-Conditional Multi-Source Guarantee:** If $P_0^{\text{test}}$ is any convex mixture $\sum_{g \in \mathcal{G}} \omega_g P_0^{(g)}$ of the calibration real sources with unknown weights $\omega \in \Delta^{|\mathcal{G}|-1}$, the worst-source threshold $\hat{\tau}_\alpha^{\text{grp}} = \max_{g \in \mathcal{G}} \hat{\tau}_\alpha^{(g)}$ satisfies
   $$\mathbb{P}_{P_0^{\text{test}}}\!\left(S(X_{\text{test}}) > \hat{\tau}_\alpha^{\text{grp}} \;\middle|\; \mathcal{D}_A\right) \;\le\; \sum_{g \in \mathcal{G}} \omega_g \mathbb{P}_{P_0^{(g)}}\!\left(S(X_{\text{test}}) > \hat{\tau}_\alpha^{(g)} \;\middle|\; \mathcal{D}_A\right) \;\le\; \alpha$$
   uniformly for all $\omega \in \Delta^{|\mathcal{G}|-1}$ without density-ratio estimation.
4. **Joint 2-Stage Cascade Corollary:** Because $S_{\text{casc}}(X)$ is a deterministic function fitted strictly on $\mathcal{D}_A$, statements (1)–(3) hold verbatim for $S_{\text{casc}}(X)$ with zero Bonferroni union-bound inflation. $\square$

---

## 4. Honest Scientific Scope & Empirically Verified Failure Modes

Rather than overclaiming universal immunity, our experiments identify five concrete boundaries where zero-fake risk control must be used with care:
1. **Why We Drop Density-Ratio Weighted Conformal Prediction (`WCP`), `ESS6`, `g_ood`, Heuristic `CDR` Handoff, and Heteroscedastic `cond_std` Division:** Empirically, density-ratio WCP in a 6-dim format subspace (`Fisher6-WCP`) degrades TPR without improving worst-case FPR over unweighted Split Conformal; stream-level `ESS6` false-alarms on valid single-format streams (`cf_webp50`: `ESS6 = 0.005`); sample-level `g_ood` degrades both FPR and TPR; unsupervised rank-distortion (`CDR = 1 - Spearman(raw, cal)`) cannot separate beneficial large format shifts (`mllmgenset_chain`) from representation blindness (`openfake_reddit`); and per-prototype heteroscedastic denominator division amplifies right-tail scores on sharp images without improving AUROC/TPR.
2. **Non-Photographic Image Types (Webpage Screenshots & Memes in `MLLMGenSet-Large`):** Authentic webpage screenshots and text-overlay memes (`Hybrid PNG-ONLY`, $n=449$, of which $70.4\%$ are classified by `PE-Core` as `screenshot`) lie far above natural photographs along $w$ (`+0.029` vs `-0.003` raw). Because photographic calibration pools (`COCO/LAION/AIVR`) contain almost no genuine webpage screenshots (only 57 photos of monitors/displays with offset `+0.008`), physically faithful $w$-orthogonal format calibration correctly assigns near-zero compression offset to lossless PNG screenshots (`b_fmt ≈ +0.004`), honestly exposing their non-photographic domain shift (`Hybrid PNG-ONLY` FPR `22.0%` under `DiffCal-Grp` on raw `mllml_clean` for `PE-Core-L`, dropping to `5.8%` overall on `matched768`). On the flagship 1.88B `PE-Core-bigG-14-448`, `SaySee-1F/3F` suffers *worse* false-alarm inflation on `MLLMGenSet-Large` (`18.5%/18.9%` FPR, `78.8%/78.9%` AUROC), whereas `DiffCal-Grp` / `DiffCal-3F-Grp` simultaneously cuts FPR (`13.6%/12.0%`), raises AUROC (`+7.1 pp` to `86.0%`), and boosts TPR (`+8.2` to `+12.2 pp`). Controlling screenshot FPR strictly below $5\%$ in deployment requires including authentic non-photographic screenshots in the real-only Image-Type calibration pool.
3. **Backbone-Dependent Compound Prototype Overfitting on Weak Encoders (`SigLIP2-L-384` Zero-Shot):** On `PE-Core-bigG-14-448` (`diff-R2 = 0.722`), `PE-Core-L-14-336` (`0.610`), and `DINOv3-L-Full`, `DiffCal-Grp` brings all four non-edited counterfactual FPRs $\le 5.0\%$ (`3.2/5.0/0.5/2.0%`, `2.2/2.8/1.0/2.0%`, and `1.2/1.2/1.8/2.2%`). On `SigLIP2-L-384` Zero-Shot (`diff-R2 = 0.539`), adding compound prototypes (`K=65`) inflates `cf_rescale_bicubic` (`8.2%` Grp vs `5.0%` SaySee), whereas keeping $K=35$ with balanced orthogonal covariance (`MultiSrc-Orth-See-Grp`) achieves `2.8%` (`CF-Max 3.5%`). Thus, compound prototype augmentation should be gated by Fold-A differential validation $R^2$ (using $K=35$ `MultiSrc-Orth-See` when $R^2 < 0.55$).
4. **Dependence of $\hat{\Sigma}_{\text{sem}}$ on Real Semantic Diversity:** Holding paired transitions and single-view Fold-B calibration strictly frozen, expanding only the unlabeled real sources inside $\hat{\Sigma}_{\text{sem}}$ reduces unseen `cf_rescale_bicubic` FPR on `PE-Core-L` (`7.2% -> 5.0%` at 2-Src, `5.5%` at 3-Src; `Grp 4.5% -> 4.2%`), slashes LOSO `WildFake-Chain` FPR on `SigLIP2-L-384` (`21.0% -> 12.0%` from 1-Src to 2-Src), and monotonically boosts `MLLMGenSet-Clean` TPR (`PE-Core-L`: `62.6% -> 69.1% -> 70.5%`; `SigLIP2-ZS`: `56.8% -> 59.0% -> 60.4%`) — confirming that diverse unlabeled real photography (zero fakes) is essential for semantic whitening.
5. **Resolution Confounding of Patch Dispersion (`CropStd`):** Unconditional 5-crop score dispersion achieves high raw AUROC ($83.6\%$–$85.9\%$) largely as a resolution proxy (`min_side` AUROC $70\%$–$91\%$, $r = +0.42$ to $+0.60$); controlling for resolution reduces its standalone signal to $67\%$–$70\%$, so we explicitly exclude `CropStd` from selective confidence.
