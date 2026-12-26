# 当前实验总清单：鉴伪器、校准/插件方法、数据集与评估指标汇总（2026-12-26 终稿对齐）

本清单按 2026-12-25/26 已跑完并归档的全部脚本与原始结果精确汇总，无任何估算或遗漏。

## 一、比较过的鉴伪器与方法（共 **12 个异构鉴伪器** + **7 类校准/风控竞品方法**）

### （A）12 个异构底层鉴伪器（全部在同口径照片防泄漏协议下实测）
1. **6 个 2024–2025 顶会端到端监督鉴伪器（End-to-End SOTA）**
   - `DRCT-ConvNeXt-B`（ICML 2024，ConvNeXt-Base 重建对比学习，纯 CNN 架构）
   - `DRCT-CLIP-ViT-L`（ICML 2024，CLIP ViT-L/14 重建对比学习，GenImage SDv1.4 权重）
   - `RINE`（ECCV 2024，多层 CLIP 中间层表征鉴伪器）
   - `FatFormer`（CVPR 2024，频域感知伪造 Transformer）
   - `B-Free`（CVPR 2025，DINOv2-reg4 五裁剪无偏鉴伪器）
   - `DDA`（NeurIPS 2025，DINOv2-ViT-L LoRA 双数据对齐鉴伪器）
2. **3 个零样本视觉语言基座鉴伪器（Zero-Shot VLM + `Say` 语义方向）**
   - `PE-Core-bigG-14-448`（18.8 亿参数视觉基座旗舰，作为纯旗舰满配/裸跑对照与级联 Stage-2）
   - `PE-Core-L-14-336`（3.16 亿参数快速视觉基座，作为推荐级联 Stage-1）
   - `SigLIP2-L-384`（Google SigLIP2 视觉语言基座）
3. **3 个在 OpenFake 真假图上训练的监督线性探针鉴伪器（Supervised VFM Probes）**
   - `DINOv3-Large (Sup. OpenFake)`（Meta `vit_large_patch16_dinov3.lvd1689m`，Clean+Aug 监督探针）
   - `PE-Core-L-14-336 (Sup. OpenFake)`（OpenFake Clean 监督探针）
   - `SigLIP2-L-384 (Sup. OpenFake)`（OpenFake Sub 监督探针）

### （B）7 类校准 / 风控 / 级联对照方法（全部在同一套标准第 $k$ 顺位保形口径下横评）
1. `Native (t=0)`：监督鉴伪器官方默认阈值（`logit > 0` / `prob > 0.5`）
2. `Raw + Pool-CP`：全局混合保形（等价于 `RACE` Eq.11 / `RealStats` ECDF 冻结基座口径）
3. `Raw + Grp-CP`：多源最差组保形（不改分数）
4. `SaySee (Xu et al., 2026)`：忠实复现 `Say` 方向 + 35 格式 GDA 后验偏移 `See`（含 `SaySee_Pool`、`SaySee_Grp`、异方差 `ZSaySee_Grp` 与强对照 `SaySee+2ViewLSE`、`SaySee-Static/OnlineB20`）
5. `Half-DiffCal`（$s - 0.5 b(z)$）与原版双向 `DiffCal`（$s - b(z)$）
6. **本文插件方案**：`PosTailCal`（单侧正尾校准 $s - g_{\mathrm{cal}}[b(z)-\delta_{0.75}]_+$ + 纯 Fold-A 多视角分组保形自动门控，6 宿主 × 3 LOSO 共 `18/18` 零泄漏一致）+ 零算力异质图块汇聚（`2ViewLSE` / `5c_PatchLSE50` / `Patch_Top2`）+ 分组保形 `Grp-CP`（$\alpha \in \{5\%, 10\%, 15\%\}$）+ 无截断有符号三路无标签在线预算闭环级联 `OnlineB20`（$w_{t+1}=w_t+\eta(B-c_t)$ 与严格 `<`，含 `Bonferroni α/2` / `Separate-α` / `Joint` 三档风险模式，对比 `Static-M20` 与 `Random20`）
7. **被证伪并保留负结果的探针基线**（Round 4–5 因果杀手对照）：主动再压缩探针 `-ds_jpeg50` / `-ds_webp50`、`TTA_Mean/Min/Max`、`ProbeMahal`、`crop_embed_disp`、`Mean+0.25Hot`、`9-crop`（在 `PE-bigG` 饱和）

---

## 二、跑过的数据集与测试队列（共 **4 大类、33 个评测/校准队列**）

1. **零假图离线校准真图库（严格按照片 ID 拆分 Fold-A / Fold-B，0 张假图）**
   - `COCO`（真实相机照片）+ `LAION-5B` + `AI-vs-Real-20K Real`（每张含 Clean / RandFmt / Comp1 / Comp2 四个退化视图；`PE-bigG` 照片分组口径 `Fold-A/B` 各 550 独立照片；端到端 SOTA `Fold-B` 1,300 独立照片；严格执行 LOSO 来源排除防泄漏）
2. **11 个公开二分类评测套件（共 `12,188` 张测试图，已去重并剔除全部校准照片 ID）**
   - `wildfake_clean`（1,000：500R / 500F）与 `wildfake_chain`（1,000：500R / 500F，6 步复合转发链）
   - `ai_vs_real`（800：400R / 400F）
   - `openfake_core`（800：400R / 400F）
   - `openfake_reddit`（798：398R / 400F，去重后）与 `openfake_reddit_cap1024`（798：398R / 400F，长边封顶 1024）
   - `mllmgenset_clean`（496：357R / 139F）与 `mllmgenset_chain`（496：357R / 139F）
   - `mllml_clean`（2,000：1,000R / 1,000F，含 `GPT Image 2 / FLUX.2 / Qwen Image 2.1 / Nano Banana 2`）
   - `mllml_matched768`（2,000：1,000R / 1,000F，分辨率对齐 768）
   - `mllml_chain`（2,000：1,000R / 1,000F，复合社交退化链）
3. **4 组非篡改压缩反事实真图压力集（共 `1,600` 张纯真图，专门审计“会不会冤枉真图”）**
   - `cf_orig`（400）、`cf_rescale_bicubic`（400）、`cf_triple_repost`（400）、`cf_webp50`（400）
4. **双真实社交平台实拍转发队列 + 零混杂因果验证队列**
   - **`real_wechat_200`（真实手机微信转发 199 对，上传前 `wx_pre` vs 转发后 `wx_post`）**：99 真图（50 `DOCCI` 相机直拍 + 49 `Reddit`）+ 100 新一代假图（`GPT Image 2` / `FLUX.2` / `Qwen Image 2.1` / `Nano Banana 2` 各 25 张；重压缩 `5.54×`，`86.6 KiB`，`Q_DC=9`，无水印）
   - **`real_xiaohongshu_200`（真实小红书下载 200 对 + 无损底部去水印对照 `XHS-NoWM`）**：与微信同源（`199/199` 精准重合），50 `DOCCI` + 50 `Reddit` + 100 新一代 2026 MLLM 假图（中等质量 CDN 转码 `2.69×`，`183.2 KiB`，`Q_DC=3`，`200/200` ICC 色彩标签 + 右下角半透明平台水印）
   - **12 组“同出生格式 2×2 因果杀手对照队列”**（Round 5 Stage 1，全部统一 768px + JPEG Q75，排查历史压缩次数捷径）
   - **3 组“严格 `768×768` 正方形 + 同原生格式零捷径队列”**（Round 5–6 Stage 2：`wildfake_sq768_jpeg` 200 张、`of_reddit_sq768_jpeg` 200 张、`aivr_sq768_png` 142 张纯原生 PNG）

---

## 三、测过的评估指标（覆盖 **5 大维度**）

1. **排序与低误报区鉴伪能力**：`AUROC`（全 ROC 曲线下面积）、`pAUC(1%–5%)`（低误报 1%–5% 区间平均检出率，带 1,000 次配对 Bootstrap `95% 置信区间`）
2. **风险控制与误报红线（标准第 $k$ 顺位分裂保形）**：各反事实误报（`CF-Orig` / `CF-Resc` / `CF-Repo` / `CF-WebP50`）与最差值 `CF-Max`、11 套件平均 `FPR`、真实微信分源误报（`DOCCI` 相机真图 vs `Reddit` 网图）、高灵敏度多档切换 $\alpha \in \{5\%, 10\%, 15\%\}$
3. **同误报鉴伪率与全流行率实战指标**：
   - `TPR@Grp-5%`（11 套件均值、7 相机套件 vs 4 网页套件拆分）、Exact-40 精确组合平均保形检出率（单模型遍历 $\binom{N_r}{40}$，FPR=`4.88%`）、50 次随机划分 Target-40 实测 `(FPR, TPR)` 与配对 `95%` 置信区间（永不丢弃实测 FPR），以及基于连续路由裕度 $M_{\mathrm{casc}}(x_t)$ 的严格等误报率 `T@5.0%`（同一 `4.92%` 实测 FPR）与 `T@2.6%`（同一 `2.55%` 实测 FPR）及 `11-pAUC(1%–5%)` 配对置信区间
   - 全假图流行率频谱 $\pi \in \{1\%, 5\%, 10\%, 20\%, 30\%, 50\%, 70\%\}$ 下的 **`PPV(π)`（精确率）**、**`F1(π)`**、**平衡准确率（`BalAcc`）** 及一致口径单分类器 WebP-50 `PPV`
4. **级联算力控制与三路分流稳定性**：
   - 大模型调用率 `Call Rate`（含跨 11 套件最小/最大值、$\pi \in [5\%, 70\%]$ 静态流以及 `5% -> 50% -> 30% -> 5%` 四阶段突发假图潮逐阶段调用率）
   - **三路分流比例**（`Fast-Real` 快放真图 / `Escalated` 灰区升级 / `Fast-Fake` 阶段一快杀明显假图）
   - 预算帕累托曲线 $B \in \{0\%, 10\%, 20\%, 30\%, 40\%, 50\%, 100\%\}$ 对比纯旗舰大模型
5. **真实硬件端到端效率与数值一致性**：RTX 5060 双塔常驻真实端到端单图延迟（`mean / p50 / p95 ms/img`）、相对纯旗舰真实加速比（`3.21×`）、峰值显存（`4,712.6 MB`）、以及与历史缓存的最小余弦一致性校验（`min_cos >= 0.999999`）
