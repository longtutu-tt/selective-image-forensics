# 同出生格式 2×2 因果杀手对照与零捷径局部图块汇聚验证（2026-12-25）

本目录归档 Round 5 自主完成的三步级联证伪与验证实验：
1. **Stage 1（`PE-Core-L`，12 组同格式/2×2 历史压缩因果对照）**：严格检验 Round 4 发现的 `-ds_jpeg50` 信号是否由源头历史格式（原生 JPEG vs 原生 PNG）混杂驱动。
2. **CPU 跨家族审计（`PE-Core-L` + `SigLIP2-L`，7 核心套件 + 4 反事实）**：利用本机已缓存的 5 裁剪分数，检验零额外算力的局部图块汇聚（`Patch_LSE`、`Patch_Top2`、`Patch_Max`、`Mean+0.25Hot`）是否跨模型家族生效且不抬高非编辑反事实误报率。
3. **Stage 2（`PE-Core-L` + 18.8 亿 `PE-Core-bigG`，严格 `768×768` 正方形零几何/零格式捷径对照 + 真实微信 199 对）**：彻底消除分辨率、长宽比、裁剪重叠度与出生格式四大混杂，对局部图块汇聚进行最终裁决。

## 文件清单

- [run_prehistory_killtest_stage1.py](run_prehistory_killtest_stage1.py) / [stage1_killtest_report.txt](stage1_killtest_report.txt) / [stage1_killtest_table.csv](stage1_killtest_table.csv) / [stage1_killtest_summary.json](stage1_killtest_summary.json)
- [run_patch_pooling_cpu_audit.py](run_patch_pooling_cpu_audit.py) / [patch_pooling_cpu_audit.txt](patch_pooling_cpu_audit.txt) / [patch_pooling_cpu_audit.json](patch_pooling_cpu_audit.json)
- [run_square_patch_verification_stage2.py](run_square_patch_verification_stage2.py) / [stage2_sq768_patch_report.txt](stage2_sq768_patch_report.txt) / [stage2_sq768_patch_table.csv](stage2_sq768_patch_table.csv) / [stage2_sq768_patch_summary.json](stage2_sq768_patch_summary.json)

## 最终科学裁决

### 1. 正式证伪并淘汰：`-ds_jpeg50` 二次压缩探针不能作为通用方法
- **历史格式混杂实锤**：在 `mllml_hyb_png` 同批原生 PNG 图上，真假均 1 代 JPEG 时 `-dsJ` 为 `71.64%`（`Raw - dsJ` 导致低误报 `pAUC` 降 `-5.33 pp`）；一旦只给真图先加一遍 JPEG Q85（`mimic_Rjpeg_Fpng`），真图掉分减半（`-0.0383 -> -0.0206`），`-dsJ` 虚高至 `95.68%`；反转给假图先加 Q85 时则跌回 `68.04%`（`pAUC -6.17 pp`）。
- **原生同格式下跨库反转**：在原生全 JPEG 的 `of_reddit_jpeg_q75` 上真图掉分（`-0.0483`）反超假图（`-0.0242`），`-dsJ` 反转至 `17.55%`，显著伤害 `pAUC(1%-5%)` 达 `-9.72 pp [-15.06, -5.33]`；在 `of_core_jpeg_q75` 上同样显著伤害 `-8.50 pp [-15.11, -1.22]`。据此彻底止损砍掉该路线。

### 2. 经受住零捷径极限考验的正向发现：零额外算力的异质图块汇聚（`Patch_LSE50` / `Patch_Top2`）
- **完全消除 4 大混杂**（全部裁为 `768×768` 正方形 + 统一 `JPEG Q75` + 同源原生格式：WildFake/Reddit 纯原生 JPEG、AI-vs-Real 纯原生 PNG + 真实手机微信 199 对），且零训练、零假图、零额外前向推理：
  - **18.8 亿 `PE-Core-bigG`**：
    - `of_reddit_sq768_jpeg`：`Patch_Top2` AUC `+5.62 pp [+3.26, +8.19]`（显著 > 0），精确保形 `FPR=4.88%` 检出率 `+4.38 pp`（`48.43% -> 52.82%`）；`Patch_LSE50` AUC `+4.52 pp [+2.21, +7.40]`，检出率 `+3.05 pp`。
    - `aivr_sq768_png`（纯原生 PNG）：`Patch_LSE50` AUC `+3.17 pp [+1.25, +5.36]`、`pAUC` `+4.87 pp [+0.96, +9.86]`（均显著 > 0），精确保形 `FPR=3.23%` 检出率 **`+5.10 pp`**（`35.14% -> 40.24%`）；`Patch_Top2` `pAUC` `+4.80 pp [+0.14, +10.03]`，检出率 `+4.18 pp`。
    - `wx_post_real_mobile`（真实微信 199 对）：`Patch_Top2` 精确保形 `FPR=4.88%` 检出率 `+3.15 pp`（`48.93% -> 52.08%`），`Patch_LSE50` `+2.95 pp`（`51.87%`）。
    - `wildfake_sq768_jpeg`（已贴近 `99.95%` 上限）：基本持平（`-0.03 pp`）。
  - **`PE-Core-L`**：在 `of_reddit_sq768_jpeg` 上 `Patch_Top2` 显著提升 `pAUC` `+7.50 pp [+1.25, +13.75]`、精确保形检出率 **`+6.72 pp`**；在 `wildfake_sq768_jpeg` 上提升 `+3.47 pp`；其余两集全正（`+0.29 pp` / `+1.02 pp`）。
  - **`SigLIP2-L`（第三家族）与非编辑反事实误报率**：不仅不抬高反事实误报率，反而压低了 `CF-Max`（`PE-L`: `17.75% -> 16.25%`；`SigLIP2-L`: `25.75% -> 19.75%`）。
- **统计机制解释**：对应用户最初“假图局部模仿真图、仅部分图块露马脚”的直觉，在稀疏异常多实例模型下，Neyman-Pearson 似然比对应 **Log-Sum-Exp 汇聚**（`Patch_LSE`）而非 5 裁剪均匀平均（后者用 3–4 块逼真背景稀释了 1–2 块造假破绽）。同时注意：未经尺寸统一时（如原始 `openfake_core` 上 `+17.5 pp`）包含一部分由分辨率导致的裁剪重叠度放大效应，因此对外主张**只能引用严格 `768×768` 正方形零混杂口径**。
