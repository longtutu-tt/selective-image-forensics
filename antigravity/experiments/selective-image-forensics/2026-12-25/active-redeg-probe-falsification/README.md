# 受控再退化主动探针与逐图块一致性最小证伪实验（2026-12-25）

本目录归档 `antigravity/` 在 2026-12-25 执行的**受控再退化主动探针**（$\Delta s_m(x) = s(\mathcal{T}_m(x)) - s(x)$）与**原图五裁剪逐图块一致性**最小证伪实验代码与完整统计结果。

- **严格只读保护**：仅读取本机 `D:/research/vfm-risk-forensics` 数据与冻结方向，原始 730 个基线文件零改动；大体积 `.npz` 特征缓存存于本机临时目录，不上传 Git。
- **统计口径修复**：全程采用标准第 $k$ 顺位 Split Conformal 分位数 $k=\lceil(n+1)(1-\alpha)\rceil$（$k>n$ 返回 $+\infty$），微信 199 对采用 $n_{\text{cal}}=40, k=39$ 全组合精确期望（平均误报严格 `4.88%`），`MLLM-Tex-Q75` 采用 $n_{\text{cal}}=60, k=58$ 全组合精确期望（平均误报严格 `4.92%`），并报告 1,000 次分层配对 Bootstrap 95% 置信区间。
- **特征一致性校验**：新提取的 `orig` 特征与历史缓存 `real_wechat_200_all_models.npz` 的最小余弦相似度均为 `1.000000`（`PE-Core-L` 与 `PE-Core-bigG` 均通过）。

## 文件清单

- [run_active_probe_falsification.py](run_active_probe_falsification.py)：完整可复现 GPU 提取与统计审计脚本。
- [falsification_report.txt](falsification_report.txt)：全量原始精度统计报表。
- [falsification_summary.json](falsification_summary.json)：机器可读完整指标、均值标准差与置信区间。
- [candidate_comparison.csv](candidate_comparison.csv)：各零假图候选打分相对 `Raw` 的完整对比表。
- [standalone_signals.csv](standalone_signals.csv)：各探针与逐图块单信号分离度诊断表。

## 核心发现与证伪裁决（未盲目宣称通过，发现强线索与关键待排混杂）

1. **第一项重大线索（`PE-Core-L` 上 `JPEG Q50` 二次压探针呈现极强真假不对称）**：
   - 真实微信压缩后 199 对（`wx_post`）：4 个 2026 MLLM 假图再压一次 `JPEG Q50` 均大幅掉分（`-0.0175` 至 `-0.0232`），其中初始分比真图还低的 `Nano Banana 2`（`s0=+0.0354`）仍掉 `-0.0175`；而两类真图几乎不动（`DOCCI -0.0008`、`Reddit -0.0036`）。单靠 `-ds_jpeg50` 的 AUROC 达 **`85.6%`**（超 `PE-L Raw` `71.3%` 达 `+14.3 pp`）；`Raw - 1.0*ds_jpeg50` 将 `PE-L` 微信 AUC 从 `71.27% -> 77.01% (+5.74 pp)`，灰区 AUC 从 `63.5% -> 74.8% (+11.3 pp)`，精确保形 `ExactWx40(4.88%)` 检出率从 `30.18% -> 36.62% (+6.45 pp)`。
   - 在微信完全不重叠且统一重编码为 `768px JPEG Q75` 的 360 张 `mllm_tex_q75` 上，`-ds_jpeg50` 单信号 AUROC 高达 **`98.8%`**，`Raw - 1.0*ds_jpeg50` 的低误报 `pAUC(1%-5%)` 提升 `+3.55 pp [+0.68, +7.38]`（95% 区间严格大于 0），`Raw - 1.0*ds_webp50` 提升 `+4.63 pp [+1.96, +7.95]`。
   - 混杂排查 1–3 已排除微信量化表 `Q_DC` 捷径（同一 `Q_DC=10` 桶内 `-ds_jpeg50` 仍 `87.6%`、`Q_DC=12` 桶内 `86.1%`）、文件体积捷径（类内相关仅 `+0.069 / -0.089`；同体积 `60–110 KiB` 桶内仍 `85.5%`）以及均值回归。
2. **第二项重大线索（`PE-Core-bigG` 上零额外算力的逐图块局部热点信号）**：
   - 在 18.8 亿参数 `PE-Core-bigG` 的真实微信图上，直接利用已有 5 裁剪计算的局部热点差 `Z_Raw + 0.25 * (max_crop - med_crop)`（零额外前向推理）将 `ExactWx40(4.88%)` 检出率从 `48.93% -> 54.24% (+5.32 pp)`，`pAUC(1%-5%)` 从 `46.70% -> 52.91% (+6.20 pp)`，灰区 AUC 从 `59.4% -> 64.1%`（注：95% 置信区间 `[-4.98, +11.44]` 仍跨零，且在 `PE-L wx_post` 上负向 `-3.09 pp`，需跨套件扩样验证）。
3. **两项必须正视的红灯警告（尚不能据此直接定型）**：
   - **跨骨干不一致**：在 `PE-Core-bigG` 上 `ds_jpeg50` 全量未过关（`FLUX.2` 几乎不掉分 `-0.0004`，`Raw - 1.0*ds_jpeg50` 的 `pAUC` 为 `-0.83 pp`，仅在灰区提升 `59.4% -> 69.1%`）。
   - **尚未排除“源头历史格式（原始 JPEG vs 原始 PNG）”混杂**：核查确认 `wx_post` 和 `mllm_tex_q75` 中的真图在统一转码/进微信之前的原始存档格式均为 `JPEG`，而 MLLM 假图原始格式均为 `PNG`。必须先做“同源历史格式（原生 PNG 真图 vs PNG 假图、原生 JPEG 真图 vs JPEG 假图）”杀手对照，确认 `-ds_jpeg50` 是真假图物理属性而非“历史压缩次数”残留，才能决定是否立项。
4. **已明确证伪的分支**：
   - 朴素多探针平均/极值（`TTA_Mean/Min/Max`）全线掉点；
   - 仅真图多探针马氏距离（`ProbeMahal`）在真实微信上反向失效（`AUC 32.2%–35.9%`）；
   - 特征空间图块离散度（`crop_embed_disp`）全线低于随机（`33.3%–46.2%`）。
