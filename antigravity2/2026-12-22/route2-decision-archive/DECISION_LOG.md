# 科研决策账本（Decision Log — 2026-12-22）

- **项目仓库**：`https://github.com/longtutu-tt/selective-image-forensics`
- **专属隔离工作区**：`antigravity2/`
- **对应论文**：*Differential Risk Calibration and Budgeted Cascades for Frozen Vision Foundation Models in AI-Generated Image Forensics*（CVPR 2027 投稿草稿，第 11 轮 `vfm-risk-forensics`）

---

## D-01：论文初稿核心漏洞识别与文本/图表勘误
- **时间**：2026-12-22 11:29 (JST)
- **依据**：通读 `main.pdf`（10 页）与 `suppl.pdf`（5 页）
- **关键发现**：
  1. **真实微信实验（Table S9）叙事风险**：冻结阈值下 Raw 的 Post-WeChat FPR 为 3.0%（T@5: 51.0% All / 72.0% DOCCI），而 DiffCal-Grp 为 18.2% FPR（T@5: 48.0% All / 67.0% DOCCI）。正文仅在不对等 FPR 下宣称 DOCCI +17.0 pp，容易被审稿人狙击。
  2. **Proposition 1(3) 条件期望缺口**：$\mathbb{E}[r_0 \mid z_{\text{dst}}]$ 与 $\mathbb{E}[r_0 \mid z_{\text{src}}]$ 对有损变换不相等，无法推出“精确抵消”，需改写为逐样本路径差分 + 带残差统计建模目标。
  3. **超球面几何脱节**：$z \in \mathbb{S}^{d-1}$ 上沿 $w$ 方向移动会导致 $\|P_\perp z\|_2 = \sqrt{1 - (z^\top w)^2}$ 收缩，Eq. (6) 未像 `LocOrth` 那样做赤道归一化 $u(z) = P_\perp z / \|P_\perp z\|_2$，导致欧氏平移不变性不等于球面测地不变性。
  4. **6 处提交前必改勘误**：未定义内部代号 `U1-B` 泄露至 Fig. 3(a) 与 Table S8；`suppl.pdf` Sec. 3 漏列 Table S9；Fig. 2(a) 符号 `†` 与正文“asterisked (`*`)”不符；Fig. S3 图注及 SigLIP2-ZS 8.2% 与正文 Table 2 的 3.5% 冲突；30 splits (bigG) vs 50 splits (PE-L) 表述不一致；代码变量名（`mllml_chain`、`min_side`）与未定义缩写 `CDR` 混入正文。
- **决策**：全部列入改稿必改清单。

## D-02：复核 GPT/Codex 本地审计结果并重新界定论文核心价值
- **时间**：2026-12-22 11:34 (JST)
- **依据**：核对仓库源码 `eval_step1_continuous_cal.py` / `eval_step3_risk_and_cascade.py` 及本地复算日志
- **采纳的 GPT 实锤修正**：
  1. **Split Conformal 分位数 off-by-one**：`n=40, α=5%` 时原 NumPy `higher` 取第 40 小（最大值，平均 FPR 2.44%），标准公式应取第 39 小（平均 FPR 4.88%，此时微信公平对照 Raw 48.93% vs DiffCal 48.62%）。
  2. **PPV 跨配置拼表**：原 `15.6% → 69.8%` 拼接了不同拟合配置；一致配置重算结果为 Raw+Pool `16.85%`、Raw+Grp `19.52%`、DiffCal+Grp `55.54%`。必须全面替换为一致配置数值。
  3. **真假图处理响应异质性**：模拟传播后 DiffCal 将真图平均绝对漂移从 `33.42` 降至 `28.49`，却将生成图漂移从 `22.45` 升至 `39.79`；自适应方法在 Reddit 上将 93% 真图退回 Raw 但仅 48% 假图退回 Raw。
  4. **48 张截图小样本二项区间**：2/48 = 4.17%，95% 区间为 `[0.51%, 14.25%]`，仅可报告样本误报率，不可宣称总体保证。
- **对 GPT 评价的修正意见**：
  - GPT 用单域事后 1%–5% 局部 ROC（pAUC）否定 DiffCal 的跨域价值，混淆了**单域事后 Oracle 排序**与**跨未知压缩格式的单一冻结阈值零点对齐**。在一致配置下，DiffCal+Grp 仍将 WebP50 PPV 从 `19.52%` 提升至 `55.54%`（近 3 倍）。
  - 论文叙事应从“全域排序提升”收缩为 **“Ranking–Calibration Trade-off（以轻微单域排序代价换取跨未知压缩链的统一阈值零点对齐）”**，并把固定半强度收缩（Tikhonov shrinkage）及真假响应异质性作为核心机理分析。
- **决策**：采纳全部工程/统计修正，同时保留并重塑跨格式统一阈值校准的核心叙事。

## D-03：启动路线 2 诊断实验（球面赤道归一化 + 主动差分响应残差）
- **时间**：2026-12-22 11:41 (JST)
- **决策内容**：在不破坏原仓库任何文件的前提下，编写独立实验模块 `code/run_route2_spherical_and_probe.py`：
  1. **实验 2A（Spherical-Equatorial Eq. 6）**：在 Eq. (6) 中用 $u(z) = P_\perp z / \|P_\perp z\|_2$ 消除 $\mathbb{S}^{d-1}$ 上的径向收缩耦合，验证是否缓解 Reddit / WildFake 假图误伤。云端自检已证实：沿 $w$ 的球面测地纬度偏移下，欧氏版存在 `2.127e-3` 偏置漂移，球面版降至 `3.903e-18`。
  2. **实验 2B（Active Differential Response Residual $r_{\text{probe}}$）**：检验待测图施加标准轻量变换 $T$ 后的残差 $r_{\text{probe}}(x, T) = (\phi(T(x)) - \phi(x))^\top w - (p_\lambda(\phi(T(x))) - p_\lambda(\phi(x)))^\top \hat{o}$ 能否把真假图漂移差（`28.49` vs `39.79`）转化为参考无关的无假图鉴伪信号（注意与 RIGID 区分）。
- **状态**：代码已通过 `--self-test` 数学自检，待本机对接 `features/` 缓存运行。

## D-04：云端每小时 GitHub 监测定时任务
- **时间**：2026-12-22 11:46 (JST)
- **决策内容**：因云端无法直接访问本机磁盘/GPU 且定时任务最高频率为每小时一次，已创建定时任务 **“监测科研仓库更新并规划实验”**（每小时大约整点检查 `longtutu-tt/selective-image-forensics` 与 `longtutu-tt/ltt-` 的新提交，仅在有更新时触发审查与下一步规划）。

## D-05 & D-06：确立 `antigravity2/` 专属多智能体隔离目录铁律
- **时间**：2026-12-22 11:43 – 12:17 (JST)
- **用户指令**：
  - 每一个决策（含完整交互内容）都必须记录在一个隔离文件夹中放入仓库。
  - 在仓库中新开独立目录 `antigravity2/`，之后本 Agent **只把内容提交到 `antigravity2/` 上**。
  - 每个隔离目录允许 copy 其他隔离目录的信息在自己的隔离目录里面进行修改，但**严禁修改其他 Agent 工作的隔离目录**。
- **执行动作**：所有文件统一归档并提交至 `antigravity2/2026-12-22/route2-decision-archive/`。
