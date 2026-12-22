# Codex 图像鉴伪研究

本目录保存用户确认属于 Codex 的 12 月 19 日及以前工作，以及 12 月 22 日的独立复核和修订。12 月 21 日材料位于 ../antigravity。后续只修改和提交 codex/，复制他人信息时在本目录记录来源。

[目录隔离规则](../AGENTS.md) · [迁移记录与用户更正](docs/repository-isolation-2026-12-22/README.md)

一张图的真假分数接近阈值时，怎样用有限的计算预算，让复核改对的次数多于改错的次数？

[第十二轮：口径修复、公平对照与实测延迟](experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/) · [第十一轮：2026 VFM 零假图差分校准与预算级联（含 CVPR 论文源码）](../antigravity/experiments/selective-image-forensics/2026-12-21/vfm-risk-forensics/) · [第十轮完整报告](experiments/selective-image-forensics/2026-12-19/counterfactual-subspace-and-value/) · [研究思路与纠偏](docs/research-log.md) · [全部插件](plugins/) · [迁移与核验](docs/migration.md) · [交互预算图](visualizations/review-budget.html)

本仓保存 2026 年 12 月 18 日至 19 日的研究记录。项目从“无法确定”这一输出出发，逐步发展为两项可分开检验的工作。**A** 使用真图建立局部统计参照，复核时不增加神经网络调用。**B** 使用小型带标签的校准集，在固定调用预算下挑选另一台冻结鉴伪器。两线的监督信息、成本与结论分别报告。整套系统仍使用已有的首轮鉴伪器。

## 最新结果

第十二轮修复分位数与 PPV 口径，补齐 Raw、固定半强度与 DiffCal 的相同数据对照。旧微信全部校准子集的精确平均在同为 4.88% 误报时，检出率为 48.93%、50.14% 与 48.86%。DiffCal 对特定传播误报有收益，域外排序与调用预算仍需独立验证。本轮保存真实端到端延迟、决策与交互记录，原目录 730 个文件未变。独立微信新批次尚未采集，协议已冻结。

第十轮在 290 个匹配新场景上检验处理响应投影和复核收益预测。正常再压变化能量仅剩 22.69%，但同场景重建与真图的差异也只剩 23.20% 至 24.46%。按局部收益选 10% 请求固定搭档，假图检出率从 22.33% 升至 25.92%，平均真图误报率从 3.88% 到 3.97%。与近阈值选图相比，检出率差的区间跨零，低假图比例和跨库结果未显示稳定优势。

![第十轮的变化能量与等误报复核](experiments/selective-image-forensics/2026-12-19/counterfactual-subspace-and-value/chart.png)

## 按问题阅读

| 轮次 | 原始报告、代码和逐图数据 | 最重要的检验 |
|---|---|---|
| 起点 | [拒判与局部重建](experiments/selective-image-forensics/2026-12-18/README.md) · [4,000 图回放](experiments/selective-image-forensics/2026-12-18/replay.csv) | 什么时候需要再看一遍 |
| 1 | [局部重建与少样本融合](experiments/selective-image-forensics/2026-12-18/patch-review/) | 可靠度加权、挖空区域与随机遮挡 |
| 2 | [特征消融与新来源](experiments/selective-image-forensics/2026-12-18/feature-transfer/) | 固定判假数量的相对排序、稀疏取块 |
| 3 | [传播处理与跨鉴伪器](experiments/selective-image-forensics/2026-12-18/processing-transfer/) | 同样的额外调用预算给谁 |
| 4 | [处理估计与反演](experiments/selective-image-forensics/2026-12-18/condition-inversion/) | 像素恢复能否转化为鉴伪收益 |
| 5 | [收益归因](experiments/selective-image-forensics/2026-12-19/review-and-residual/) · [残差旁路](experiments/selective-image-forensics/2026-12-19/review-and-residual/residual-report.md) | 正收益有多少依赖第二模型 |
| 6 | [单模型残差](experiments/selective-image-forensics/2026-12-19/residual-and-peer-selection/residual.md) · [公开校准选配](experiments/selective-image-forensics/2026-12-19/residual-and-peer-selection/peer-report.md) | 单图残差和静态搭档的独立贡献 |
| 7 | [条件取证](experiments/selective-image-forensics/2026-12-19/conditional-residual-dynamic-peers/A-report.md) · [动态搭档](experiments/selective-image-forensics/2026-12-19/conditional-residual-dynamic-peers/B-report.md) | 低预测误差与纹理混淆，换搭档的有效性 |
| 8 | [同场景重建与编辑、分歧选配](experiments/selective-image-forensics/2026-12-19/paired-evidence-and-disagreement/) · [原分析约定](experiments/selective-image-forensics/2026-12-19/paired-evidence-and-disagreement/PROTOCOL.md) | 排除场景差异后还有没有纠错信号 |
| 9 | [误报约束、无编辑控制与跨库检验](experiments/selective-image-forensics/2026-12-19/false-alarm-controlled-review/) · [方法](experiments/selective-image-forensics/2026-12-19/false-alarm-controlled-review/METHODS.md) | 实际误报相同，第二模型还能多检出多少 |
| 10 | [反事实响应投影、有限预算的收益预测](experiments/selective-image-forensics/2026-12-19/counterfactual-subspace-and-value/) · [方法](experiments/selective-image-forensics/2026-12-19/counterfactual-subspace-and-value/METHODS.md) | 去除处理响应保留了什么，10% 预算能获得多少全查收益 |
| 11 | [2026 VFM 零假图差分校准、保形风险控制与快慢级联](../antigravity/experiments/selective-image-forensics/2026-12-21/vfm-risk-forensics/) · [理论推导](../antigravity/experiments/selective-image-forensics/2026-12-21/vfm-risk-forensics/docs/theory_and_method.md) · [CVPR LaTeX 手稿](../antigravity/experiments/selective-image-forensics/2026-12-21/vfm-risk-forensics/paper/main.tex) | 冻结 2026 基础模型在严格 5% 误报约束下的跨传播链校准、无混杂 MLLM 评测与零假图快慢级联 |
| 12 | [统计修复、公平对照与实测级联](experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/) · [逐项决策与交互](experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/docs/决策与交互记录.md) | 一致配置 PPV、照片级外层验证、旧微信配对校准、Raw 级联与实测延迟，独立新批次协议冻结 |

## 复算与引用

从根目录运行 `python docs/check_history.py` 可核对迁入的 916 个文件。第十轮离线验证不需要下载神经网络或原图，使用 Python 3.13 和 [依赖清单](experiments/selective-image-forensics/2026-12-19/counterfactual-subspace-and-value/requirements.txt)。

```sh
cd experiments/selective-image-forensics/2026-12-19/counterfactual-subspace-and-value
python -m pip install -r requirements.txt
python code/verify10.py .
```

各轮评测对象和分母不同，不能直接把跨轮数字当作纵向排名。优先查看每轮的测试集、是否事后选择、误报与漏检。原图、受限模型权重和第三方论文全文未再分发。论文笔记与实验结果分开存放。

* [CINEMAE 与遮挡复核](papers/cinemae/notes.md)
* [ReSIDe 与首轮拒判](papers/reside/notes.md)
* [SaySee 与处理变化](papers/saysee/2026-12-18.md)
