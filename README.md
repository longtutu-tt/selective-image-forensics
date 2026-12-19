# 图像鉴伪的选择性复核

一张图的真假分数接近阈值时，怎样用有限的计算预算，让复核改对的次数多于改错的次数？

[第九轮完整报告](experiments/selective-image-forensics/2026-12-19/false-alarm-controlled-review/) · [研究思路与纠偏](docs/research-log.md) · [全部插件](plugins/) · [迁移与核验](docs/migration.md) · [交互预算图](visualizations/review-budget.html)

本仓保存 2026 年 12 月 18 日至 19 日的研究记录。项目从“无法确定”这一输出出发，逐步发展为两项可分开检验的工作。**A** 使用真图建立局部统计参照，复核时不增加神经网络调用。**B** 使用小型带标签的校准集，在固定调用预算下挑选另一台冻结鉴伪器。两线的监督信息、成本与结论分别报告。整套系统仍使用已有的首轮鉴伪器。

## 最新结果

第九轮用 300 张真图定尺度、500 张真图定阈值、400 个匹配场景测试。随机传播再追加 JPEG75 后，固定搭档将假图检出率从 26.50% 提到 28.90%，平均真图误报率从 4.75% 降至 4.35%，实际额外请求占 7.61%。分歧选配与真图差分校正均未超过主要对照。收益集中在两个重建版本，SD 3.5 与跨库 N 仍接近无法区分。仅做无编辑缩放，240 张真图中就有 224 张低误差分数上移。

![第九轮的无编辑对照与等误报检验](experiments/selective-image-forensics/2026-12-19/false-alarm-controlled-review/chart.png)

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

## 复算与引用

从根目录运行 `python docs/check_history.py` 可核对迁入的 916 个文件。第九轮离线验证不需要下载神经网络或原图，使用 Python 3.13 和 [依赖清单](experiments/selective-image-forensics/2026-12-19/false-alarm-controlled-review/requirements.txt)。

```sh
cd experiments/selective-image-forensics/2026-12-19/false-alarm-controlled-review
python -m pip install -r requirements.txt
python code/verify9.py .
```

各轮评测对象和分母不同，不能直接把跨轮数字当作纵向排名。优先查看每轮的测试集、是否事后选择、误报与漏检。原图、受限模型权重和第三方论文全文未再分发。论文笔记与实验结果分开存放。

* [CINEMAE 与遮挡复核](papers/cinemae/notes.md)
* [ReSIDe 与首轮拒判](papers/reside/notes.md)
* [SaySee 与处理变化](papers/saysee/2026-12-18.md)
