# ReSIDe 与首轮拒判

## 2026-12-18

Zheng 与 Seidman，[Post-hoc Selective Classification for Reliable Synthetic Image Detection](https://arxiv.org/abs/2605.08574)。本次核读 arXiv v1，2026-05-09。

**问题概括。** 用户希望允许阈值附近的样本暂不表态，并把额外推理预算留给这些图。关注是否能作为既有鉴伪器的轻量扩展。

**原文。** 作者研究固定鉴伪器的选择性分类，报告末层置信分数在部分分布偏移下不能可靠排序错误。方法从中间层训练样本特征提取聚类中心，形成多层置信估计，再借助有标注的留出验证集优化组合。若部署端只有单个黑盒分数，无法原样复用这些中间层信息。

**本轮理解。** 拒判看能否避开错判，级联复核看能否减少全体错误，两个指标有区别。固定两模型的净收益可参照 [Jitkrittum 等，NeurIPS 2023，命题 3.1](https://arxiv.org/abs/2307.02764)。本项目没有复现 ReSIDe，采用两个既有鉴伪器的历史分数模拟直接替换。见[四组 4,000 张图的回测](../../experiments/selective-image-forensics/2026-12-18/README.md)。
