# 第四轮复算说明

先读报告、protocol.md、lock.md、ablation.md 和 appendix.md。所附数据不含原图、论文 PDF、登录信息、外部代码权重。phase3 只含本轮使用的旧分数和索引。phase4/data 是逐图手工特征，phase4/results 是汇总、逐图记录和参数，code 是脚本目录。A 至 G 分别是 fresh、bench、small、known、stream、ext、reserve。y=1 为生成，view=unknown 为随机链末步双三次，linear 为同链末步双线性。png、sd 是 F 的子组，随原批执行选图后拆分，不能与 F 重复计入。

### 跑通复算

Python 3.13.3。实测 NumPy 2.5.4、Pillow 13.0.0、scikit-learn 1.9.1、SciPy 1.18.1、pandas 3.1.0。进入解压根目录，在副本执行后续命令。第一条直接核对现有发布数据，之后各条会覆盖对应结果。

```text
python code/verify.py phase4
python code/replay.py phase4
```

replay 只读手工描述子和实测分数，重新拟合 800 张真图的条件模型、温度、160 张真图的四组偏移、240 张有标注开发图的独立头和留出首轮的融合头。像素滤波系数沿用发布值。随后重新统计像素重测、缩放重测、纠错、配对区间。机器精度、依赖版本和随机数实现可能带来微小差异。复算不包含原始图片的重新解码和 GPU 前向。原始数据和模型需按各自许可另备。

### 原始流程对应脚本

- 旧图及冻结模型来源见报告和上轮公开记录。views.py、novel.py 是传播操作。使用新图时 download_aigi.py 指定目录和分片 1 7，external.py 先生成 F，再带 reserve 参数取 G，依赖 PyArrow、Pillow 和历史去重清单。F/G 两份索引的行号从 1 起计。
- calibration.py 与 infer4.py 生成校准和开发分数。fit4.py 用真图对拟合处理偏移与像素滤波。pixel4.py 生成重测输入。train4.py、eval4.py 为分类头及主表。训练集上的处理识别无需读取生成图。G 的估计器只用像素，无训练。
- lattice.py 与 period.py 估计缩放，recover_g.py 对 F/G 的重建误差计分，stress.py、periodtest.py 评估后续干扰。retest.py、auditgpu.py 只重测每组每视图每首轮最不确定的 10%，两种对照分别运行，实测分数保存在 phase4/audit-鉴伪器-鉴伪器.csv，映射在 results/audit-鉴伪器.csv。
- compare.py 计算分层配对区间，bench4.py 计时，verify.py 核对逐图指标和区间中心。ci.csv、second-ci.csv 的区间针对 delta。pixel-summary 的 before、after、psnr、old_shift、new_shift 是该组全量复原诊断，共享于同组不同路由行。expected.csv 的 expected 是开发模型输出的净收益之和，并非真实收益。
- audit 表 inverse 为等权融合，inverse_alone 为重测替换，effective 为拟合失败保留首轮，fallback 为失败时改用翻转。lattice.csv 中未处理基准只核对边长。原随机链的最后缩放前末帧只用于评价，在预测时不可见。period.csv 的 native 指随机链后无追加压缩。stress.csv 的 crop_center 评估旧尺寸可否恢复，裁剪后存在新的插值。
- GPU 部分依赖作者仓库和对应权重，完整调用需要按旧记录的相对布局准备，不能直接用随附表格重跑神经网络。所用 AI 图像基准与模型均遵循原发布者条款。
