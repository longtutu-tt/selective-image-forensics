# 图像鉴伪第七轮　真图条件取证与逐图动态选配

2026-12-19 · 用户希望沿第六轮提出的两条论文路线实际验证。第一条要求仅学习真图内部的条件关系，考察局部残差在新生成器、传播干扰下是否比 39 维局部统计更有用。第二条希望只看首分与低成本信息，在有限预算内选取最有互补价值的冻结鉴伪器。两线分开运行，无事后拼接。后续各轮延续双线，保留强基线与未改善结果。

[主线报告](A-report.md)　[支线报告](B-report.md)　[对照图](chart.png)　[主试验规则](lock.md)　[补充规则](holdout.md)

## 结论与边界

两条主检验均未通过。M 追加 JPEG75 上，真图双侧条件异常增益 −0.208 个百分点，动态搭档相对首轮 +1.354，相对静态最强 −0.313。事后重点追查的低预测误差在补充 O 上有正收益，但纹理对照也能复现。没有验证跨来源通用的生成指纹或动态选配优势，没有声称首创。本目录的结论均为项目实验，不代表原论文的结果。

## 样本与处理

本轮 2,560 张不同中心 RGB 哈希的测试原图，1,280 对，真假各半。M、N 各三视图，O 一视图，合计 6,080 个输入视图、24,320 个图像与模型组合。M、N 主表 21,120 行，补充表含 M、N 再压及 O 共 10,240 行，重复的 M、N 未再次计入总数。每组视图分别按四台等权，所有路由以 0.5 判假为默认阈值。原始概率未保证校准。

| 组 | 公开来源与抽样 | 使用情况 |
|---|---|---|
| H、I、J | [AIGC-Detection-Benchmark](https://huggingface.co/datasets/TheKernel01/AIGC-Detection-Benchmark/tree/c91d9024a5a77ef06e2ec681b53f9caf08675663/data)，480、320、800 张旧图 | A 只读真图拟合，B 用 H/I 公开校准，另有混合清单 |
| K | [CommunityForensics-Eval](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval/tree/7d4a74a88d2cac93b513c0853bf92c260eaceea0/data)，旧 JPEG 400 张 | A 真图开发、B 混合清单 |
| M | AIGC-Detection-Benchmark 的 13、17、23、27、34 号分片，256 PNG 统一放大 512。真 480，ADM、BigGAN、GauGAN、GLIDE、StarGAN、StyleGAN、StyleGAN2、VQDM 各 60 | 预先指定的主比较，旧库不同图片，含已知来源 |
| N | [theminji/ai-vs-real-20k](https://huggingface.co/datasets/theminji/ai-vs-real-20k/tree/7f15e6b97b5508fad51813c27893e4987cb71ef8/data) 分片 0、8。原标签为 0 AI、1 真，已反转为统一的 0 真、1 生成。使用公开 train 分片作项目外测。 | 当轮模块未使用该库训练。只评估跨库，不知道真实生成器，未审计所有标签或上游模型的预训练数据 |
| O | [WildFake cross_generator](https://huggingface.co/datasets/techjam-aigc/wildfake-eval-subset/tree/a24ae914e4fe8ae1956c671b4fcd902f5bca1a0d/cross_generator)，LAION 400 与 DALL·E 3、Midjourney v5、SDXL、GigaGAN 各 100 张。256 JPEG 统一放大至 512 | 观察 M、N 后新增，原始模型不重训。历史实验见过 WildFake 其他配置。参见 Hong & Zhang, WildFake, [arXiv:2402.11843](https://arxiv.org/abs/2402.11843) 及数据卡，研究用途遵守原许可 |

H/I/J/M 对应 test-%05d-of-00060.parquet，K 为 CompEval-%05d-of-00413.parquet，N 为 train-%05d-of-00009.parquet。清单中 part 从零、row 从 1 起。M、N、O 按统一 RGB 的 SHA-256 排除历史样本及当轮其他组。O 另按旧 WildFake 两分片的 ID 与文件名主干排重。中心哈希和来源名无法排除近重复、共享语义或不同图像库间的上游交叉。并未证明原始生成机制从未出现在首轮预训练中。

N 只取 RGB JPEG、短边 ≥512 的样本。候选真 616、假 1,782。用标准化后的原始宽高对数、两张量化表均值对数、中心裁剪缩略图亮度、对比度及梯度做线性和分配匹配，保留距离最小的 400 对。800 张完整 JPEG 量化表哈希完全相同，均为 4:2:0。只有 4 对原图宽高同时相同，真假原图高度中位数分别 800、1,024。裁剪 512 不保证历史采样一致。N 为有意筛选的压力组，不能代表这个库的总体准确率。M、O 随机配对。所有组均未匹配语义。

M/N 的 native 指统一 512 输入。recode 为逐对共享随机链，顺序打乱缩放、调色与 JPEG，边长 220–488，双三次、双线性或 Lanczos，饱和度 0.83–1.18，亮度 0.8–1.2，首压质量 55–93，再 JPEG 或 WebP 质量 38–87，双三次回到 512，最后 JPEG75。M、N、O 中间 WebP 分别 151、134、133 对。webp 视图从 native 独立缩小到 384，反锐化掩蔽后 WebP72，双三次回到 512。O 仅 recode。开发图 H/I/J/K 依次为 native、旧随机传播 unknown、再压 recode。模拟传播没有模拟平台所有历史行为。除离线评估外，模型没有读到处理参数、数据源、文件头或配对标签。

## 统计与费用

锁定的主比较为 M 追加 JPEG75，N 同链作外部压力测试。O 方向与共识对照在查看 O 之前写入 holdout.md，属于看过前两组后追加的探索。12 维及完整 39 维解释性回归在查看 O 后增加。两份锁定文件均为本地记录，未经第三方预注册。

所有区间为百分位 95% 区间，5,000 次按整对有放回抽样，四个首轮与各视图保留相关性。以现有路由和现有训练结果为条件，未在每次重抽样重新分流、重配对或重拟合。M/N 的主结果用 intervals.csv，O 和补充以 repeat-ci.csv 为准。补充重复评估使用独立随机种子，区间端点会略有不同。近分置换在同一数据组、视图、首轮内按首分排序，每 8 张候选一组，使用逐原图共用随机优先级置换 2,000 次，单侧 p = (1 + 不低于实测的次数)/2001。依赖组内可交换假设，未对探索比较做多重校正。严禁把多项事后比较中的正结果当成独立确认。

四个首轮采用[第六轮模型及权重清单](https://github.com/longtutu-tt/ltt-/tree/70139a896aa636e9f7c0eea8372e9dc2d3e88ee3/experiments/selective-image-forensics/2026-12-19/residual-and-peer-selection)。DRCT 使用 SD1.4 ConvNeXt-B 中心 224，B-Free 采用旧项目 512 单裁剪适配的 BFREE_dino2reg4，ResNet50NoDown ProGAN 缩小到 256，DDA DINOv2 ViT-L/14 + LoRA 中心 336。固定具体实现，未重新训练。CUDA 混合精度，离阈值小于 0.10 或每 20 批抽检 FP32。参照批判决一致。为比较候选集而缓存全部四台分数。额外 10% 为部署每个首轮的图像评分次数，绝非等同于增加 10% 端到端耗时。插件计时不含读取和第三方前向。

## 复算

从完整包解压根目录运行，Python 3.13、NumPy 2.5.4、pandas 3.1.0、Pillow 13.0.0、SciPy 1.18.1。无需网络、GPU、原图或第三方权重。

    python code/refit_public.py public256
    python code/refit_public.py mixed256
    python code/verify7.py .
    python code/verify_extra.py .
    python code/replay7.py .

最后一条在临时目录重建统计、重拟合参数、比较输出，不覆盖交付文件。计时另行保留，不在离线复算范围。code/plot7.py 依赖 Windows 微软雅黑。A、B 插件分别见 USAGE-A.md、USAGE-B.md。

- bank/*.npy 为原图 × 视图 × 16 × 25 的局部统计，前 13 维为原图描述，后 12 维为多质量残差。旧组 -P.npy 为对应首分，四列顺序为 drct、bfree、resnetnd、dda。新组首分为独立 CSV，含精度复核标记。prior39.npz 为第六轮对照。prior.csv 为旧校准清单。jpeg-meta.csv 只作采样审计。
- results 目录的 cases、gains、evidence、perms 为逐图决策、选配、证据和置换结果。metrics、intervals、budget、routing、null、ranking、sources、rankci 为主实验结果。repeat-*、switches、corr 为追加检验，texture 和 texture-counts 为事后纹理回归。分类列 1 表示生成，随机或置换列为判假的期望值，勿再次阈值化。with_ 自身列为占位，实际比较不允许自选。positive 跳过预测效用非正项，调用数与候选数不同。
- code/cohort.py、external.py、wild.py、bank7.py、prep7.py、scores.py、backbones.py 记录原始采样和推理过程。原图重建另依赖历史缓存、去重清单、数据分片、PyArrow、CUDA 和模型源码权重。补充 O 的分数按 o-鉴伪器名.csv 从原始评分目录复制至 bank。未分发原图、论文、外部权重或私有路径。保存旧版本代码和数据仅限本轮用到的部分。
