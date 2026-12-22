# 图像鉴伪第六轮　残差证据与冻结鉴伪器选配

2026-12-19。用户希望把“冻结鉴伪器提供的互补信息”独立为支线，同时追问怎样从传播残差中找到真正有助于单图纠错的生成证据。用户希望选配方式轻量且可公开复算，主线少依赖外部网络。结果、解释与未来假设分开记录在 [主线报告](residual.md) 和 [支线报告](peer-report.md)。[对照图](overview.png) 为本轮汇总。

**后续沿用双线实验。** 每轮优先在同图、同处理上分别评估 A 无额外网络的局部证据和 B 冻结搭档，标明真图先验、额外标签和调用成本。A 至少保留 39 维、近分置换、单图门限和跨生成器对照。B 使用公开校准清单，保留最强其他鉴伪器、旧固定搭档、均匀随机、校准首轮与事后上界。两条线各自报告，不挑每个测试集的最优方法拼接。若当前批次缺失某台的同图分数，记录缺口。不预设可以分成两篇论文。

## 从分数与特征重跑

解压后在根目录执行。实际环境为 Python 3.13、NumPy 2.5.4、pandas 3.1.0、SciPy 1.18.1、Pillow 13.0.0。离线可运行，不会覆盖原始结果。

    python code/choose_public.py 256
    python code/verify.py .
    python code/rerun.py .

第一条只需 NumPy，第二条重新按图核算纠正和改错，第三条在临时目录重拟合、重复置换和聚类区间并比较输出文件。计时不复算。绘图脚本选用 Windows 微软雅黑，独立于核算。若使用其他平台，需调整 chart.py 的字体。protocol.md、lock.md、extra-lock.md 保留两次分析前的选择，后续的跨生成器重拟合、少样本、线性读出和分数校准敏感性均为事后补充。

- bank 包含旧组及 J/K/L 的特征、匿名哈希、处理参数、首轮分数和复算校准清单。特征轴为图、视图、通道。L 仅一个视图，无视图轴。通道前 39 为局部统计，后接 90 维多质量和 120 维错相响应。第五轮对照参数为 fifth.npz 和 constant.npy。
- results/metrics.csv 和 l-metrics.csv 分别汇总 J/K 和 L。cases、scores、permutations 的压缩 CSV 保留逐图判决、旁路分和置换分数。shuffled 和 random 为判假的期望值，不能按 0.5 再阈值化。with_ 自身列占位为原首轮，选搭档时排除自身。intervals 与 l-ci 为准确率及方法差，l-ranking 的 chance 行记录排序率本身。排名换向、校准头、样本数、生成来源留出与计时另见 by_generator、calibrated、few、heldout、runtime 等表。
- verify.py 的 rgb 参数需本机三组 RGB 缓存。原始实验使用该模式重提取入选图片并核对插件。部署代码使用 light.review 或 peer.review。真实输入要求与首轮预处理前的 512×512 RGB 完全相同，不能自行二次缩放。
- 两次协议文件对应工作区 SHA-256 为 protocol.md 68dfce4bf966dcbd7f0ceb2d8ee811ee5c6c75739deeeb3c263a9e1ebbf316d2、lock.md 85280f0e023cc3ac1dbb8c20c8cf7b5f98d7139b08b8a711e4d268847d7e69ce。仅本地流程留痕，未作第三方预注册。

## 数据与模型

J、L 和校准表来自 [TheKernel01/AIGC-Detection-Benchmark](https://huggingface.co/datasets/TheKernel01/AIGC-Detection-Benchmark/tree/c91d9024a5a77ef06e2ec681b53f9caf08675663/data) 的 test-%05d-of-00060.parquet，分片 part 从 0 起，row 从 1 起。J 和 L 使用 13、17、23、27、34，H 和 I 使用 0、1、2、3、4、5、6、7、11。K 来自 [OwensLab/CommunityForensics-Eval](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval/tree/7d4a74a88d2cac93b513c0853bf92c260eaceea0/data) 的 CompEval-%05d-of-00413.parquet。K 只保留 nsfw_flag 为 false 的条目。原始分片、图像、论文和预训练权重不随包分发，需按来源条款另行取得。

从底层重建依赖历史工作区、分片、第三方模型源码与权重。dataset.py、cf6.py、matched.py 负责采样，views.py、novel.py 负责传播，scores.py 和 backbones.py 负责冻结推理，bank.py、lbank.py、prep.py 生成可独立复算的数据。生成脚本使用的历史排重表和 RGB 缓存没有打包。从特征与首分复算结论无需这些外部资源。区别于重新跑四台网络。

| 分数列 | 公开实现及本轮输入 | 权重 SHA-256 |
|---|---|---|
| drct | [DRCT](https://github.com/beibuwandeluori/DRCT/tree/01aa7d0b6de903cf3208801f8f6b469edffbc762)，ConvNeXt-B，SD1.4，中心 224 | d3de0fe494bf345cb165334741cc2bc18bed62c3b858bc090ee406bd41d13861 |
| bfree | [B-Free](https://github.com/grip-unina/B-Free/tree/c6a9f898782fb466b29af01f21960b67415afb0e)，BFREE_dino2reg4，沿用本项目 512 单视图适配，首裁剪前向后复制至五位汇聚 | 5948ca78f4d94e820c250d24cdf155035b4a85960443800bfe6bb7f06bffe947 |
| resnetnd | [GANimageDetection](https://github.com/grip-unina/GANimageDetection/tree/543943cdf281df7417751e794109431d0975df88)，ResNet50NoDown ProGAN，缩到 256 | 4c9b97ff7bb51d49e23f72e44437bdacce5219afc5a09bbd0619d79ece2d8461 |
| dda | [Dual-Data-Alignment](https://github.com/roy-ch/Dual-Data-Alignment/tree/08d6b414a33826403b9096cfdb7758d5eae12dbb)，DINOv2 ViT-L/14 与 LoRA，中心 336 | b27a31d39374803ddeff02bfabb2be76e190b04300490cddfafb24f683f37e3e |

采用本项目既有预处理。结果只针对这些实现。首分在 CUDA 上使用 FP16 自动混合精度，距阈值小于 0.10 或每 20 批抽一批以 FP32 复算；因此单次评分可含精度复核。旧样本 FP32 参照批分类一致。路由预算以图像与模型评分计，不等于底层前向次数。全部 2,800 张新图对应 5,200 个视图和 20,800 个首轮判决。

## 复现范围

两份报告的数值是本项目实测。基准组与扩展组均未形成外部独立数据库验证。支线的开放选择过程可以用 CSV 和 NumPy 独立复算，代码不改变仓库访问权限。精确去重排除相同中心 RGB，未排除感知近重复。未经真实平台和域外验证，不建议作为单图证据作高风险决策。
