# 第五轮数据与复算

解压后在根目录执行以下命令。第一条只核对，第二条重新拟合并覆盖复算结果，建议先保留压缩包。

```text
python code/verify5.py .
python code/verify5.py . replay
```

参考环境为 Python 3.13、NumPy、Pandas。训练头为显式多输出岭回归。部署代码还需 SciPy。数据、系数和两份汇总使用相对路径。压缩包包含全体首轮概率、每个候选的额外视图概率、几何拟合质量与本轮实际使用的特征向量。没有原始图像、论文或神经网络权重。data/prior.npz 是第四轮真图逆映射、分数偏移和独立局部基准头的子集，重跑复算固定这些参数。results/gates.npz 是本轮拟合的选择器。先前分数与本轮新增神经网络分数是实测值，复算不再加载神经网络。

## 数据

- data/older.csv.gz 为 A–G 的 81,200 个首轮判决及选中 10% 的重测分数，data/new.csv.gz 为 H 的 5,760 个首轮判决及候选的三个视图。按 tag、view、det、id 对齐。y=1 是生成。side=512 表示几何模型未通过，非候选的重测分数为空。data/*.npy 的轴为原图、视图、39 维描述子。视图顺序采用相应文件第一次出现的顺序。data/historical.csv 为第三轮指定对照。数据来源、前处理和标签限制详见报告。
- results/decisions.csv.gz 每行含首轮、配对第二模型的输出和各方法判决。random 与 shuffled 两列是正确率的精确期望，不是逐图二分类结果。chosen.csv.gz 是候选动作。counts.csv 是每个条件的统计。summary.csv 先在来源内部等权平均，再跨组等权；fix、harm 是判决次数直接累计。contrast.csv 为成对差，lo 和 hi 对应增益，不是准确率自身。partners.csv 记录替换复核器的对照。
- adaptive 使用完整信息。no_patch 只用首分和几何信息在保留、翻转、反演之间选。margin 仅用首分。no_comp 允许使用局部信息选翻转或反演，禁用直接局部改判。local 禁用额外网络调用。transfer 用另外三台首轮的开发记录拟合。observed_only 禁用所有逆映射局部动作，保留未经修正的局部头、翻转与逆投影。all_or_none 允许整体补偿，禁用分组补偿。minus_* 只删除该单组动作，相关信息仍可能用于其他动作。only_* 是强制在候选上应用指定局部动作。cost_* 以完整选择器实际调用数为预算，从离门限最近的图中选。same_calls_* 只对完整选择器真正重测的同图采用其他重测策略。oracle_diag 使用真值，仅展示动作集合的事后上界，不能部署。
- 旧 single 为 0.1–0.9 固定范围的异模型融合，peer10 为 10% 固定预算版。flip_matched、inverse_matched、padonly_matched 复用第三轮融合公式。flip、inverse、padonly 是等权 logit。padonly 实现估计出的相同边长、常规 Lanczos 缩小、相同反射补边。该对照同时包含普通重采样与补边。geometry 在拟合失败时保留首轮。repeat 是同模型输入不变、复用首分的解析对照。原图不变且确定推理时该公式保持判决符号。real_bias 为只对候选做真图分数校正，real_bias_all 全量校正。
- newh.py 使用上一轮工作目录的历史哈希清单和 0–4 号公开分片，inference.py 用四台冻结检测器实测，prepare.py 整理缓存，testdeploy.py 验证真实像素输入。上述原始流程另需旧实验目录、PyArrow、Pillow、PyTorch、作者模型代码及合法权重，不是离线复算步骤。部署入口见 usage.md。
