# 补充实验复算

在解压根目录用 Python 3.13 运行。依赖 NumPy、SciPy、scikit-learn、pandas 和 Pillow。先执行 code/reproduce.py 可复算两部分，单独执行以下命令只复算新增的残差实验。

```text
python code/sidetrain.py .
python code/sideci.py .
```

side 目录文件是 90 维描述子，data 目录包含 39 维旧统计、冻结首轮逐图分数、原始真值、匿名哈希与双模型对照。side 文件轴顺序为原图、视图、特征。I 的视图顺序为 native、unknown、recode、webp，后三个依次为未知传播链、相同链再压 JPEG75、相同链再压 WebP75。H 的前三种视图定义相同。resdata.py、newi.py、iscores.py 和 sideprep.py 对应原数据生成和实测过程，依赖旧工作区和外部原图、GPU 权重、PyArrow 等，不是从汇总复算所需的步骤。

results/side-metrics.csv 是逐处理、逐模型计数，side-summary.csv 的区间针对相对首轮准确率变化。side-pair.csv 是同图额外受压后相对压缩前的准确率变化之差，loss_avoided 为正代表减少损失。side-contrast.csv 是方法间差异，side-stability.csv 给出旁路分数的排序和稳定性，paired_norm 用处理前标准差归一化，防止仅靠缩小打分范围显示更稳定。side-cases.csv.gz 和 side-evidence.csv.gz 分别保存判决与旁路分数。side-check.csv 是重新从 RGB 计算的 28 批核验与计时。main 为程序入口，输出前缀 side-* 区别于前半轮选择器。为便于分发，包内不含原始图像、论文、外部模型和下载分片。

打乱、常数替代和归一化对照为事后机制诊断。运行 python code/shuffle.py . 和 python code/specificity.py . 可复算。side-shuffle.csv 记录条件置换的精确期望和区间，center.csv 为中心化或批内常数替代对照，sign.csv 给出对齐前后旁路自身翻转率的差值。
