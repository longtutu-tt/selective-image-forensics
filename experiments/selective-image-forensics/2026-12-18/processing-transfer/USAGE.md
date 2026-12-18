# 选择性复核工具

依赖 Python 3.11+、NumPy 和 Pillow。包内没有首轮或第二个鉴伪器的权重。所有输入分数均为同一幅当前图片的 AI 类分数，范围 [0,1]。0 表示真实，1 表示生成。门限和系数沿用本轮实验。属于科研原型，不能单独作为认定真伪的凭据。

## 单张输入，选择性使用另一个模型

```python
from routing import review_single

# first_ai 和 peer_ai 分别是你的模型推理函数，均输出生成类别分数。
def check_one(image, first_ai, peer_ai):
    p = float(first_ai(image))
    return review_single(p, lambda: float(peer_ai(image)))
```

当首分在 [0.1,0.9] 时才会调用 peer_ai。实验里 B-Free、DRCT 和 ResNet50NoDown 的复核器用 DDA，DDA 的复核器用 B-Free。换模型前要验证输出方向和互补性。该规则不训练新网络，但被调用的鉴伪器都已有权重。

## 整批输入，固定额外模型预算

```python
from routing import apply_budget

def review_ten_percent(paths, first_scores, peer_ai):
    def second(selected):
        return [peer_ai(paths[i]) for i in selected]
    return apply_budget(paths, first_scores, second, method="confidence",
                        fraction=0.10, keep=False)
```

返回最终判定数组、需要复核的样本下标、提取局部特征的样本下标。confidence 不需要读取局部图片。可将 method 换为 real、pair、anchor，分别测试真图异常度、共享少样本或同批伪标签。keep=True 只在被选中的子集中保留原判假总量，可能无法纠正单边类别偏差。

## 不使用额外网络，复现本轮真图方案

```python
from real_review import apply
from flex import apply_local

# paths 和 first_scores 是顺序一致的列表。
def audit_local(paths, first_scores):
    q, sent = apply(paths, first_scores, budget=0.30)
    guard, evaluated = apply_local(paths, first_scores, mode="cap_real")
    return q, sent, guard, evaluated
```

默认按原始 RGB 中心 512 读取。已执行过处理的图片要传入实际处理版本。短边不足 512 不自动拉伸。若直接传入 RGB 缓冲区列表，将 reader 参数设为 lambda b: b，每个元素应为 512×512×3 字节。cap_pair 为 240 张标签拟合的共享对照。anchor 借用高置信伪标签，需额外提取同批锚点特征。只用真图的排序方案在本轮多项实验出现退化，留作复现实验。批量接口至少需要一个真判和一个假判才能交换结果。

用 rescue.review 可测试类别单边时的分位抽查。该实验依赖当批构成，不作为默认方案。

## 精确提前退出

用 exact.review_exact(p, callback) 或 exact.batch_exact(first_scores, run_peer)。回调只在首轮 logit 位于 [−3,3) 时调用。输出和每张都做首轮 logit 加 0.5 倍截断到 [−6,6] 的第二个 logit 完全一致。不能替代概率平均公式。单图入口返回 decision 和 reviewed，批量入口返回决策数组与查询下标。此界只对实数融合分数做二分类，不能用来恢复跳过的第二个原始概率。
