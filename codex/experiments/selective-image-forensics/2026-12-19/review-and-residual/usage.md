# 研究插件

这份实验性代码只调用正在使用的原鉴伪器。依赖 NumPy、SciPy，传入连续 RGB uint8 的 512×512 图像字节。分数必须为与历史流程一致的判假分数。d 取 drct、bfree、resnetnd、dda，使用与首轮匹配的权重。每批按原顺序稳定排序，最不确定的 floor(n/10) 张提取局部证据，其余保留首判。小批不到 10 张不触发。

```python
from utility import run
# buffers 为原图 RGB bytes 列表。detect 是现有首轮函数，接收一批 bytes，返回一维判假分数
first = detect(buffers)
pred, log = run(buffers, first, detect, 'bfree')
# 禁用所有额外神经网络调用，仅测试局部补偿
local, detail = run(buffers, first, None, 'bfree', local_only=True)
```

结果 True 表示判生成，日志为（原始序号，动作，最高预计净收益）。最高收益为岭回归估计，可能失准，不应当作置信概率。保留原判时的数值也可能为负。若最高分不超过 0.02 则保持原判。模型只拟合过特定权重和预处理，输入不同要另测。各组 50 与 100 分别代表局部统计逆映射应用一半与全部修正，均不写回原像素。完整复核分支在调用之前就确定一个动作。flip 与 inverse 调用当前首轮一次，其他动作零次。多分支比较使用全量缓存作回放。该插件用于可复核实验，尚不建议作为生产自动改判流程。
