# 第十轮按需复核插件

插件解压后只需 NumPy 和 Pillow，调用方提供统一首分与按索引取分的函数。没有附带神经网络。默认用再压条件的校准参数，实际传播未知时切勿假设标定有效。

```python
import module10

# 概率 p 对应首轮 DRCT 输出，值越大越倾向为假。
# buffers 与 p 同序，每个元素是 512×512×3 的 RGB uint8 连续字节串。
labels, ids = module10.review(p, "drct", "remove6", buffers=buffers)

# callback(name, ids) 按照传入顺序返回选中图片的搭档判假概率。
labels, ids = module10.review(
    p, "drct", "value", view="recode", pct=10, buffers=buffers, callback=callback
)

# 仅用首分的分流与保守阈值
labels, ids = module10.review(p, "drct", "score", callback=callback, safe=True)
```

* 返回整批判决和复核索引。True 表示判假。det 可选 drct、bfree、resnetnd、dda。view 可选 native、recode、webp，表示已知的处理条件。请先核对原模型和预处理版本。
* base 使用首轮分位阈值。A 的 remove6 去掉六个处理响应方向，remove0、remove3、remove9 作维数对照，keep6 仅保留这六个方向，random6 保留随机六维，lower 与 r39 是历史基线。仅对入选图片提取局部特征。
* B 的 value 使用局部统计和首分估计复核收益，unit 去掉额外误报代价。两者均需先计算全批的 39 维局部统计，未调用其他神经网络。score 只用首分预测收益，near 选最接近先导阈值的图，zero 选 Platt 校准后最接近零的图，random 为固定种子抽样，full 获取全量搭档判断。B 均需要 callback。
* pct 可取 5、10、20，以百分数指定预算，向下取整。full 始终按 100% 调用。默认阈值由 500 张真图模拟相同批次路由得到，safe=True 为逐图最大分数校准的保守方案。两者在新域均须重新验证。等误报后验分析不用于部署。
* 这是一组研究对照。模型未被验证适用于任意来源、生成器或压缩链。使用计算代价、标签和边界见完整实验报告。
