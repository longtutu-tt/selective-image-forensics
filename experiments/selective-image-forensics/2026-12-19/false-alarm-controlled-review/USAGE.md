# 有限预算的二次复核插件

在插件解压目录导入 gate9。依赖 NumPy 和 Pillow。包含 3 个视图的真图尺度、阈值和 300 张先导真图的统计描述，未附原图或鉴伪器网络。

```python
import gate9

# p 是一批同一台首轮模型的判假概率，顺序与 buffers 对齐。
# RGB 为 512×512×3 连续 uint8 字节串，每张一个。
pred_a, idx_a, _ = gate9.review(
    p, "drct", "contrast", view="recode", alpha=5, buffers=buffers
)

# callback(peer_name, ids) 按 ids 顺序返回指定搭档的判假概率。
pred_b, idx_b, peers = gate9.review(
    p, "drct", "strong", view="recode", alpha=5, callback=callback
)
# 若处理类别未知，可用同一规则，不需要输入图片的处理元数据。
pred_c, idx_c, peers_c = gate9.review(
    p, "drct", "strong", blind="envelope", callback=callback
)
```

* det 取 drct、bfree、resnetnd 或 dda，True 表示判假。idx 是实际复核的索引。只有选中的图片会发出请求，不调用默认和备选两台再挑结果。
* base 为定标首轮。A 可用 lower、texture、r39、contrast，必须给出 buffers。B 可用 strong、plattmix、switch、dynamic、overlap。B 必须有 callback，后三种还需要 buffers。随机搭档与等误报后验诊断没有作为部署模式。
* view 取 native、recode 或 webp，alpha 取百分数 1、5、10。blind 取 jpeg、mixed、envelope、tolerance 时，固定按 recode 的尺度和路由、alpha=5，支持 base、contrast、strong、switch、overlap、plattmix。blind 的三个视图来自相同数据库，不能保证外域误报率。
* 默认 budget=0.1，调用量最多为向下取整的 10%。小于 10 张的批次不会触发复核，未查的边界图按下界判决，可能漏检。order 默认 high，另可用 near。单图完整复核可用 budget=1.0，此时调用上限与主实验不同。
* 插件内置的阈值来自匹配筛选的 COCO 真图。真实部署应先用目标域独立真图校准和验证。不同权重版本、输入变换或打分方向可能让阈值失效。
