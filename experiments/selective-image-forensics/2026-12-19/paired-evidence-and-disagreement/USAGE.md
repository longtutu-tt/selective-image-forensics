# 轻量复核接口

A 和 B 作为独立实验使用，解压各自插件后从解压目录导入。均依赖 NumPy 和 Pillow。buffers 是每图 512×512×3 的 RGB uint8 连续字节串列表，p 是同序、范围在 0 与 1 之间的判假概率。单批至少十张时，按首轮绝对 logit 从小到大选择向下取整的 10%。少于十张不会复查。两条线都返回整批真假判决，其中 True 为判假。

## A　仅使用现有首分及局部信息

```python
import signal8
pred, selected, z = signal8.review(buffers, p, method="lower")
```

method 可选 lower、texture、processing、combined、left。默认 lower，left 为扣除代理后的读数。保持队列的首轮判假总数。附属模块只使用真图拟合。单图门限在 code/run8.py 中另作比较。主测中未验证稳定增益。

## B　选择后再调用

```python
import switch8
# get_scores(peer_name, indices) 只对 indices 指定的图运行所选鉴伪器
pred, selected, peers = switch8.review(buffers, p, "drct", get_scores)
```

首轮名称使用 drct、bfree、resnetnd、dda。get_scores 按参数索引顺序返回一维判假概率，列表长度必须等于索引数量。每张入选图片请求一次，不读取其余搭档的输出。训练分歧头使用 public256 的真假标签。分歧选配未超过静态基准。固定和校准对照的映射在 map.json 的 prior 项，具体实现见完整复算包 code/run8.py。请在目标域独立验证误报和漏检。
