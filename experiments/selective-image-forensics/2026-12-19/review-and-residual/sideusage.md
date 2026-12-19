# 残差旁路插件

只需要 NumPy 和 Pillow。输入是首轮实际收到的 512×512 RGB uint8 连续字节，每张图对应一个生成类分数。先运行现有的一个鉴伪器。旁路只重编码图块并读取差分，不把变换图再次送入任何神经网络。

```python
from sidecar import run_side
# detect 表示调用者现有的首轮，返回形状为 (n,) 的生成类分数
first = detect(buffers)
pred, selected = run_side(buffers, first, 'bfree')
```

返回布尔标签和旁路实际计算的下标。True 表示生成。首轮名称为 bfree、drct、resnetnd、dda。给当前批次最接近门限的 floor(n/10) 张提取残差，少于 10 张不会改判。请保持与报告一致的预处理和权重。包内 residual.npz 为多质量对齐主方案，包含 90 维标准化统计、线性头和 4 套 3 参数门控。方法有监督。独立加载只需 sidecar.py、micro.py、residual.npz。实验代码不能证明某张图片的真实来源。

部署降级建议为保留首判，旁路只记日志。旁路会随 JPEG 实现、颜色空间、缩放和同批样本组成变化。原有几何选择器是本轮对照，使用不同的代码入口。
