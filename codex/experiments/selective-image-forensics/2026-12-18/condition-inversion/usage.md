# 轻量鉴伪复核研究插件

这些分支用来复现实验，不能据此对照片来源作确定性声明。只有局部独立头和传播几何估计可脱离现成鉴伪器使用。独立头在本轮盲测接近随机，不建议用于实际判定。包内无大型模型。单独使用 period.py 只需 NumPy。逆投影还需 SciPy。处理图像示例需要 Pillow。

```python
from PIL import Image
from plugin import readmodel, score_one, debias, batch, rerun
from lattice import estimate, invert
from period import phase

im = Image.open('input.png').convert('RGB')
assert im.size == (512,512)  # 以统一输入为准，无需再次缩放
buf = im.tobytes()
m = readmodel()
print(estimate(buf))            # 边长、插值核、拟合误差。512 / none 表示未通过
print(phase(buf))               # 强制估计 220 至 488，有放大先验才有意义
rgb, side, kernel, err = invert(buf)
print(score_one(buf,m))         # 独立线性头，输出 fake 和 local_logit
print(score_one(buf,m,.55))     # 有界局部项，首轮输入为判假分数
print(debias(buf,.55,'drct',m)) # 仅额外用真图校准的偏移，名称须与首轮匹配
```

批量输入要求一张图一项，buffers 是 RGB bytes 序列，first 是对应的原始 P(生成) 序列。d 取 drct、bfree、dda、resnetnd。批内按原始顺序处理并列，预算向下取整。少于 10 张时 10% 预算为 0。建议固定批次协议，不在待测集重设阈值。所接模型、裁剪与分数方向要和报告一致。

```python
pred = batch(buffers,first,'drct',m,'joint')  # 扫 30%，至多改 10%
pred10 = batch(buffers,first,'drct',m,'joint_10') # 只扫 10%
# detect 是调用者现有的同一首轮函数，接收一批 bytes，返回一维判假分数
pred2, trace = rerun(buffers,first,detect,mode='inverse',budget=.1)
```

inverse 严格按报告做等权 logit 融合，失败时重测原输入。effective 在失败时保留原分并跳过重测。flip 采用水平翻转，fallback 在无法反演时用翻转。后二者均为对照或事后诊断。侧重轻量时优先使用 period.py 做处理诊断。它没有无缩放类，不能直接拿来改真假判决。inverse 只适合整幅居中等比且末步插值的假设，彩色图片须为 512 方形的 uint8 RGB 字节。几何恢复结果使用反射补边供同一鉴伪器接收。若需未补边小图，请调用 lattice.project(buf,side,kernel)。
