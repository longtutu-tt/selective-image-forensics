# 轻量选择性复核插件

此版本是研究原型。将 sparse.py、sparse.json 和 swap.py 放在同一目录，安装 NumPy、Pillow。输入必须是同一中心 512×512 RGB 对应的冻结首轮 AI 分数，0 为真，1 为 AI。B-Free 和 DRCT 的参数不能混用。不得把其他鉴伪器的分数直接套在此阈值上。权重、首分计算和图片不随插件提供。

## 单张图

```powershell
python sparse.py bfree 0.52 sample.jpg
python sparse.py drct 0.48 sample.jpg --mode five
```

上面的分数是接口示例。默认 full 只在 16 块算 11 维取证特征。five 是消融，部分来源明显变差。reviewed 表示是否送审，decision 为最终二分类，0 真、1 AI。head_score 并非校准概率。保留“不确定”可查看 reviewed 并选择人工复核，实验的最终结果未拒判。文件短边小于 512 时，复核函数报错。不要静默缩放或旋转。

## 整批图

```python
from PIL import Image
import sparse
from swap import apply_batch

def center(path):
    with Image.open(path) as im:
        if min(im.size) < 512:
            raise ValueError("short side below 512")
        x, y = (im.width - 512)//2, (im.height - 512)//2
        return im.convert("RGB").crop((x,y,x+512,y+512)).tobytes()

def review_batch(paths, scores, detector="drct"):
    p = sparse.params(detector)
    buffers = (center(f) if abs(x-0.5) <= p["margin"] else None
               for f, x in zip(paths, scores, strict=True))
    return apply_batch(p, scores, buffers)
```

paths 和 scores 使用长度相同且顺序一致的列表。选择有意义的自然批次，不要把标签、数据来源或测试最优阈值用于分组。每批判假量等于首轮，改变的是被判假的图。单一类别的批次无法靠这个约束减少错误总数。只有单张图时，批量模式会保持原判。实际使用前要按业务批次和误判成本验证。
