# A　条件残差研究插件

依赖 Python、NumPy、Pillow。输入 buffers 必须是顺序对齐的 512×512 RGB 原始字节，每图 786432 字节，或形状相同的连续 uint8 数组。p 为判假分数。首轮模型与读图流程由调用者提供。本插件只计算局部统计，不加载其他网络，不改写待测图片。当前结果未证明能稳定提升准确率，适合作为研究对照。

    import condition
    pred, selected, evidence = condition.review(buffers, p, mode="fixed")

True 表示生成。selected 给出入选索引，evidence 是该顺序下的统计证据，不能解释为概率。fixed 按批内离阈值最近的 floor(n/10) 个样本复核，并保持原判假数。free 允许改变批次判假数。single 对每张 |logit(p)| ≤ 0.5 的样本独立复核。批内样本少于 10 时前两种模式不触发。若加载自定义拟合结果，用 path 指定 .npz。

    import numpy as np
    from patches import local
    X = np.stack([local(buf) for buf in buffers])
    with np.load("conditional.npz") as f:
        par = dict(f)
    par["method"] = str(par["method"])
    z = condition.infer(X, par, side="lower")

lower 用于检验“生成图残差更易预测”，仅属探索。默认部署接口仍使用双侧证据，不能用测试标签事后按库切换。训练程序在完整包的 code/train7.py 中。

低误差方向可直接调用 condition.review(buffers, p, side="lower")。如需真正单张，再传入 mode="single"。探索性纹理对照可调用 texture7.texture_review(buffers, p)，只用 12 个原始统计量，不对图片再编码。它的目标是在真图中预测低误差证据，属于 O 出结果后的对照。插件未使用测试图拟合。
