# 无额外神经网络的复核插件

需要 NumPy、Pillow。输入 p 是首轮判假分数序列，[0,1]。buffers 与 p 一一对应，每个元素为 512×512 RGB 字节流，HWC 连续 uint8，须与首轮裁剪或归一化之前的画面相同。只在复核时取用图像。模型不接受任意尺寸、不读取原编码头。示意代码在解压目录执行。

    from pathlib import Path
    import light
    pred, indices, evidence = light.review(buffers, p, mode="fixed", path=Path("raw39.npz"))

pred 为布尔数组，True 代表生成图。indices 是入选索引，evidence 与 indices 对齐，仅供重排和诊断。证据分本身没有校准成概率。默认 light.npz 为原先的真图变化校正旁路。mixture.npz 为在 J 上追加监督后的多方向残差，raw39.npz 只使用 39 维局部统计。后两者用过 J 的 800 张标签，属于同库探索实验。在 L 中 39 维结果略高、成本更低，差异未达显著。

- fixed 按批次复核最靠近 0.5 的 10%，向下取整，保持候选原判假数。长度小于 10 时不触发。输出受批次组成影响。
- free 同样选取但允许改变数量。
- single 对每张 |logit(p)| ≤ 0.5 的图片独立复核。即使单张也可运行，计算比例不固定。

不要叠加三种判决后再选更有利的结果。完整版代码、来源留出、按图指标和负结果在第六轮复算包。
