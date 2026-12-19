# B　逐图选配研究插件

选择器只用首轮概率与 39 个低成本统计量。NumPy 可复算选配参数，读图和提取特征还需 Pillow。此处不分发任何冻结网络或测试原图。

    python refit_public.py public256
    python refit_public.py mixed256

同一套校准表每张一行。d = drct、bfree、resnetnd 或 dda。p 是一维判假分，buffers 在同一顺序下提供 512×512 RGB 原始字节。回调 get_scores(name, ix) 需要返回被选中的鉴伪器对 ix 这些图片的判假分，严格保持 ix 顺序。

    import route
    pred, selected, names, utility = route.review(buffers, p, d, get_scores)

pred 的 True 代表生成。selected 为候选图索引，names、utility 给出对应的复核器和未经概率校准的预测效用。每图最多调用一个复核器。默认 route.npz 使用 H/I 共 256 张。path="mixed.npz" 使用 H/I/J/K 各 64 张。positive_only=True 时只让预测收益为正的图片进入复核，跳过的 names 为空字符串。其他图片保留首判。算法按批内比例选取，少于 10 张时不触发。

支线未稳定超过静态最强搭档。建议同批保存不加复核与静态最强结果供审计。校准清单包含 RGB 哈希、固定来源行号、视图、特征、标签、四台分数。原始数据、权重出处见说明。

共识对照示例为 route.review(buffers, p, d, get_scores, agree_path="mixed.npz", fallback=strong[d])，其中 strong 用 map.json 的 prior.strong。两个模型意见不一致的条目使用固定搭档，utility 填入 NaN。不能同时开启 positive_only。共识规则校准图并集为 384 张，部署仍保持一张最多一台复核。
