# 冻结搭档选择和按需评分

需要 NumPy。解压后运行 python choose_public.py 或 python choose_public.py 64，使用公开校准表的前 256 或 64 条。行号、处理视图、RGB SHA-256 和分数都在 calibration.csv。每张图只有一行，首列 tag 表示旧组，rank 从零开始。原文件与分片获取方式见 peer-report.md 和 SOURCES.md。

    import peer
    mapping, strongest, table = peer.choose(P, y, names=["drct", "bfree", "resnetnd", "dda"])
    d = "drct"
    pred, selected = peer.review(p, lambda ix: score_only_these(mapping[d], ix))

P 每行同一张图同一处理，每列一个候选首轮，取值为 [0,1] 的判假分，y 为真 0 假 1。选配用带标签的固定开发集。测试时 p 为当前首轮的一维分数，score_only_these 由使用者接入，须按 ix 的顺序返回搭档分数。若已有全量搭档分可写 lambda ix: peer_scores[ix]。pred 为布尔数组，True 表示生成，selected 为索引。长度小于 10 时不调用其他模型。部署额外评分 floor(n/10) 张。程序不携带第三方权重。pairs.json 的 256 项是本轮固定映射。不要在测试集上重新选配。
