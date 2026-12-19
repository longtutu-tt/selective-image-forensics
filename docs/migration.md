# 历史迁移与完整性

2026-12-19 按研究者要求，将本会话相关的研究记录独立迁至此处。旧仓保留历史。仅摘取本课题的路径和提交，未合并其他课题的历史。提交时间保留原记录，提交标识因独立建仓而变化。

| 阶段 | 原提交 | 本仓提交 | 文件变更数 |
|---|---|---|---:|
| 起点 | [3daabdea](https://github.com/longtutu-tt/ltt-/commit/3daabdea08b37050c6605dbd1948e5f3bd729fd0) | [c7abc216](https://github.com/longtutu-tt/selective-image-forensics/commit/c7abc216838f50c1228e0cc46e929073b8593a17) | 5 |
| 1 | [0b3925cf](https://github.com/longtutu-tt/ltt-/commit/0b3925cf2705c6179c3ef6ef9f6d3ca9def41e90) | [93b83175](https://github.com/longtutu-tt/selective-image-forensics/commit/93b8317556671caedf40d23e7b35d25c116f4fee) | 56 |
| 2 | [fc61abde](https://github.com/longtutu-tt/ltt-/commit/fc61abde1fde93ef37a9f61c5da0bfe0a1c43fca) | [8ced9ba8](https://github.com/longtutu-tt/selective-image-forensics/commit/8ced9ba8207ccd7b8a4cc46b8822a30a7947bf91) | 185 |
| 3 | [e9f434ba](https://github.com/longtutu-tt/ltt-/commit/e9f434bab95019dede37b22219a6fc77dd4c9660) | [7e17ec3a](https://github.com/longtutu-tt/selective-image-forensics/commit/7e17ec3ab2bb701dd78a7fe0b0f1e288fe71d50d) | 169 |
| 4 | [4b78ecd8](https://github.com/longtutu-tt/ltt-/commit/4b78ecd81767bc416fe6935e78f6acf5a2e62fb9) | [f3dfc204](https://github.com/longtutu-tt/selective-image-forensics/commit/f3dfc20479dec300a8ceb3a6d1a8dcd973f0a21a) | 146 |
| 5 | [31180b13](https://github.com/longtutu-tt/ltt-/commit/31180b1361621239313f185fcfca2c44c074e8b5) | [d91edbce](https://github.com/longtutu-tt/selective-image-forensics/commit/d91edbcef86129017fa53b67d8f9f393c086ba1f) | 115 |
| 6 | [70139a89](https://github.com/longtutu-tt/ltt-/commit/70139a896aa636e9f7c0eea8372e9dc2d3e88ee3) | [34a1beb2](https://github.com/longtutu-tt/selective-image-forensics/commit/34a1beb20ad7f230fe1457649f952cc83762d2c3) | 114 |
| 7 | [dee464a0](https://github.com/longtutu-tt/ltt-/commit/dee464a0b0ece6bb918bb62a7b40ff27dcc77eb1) | [c4333789](https://github.com/longtutu-tt/selective-image-forensics/commit/c4333789179e1207260032396ab3ed0c54c79e6b) | 126 |

新仓第七轮提交含 916 个历史文件，已逐个核对 Git 文件对象。可在仓库根目录运行 `python docs/check_history.py` 检查迁移时的文件内容。部分历史报告保留指向旧仓的时间点链接，建议按[首页](../README.md)浏览本仓。

## 独立交付物核对

七个完整复算包已按目录展开。第一轮略去 5 个 Python 字节码缓存。第四轮独立包的 extract.py 末尾多一空行，writeup.py 一空行多一空格，校验表相应不同，仓内使用原 Git 版本。第 2、3、5 轮独立报告的相对链接随本地文件名调整。以下补存独立下载版本和第四轮差异文件。其他相同的大包没有重复入库。

| 轮次 | 报告与复算目录 | 原始 ZIP 的 SHA-256 |
|---|---|---|
| 1 | [局部复核实验与复算包.zip](../experiments/selective-image-forensics/2026-12-18/patch-review/) | `31e0a4dcc30a8135fadef16f3b10a75ad5bcb75d6a74699f25218dc1053a3ab0` |
| 2 | [第二轮鉴伪实验与复算包.zip](../experiments/selective-image-forensics/2026-12-18/feature-transfer/) | `f0e08e97b0e5181c06a8b8762bde273171df9062edf80e6d20900ed319bf8624` |
| 3 | [第三轮实验与逐图复算包.zip](../experiments/selective-image-forensics/2026-12-18/processing-transfer/) | `e6ebeae1c4a520dbb8b0c99346205748879c3eedbb6786d77a5367439f034478` |
| 4 | [第四轮代码与逐图复算包.zip](../experiments/selective-image-forensics/2026-12-18/condition-inversion/) | `a4b4aaa8dabe23d17f552dc012c6fe63095982e0c46d602b3c5515610a995987` |
| 5 | [第五轮-实验代码与逐图复算包.zip](../experiments/selective-image-forensics/2026-12-19/review-and-residual/) | `e02127102e9075017a39422167966c7b78100e800e94ce220e7b80d2d9ca242f` |
| 6 | [第六轮-双线代码和逐图复算包.zip](../experiments/selective-image-forensics/2026-12-19/residual-and-peer-selection/) | `dd4d2862be084f73237c753396e20acdd932cddd4618e3ad2e7fa6c1605fb656` |
| 7 | [第七轮-双线代码与逐图复算包.zip](../experiments/selective-image-forensics/2026-12-19/conditional-residual-dynamic-peers/) | `893ecd6f8c11d6717deaabdae6ba5360c99aa7a50ffdc103320b7d6878a2301f` |
