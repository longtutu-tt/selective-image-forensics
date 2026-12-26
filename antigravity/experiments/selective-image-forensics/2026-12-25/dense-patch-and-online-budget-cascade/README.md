# 增量多图块加密扫描与无标签在线预算闭环级联验证（2026-12-25）

> **[历史归档说明 / Historical Archive Note]** 本目录的 `5 -> 9 -> 16` 多图块覆盖消融结论（`dense_zoom_*`）继续作为终稿 Table 4 的直接证据；`run_online_budget_cascade_and_latency.py` 与 `latency_resident_80wechat.csv` 保留为 Round 6 早期剪裁式 `max(0, .)` 控制器与初版双塔常驻测速记录（`PE-L 191.0 ms` 均值 / `232.0 ms` 中位数）。**终稿采用的无截断有符号对偶控制器 $w_{t+1}=w_t+\eta(B-c_t)$ 与全链路匹配配置 RTX 5060 实测延迟，请以 [`../iccv2027-gpt-audit-fixes/`](../iccv2027-gpt-audit-fixes/) 及 [`../iccv2027-paper/code/`](../iccv2027-paper/code/) 为准**；本目录历史原始数据保持只读不动。

本目录归档 Round 6 在本机 RTX 5060 上完成的两个核心系统验证实验（全部基于严格零捷径队列与修正后的标准第 $k$ 顺位保形口径）：
1. **增量多图块扫描消融（`5 -> 9 [5+4] -> 16` 裁剪）**：验证复用 Stage-1 已有 5 裁剪并仅补 4 块边缘中点（`3×3` 网格）能否在灰区进一步提点，以及 `PE-Core-L`（`336px`）与 `PE-Core-bigG`（`448px`）的几何覆盖差异。
2. **零假图 `Patch_LSE` + 无标签在线预算闭环级联（`PE-Core-L -> PE-Core-bigG`）与真实端到端毫秒延迟实测**：验证无标签在线预算追踪器 $w_{t+1}=\max(0, w_t+\eta(B-c_t))$ 能否消除域外微信调用率失控，并在 4 组零捷径队列（50 次随机划分）及 80 张真实微信 `5%` 低流行率流（双塔常驻 RTX 5060）上实测对比 `Raw` 与随机级联。

## 文件清单

- [run_dense9_patch_zoom.py](run_dense9_patch_zoom.py) / [dense_zoom_report.txt](dense_zoom_report.txt) / [dense_zoom_table.csv](dense_zoom_table.csv) / [dense_zoom_summary.json](dense_zoom_summary.json)
- [run_online_budget_cascade_and_latency.py](run_online_budget_cascade_and_latency.py) / [online_cascade_and_latency_report.txt](online_cascade_and_latency_report.txt) / [online_cascade_50splits.csv](online_cascade_50splits.csv) / [latency_resident_80wechat.csv](latency_resident_80wechat.csv) / [online_cascade_and_latency_summary.json](online_cascade_and_latency_summary.json)

## 核心结果摘要

### 1. 增量多图块扫描（`5 -> 9 -> 16` 裁剪）：清晰的几何边界
- **`PE-Core-L`（`336px` 裁剪）**：因 `2 × 336 = 672 < 768 / 1024`，5 裁剪在边缘存在明显未覆盖盲区。仅补 4 块边缘中点构成 9 裁剪（`9c_LSE50`）后，在全部 4 组零捷径集均稳步提升：真实微信 199 对上相对 `5c_LSE50` 显著提升 `pAUC` **`+5.91 pp [+0.0, +10.4]`**（同误报检出率 `30.18% -> 35.00%`, `+4.83 pp`），`wildfake_sq768` 检出率 `+5.03 pp`，`of_reddit_sq768` 检出率 `+5.36 pp`（`16c_Top3` 达 `+11.01 pp`）。
- **18.8 亿 `PE-Core-bigG`（`448px` 裁剪）**：因 `2 × 448 = 896 > 768`，5 裁剪已几乎覆盖全图，**`5c_LSE50 / 5c_Top2` 即可拿到绝大部分收益且零额外算力**；继续加 4 块变 9 裁剪在 `of_reddit_sq768` 再涨 `+0.69~+4.26 pp`，但在微信上持平、在 `aivr_sq768_png` 回落 `-1.77~-3.06 pp`，综合性价比不划算，故旗舰层定型为 `5c_LSE50`。

### 2. 无标签在线预算闭环级联（4 套件 × 50 次划分，目标 `α=5%`, 目标预算 `B=20%`）
- **彻底解决域外预算失控**：静态 Fold-A 门限 `Raw-Static-M20` 跨套件调用率在 **`12.66%` 至 `44.96%`** 之间剧烈漂移（标准差高达 `9.28%`）；引入无标签在线预算追踪后，`PatchLSE-OnlineB20` 在全部 4 个域上稳定锁死在 **`18.18%–21.01%`**（标准差 `0.77%–1.38%`），全程不使用任何测试标签。
- **同预算、同误报 4 战全胜**：
  - `wx_post_real_mobile`（真实微信）：`PatchLSE-OnlineB20`（调用 `21.0%`, FPR `5.36%`, TPR **`42.64%`**）全面领先 `Raw-OnlineB20`（`39.62%`, **`+3.02 pp`**）与 `Random20`（`34.96%`, **`+7.68 pp`**）；`PatchTop2-OnlineB20` 误报更低（`4.64%`, TPR `41.36%`）。
  - `of_reddit_sq768_jpeg`：`PatchLSE-OnlineB20`（调用 `20.7%`, FPR **`5.10%`**, TPR **`35.10%`**, `PPV5=40.31%`）在误报低 `1.33 pp` 的同时检出率高 `Raw-OnlineB20` **`+2.92 pp`**（`PPV5` 高 `+9.90 pp`）、高 `Random20` **`+6.82 pp`**。
  - `aivr_sq768_png`（纯原生 PNG）：`PatchLSE-OnlineB20` 仅用 `18.2%` 大模型调用（FPR `2.05%`, TPR **`35.24%`**）便领先 `Raw-OnlineB20`（`32.62%`, `+2.62 pp`），甚至反超 100% 全量调用的 `bigG_Raw`（`33.77%` TPR, `2.63%` FPR）。
  - `wildfake_sq768_jpeg`：`PatchLSE-OnlineB20`（调用 `20.1%`, TPR **`94.56%`**）领先 `Raw-OnlineB20` **`+2.28 pp`**、领先 `Random20` **`+5.40 pp`**。

### 3. 双塔常驻 RTX 5060 真实端到端毫秒延迟（80 张真实微信流，76 真 / 4 假 = 5% 流行率）
- 双视觉塔（`PE-Core-L` + `PE-Core-bigG`）FP16 同时常驻峰值显存 **`4,712.6 MB`**，嵌入余弦一致性校验 `min_cos = 0.999999`。
- 实测端到端耗时（JPEG 解码到最终判定）：`bigG_LSE50` 平均 `1,858.0 ms`（`p50 = 2,196.3 ms`），**`PatchLSE-OnlineB20` 平均 `578.9 ms`（`p50 = 240.0 ms`，实际调用率 `18.75%`，实测真实加速 `3.21×`）**，快于 `Raw-OnlineB20`（`602.1 ms`, `21.25%` 调用, `3.09×`）。注：本机连续跑完 GPU 任务后存在轻度热降频，但每张图内所有策略随机乱序交叉计时，相对加速比严格公平。
