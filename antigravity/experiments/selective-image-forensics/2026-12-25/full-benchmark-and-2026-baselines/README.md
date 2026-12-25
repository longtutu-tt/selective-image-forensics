# 全 11 套件 + 4 反事实 + 真实微信 + 2026 竞品同台主基准（2026-12-25）

本目录归档 Round 7 基于照片分组防泄漏 Fold-A/B 模型（只读引用 `codex/` 审计后的 `models.pkl`，原文件未改动）与标准第 $k$ 顺位 Split Conformal 口径完成的完整主表验证，系统对比了 2025–2026 竞品基线，并验证了**单侧正尾校准（`PosTailCal`）**与**无标签在线预算闭环级联**在全 11 套件上的综合表现。

## 文件清单

- [run_full_11suite_2026_benchmark.py](run_full_11suite_2026_benchmark.py)：完整可复现 CPU 基准脚本（62 秒完成全量 11 套件 + 4 反事实 + 微信 + 外部 SOTA + 级联评估）。
- [master_11suite_2026_report.txt](master_11suite_2026_report.txt)：全量原始精度报表。
- [master_11suite_2026_table.csv](master_11suite_2026_table.csv)：逐套件逐方法明细 CSV。
- [master_11suite_2026_summary.json](master_11suite_2026_summary.json)：机器可读完整结果。

## 核心结论摘要

1. **单侧正尾校准（`PosTail_q75_Grp`: $s(x) - \max(0, b(z) - \delta_{0.75})$，零假图、零调参）在 `PE-Core-bigG` 上全面帕累托占优于原版 `DiffCal_Grp`**：
   - 将 4 项非编辑反事实最大误报率 `CF-Max` 从 `Raw_Pool`（`RACE`/`RealStats` 等价口径）的 `27.75%`、`Raw_Grp` 的 `21.00%`、`Half_DiffCal` 的 `12.00%`、`SaySee_Grp` 的 `7.00%` 以及 `DiffCal_Grp` 的 `5.25%` 压至 **`4.50%`（严格 $\le 5.0\%$）**；
   - 同配置一致 WebP-50 低流行率精准率 `PPV(π=5%)` 从 `Raw_Pool 16.85% / Raw_Grp 19.52%` 提升至 **`51.56%`**（`WF-Chain TPR 91.00%` 高于 `DiffCal` 的 `88.80%`）；
   - 同时在 11-AUC（`88.52%` vs `88.33%`）、11-pAUC（`61.00%` vs `60.61%`）、`WF-Chain pAUC`（`84.23%` vs `82.38%`）、微信精确 40/59 检出率（`49.33%` vs `DiffCal 48.86% / Raw 48.93%`）和微信未修图实拍 `DOCCI` 误报率（**`0.0%`** vs `2.0%`）上全部优于 `DiffCal_Grp`。
2. **叠加局部图块汇聚（`2ViewLSE` / 全 5 裁剪 `Patch_LSE50`）实现排序与抗压双赢**：
   - `PE-Core-L` 上 `PosTail_q75_2ViewLSE_Grp`：`CF-Max = 3.25%`（严格 $\le 5\%$），同时 11-AUC（`81.84%` vs `Raw 80.85%`）、11-pAUC（**`48.66%` vs `Raw 44.86%`, `+3.80 pp`**）、11-TPR（`51.7%` vs `Raw_Grp 46.8%`）与微信 `Exact40-TPR`（`33.01%` vs `30.18%`）全部反超 `Raw`；
   - `PE-Core-bigG` 上 `5c_PatchLSE50 + PosTail_q75` 将真实微信精确同误报检出率拉至 **`51.81%`**（`Raw 48.93%`, `DiffCal 48.86%`），`PosTail_q75_2ViewLSE_Grp` 将 11-AUC 恢复至 `89.50%`（超 `Raw 89.41%`）、`OF-Reddit pAUC` 较 `DiffCal` 回升 `+6.80 pp`（`46.85% -> 53.65%`）。
3. **全 11 套件无标签在线预算闭环级联彻底治愈预算失控，且大幅碾压 2025 监督 SOTA**：
   - `DiffCal-Static-M20` 跨 11 套件调用率剧烈漂移（`12.2%..53.0%`），在真实微信上爆飙至 **`62.8%`**；
   - 我们的 **`PosTail_q75-OnlineB20`** 全程不看任何测试标签，把全部 11 套件调用率稳锁在 **`19.9%..20.4%`**（微信 **`22.1%`**），`CF-Max = 4.75%`（严格 $\le 5\%$），11 套件平均检出率 `58.7%`（高于 `DiffCal-OnlineB20` 的 `57.1%` 和 `Raw-OnlineB20` 的 `55.4%`），微信未修图实拍 `DOCCI` 误报仅 `2.0%`（`PosTail_q75_2ViewLSE-OnlineB20` 为 `0.0%` 误报 / `55.0%` 检出，比同预算 `Raw-OnlineB20` 的 `33.0%` 高 **`+22.0 pp`**）；
   - 同协议下外部监督 SOTA：`B-Free` 11-TPR 仅 `28.3%`（微信 `Exact40-TPR = 3.12%`），`DDA` 11-TPR 仅 `31.2%`（微信 `Exact40-TPR = 3.62%`）。
4. **必须诚实保留的两项边界**：
   - `mllml_clean` 上实测误报仍约 `14.8%–17.9%`（根因是其 44.9% 真图为网页配图/表情包等非摄影域，需按已知作用域边界配合 `LocOrth` 局部支持度门控处理）；
   - 在重度 6 步退化的 `WF-Chain` 上，`PosTail_q75` 虽比 `DiffCal` 回升 `+1.85 pp`（`82.38% -> 84.23%`），但仍低于未校准 `Raw`（`95.56%`），说明类别条件处理响应失配在强退化区仍存在客观折中（以约 `11 pp` 的 `WF-Chain` 局部排序代价换取 `WebP-50` 误报从 `21.0%` 压到 `2.75%`）。
