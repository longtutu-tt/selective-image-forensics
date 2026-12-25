# P0/P1 2026 Baselines, Sensitivity & Novelty Update (`antigravity2/2026-12-25/p0-p1-baselines-and-sensitivity`)

本目录归档 2026-12-25 基于 **InsightPro 公开 API**（2026-12-01 快照，256,227 篇论文）与 2026 年 11–12 月 arXiv / OpenReview 实时查重后生成的 CVPR 2027 补强材料，严格遵守 `AGENTS.md` 多智能体隔离规范（仅写入 `antigravity2/`）。

## 文件清单与真实类型还原命令

因浏览器安全策略限制，源码与 LaTeX 文件均以 `.原后缀.txt` 格式归档：

| 仓库文件名 | 真实文件类型 | 用途说明 |
| :--- | :--- | :--- |
| `run_p0_p1_2026_baselines_and_sensitivity.py.txt` | Python 脚本 (`.py`) | 纯 CPU（~1–2 min）本地复现脚本：P0-1 竞品同台对比（`Raw+RACE-CP` / `SaySee` / `ReSIDe` AURC / `DZ95+DDA`）、P1-3 真图库规模 $N$ 与跨源偏移消融、P1-4 `mllml_clean` 机理诊断 |
| `related_work_and_positioning_patch_cvpr2027.tex.txt` | LaTeX 源码 (`.tex`) | CVPR 2027 Section 2（Related Work）替换稿、竞品定位对比表 `tab:related_taxonomy` 及 7 条已核验 BibTeX |
| `NOVELTY_AND_RELATED_WORK_2026_V2.md` | Markdown (`.md`) | 2026 查重与新颖性审计报告（InsightPro API + 2026.11–12 arXiv/OpenReview） |

### 本地还原与运行命令

```bash
# 在仓库根目录还原后缀
cp antigravity2/2026-12-25/p0-p1-baselines-and-sensitivity/run_p0_p1_2026_baselines_and_sensitivity.py.txt \
   antigravity2/2026-12-25/p0-p1-baselines-and-sensitivity/run_p0_p1_2026_baselines_and_sensitivity.py

cp antigravity2/2026-12-25/p0-p1-baselines-and-sensitivity/related_work_and_positioning_patch_cvpr2027.tex.txt \
   antigravity2/2026-12-25/p0-p1-baselines-and-sensitivity/related_work_and_positioning_patch_cvpr2027.tex

# 在 Windows 本机运行 P0/P1 纯 CPU 实验（结果自动写回本目录）
python antigravity2/2026-12-25/p0-p1-baselines-and-sensitivity/run_p0_p1_2026_baselines_and_sensitivity.py \
  --feat-root D:/research/vfm-risk-forensics
```
