# ICCV 2027 Adversarial Red-Team Audit & Pre-Submission Patches

> **[历史归档说明 / Historical Archive Note]** 本目录中的 `run_redteam_ablation_patches.py` 保留为 Round 17 红队消融原始记录（其中早期的剪裁版控制器与门控脚本已由外部审稿复核指出并替换）。**最新权威代码与复验脚本请以 [`../iccv2027-gpt-audit-fixes/`](../iccv2027-gpt-audit-fixes/) 及 [`../iccv2027-paper/code/`](../iccv2027-paper/code/) 为准**；本目录中的 `CCFA_REVIEW_REPORT_ICCV2027.md` 与 `ICCV2027_REBUTTAL_PLAYBOOK.md` 持续与终稿同步更新。

本目录归档面向 ICCV 2027 投稿包的模拟 3 位领域审稿人 + Area Chair 红队毒舌预审报告，以及针对全部 P0/P1 高危攻击点的本地 CPU 实证补丁实验（100% 照片隔离 Fold-A/B 缓存，零测试集偷看）。

## 文件清单

- [REDTEAM_REVIEW_ICCV2027.md](REDTEAM_REVIEW_ICCV2027.md)：3 位模拟审稿人（理论保形 / 鉴伪鲁棒 / 效率系统）+ AC 汇总评语、P0/P1/P2 优先级矩阵与逐项修复闭环。
- [CCFA_REVIEW_REPORT_ICCV2027.md](CCFA_REVIEW_REPORT_ICCV2027.md)：严格遵循本地 `CCFA-Skills` (`ccf-paper-reviewer` / `ccfa-review-1` / `generic-7` / 14 节标准格式 + `check_prose_quality.py` 自动化文风检查 + `validate_version_comparison.py --report --mode full` 零错通过) 的正式审稿评分报告（当前校准总分 **`7/10` Lean Accept**，置信度 `4/5`）。
- [run_redteam_ablation_patches.py](run_redteam_ablation_patches.py)：一键复现全部 4 组补丁消融实验（$q / \beta / \eta$ 超参敏感性、11 套件逐数据集拆分与 40 张目标域重校准、6 宿主 Fold-A 零假图自动门控诊断、50 种子流顺序鲁棒性 + 与路由无关的 Bonferroni 联合界 + CPU 微秒级开销）。
- [redteam_ablation_patches_report.txt](redteam_ablation_patches_report.txt)：完整可读原始数值报表。
- [redteam_ablation_patches_summary.json](redteam_ablation_patches_summary.json)：完整 JSON 结构化结果，已直接回填至 `iccv2027-paper/` 的 `main.pdf` 与 `suppl.pdf`。
