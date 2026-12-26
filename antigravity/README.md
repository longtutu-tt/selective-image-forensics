# Antigravity 图像鉴伪研究（ICCV 2027 零假图通用鉴伪插件）

本目录归档 Antigravity 线的全部图像鉴伪实验、理论证明、匿名投稿包与复审记录。为便于审阅与复现，首页按“**权威终稿 → 完整实验索引 → 历史基线归档**”分级呈现；2026-12-21 历史迁移的 109 个已跟踪基线文件保持原样未动。

## 一、权威终稿入口（Start Here — ICCV 2027 Canonical）

| 交付资产 | 路径 | 说明 |
|---|---|---|
| **ICCV 2027 匿名投稿包** | [`experiments/selective-image-forensics/2026-12-25/iccv2027-paper/`](experiments/selective-image-forensics/2026-12-25/iccv2027-paper/) | 严格 8.00 页正文 `main.pdf` + 补充材料 `suppl.pdf` + 4 张主图 & 3×3 定性图 + 自包含匿名代码包 `code/`（`5/5 PASS`）+ Overleaf/OpenReview 打包件 `release/` |
| **外部审稿全量复验归档** | [`experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes/`](experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes/) | 无截断有符号定理 2 对抗回归、18/18 格纯 Fold-A 门控、50 次划分 Target-40 实测 `(FPR, TPR)` 与全 11 宿主精确同误报 `95% CI`、全链路匹配配置 RTX 5060 双塔常驻测速 CSV |
| **审稿报告与 Rebuttal 手册** | [`experiments/selective-image-forensics/2026-12-25/iccv2027-redteam-audit/`](experiments/selective-image-forensics/2026-12-25/iccv2027-redteam-audit/) | 官方 CCFA-Skills 审稿报告与 OpenReview Rebuttal 防弹问答手册 |
| **2026-12-25/26 完整实验地图** | [`experiments/selective-image-forensics/2026-12-25/README.md`](experiments/selective-image-forensics/2026-12-25/README.md) | 清晰区分权威终稿、核心基准（12 鉴伪器 / 33 队列 / 微信+小红书双真实平台 / SaySee / 因果证伪）、历史初探只读留档与会话台账 |

## 二、核心实验与日志直达

- **会话台账、流程图与实验总清单**：[`session-audit-and-alignment/`](experiments/selective-image-forensics/2026-12-25/session-audit-and-alignment/)
- **主基准（11 套件 + 4 反事实 + 微信）**：[`full-benchmark-and-2026-baselines/`](experiments/selective-image-forensics/2026-12-25/full-benchmark-and-2026-baselines/)
- **第二真实社交平台（小红书 `n=200` + 水印消融）**：[`real-xiaohongshu-platform/`](experiments/selective-image-forensics/2026-12-25/real-xiaohongshu-platform/)
- **与 SaySee (2026) 全 6 宿主正面横评**：[`saysee-head-to-head/`](experiments/selective-image-forensics/2026-12-25/saysee-head-to-head/)
- **6 大 2024–2025 顶会端到端 SOTA 插件横评**：[`sota-6detectors-plugin-benchmark/`](experiments/selective-image-forensics/2026-12-25/sota-6detectors-plugin-benchmark/)
- **6 个 VFM 宿主泛化基准**：[`multi-host-plugin-benchmark/`](experiments/selective-image-forensics/2026-12-25/multi-host-plugin-benchmark/)
- **假图全流行率 $\pi \in [5\%,70\%]$ 与 $\alpha$ 切档**：[`prevalence-and-operating-point-audit/`](experiments/selective-image-forensics/2026-12-25/prevalence-and-operating-point-audit/)
- **12 组预压缩格式因果证伪与 `768×768` 零捷径验证**：[`prehistory-format-killtest/`](experiments/selective-image-forensics/2026-12-25/prehistory-format-killtest/) & [`active-redeg-probe-falsification/`](experiments/selective-image-forensics/2026-12-25/active-redeg-probe-falsification/)
- **历史初探只读归档（`5→9` 裁剪消融保留，旧级联/旧测速已由 `iccv2027-gpt-audit-fixes/` 替代）**：[`dense-patch-and-online-budget-cascade/`](experiments/selective-image-forensics/2026-12-25/dense-patch-and-online-budget-cascade/) & [`flagship-pareto-comparison/`](experiments/selective-image-forensics/2026-12-25/flagship-pareto-comparison/)

## 三、历史基线与协作规则

- [VFM 差分校准与级联实验（2026-12-21 历史基线，109 文件原样保留）](experiments/selective-image-forensics/2026-12-21/vfm-risk-forensics/)（[理论与方法](experiments/selective-image-forensics/2026-12-21/vfm-risk-forensics/docs/theory_and_method.md) / [原稿 LaTeX](experiments/selective-image-forensics/2026-12-21/vfm-risk-forensics/paper/main.tex)）
- [跨智能体规则](../AGENTS.md)
- [Codex 独立复核与修订（只读参考）](../codex/experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/)

后续只在本目录修改。使用其他智能体的材料时，复制到本目录并记录来源。原稿主张、历史结果与后续复核的口径分别保留，目录归属不代表对科学结论的认可或否定。
