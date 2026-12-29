# Antigravity 2026-12-25/26 完整实验与 ICCV 2027 投稿归档总索引

本目录按“**权威终稿与外部审计修复 → 核心实证基准 → 历史初探只读留档 → 会话与决策台账**”四层结构清晰划分，确保审稿人与复现者一眼定位权威版本，同时严格遵守根目录 `AGENTS.md`（不删除任何历史实验原始日志与数据）。

---

## 1. 权威终稿与外部审稿复验（Start Here — Canonical）

| 目录 | 定位与内容 | 状态 |
|---|---|---|
| [`iccv2027-paper/`](iccv2027-paper/) | **ICCV 2027 最终匿名投稿包**：严格 8.00 页正文 `main.pdf`（10 页，0 警告）+ 补充材料 `suppl.pdf`（12 页，0 警告，表 1–12 完整含双侧未见 AVIF/HEIC 审计与 SigLIP2 37-Fmt 消融）+ 4 张主图 & 1 张 3×3 定性图 + 自包含匿名代码包 `code/`（`verify_plugin_package.py` **6/6 PASS**，公开 API 精确满足 Prop. 2(1) `1.53e-16`）+ Overleaf/OpenReview 匿名交付压缩包 `release/` | **权威终稿** |
| [`iccv2027-gpt-audit-fixes/`](iccv2027-gpt-audit-fixes/) | **外部独立审稿四轮全部硬伤修复与冲 5/6 跨家族/基线全量复验**：无截断有符号定理 2 对抗回归、4 大 VLM 家族 × 10 宿主（30/30 格）多编码器 `{comp2, webp50}` 纯 Fold-A 门控（Google `SigLIP2-L-384` 跨家族 3/3 正向激活 + `EVA02-336`/`SigLIP-SO400M-384`/`CLIP-336`/`CLIP-224`）、通用校准与 RESIDE/Oracle-Static20 路由对比、`wildfake_chain` 定量类条件漂移、50 次划分 Target-40 实测 `(FPR, TPR)` 与全 11 宿主精确同误报 95% CI、及匹配配置 RTX 5060 双塔常驻测速 | **权威复验** |
| [`iccv2027-redteam-audit/`](iccv2027-redteam-audit/) | **官方 CCFA-Skills 审稿报告**（`CCFA_REVIEW_REPORT_ICCV2027.md`）与 **ICCV 2027 Rebuttal 防弹问答手册**（`ICCV2027_REBUTTAL_PLAYBOOK.md`）；同目录早期的 `run_redteam_ablation_patches.py` 保留作 Round 17 历史记录 | 报告与手册持续同步 |

---

## 2. 核心实证基准（Mode A、双真实社交平台、SaySee 横评与因果证伪）

| 目录 | 核心实验内容 | 对应论文位置 |
|---|---|---|
| [`full-benchmark-and-2026-baselines/`](full-benchmark-and-2026-baselines/) | 全 11 公开套件（`12,188` 图）+ 4 反事实（`1,600` 图）+ 真实微信 199 主基准（`PosTailCal + 2ViewLSE` vs `Raw/Pool-CP/SaySee/DiffCal`） | 主文 Table 1、§4.2 |
| [`real-xiaohongshu-platform/`](real-xiaohongshu-platform/) | **第二真实社交平台：小红书（`n=200`）** 1-to-1 对齐、12 鉴伪器 + SaySee + Mode A/B + 无损去水印 `XHS-NoWM` / `4c-NoBR` 消融 | 主文 Table 1–2、Fig. 4c、Supp. Table 4 |
| [`saysee-head-to-head/`](saysee-head-to-head/) | 与忠实复现 `SaySee (Xu et al., 2026)` 的全 6 个 VFM 宿主 + 三档 $\alpha$ + 级联正面横评 | 主文 Table 1、Fig. 2a、Supp. Table 2 |
| [`sota-6detectors-plugin-benchmark/`](sota-6detectors-plugin-benchmark/) | 6 大 2024–2025 顶会端到端监督 SOTA（`DRCT-ConvB` / `DRCT-CLIP` / `RINE` / `FatFormer` / `B-Free` / `DDA`）全量实测 | 主文 Table 2、Fig. 4b–c |
| [`multi-host-plugin-benchmark/`](multi-host-plugin-benchmark/) | 6 个 VFM 宿主（3 零样本 + 3 监督探针）Mode A/B 插件泛化横评 | 主文 Table 2、Fig. 3b |
| [`prevalence-and-operating-point-audit/`](prevalence-and-operating-point-audit/) | 全假图流行率频谱 $\pi \in [1\%, 70\%]$、$\alpha \in \{5\%,10\%,15\%\}$ 零重训切档与非平稳假图潮压力测试 | 主文 Fig. 2、§4.3、Supp. Table 3 |
| [`prehistory-format-killtest/`](prehistory-format-killtest/) | 12 组“同出生格式 2×2 因果杀手对照”（证伪主动再压缩探针 `-ds_jpeg50`）与 3 组严格 `768×768` 零捷径图块汇聚验证 | 主文 Table 4、Fig. 4a、Supp. Table 1 |
| [`active-redeg-probe-falsification/`](active-redeg-probe-falsification/) | Round 4 主动再退化探针与逐图块一致性最小证伪初探（完整保留负结果证据） | 主文 §4.6、Supp. §B |

---

## 3. 历史初探只读留档（Pre-Fix Historical — Preserved Read-Only）

| 目录 | 历史内容说明 | 权威替代入口 |
|---|---|---|
| [`dense-patch-and-online-budget-cascade/`](dense-patch-and-online-budget-cascade/) | `dense_zoom_*`（`5→9→16` 裁剪几何覆盖消融，仍用于 Table 4）；早期剪裁式 `max(0,.)` 在线级联脚本与 Round 6 初版测速 `latency_resident_80wechat.csv` 仅保留作历史记录 | 级联与全链路匹配延迟见 [`iccv2027-gpt-audit-fixes/`](iccv2027-gpt-audit-fixes/) |
| [`flagship-pareto-comparison/`](flagship-pareto-comparison/) | Round 11 早期帕累托初探（旧剪裁控制器 + 经验联合阈值 + 取整常数 `230 ms`），仅保留作历史记录 | 权威无截断帕累托与等误报 CI 见 [`iccv2027-gpt-audit-fixes/`](iccv2027-gpt-audit-fixes/) |

---

## 4. 会话日志、决策台账与系统总览

- [`session-audit-and-alignment/`](session-audit-and-alignment/)：`INTERACTION_LOG.md`（逐轮记录）、`DECISION_LOG.md`（全过程决策与跨智能体只读 SHA-256 来源台账）、`COMPUTE_ENVIRONMENT_POLICY.md`（有限算力最优环境调度与生产隔离规范）、`SYSTEM_PIPELINE_OVERVIEW.md`（端到端流程图）、`EXPERIMENT_INVENTORY.md`（12 鉴伪器 × 33 队列 × 5 大维度总清单）。
