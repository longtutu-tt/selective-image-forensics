# 交互记录（Interaction Transcript — `antigravity2`, 2026-12-22）

> 依据仓库 `AGENTS.md` 硬性约束归档于隔离目录 `antigravity2/2026-12-22/deadzone-cal-and-cascade/`。全程未修改 `codex/`、`antigravity/` 或任何原始数据。

## 1. 协作设定与仓库体检
- **用户指令**：要求担任拒绝奉承、敢于质疑、打破关键词幻觉、思维链透明化的资深科研协作者；评价 `selective-image-forensics` 仓库并按建议直接推进实验。
- **核心诊断与对齐**：
  - 核查 Round 11（`antigravity/`）与 Round 12 审计（`codex/`），指出原稿摘要中的旧数字（`15.6% → 69.8%`、混用 50 splits 宣称）与第 12 轮审计结果（`photo_grouped` 同口径 `16.85% → 19.52% → 60.91%`、`pebigg` 30 splits 仍有 `4/30` 越界）存在矛盾。
  - 清理了用户此前误传至仓库根目录的 `run_onesided_contractive_cal.py` 与 `run_onesided_contractive_cal_1.py`（commits `920a6bf`、`a1d26ca`），并按 `AGENTS.md` 新规（commit `2b38ff1`）收敛所有产物至 `antigravity2/`。

## 2. 死胡同证伪与偏移量泄漏诊断
- **证伪路线 1（主动重编码探针 `-Δs`）**：在 Round 10 真实序列化 `native → webp` 数据上，剥离与 $s_{\text{native}}$ 的线性 Ornstein-Uhlenbeck 收缩后，正交残差 AUROC 仅剩 `54.09%`（B-Free）/ `52.50%`（DDA），否决。
- **证伪路线 2（按原始分门控的单边阻尼 `OS-Sigmoid / OS-Hinge`）**：因 `cf_webp50` 真图原始分与 Fold-A 上尾重叠，最坏反事实 FPR 恶化至 `15.25% / 11.50%`，否决。
- **根因发现**：用户本地导出并上传 `scalar_scores_for_cloud.npz`（265.5 KB）后，云端诊断发现 `PE-bigG` 存在系统性正向清洁底噪（`mean=+0.0083`, `q95=0.0132`）以及假图偏移量泄漏（`openfake_reddit` 假图 $\hat{b}$ 为真图 2.4×，`ai_vs_real` 为 1.9×）。

## 3. 云端真实标量包实验（Exp 1A / 1B / 2 / 3 / 4）
- **提出零参数死区校准（`DZ-DiffCal`）**：$s_{\text{DZ}(q)}(x) = s_{\text{raw}}(x) - \max(0, \hat{b}(x) - \tau_q)$，$\tau_q$ 仅取 Fold-A 干净真图分位数，严格保持 Fold-B 共形覆盖保证。
- **Exp 1A（1,000× 分层配对 Bootstrap）**：`PE-bigG` 上 `DZ95` 相对 `DiffCal` 在 10/11 套件为正、5 个统计显著（`wildfake_chain +3.09 pp [+1.38, +5.08]`、`openfake_reddit +1.34 pp [+0.24, +3.04]`），0 个显著为负。
- **Exp 1B（阈值敏感度扫描）**：$q \in [0.75, 0.98]$ 全区间单调帕累托占优（`lTPR11 60.62% → 61.02%–61.52%`，`CF-Max 5.25% → 4.00%–4.75%`）。
- **Exp 2 & 3（级联路由与单边分诊证伪）**：
  - 提出并实测异构单边上尾分诊（`DiffCal-triage20 → DZ95`），虽将 `CF-Max` 压至 `2.50%`（50-split `0/50`），但在 `wildfake_chain` 上损失 `5.80 pp`（`81.00%` vs `86.80%`），诚实否决其作为默认路由。
  - 锁定对称边际 `DZ95-margin20 → DZ95`（WebP50 调用 `21.0%`，50-split `0/50`，`PPV5 67.00%`，`3.17×` 加速）。
- **Exp 4（跨骨干与跨校准池边界诊断）**：
  - 50-split 固定 $\hat{b}$ 测试中 `PE-bigG` 超 5% 次数由 `DiffCal 23/50` 降至 `DZ95 1/50`（p95 `4.75%`）。
  - 量化钉死两条边界：`PE-L` 偏移天然以 0 为中心（`mean=-0.0012`），无需死区；`laion5b` 杂图池将 `PE-bigG` `q95` 抬高 `+26%`（`0.0132 → 0.0166`），必须使用干净真图池。

## 4. 本地实机闭环验证（用户执行 + 排错 + 归档）
- **脚本排错**：提供一键脚本 `run_local_dz95_wechat_and_30split.py`，经历两次快速修复（修正 `fit_loso_calibrators` 签名参数 `subset_ids_by_src` / `photo_group_cv=True`，以及修正 `sys.path.insert(0, ...)` 倒序以防旧版 `D:\research\vfm-risk-forensics\src` 遮蔽第 12 轮修订版模块），随后在用户本地一次跑通并回传 4 份实测输出。
- **本地完整 30 次重训稳定性（`PE-bigG`，与第 12 轮同随机种子）**：
  - `Raw 30/30`、`Half 24/30`、`DiffCal 4/30 (p95=6.02%)`（与 `codex` 基线逐位一致）
  - `DZ90 2/30` → **`DZ95 1/30 (mean=3.22%, p95=5.00%)`** → **`DZ98 0/30 (mean=3.08%, p95=4.75%, max=5.00%)`**。
- **199 张真实微信双域级联实测**：
  - `Raw-margin20 → DZ95` 微信 `28.0%` 但 WebP50 爆至 `60.8%`；
  - `DiffCal-margin20 → DiffCal` WebP50 `18.5%` 但微信爆至 `55.1%`（`1.51×`，未适配 FPR `14.14%`）；
  - **`DZ95-margin20 → DZ95` 为唯一双域稳定解**：WebP50 `21.0%`、真实微信 `28.0%`（`2.55×` 提速）、未适配微信 FPR 降至 `8.08%`、TPR `54.0%`（高于 `Raw` 的 `45.0%`）。
- **老微信 40 图重校准公平对照（`n=40, j=39`，匹配 FPR `4.88%`）**：`Raw 48.93%` / `Half 50.14%` / `DiffCal 48.86%` / `DZ95 48.25%` / `DZ98 48.09%`，如实归档为目标域重校准后的平局边界。

## 5. 论文核心章节定稿与全量同步
- 更新 `revised_sections_cvpr2027.tex.txt`（commit `618f540`），填入全部云端与本地实测数字，移除所有待验证占位符。
- 面向用户完成方法演进 5 阶段梳理，并结合 `codex/docs/research-log.md` 中的原始创新初心做出大白话评估。
- 本文件 `INTERACTION_TRANSCRIPT.md` 补齐最后一项交互记录归档。
