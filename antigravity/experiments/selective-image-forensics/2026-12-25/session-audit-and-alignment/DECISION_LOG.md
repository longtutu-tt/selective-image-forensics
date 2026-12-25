# 2026-12-25 决策台账与来源核验（antigravity/）

本文件记录本轮在 `antigravity/` 下作出的每项科研与工程决策，以及所参考的跨智能体只读材料元数据。

## 一、决策台账

| 编号 | 证据与问题 | 考虑过的备选方案 | 本轮选择与理由 | 验证结果与限制 |
|---|---|---|---|---|
| A-D01 | 12-21 `main.pdf` 仅差 2 行溢页未修，但 12-22 独立审计已发现分位数偏移、PPV 混用配置、缺同口径 `Raw+Grp` 对照与证明缺口 | 方案 1：原地微调 2 行并按旧稿推送；方案 2：不改旧基线，先透明暴露硬伤并对齐科研路线 | **选方案 2**。避免把已知有统计与实现漏洞的版本包装为可投稿终稿，同时保护已做 SHA-256 封存的 730 个基线文件 | 原始 730 文件零改动；旧 PDF 保留作历史对照 |
| A-D02 | 外脑插件 `ask_gemini_web` 在后台标签页 `waiting_response` 阶段超时（`vis=hidden, responses=0`） | 方案 1：反复重试阻塞当前轮次；方案 2：按零阻塞规则记录状态并立即切回本地推演 | **选方案 2**。遵守外脑回退规范，不阻塞用户，并如实汇报排查方法 | 已在本轮记录外脑超时实况；后续需将 Chrome 中 Gemini Web 标签置于前台确认 |
| A-D03 | 原始想法与全部实证结果交叉定位出“真假图对同一压缩算子响应不对称”，且 `antigravity2/` 依赖的 `DDA` 在真实微信上崩盘（`45.1%`） | 方案 1：继续微调静态偏移公式；方案 2：立即采集 2,200 张新微信图；方案 3：先在现有零格式/零分辨率捷径的 199 对真微信图 + `Matched-768` 灰区做受控再退化主动探针 $\Delta s(x)$ 最小证伪实验 | **选方案 3**。投入最小、信息增益最大，正结果可立真正原创主方法，负结果可立刻止损收缩为风险审计 + 在线预算闭环级联，避免在未过关的方法上盲目采大图 | 等待用户确认启动实验；尚未执行 GPU 推理 |
| A-D04 | 本机存在 3 份 `selective-image-forensics` 克隆（`592 MB` / `777 MB` / `134 MB`）及过时临时预览缓存 | 方案 1：删除所有其他克隆；方案 2：仅重建属于 `antigravity/` 的克隆为稀疏按需克隆并清理自身过时临时预览，严格保留其他智能体克隆不动 | **选方案 2**。严格遵守 `AGENTS.md`（另一克隆内含 `antigravity2/` 本地未提交文件且被 Codex 自动任务引用，12-19 旧克隆位于 Codex 目录） | `antigravity/` 克隆由 `592.13 MB` 精简至 `10.76 MB`（工作区 `6.24 MB`），临时缓存再释放约 `30.02 MB`；已安装 `pre-commit` 隔离钩子 |
| A-D05 | 用户要求每轮对话后自动按仓库规则提交到 `antigravity/` | 方案 1：零散提交文件；方案 2：建立 2026-12-25 隔离目录，固定维护 `README.md` / `INTERACTION_LOG.md` / `DECISION_LOG.md` 并更新 `antigravity/README.md`，每次提交前运行 `check_agent_scope.py --agent antigravity` | **选方案 2**。保证结构清晰、来源可追溯、绝不触碰公共根文件或其他智能体目录 | 由本地 `pre-commit` 钩子与显式范围检查双重核验 |
| A-D06 | Round 4 最小证伪实验在 `PE-Core-L` 上发现 `-ds_jpeg50` 强信号（微信 `85.6%`、`MLLM-Tex-Q75` `98.8%`），在 `PE-Core-bigG` 上发现零算力 `CropHot`（微信 `+5.32 pp`），但核查暴露真假图在转码/上传前的原始存档格式分别为 JPEG 与 PNG | 方案 1：直接基于现有 `+6.45 pp` / `+5.32 pp` 写新方法；方案 2：先做“同源历史格式（原生 PNG-vs-PNG 与原生 JPEG-vs-JPEG）”杀手对照排除历史压缩次数捷径 | **选方案 2**。拒绝在未排除源头格式历史混杂前宣称发现物理规律；实验仅需数分钟即可一锤定音 | 失败恢复记录：`PE-Core-bigG` 初次 `batch_imgs=2` 显存溢出，已改为 `batch_imgs=1` 完整重跑并通过 `min_cos=1.000000` 校验；结果已归档于 `active-redeg-probe-falsification/` |
| A-D07 | Stage 1 12 组因果杀手对照实锤 `-ds_jpeg50` 存在历史压缩混杂且在 `of_reddit_jpeg_q75`（`17.55%`, `dpAUC -9.72 pp`）与 `of_core_jpeg_q75`（`dpAUC -8.50 pp`）显著反转 | 方案 1：保留 `-ds_jpeg50` 并加启发式门控修补；方案 2：立即证伪淘汰 `-ds_jpeg50`，转向同一批实验中 10/12 队列全正且零额外算力的异质图块汇聚（`Patch_LSE` / `Patch_Top2`） | **选方案 2**。避免重蹈“为不稳定信号打补丁”的覆辙；且 `Patch_LSE` 直接回归用户原始“假图局部露马脚、不应平均稀释”的直觉 | 已通过 `stage1_killtest_report.txt` 完整留存负结果证据 |
| A-D08 | CPU 7 套件审计发现 `Patch_LSE/Top2` 跨 `PE-L` 与 `SigLIP2` 均大涨且降反事实 `CF-Max` 误报，但 `wildfake`（原生 256px）增益为 `0` 暴露原始图像尺寸差异会放大 5 裁剪离散度 | 方案 1：直接引用未缩放到统一尺寸的 `+14~17 pp` 大数；方案 2：立即自主追加 Stage 2 严格 `768×768` 正方形 + 同原生格式对照，在 `PE-L` 与 18.8 亿 `PE-bigG` 上剔除全部几何与格式捷径后核验真实净增益 | **选方案 2**。杜绝分辨率/长宽比/裁剪重叠度捷径；结果显示剔除全部混杂后 `Patch_LSE50 / Patch_Top2` 在 `PE-bigG` 与 `PE-L` 上依然跨多数据集显著胜出（`+3.0` 至 `+6.7 pp` 精确保形检出率），确立为干净可靠的核心积木 | `stage2_sq768_patch_report.txt` 完整留档；`Mean+0.25Hot` 在 `PE-L` 微信负向 `-3.09 pp`，故主选更稳健无参/单参的 `Patch_LSE50` / `Patch_Top2` |
| A-D09 | 两台内网服务器 SSH 握手被远端直接断开（`kex_exchange_identification`） | 方案 1：停等用户排查网络；方案 2：记录连接诊断，不将任何凭据写入仓库，立即切换本机 RTX 5060 执行闭环验证 | **选方案 2**。零阻塞推进且严格守住 `AGENTS.md` 安全红线 | 完整实验均在本机 RTX 5060 完成并通过 `min_cos=0.999999` 校验 |
| A-D10 | 检验 Stage-2 增量加密扫描（5 裁剪复用到 9 裁剪）是否值得用于旗舰层 `PE-Core-bigG` | 方案 1：在 `PE-Core-bigG` 上强行启用 9 裁剪；方案 2：基于几何覆盖实测对快模型与旗舰模型区别定型 | **选方案 2**。实测表明 `PE-Core-L`（`336px`）补 4 块边缘中点在微信上显著提 `+5.91 pp`，而 `PE-Core-bigG`（`448px`）5 裁剪已近全覆盖，加 4 块在 `aivr_sq768_png` 反降且增 80% 耗时，故旗舰层定型为 `5c_LSE50` | `dense_zoom_report.txt` 完整保留正负两面实测数据 |
| A-D11 | 静态 Fold-A 路由门限在域外流上调用率漂移严重（`12.7%–45.0%`） | 方案 1：继续静态调门限；方案 2：采用无标签在线预算追踪器 $w_{t+1}=\max(0,w_t+\eta(B-c_t))$ 并结合 `Patch_LSE` 做 4 套件 × 50 划分与 80 张微信真实常驻延迟实测 | **选方案 2**。理论上界 $O(1/T)$ 无需任何测试标签，实测 4 套件全部锁回 `18.2%–21.0%`、4 战全胜 `Raw-OnlineB20` 与 `Random20`，并在真实微信 80 张 `5%` 流上实测 **`3.21×`** 端到端加速 | `online_cascade_and_latency_report.txt` 与 `latency_resident_80wechat.csv` 完整留档；已如实注明热降频背景与乱序交叉计时的相对公平性 |

## 二、跨智能体只读引用来源元数据（未复制修改，仅只读参考）

| 源智能体 | 仓库相对路径 | 来源提交 | 读取日期 | 源文件 SHA-256 | 引用目的 |
|---|---|---|---|---|---|
| `codex` | `codex/experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/README.md` | `419ba5fe0e0c` (`origin/main`) | 2026-12-25 | `932aa2f907c351c5818b048a39591af2e4cf09e2e0b33a8fd6a76871098d9c4e` | 核对修正后的同口径 PPV、微信精确均值、外层 $R^2$、真假漂移与实测延迟 |
| `codex` | `codex/experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/docs/论文评估与修改优先级.md` | `419ba5fe0e0c` (`origin/main`) | 2026-12-25 | `d2f47ac41dca52959ffd4fb85abed3979c2b7db0c06beb06709a6c902e8e85b0` | 核对 12-21 原稿统计/实现/理论缺陷清单与局部 ROC 诊断 |
| `codex` | `codex/experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/paper/修订主张.md` | `419ba5fe0e0c` (`origin/main`) | 2026-12-25 | `205055eb6d3daa3957fe6eee546f56c6766cd2f0ed5522c0cc97d51446967a76` | 核对收缩后的主张边界 |
| `codex` | `codex/experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/paper/修订理论.tex` | `419ba5fe0e0c` (`origin/main`) | 2026-12-25 | `31cb4fa6e84e04d95f18da4871a997da5252fcbf6cdd083dbbcf81e7c8adcdbd` | 核对撤下精确抵消命题后的理论边界 |
| `antigravity2` | `antigravity2/2026-12-25/p0-p1-baselines-and-sensitivity/NOVELTY_AND_RELATED_WORK_2026_V2.md` | `419ba5fe0e0c` (`origin/main`) | 2026-12-25 | `3f63bc7772bf081fe89d723bfd3d93057759779ad0929c5c77a810103d11baff` | 核对 2026 年底竞品格局（`SaySee`/`ReSIDe`/`RACE`/`CARE`/`RealStats`） |
| `antigravity2` | `antigravity2/2026-12-24/adadz-v4-plugin-final/README.md` | `81573ae771c7`（仅本机只读克隆，尚未推送远端） | 2026-12-25 | `feccc50d1d607b11dd5434edd9d183fae9822de90a740316f4fafb09cb24efe7` | 核对 `AdaDZ-v4` 在 5 宿主与 `LAION-5B` 上的门控行为及 Route 2 级联表现 |
| `antigravity2` | `antigravity2/2026-12-24/stage2-grayzone-patch-ablation/README.md` | `81573ae771c7`（仅本机只读克隆，尚未推送远端） | 2026-12-25 | `c31d6352400c8399b09f2145f8ea4365d342a4f49ac949a20d7c646007b62d9c` | 核对灰区多裁剪缓存诊断结果与 GPU 脚本中断状态 |
