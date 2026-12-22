# 按智能体隔离目录与提交范围

本次整理沿用仓库 longtutu-tt/selective-image-forensics，在用户明确授权的结构调整范围内执行。开始时 main 与远端一致，提交为 `523b1089a8ef77ea3bba0a5106bd4e73dd4b78be`，没有未提交改动。

## 用户指令与更正

用户首次要求原话如下。

> 你检查一下仓库把仓库整理一下,为每一个agent开一个隔离目录在仓库里面,原本内容全是智能体反重力的,做成一个隔离目录,一个是关于你处理数据的隔离目录叫做codex,每个隔离目录允许copy其他隔离目录的信息在自己的隔离目录里面进行修改,但是不允许修改其他agent工作的隔离目录

助手先检查了目录、现有说明与 Git 状态，尚未移动文件。用户随后更正。

> 之前的工作不全是antigravity的,我说错了12.19的是codex的,12.21是antigravity的

助手接受日期归属更正，并继续核对更早材料和公共文档来源。用户进一步明确。

> 12 月 19 日之前都是codex

用户最终补充提交范围要求。

> 之后每个agent只把内容提交到自己的工作目录上面

助手据此采用最终归属。12 月 19 日及以前的内容归 Codex，12 月 21 日内容归 Antigravity，12 月 22 日的 Codex 实验继续归 Codex。首条消息中“原本内容全是智能体反重力的”已被用户更正，不作为最终归属依据。

本文件逐字记录上述用户请求。助手动作与判断以摘要呈现，不重建未访问的完整历史对话。

## 最终目录

```text
README.md
AGENTS.md
.gitignore
.gitattributes
antigravity/
  README.md
  AGENTS.md
  experiments/selective-image-forensics/2026-12-21/
codex/
  README.md
  AGENTS.md
  docs/
  experiments/selective-image-forensics/2026-12-18/
  experiments/selective-image-forensics/2026-12-19/
  experiments/selective-image-forensics/2026-12-22/
  papers/
  plugins/
  visualizations/
  tools/check_agent_scope.py
  tests/test_agent_scope.py
```

原根目录的 README.md 和 AGENTS.md 是混合历史及公共说明，原字节完整保存在 snapshots。根目录重新建立共同规则与索引。Codex 索引保留原导航内容，并把 12 月 21 日的现行入口指向 Antigravity。历史快照和发布记录内的旧路径不批量改写。

## 决策与证据

| 编号 | 证据或约束 | 考虑的做法 | 选择与理由 | 验证或限制 |
|---|---|---|---|---|
| I01 | 用户先要求归入 Antigravity，随后纠正日期归属 | 按首条归类或按最新更正归类 | 使用最终明确的日期归属 | 错误归属未执行，没有先移错再覆写 |
| I02 | docs、papers、plugins、visualizations 均与 12 月 19 日提交一致 | 按当前根位置猜归属或查 Git 历史 | 核对 0beae63 到迁移前提交的差异，归入 Codex | 这些路径在 12 月 21 日未改，只有根 README 更新 |
| I03 | 克隆原为稀疏检出 | 只移动可见文件或完整检出 | 关闭稀疏检出后列出全部 1552 个已跟踪文件 | 逐个建立迁移映射及 SHA-256 |
| I04 | 需要保留历史与全部内容 | 重建仓库或普通移动 | 使用 git mv 和普通提交，不重写提交历史 | 原 1552 个文件内容全相同 |
| I05 | 原根导航混合两方工作 | 丢弃旧文档或保存快照后重建 | 原 README、AGENTS 原样移入本目录 snapshots | 新公共规则和各自入口单独建立 |
| I06 | 允许复制但禁止改他人工作 | 共用可写数据或接收方副本 | 其他目录只读，副本写入自身目录并记来源与哈希 | 禁止脚本输出和格式化工具间接跨目录写入 |
| I07 | 用户要求之后只提交自己的目录 | 仅口头约定或增加检查 | 根与各目录 AGENTS 写明规则，提供对称的路径检查器 | 检查暂存或已提交路径，跨目录重命名按删增检查 |
| I08 | Git 不识别模型身份，代理共用本机账户 | 宣称强制隔离或明确能力范围 | 提供目录规则和可执行范围检查，说明未配置系统与服务端权限隔离 | 参数中的 agent 身份由调用方声明 |
| I09 | 现有定时任务提示词含 787 个替换字符 | 继续沿用或修复提示词 | 先暂停任务，完成迁移后以清晰中文重写并恢复 | 频率、会话绑定和停止条件保持不变，状态另存验证 |
| I10 | 用户要求保留原数据 | 移动本机科研数据或仅整理仓库 | 不操作 D:/research/vfm-risk-forensics 的数据、权重和论文 | 本次校验针对仓库 386,356,758 字节的迁移内容 |
| I11 | 未来自动实验可能沿用历史绝对输出路径 | 直接运行旧脚本或先检查输出 | 历史源码原样保留，未来运行先复制至 codex 自身运行目录并核对导入与输出路径 | 不能用旧脚本间接写入 Antigravity |
| I12 | 本次整体迁移必须同时移动两方文件 | 将迁移混作日常科研提交或记录一次性授权 | 本次作为用户授权的结构迁移提交，此后按各自目录提交 | 本次提交跨目录属于结构调整，后续没有该默认例外 |
| I13 | 用户明确要求每个 agent 只提交自己的工作目录 | 仅提供手动检查或启用本地提交钩子 | 提供钩子并在本机克隆迁移完成后启用，agent.workspace 为 codex | 其他克隆需自行安装，不能识别模型身份 |

## 内容完整性

[migration_manifest.json](migration_manifest.json) 保存每个原路径、新路径、归属、长度及 SHA-256，来源为迁移前提交。原 1552 个已跟踪文件中，1441 个迁入 Codex，109 个迁入 Antigravity，2 个公共 Git 配置保留原位。原根 README 与 AGENTS 计入 Codex 的历史快照，归档位置不用于推断原始作者。

[migration_validation.json](migration_validation.json) 保存完整性核对。它确认每个原文件在对应新位置均存在且字节一致，没有漏文件或内容变化。新增导航、规则、检查器和迁移记录单独列入提交，不冒充原文件。

原有 916 文件历史校验从 Codex 内运行，入口为 `python codex/docs/check_history.py`。新的范围检查测试运行 `python codex/tests/test_agent_scope.py`。原实验统计单元测试入口为 `python codex/experiments/selective-image-forensics/2026-12-22/vfm-risk-forensics-revision/tests/test_metrics.py`。

## 后续提交和复制

Codex 只提交 codex/，Antigravity 只提交 antigravity/。提交前检查暂存区，避免把对方已暂存的改动带入。存在其他人改动时，仅提交自己的显式路径。常规进展不修改公共根文件。

复制到自己的目录时，记录源 agent、相对路径、提交号、复制时间、SHA-256、目的及修改说明。副本可以独立修改，源文件保持只读。取数、依赖、缓存和实验输出路径同样服从目录归属。

隔离规则与检查器不具备操作系统或 GitHub 服务端按模型身份分配写权限的能力。本次没有配置此类强制访问控制，也没有声称它已生效。
