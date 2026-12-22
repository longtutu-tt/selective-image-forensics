# 图像鉴伪研究的智能体隔离仓库

同一课题按智能体分别维护。每个智能体只修改自己的目录，可以读取其他目录，也可以复制材料到自己的目录后修改。复制来源和后续改动记录在接收方目录中。

| 工作目录 | 归属与内容 | 入口 |
|---|---|---|
| `codex/` | 用户确认的 2026 年 12 月 19 日及以前工作，以及 Codex 在 12 月 22 日完成的处理、复核和实验 | [Codex 索引](codex/README.md) |
| `antigravity/` | 用户确认的 2026 年 12 月 21 日工作，含 VFM、DiffCal、论文和相关实验 | [Antigravity 索引](antigravity/README.md) |

## 工作规则

- 修改、新增、删除、重命名和实验输出均须留在当前智能体自己的目录内。
- 其他智能体的目录只读。需要修改其中信息时，先复制到自己的目录，再注明来源、源提交和文件哈希。
- 根目录保存公共导航、Git 配置和 [AGENTS.md](AGENTS.md)。常规科研进展更新各自索引。
- 本次用户授权的整理只调整存放位置，迁移前 1552 个已跟踪文件的内容全部保留。

[迁移说明、用户更正与决策](codex/docs/repository-isolation-2026-12-22/README.md) · [逐文件迁移清单](codex/docs/repository-isolation-2026-12-22/migration_manifest.json) · [内容校验](codex/docs/repository-isolation-2026-12-22/migration_validation.json)

暂存范围可用 `python codex/tools/check_agent_scope.py --agent codex` 检查。Antigravity 将参数改为 `antigravity`。检查器会拒绝包含其他目录或公共根文件的变更，重命名的源路径和目标路径都纳入检查。

本次工作的本机克隆在迁移提交完成后启用提交钩子，声明的工作目录为 codex。其他克隆可按 AGENTS.md 安装。

目录规则与检查器提供协作约束。当前没有配置按智能体区分的操作系统账户或 GitHub 服务端写权限，不能将其视为权限沙箱。
