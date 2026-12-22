# `antigravity2` Isolated Decision & Interaction Archive (`2026-12-22`)

本目录位于仓库专属隔离工作区 `antigravity2/` 下，严格遵循多智能体隔离协作规范：
- 本 Agent 之后的所有提交**仅写入 `antigravity2/`**；
- 允许读取并复制其他隔离目录中的信息到 `antigravity2/` 内进行修改；
- **严禁修改**其他 Agent 工作的隔离目录或仓库原始数据与历史结果。

## 目录结构

```text
antigravity2/2026-12-22/route2-decision-archive/
├── README.md                              # 本说明与多智能体隔离规范
├── DECISION_LOG.md                        # 结构化科研决策账本（D-01 至 D-06）
├── INTERACTION_TRANSCRIPT.md              # 完整交互记录
├── code/
│   └── run_route2_spherical_and_probe.py  # 路线 2 实验模块（含数学自检与标准保形分位数）
└── MANIFEST.sha256                        # 本目录所有文件的 SHA-256 校验清单
```

## 快速校验与运行

```bash
sha256sum -c MANIFEST.sha256
python code/run_route2_spherical_and_probe.py --self-test
python code/run_route2_spherical_and_probe.py \
    --features-dir D:/research/vfm-risk-forensics/features \
    --out-dir D:/research/vfm-risk-forensics/revisions/2026-12-22/results/route2
```
