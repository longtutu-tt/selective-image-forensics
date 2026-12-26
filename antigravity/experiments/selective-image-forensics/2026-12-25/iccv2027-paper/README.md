# ICCV 2027 Submission Package (Main Paper + Supplementary + Anonymous Code)

本目录归档面向 **ICCV 2027** 的完整匿名投稿包，包括严格 8 页正文主论文、独立补充材料、全部 4 张数据驱动高清矢量图以及可独立运行验证的匿名插件代码包。

## 目录内容一览

| 路径 | 说明 | 核验状态 |
|---|---|---|
| `main.pdf` / `main.tex` | ICCV 2027 匿名双栏主论文（**严格 8.00 页正文** + 第 9–10 页共 26 条参考文献） | Tectonic 零报错编译，零 Overfull / 字体 / 引用警告，全 10 页逐页目视过关 |
| `suppl.pdf` / `suppl_main.tex` | 独立补充材料（5 页：完整定理/命题证明 + 动态 $w_t$ 联合界证明 + 12 组因果证伪全表 + 6 宿主 SaySee 完整横评表 + 全流行率与三路路由分解表 + Appendix F 超参 $q/\beta/\eta$ 敏感性 + 11 套件逐数据集拆分与 Exact-40 + 6 宿主 Fold-A 自动门控 + 50 种子流顺序/联合界与 CPU 开销） | Tectonic 零报错编译，零警告，全 5 页逐页目视过关 |
| `figures/fig1_pipeline.pdf` | 图 1：离线双阶段零假图准备 + 在线 Mode A / Mode B 三路在线预算级联总流程 | 矢量 PDF，零重叠，已目视复核 |
| `figures/fig2_prevalence_and_alpha.pdf` | 图 2：高假图率 $\alpha \in \{5\%,10\%,15\%\}$ 切档对比 + 非平稳突发假图潮（$5\%\to 50\%\to 30\%\to 5\%$）级联稳定性 | 矢量 PDF，直接从 JSON 读取数据绘制 |
| `figures/fig3_pareto_and_multihost.pdf` | 图 3：RTX 5060 实测速度–精度帕累托曲线 vs 纯旗舰 `PE-bigG` + 全 11 个非旗舰宿主（含 6 大 2024–2025 顶会 SOTA）Mode B 提点哑铃图 | 矢量 PDF，直接从 JSON 读取数据绘制 |
| `figures/fig4_causal_and_wechat.pdf` | 图 4：严格 `768×768` 零捷径图块汇聚增益 + 真实手机微信全流行率 $\pi \in [5\%,70\%]$ 曲线（vs SaySee 与 6 大监督 SOTA） | 矢量 PDF，直接从 JSON 读取数据绘制 |
| `scripts/make_iccv2027_figures.py` | 4 张主图一键复现脚本（严格从 `2026-12-25/` 各实验 JSON 读取实测数据） | 可重复运行 |
| `code/` | 干净、自包含、100% 双盲匿名的插件参考代码包（`zero_fake_plugin` + `verify_plugin_package.py`） | 4/4 单元测试与定理验证全部 PASS |

## 模板与编译说明

- `iccv.sty` 与 `ieeenat_fullname.bst` 源自本地官方 ICCV LaTeX 模板（`CCFA-Skills/ccf-latex-templates/ICCV`，并将年份标识适配为 ICCV 2027）。
- `preamble.tex` 通过 `\ifXeTeX` 自动在 Tectonic / XeLaTeX 下启用 `TeX Gyre Termes` / `Heros` / `Cursor`（恢复纯正 ICCV Times 加粗、斜体与小型大写字形），同时在标准 `pdflatex` / Overleaf 环境下保持 100% 原生兼容。

## 本地一键复现命令

```powershell
# 1. 验证匿名插件代码包（CPU，约 1 秒）
python code/verify_plugin_package.py

# 2. 重新生成全部 4 张矢量主图
python scripts/make_iccv2027_figures.py

# 3. 编译主论文与独立补充材料
tectonic -X compile main.tex
tectonic -X compile suppl_main.tex
```
