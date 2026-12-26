# ICCV 2027 Submission Package (Main Paper + Supplementary + Anonymous Code)

本目录归档面向 **ICCV 2027** 的完整匿名投稿包，包括严格 8 页正文主论文、独立补充材料、全部 4 张数据驱动高清矢量图以及可独立运行验证的匿名插件代码包。

## 目录内容一览

| 路径 | 说明 | 核验状态 |
|---|---|---|
| `main.pdf` / `main.tex` | ICCV 2027 匿名双栏主论文（**严格 8.00 页正文** + 第 9–10 页共 26 条参考文献） | Tectonic 零报错编译，零 Overfull / 字体 / 引用警告，全 10 页逐页目视过关 |
| `suppl.pdf` / `suppl_main.tex` | 独立补充材料（7 页：完整定理/命题与联合界证明 + 12 组因果证伪全表 + 6 宿主 SaySee 完整横评表 + 全流行率与三路路由分解表 + §E 微信/小红书双真实平台 12 鉴伪器与水印消融全表 Table 4 及 Broader Impact + §F 超参/11 套件/自动门控/50 种子表 + §G 3×3 真实图片定性可视化与失败案例图） | Tectonic 零报错编译，零警告，全 7 页逐页目视过关 |
| `figures/fig1_pipeline.pdf` | 图 1：极简高清 AI 生成架构总图（在线零假图三模块主流程 + 离线纯真图双拆分校准，`1313×564` 紧裁 300 DPI PDF） | 逐词目视核验零错字/零乱线，已嵌入原生 `pdflatex` 终稿过检 |
| `figures/fig2_prevalence_and_alpha.pdf` | 图 2：高假图率 $\alpha \in \{5\%,10\%,15\%\}$ 切档对比 + 非平稳突发假图潮（$5\%\to 50\%\to 30\%\to 5\%$）级联稳定性 | 矢量 PDF，直接从 JSON 读取数据绘制 |
| `figures/fig3_pareto_and_multihost.pdf` | 图 3：RTX 5060 实测速度–精度帕累托曲线 vs 纯旗舰 `PE-bigG` + 全 11 个非旗舰宿主（含 6 大 2024–2025 顶会 SOTA）Mode B 提点哑铃图 | 矢量 PDF，直接从 JSON 读取数据绘制 |
| `figures/fig4_causal_and_wechat.pdf` | 图 4（三联图）：(a) 严格 `768×768` 零捷径图块汇聚增益 + (b) 真实手机微信（$n{=}199$，$5.54\times$）全流行率曲线 + (c) 真实小红书（$n{=}200$，$2.69\times$+水印）全流行率曲线 | 矢量 PDF，直接从 JSON 读取数据绘制 |
| `figures/fig_suppl_qualitative.pdf` | 补充材料图 1：3×3 真实图片定性可视化案例图（WeChat 局部假块 `PatchLSE` 救回 + WebP-50 真图 `PosTailCal` 救回 + Reddit 域偏移误报与 DOCCI 对照） | 高清图，零重叠，已目视复核 |
| `scripts/make_iccv2027_figures.py` / `make_suppl_qualitative_figure.py` | 主文 4 张矢量主图 + 补充材料 3×3 定性图一键复现脚本 | 可重复运行 |
| `scripts/package_iccv2027_overleaf.py` | 一键打包 100% 双盲匿名 Overleaf LaTeX 压缩包与匿名代码补充包（落盘 D 盘 `D:\research\iccv2027_submission_ready\`）并执行全量泄露扫描 | 已通过原生 TeX Live 2025 `pdflatex` 实测复编（主文严格 8.00 页正文、补充材料 7 页、0 字体/溢出警告、0 泄露） |
| `release/iccv2027_overleaf_latex.zip` | 100% 双盲匿名 Overleaf LaTeX 源码打包件（`3.0 MB`，17 个干净的 `.tex/.bib/.sty/.bst` 与 5 张主/辅图，可直接上传 Overleaf） | 原生 TeX Live 2025 `pdflatex` 实编过检（8.00 页正文 + 7 页补充材料，0 泄露） |
| `release/iccv2027_code_anonymous.zip` | 100% 双盲匿名插件源码打包件（`11.8 KiB`，7 个干净文件，可直接上传 OpenReview/CMT 代码附件栏） | 4/4 定理与单元测试 PASS，0 泄露 |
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
