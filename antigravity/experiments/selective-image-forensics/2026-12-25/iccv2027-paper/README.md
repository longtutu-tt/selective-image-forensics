# ICCV 2027 Submission Package (Main Paper + Supplementary + Anonymous Code)

本目录归档面向 **ICCV 2027** 的完整匿名投稿包，包括严格 8 页正文主论文、独立补充材料、全部 4 张数据驱动高清矢量图以及可独立运行验证的匿名插件代码包。

## 目录内容一览

| 路径 | 说明 | 核验状态 |
|---|---|---|
| `main.pdf` / `main.tex` | ICCV 2027 匿名双栏主论文（**严格 8.00 页正文** + 第 9–10 页共 28 条已核验参考文献 [含 `EIRES (CVPR'26)` / `LoRC (ECCV'26)`]；已完成 Round 7 **P0+P1 终极闭环**：升级为**真正双侧未见现代编码器（AVIF-50 / AVIF-35 / HEIC-40：400 CF-Orig 真图 + 500 WildFake + 139 MLLMGenSet 2026 假图全量转码）**压力测试、补齐 `SigLIP2-L` 原型库扩充因果消融、验证预算守恒随机冷却审计 `p_audit=2%/5%`、清零全部表文/符号/措辞微差） | 编译零报错、**0 警告**、**0 重叠**、**0 泄露**过关 |
| `suppl.pdf` / `suppl_main.tex` | 独立补充材料（**12 页**：§E 如实对齐匿名代码包清单与公开数据合规声明；§F 表 7b 补充预算守恒随机冷却审计实测；表 4/9/11 精确对齐 `SigLIP2-L XHS 12.0%`、`1.1%–3.7%` 汇总与 `61.7%` 舍入；**表 12 升级为双侧未见现代编码器（AVIF-50 / AVIF-35 / HEIC-40）全量真假图实测 + `SigLIP2-L` 37 格式原型扩充因果消融 + 补齐全部缺失单元**；另含表 1–11 与 §G 3×3 定性图） | 编译零报错、**0 警告**、**0 重叠**、**0 泄露**过关 |
| `figures/fig1_pipeline.pdf` | 图 1：极简高清 AI 生成架构总图 v3（在线零假图三模块主流程 + 离线纯真图双拆分校准；模块 2 已精确重绘为 $\delta_{0.75}$ 左侧恒 0、右侧单调线性上升的单侧 ReLU/hinge 扣减曲线，`1309×565` 紧裁 300 DPI PDF） | 逐词目视核验零错字/零乱线，已嵌入原生 `pdflatex` 终稿过检 |
| `figures/fig2_prevalence_and_alpha.pdf` | 图 2（已放大字号重绘）：高假图率 $\alpha \in \{5\%,10\%,15\%\}$ 切档对比 + 非平稳突发假图潮（$5\%\to 50\%\to 30\%\to 5\%$）无截断有符号级联稳定性 | 矢量 PDF，直接从 JSON 读取数据绘制，目视零遮挡 |
| `figures/fig3_pareto_and_multihost.pdf` | 图 3（已放大字号并精简标注重绘，栏宽 `0.76\textwidth`）：调用率匹配 RTX 5060 速度–精度帕累托曲线（精简为 `B20 Sep-α (3.1×)`、`B20 Bonf. (≤α)`、`bigG Raw` 等清晰标注）+ 全 11 个非旗舰宿主统一 Separate-$\alpha$ 提点哑铃图（`SigLIP2-L` 与表 2 精确对齐 `+8.6`） | 矢量 PDF，直接从 JSON 读取数据绘制，100% 缩放清晰可读 |
| `figures/fig4_causal_and_wechat.pdf` | 图 4（已放大字号并清除冗余方框重绘，栏宽 `0.83\textwidth`）：(a) 严格 `768×768` 零捷径图块汇聚增益 + (b) 真实手机微信（$n{=}199$，$5.54\times$）全流行率曲线 + (c) 真实小红书（$n{=}200$，$2.69\times$+水印）全流行率曲线 | 矢量 PDF，直接从 JSON 读取数据绘制，100% 缩放清晰可读 |
| `figures/fig_suppl_qualitative.pdf` | 补充材料图 1：3×3 真实图片定性可视化案例图（WeChat 局部假块 `PatchLSE` 救回 + WebP-50 真图 `PosTailCal` 救回 + Reddit 域偏移误报与 DOCCI 对照） | 高清图，零重叠，已目视复核 |
| `scripts/make_iccv2027_figures.py` / `make_suppl_qualitative_figure.py` | 主文 4 张矢量主图 + 补充材料 3×3 定性图一键复现脚本 | 可重复运行 |
| `scripts/package_iccv2027_overleaf.py` | 一键打包 100% 双盲匿名 Overleaf LaTeX 压缩包与匿名代码补充包（同步落盘 `release/` 与 `D:\research\iccv2027_submission_ready\`）并执行源码文本 + **PDF 二进制元数据**全量泄露扫描 | 已验证 **0 文本泄露 + 0 PDF 元数据泄露** |
| `release/iccv2027_overleaf_latex.zip` | 100% 双盲匿名 Overleaf LaTeX 源码打包件（17 个干净的 `.tex/.bib/.sty/.bst` 与 5 张主/辅图，可直接上传 Overleaf） | 复编过检（8.00 页正文 + 12 页补充材料，0 警告，0 泄露） |
| `release/iccv2027_code_anonymous.zip` | 100% 双盲匿名插件源码打包件（10 个干净文件：核心模块 + `preprocess_transcode_codecs.py` + `evaluate_scores_pipeline.py` + `manifests/benchmark_cohorts_manifest.json` + 6 项测试） | **6/6** 定理、公开 API `1.53e-16` 轴不变性、多编码器 WebP 门控、对抗反例与随机冷却审计 PASS，0 泄露 |
| `code/` | 干净、自包含、100% 双盲匿名的插件参考代码包（`zero_fake_plugin`、预处理与编码转码脚本、36 队列脱敏清单、Mode A/B 评估 CLI 与 `verify_plugin_package.py`；同步 `gamma_gda`、`alpha1_frac=0.4` 与预算守恒 `audit_prob`） | **6/6** 自动化测试 + `evaluate_scores_pipeline.py --demo-synthetic` 全部 PASS |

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
