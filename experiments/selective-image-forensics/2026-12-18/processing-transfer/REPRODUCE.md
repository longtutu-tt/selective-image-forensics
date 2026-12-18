# 复算说明

根目录的 README.md 是研究报告，USAGE.md 是部署接口。表内 0 为真实、1 为生成。没有附原图、用户私人资料、大型检测器模型、逐块测试特征。逐图 ID 为中心 RGB SHA-256。包含源文件特征摘要和每张图的决策，不能从分数复原图片或证明底层数据独立性。不要用目标库标签重训审查器。若需重新生成结果，先复制整个包，保留一份只读备份。

## 直接核对

在解压目录打开 PowerShell。实测 Python 3.13.3、NumPy 2.5.4、SciPy 1.18.1、Pillow 13.0.0。第一条只需 NumPy。若已对副本重算，文件哈希可能因浮点或序列化差异而变化，请在原包执行。

```powershell
python -X utf8 code/audit.py
python -X utf8 code/checks.py
```

audit 核验发布文件 SHA-256，从逐图记录重算主预算和所有路由规则的纠正数、改错数、误报、漏检、BA，独立核对单图复核及未送审约束。checks 重拟合三个真图库分布和五个少样本排序方向，核对 E 的配对结果。real-vectors.npz 是原真图标准化、选块之后的图级向量，不含原图，检查中采用包内既有真图预处理参数。checks 的 --rgb 选项还需本地 512 RGB 缓冲，发布结果中的 implementation.csv 是该测试的记录。

## 无需图片重新计算主表

为避免写入原包，在独立副本中执行。主表依赖发布的首分、图级证据和标签。alt_run 与 routing 的批内锚点需要从图像重新提取统计量，若不提供图像则直接复算已发布的决策。

```powershell
python -X utf8 code/compare.py . fresh bench small known
python -X utf8 code/intervals.py . fresh bench small known summary
python -X utf8 code/rescue.py . fresh bench small known
python -X utf8 code/summarize.py .
python -X utf8 code/extras.py .
python -X utf8 code/cost.py .
python -X utf8 code/exact.py .
python -X utf8 code/figure.py .
```

最后一条用 Windows 的微软雅黑字体。第三方库版本变化可能造成同分排序的舍入差异，原计算使用稳定排序，优先保留原判，再按图序破同分。

## 表格索引

- 根目录的 fresh、bench、small、known、stream 对应 A、B、C、D、E。每张原图的真实标签、原格式、尺寸、来源和哈希见各组同名 csv。各组后接模型名的 csv 是首分记录。p 为最终使用分数，fast 为混合精度首分，fp32 为是否复算。stream-chain.csv 是 E 的实际传播参数。真实照片先验与排序训练的编号见 real.csv、dev.csv。
- results/overview.csv 是主对照按条件汇总，methods.csv 是所有策略在各处理、各首轮上的结果。external 表示 A/B/C 等权，BC 为 B/C 等权。gain_pp 为相对首轮的 BA 增量，单位百分点。单一处理的标签依次为 native、jpeg95、jpeg75、jpeg50、webp75、resize、crop、blur、sharpen、chain。
- real 为仅用真图的复核头，native 作为方法名时为只使用原图分布，oracle 为给定处理类型的距离，all、random 为使用所有图块与随机块，pair、robust、direct、unaug、oracle_rank 为五个少样本排序头，old 为上轮两个局部项合并，consensus 为额外三模型分位秩。cap_ 开头为限制改判幅度，anchor 和 oriented 为同批伪标签版本。
- single 为不依赖批次的单图复核，one_threshold 多一个前 30% 候选限制，one_K 保持候选内原判假数。full_avg 对所有图片都算两个模型的概率均值，helper 是只用另一个模型。confidence_10 是只复核 10% 的首分最不确定样本，real_10、pair_10、anchor_10 是 10% 的局部证据选图版本，_only 只看证据冲突，_K 保留原判假数。route-order.json 是 route-cases 中 decisions 字符串各位的顺序。请按文本读取，避免丢失开头的 0。
- 各组的 cases、flex-cases、route-cases、rescue-cases 是逐图判定，metrics、flex-metrics、route-metrics、rescue 为汇总。基线行的 review 为比较用候选池大小，首轮本身不调用复核器。nextra 表示第二鉴伪器的调用次数。nlocal 为提取局部特征的图数上界。additional.csv 包含按批次、预算、复核器搭配和受控类别比例的补充比较。peer-matrix 为 12 个有序模型对。
- ranktest、pair-summary 是近分配对诊断，方向不等于分类准确率，未控制原文件格式。direction.csv 是不依赖首分的证据 AUROC。intervals.csv、single-effects.csv、equal-cost.csv、same-formula.csv 为重采样与开销对照，点估计看 reference 的比较对象。single-effects 的 FPR、FNR 正值表示误报率或漏检率下降。equal-cost 中 random_cost 是随机取相同数量图片采用同一复核公式的精确期望。stream-* 为 E，和 A/B/C 主试验分开分析。

## 从头提取与推理

完整重跑需要准备前两轮归档对应的源图及模型，另需 requests、pyarrow、PyTorch、torchvision、timm、PyYAML、CUDA。下列 S 表示新工作目录，S 的上级放上轮 patch-review 的 manifest.csv。S 同级目录 phase2 需要上轮的 cal-rows.csv、train 下 1000 张真图的哈希命名 RGB 缓冲、wild/tellif/extra/hold/seal.csv、seal.rgb、results/development.csv、results/scenes-long.csv。上一轮的原始图片未随包分发。CACHE 为历史输入缓存目录，MD 指向含 bfree-minimal、resnetnd-official、weights 的模型目录，OTHER 含 DDA_ckpt.pth、dda/Inference、dinov2，旁边需 four-detector-multipliers-20261210 的 512 旧分数用于启动确认。权重文件路径及 SHA-256 见代码。请按相应数据协议准备文件。

从 code 目录以绝对路径 S 等为参数执行。各命令前加 python -X utf8。先创建 S/results。

1. fresh.py S。download_bench.py S 0 2 5 7 11 13 17 23 27 34 1 3 4 6。执行 select_data.py S bench collect . 和 select_data.py S bench 250 any。执行 select_data.py S fresh collect 和 select_data.py S fresh 225 any。初次采集时 A 对照早期四分片的 B 名单，最终全体中心图互斥已核对。
2. controls.py S 和 novel.py S。views.py S real fresh bench small known 和 dev.py S CACHE。图片经处理后逐个核对 SHA-256。select_data 的 . 是可选 pyarrow 包目录。
3. evidence.py S fit fresh bench small known。rankfit.py S fit fresh bench small known。将 S/results/rank.json 复制到代码目录。基础先验与上轮 loc 和 scale 做一致性断言。
4. backbones.py S MD OTHER bfree,drct,dda,resnetnd fresh bench small known。stream_gpu.py S MD OTHER。四模型全部输入独立运行，每个模型都重新评估处理后的图像。
5. pipeline.py S fresh bench small known summary。stream_eval.py S。随后运行上面无图复算中的 rescue、summarize、extras、cost 和 figure。checks.py S --rgb 核对稀疏运行。当前版本包含额外分析脚本，开发和评测时按实验记录先后冻结，不通过目标库标签优化权重。

原始外部数据不在本包内。E 的未见处理只在评测时出现，不为 E 训练新的模型或条件分布。
