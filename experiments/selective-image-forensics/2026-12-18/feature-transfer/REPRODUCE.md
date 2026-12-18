# 复算与文件索引

本包不含外部原图、外部逐块特征、大模型权重或令牌。在解压后的根目录运行。建议将所有重新计算的输出放到新目录，以保留发布结果和哈希。

## 不需要 GPU 或原图的部分

```powershell
python -X utf8 code/audit.py
python -X utf8 code/refit.py
```

第一项只用 Python 标准库，核对 SHA-256、标签计数、分类指标、增量和未送审图片的判定。第二项用 NumPy、Pillow、SciPy、scikit-learn，读取 results/dev-input.npz、development.csv 的训练汇总量重拟合 68 个头，与 frozen.json 和 control.json 对照。实测 Python 3.13.3，NumPy 2.5.4、Pillow 13.0.0、SciPy 1.18.1、scikit-learn 1.9.1。不同版本的浮点误差可能不同。重新计算批量主区间可把 results 复制到一个新路径，再运行 python code/rerank_ci.py 新路径。图由 code/figure.py 读取给定工作目录的 results，使用 Windows 微软雅黑。单独使用插件见 USAGE.md。

- protocol.md 是本轮初始方案。supplement.md 规定图内对照，gate.md 规定压缩重放，swap.md 和 seal.md 规定排序及最后的全 JPEG 组。
- 每组 -cases.csv 是逐图 0/1 判定及首分、送审、原复核阈值差。-metrics 汇总，-pairs 比较，-by_source 按来源。-control 是图内匹配、五维和单向改判，-gate 为压缩干预，-swap 为固定数量的批量策略，-equalK-cases 为追加的同预算选块对照。主批量区间以 rerank-ci 为准。equalK-metrics 为各方法同 K 的汇总。
- rank-pairs 与 rank-summary 为首分近似相同的一对一真假配对。effects-long、scenes-long 是每图每个变换下的误差，paired_treatment、scene_pairs、paired_change、same_prompt、dimensions 为机理实验。oldB_drift 和 train_drift 为局部 logit 的响应。
- sparse-audit、batch-check、cpu-latency 为实现核对和延迟。sources 存每组筛选计数、文件格式、不可逆内容哈希、来源和原尺寸。不含原图内容。holdjpg 的 id 为新 RGB 哈希，paired 为原图哈希。结果按发布方标签解释。
- -swap-metrics 的 seq128 表示原文件次序每批最多 128 张。rand128、rand32 使用一次固定置换。fmt 从当前文件格式分组，重编码组全为 JPEG。-gate-metrics 的同格式子组以原格式切分，equal_count 在整组匹配总改判数，分组后不保证等量。只做对照。

## 涉及图片的完整重跑

这是采集与推理步骤的记录，需要另行取得符合使用条件的数据及模型。历史输入按上一轮 patch-review 归档准备。设 P 为历史实验工作目录，S 为 P 下的新子目录，CACHE 为本机历史检测器图像缓存根，BASE 为旧场景清单和图像的根，MD 为含 bfree-minimal 和 weights 的检测器目录。路径用实际值替代。把 patch-review/cache 中的 manifest.csv.gz、drct-b.csv.gz 解压到 P，复制 tiles.npz，在 P/final 放解压后的 plugin_cases.csv 和 latency.csv。CACHE 与 BASE 对应的源图清单格式在 paired.py 和 extract.py 里，并不包含在本包。下载另需 requests 与 pyarrow，模型推理需 PyTorch、torchvision、timm、PyYAML 及模型代码。B-Free 和 DRCT 权重哈希见 infer_new.py 和 drct.py。

1. 在空 S 中依次运行 python code/download.py S、tellif.py S、cfdownload.py S、cfhold.py S、cfseal.py S。均以 code 为前缀。HF 版本固定，原有文件会跳过，分片传输失败须先补齐。
2. 分别运行 python code/acquire.py S 组名 .，组名顺序 wild、tellif、extra、hold、seal。第三个参数是额外 pyarrow 包目录，已安装可用句点。然后 python code/jpeg92.py S。核对 sources 中计数和哈希。
3. python code/paired.py S CACHE BASE cal effects scenes wild tellif extra hold holdjpg seal。python code/infer_new.py S MD CACHE wild tellif extra hold holdjpg seal。推理会核验 12 张旧图，如已有 -scores.csv 会按哈希检查再续跑。真实实验按方案分批执行，封存模型后才读评测结果。
4. python code/build.py S 与 python code/within.py S freeze 生成参数。原研究冻结文件在 results。若只跑外部样本，可复制 results 中的 frozen.json 和 control.json 到 S/results 跳过拟合，并省略后续 oldB 和旧图机理步骤。开发参数 SHA-256 分别是 1c816d65f03d6c2680333b023287b757d8034afcd804d7ed11ac8429220476d0 和 615f81c8101227bd33d900a53cd49273cdbef36576d3726c046a5d8fc505c0dd。
5. 以下每个脚本独立运行，前缀均为 python code/。test_heads.py、within.py、swap.py 依次接参数 S oldB wild tellif extra hold holdjpg seal。然后 gate.py S wild tellif extra hold，pair_rank.py S，equal_k.py S，rerank_ci.py S/results。旧图机理为 effects.py S 和 contrast.py S。用 check_sparse.py S、batch_check.py S、refit.py S --export 生成核验数据，最后 audit.py S。check_sparse.py 在代码同级重新导出 sparse.json，建议用代码副本。使用旧目录或重跑会覆盖部分表格。

外部来源条款见 README 中链接。分片选取不等同于官方测试协议。研究代码不依赖测试标签决定批量 K。配对分析和指标计算使用标签，不能把配对分析当部署算法。
