# 数据来源与复现范围

正文的来源链接指向固定版本的 DDA-COCO 和 MagicBrush。COCO 原始包由 [COCO val2017](https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip) 获取。六个源文件的大小与 SHA-256 见 [inputs.json](inputs.json)。原始图像、文本编辑指令和第三方模型权重不随仓库发布，使用各数据与模型需遵循原许可。

## 两种复现范围

1. 仓内复算由 bank 中的局部统计、模型分数、场景对应和 frozen 中的旧参数、旧校准清单开始。运行 README 中的验证器即可，不会下载数据。第七轮的历史训练数组已按 real-only.csv 和三视图顺序合并。fit8.py 可用第七轮目录重新准备冻结输入，其第二个参数是该目录。复核、校准和区间可离线复算。
2. 从 RGB 重做推理还需要下载公开源数据、取得模型与官方实现，并准备本项目历史文件。code/fetch8.py 和 coco_download.py 接收存放数据的目录。make8.py 先运行 q 再运行 p，需要前轮历史 manifest 及分组 ID 以排除旧图。P 的模型与原图通过 COCO 文件名对齐，Q 可按 q.csv 的 part、row（分片从零、行从一）复查。make8.py 的 chain 固定图像变换，paired.py 的 draw 负责随机传播。bank8.py 对各视图逐图核对 RGB 哈希后提取统计量。bank 中包含已确定的抽样清单，重新选样时以此为准。
3. code/scores.py 的参数依次为本轮数据目录、首轮模型目录、DDA 与 DINOv2 所在目录及组名。backbones.py 依赖前期基准图、参考评分和外部模型实现校验推理环境。依赖包括 PyTorch、torchvision、timm、PyYAML，原始数据另需 requests、pyarrow、Pillow 的 JPEG 与 WebP 支持。需按原实验准备资源，离线复算依赖清单不覆盖此步骤。将四台评分 CSV 复制到 bank 后即可复算。完整原图重跑不是单命令完成。
4. 原图可用时，验证器附加 --rgb 可以比较逐图插件与离线回放。需要本轮数据目录下的 p-views.rgb、q-views.rgb 以及名为 pluginA 的目录，内含 frozen/conditional.npz、frozen/texture.npz 与 results/projection.npz。原实验已完成两条插件共 23,040 条决策记录的核对，并断言每个入选索引只请求一个搭档。

所有数字为项目实测。MagicBrush 为局部编辑，DDA-COCO 为同场景重建。两组不可作为任意纯文本生成图的代表。
