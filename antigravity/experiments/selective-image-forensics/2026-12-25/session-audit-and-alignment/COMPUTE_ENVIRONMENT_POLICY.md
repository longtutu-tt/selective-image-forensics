# Compute Environment Allocation & Isolation Policy (Finite-Compute Protocol)

本规范确立本课题在有限算力下的**最优环境匹配与生产负载隔离准则**，防止宿主机的桌面/生产后台进程干扰实验结果（尤其是延迟测速）或引发抢占/显存溢出（OOM）。所有主机名与地址均已脱敏处理。

---

## 1. 三台可用主机实测画像与隔离红线（2026-12-27 实测核验）

| 主机代号 | 硬件配置 | 生产/后台占用特征 | 安全可用边界 | 核心瓶颈与隔离红线 |
|---|---|---|---|---|
| **Host-Local（Win11 本机）** | RTX 5060 Laptop（`8,151 MiB` VRAM）、Intel Ultra 7 255HX（20 核）、31.4 GB RAM、D 盘充裕高速存储 | 35+ 桌面/办公 GUI 进程常驻占用 **`~4.0 GB` VRAM（~50%）**，即便 GPU 利用率仅 5% | **`<= 3.5 GB` 安全显存**（距 8 GB 留足 `>= 0.6–1.5 GB` 缓冲）、`14 GB` RAM、20 核 CPU | **Windows WDDM 隐式显存换页陷阱**：显存需求一旦逼近/超过 `8.15 GB` 不会直接报错 OOM，而是静默换页至主机内存导致单图延迟暴涨 **2×–30×**；禁止在未清出显存余量时跑 `> 3.5 GB` 的延迟基准 |
| **Host-Linux-GPU-A（Linux 12 GB 算力机）** | RTX 3060（`12,288 MiB` VRAM）、24 核 CPU、30 GB RAM、`/` 仅余 `33 GB`（`97%`）、`/tmp` `16 GB` tmpfs | 可能存在其他同组实验进程（例如本次巡检检测到 `exp16_multiscale_largeN_linux.py` 正在跑 `Qwen3-VL-4B/8B`） | **空闲期**提供 **`~11.5 GB` 原生 Linux CUDA 显存**（无 WDDM 换页）、`22 GB` RAM；**忙碌期禁止抢卡** | ① 启动前必须巡检 `nvidia-smi --query-compute-apps`，只要有活跃多模态推理进程一律等待或绕行；② 根分区 `/` 仅余 `33 GB`，严禁永久堆积大权重，必须优先使用 `/tmp` 并在任务结束立即清空临时目录 |
| **Host-Linux-Prod-B（Linux 12 GB 生产服务机）** | RTX 3060（`12,288 MiB` VRAM）、24 核 CPU、31 GB RAM、`/` 余 `165 GB` | 常驻生产推理引擎（`strata`）持续占用 **`11.5 / 12.3 GB` VRAM（94%）** 与 **`28 / 31 GB` RAM（90%）** | **`0 GB` 可用 GPU**、仅 `2.8 GB` 空闲 RAM | **严格禁区（Do-Not-Touch）**：严禁在其上调度任何 GPU 或重内存实验，既防自身 OOM，也防击穿生产服务 |

---

## 2. 按实验类型匹配最优环境的调度矩阵

| 实验类型 | 对生产环境干扰的敏感度 | 最优运行环境（首选 → 备选） | 启动前强制门禁（Pre-Flight Gate） |
|---|---|---|---|
| **① 延迟 / 吞吐 / 显存基准测试（Timing-Sensitive）** | **极高（直接决定论文速度结论）** | **首选**：**空闲态 `Host-Linux-GPU-A`**（原生 Linux CUDA，无 WDDM 换页，12 GB 余裕充沛）<br>**备选**：**清场态 `Host-Local` RTX 5060**（关闭占用显存的非必要 GUI，确保 `free_vram >= peak + 1.5 GB`） | `competing_compute_procs == 0`、`gpu_util <= 5%`、`temp < 55°C`、`free_vram >= peak + 1.5 GB`；强制执行 warmup + `torch.cuda.synchronize()` + 交错顺序 + 逐图 CSV 尖峰审计（`> 3× p50` 尖峰占比 `<= 2%`） |
| **② 重型 GPU 特征提取（`4–10 GB` VRAM，如 1B–2B VFM / 双塔）** | 低（数值确定性，但易 OOM / 降速） | **首选**：**空闲态 `Host-Linux-GPU-A`**（BF16/FP16 原生显存，跑完即清临时缓存）<br>**备选**：**`Host-Local` 分块流式 CUDA**（如 `extract_pebigg_streamed.py`，峰值 `<= 1.0 GB` VRAM，附 `min_cos >= 0.9999` 数值等价断言） | 严禁触发 WDDM 换页或抢占他人正在运行的 GPU 进程；权重与持久化特征缓存统一落盘本机 D 盘 |
| **③ 轻量/中型 GPU 特征提取（`<= 3.5 GB` VRAM，如 `<= 400M` ViT）** | 极低（纯前向数值确定） | **首选**：**`Host-Local` RTX 5060**（零网络传输，本地 D 盘直读数据，batch=2–4 控制峰值 `<= 3.0 GB`） | 校验 `used_vram + peak <= 7.0 GB`，且跑完后与参考实现做余弦一致性校验 |
| **④ 纯 CPU 统计审计 / 保形校准 / Bootstrap / 绘图** | 无 GPU 依赖 | **首选**：**`Host-Local` 20 核 CPU**（本地直读缓存、秒级完成、零 GPU 争用） | 确认 `free_ram >= 4 GB`；脚本使用 `-B` 避免生成 `__pycache__` |
| **⑤ 原生 Overleaf 等效 LaTeX 编译（`pdflatex`/`bibtex`）** | 无 GPU 依赖 | **首选**：**`Host-Linux-GPU-A` 纯 CPU `/tmp`**（TeX Live 2025 与 Overleaf 同引擎，耗时 ~5 秒、0 显存占用，编完即删 `/tmp` 临时目录） | 仅占用轻量 CPU，不触碰 GPU，不向 `/` 遗留构建产物 |

---

## 3. 对已有 ICCV 2027 实验的环境污染复盘（诚实审计）

| 实验类别 | 对应成果 | 是否受生产环境影响 | 核验证据与结论 |
|---|---|---|---|
| **全部精度 / 特征提取 / 消融 / 跨家族实验** | 主文 Tables 1, 2, 4；Figs. 2, 3b, 4；Supp. Tables 1–11（含 12 鉴伪器、4 家族 30 格、双真实平台、RESIDE/Oracle） | **零精度影响（100% 干净）** | 前向数值完全确定，多项跨设备/流式提取均通过 `min_cos = 0.999969–0.999999` 等价断言；后台负载仅影响运行速度，未改变任何 AUC/pAUC/FPR/TPR |
| **初版 RTX 5060 交错测速** | `latency_resident_80wechat.csv`（`191.0 / 1,858.1 ms`，`3.09×–3.21×`） | **无明显换页污染** | `PE-L` `p50=232.0 ms / p95=261.3 ms` 紧凑无跳变，属干净参考基线 |
| **Round 31 匹配配置双塔常驻测速** | `latency_signed_resident_80wechat.csv` / `latency_signed_resident_per_image.csv`（`2.87×–3.06×`） | **受本机桌面生产显存换页（WDDM）保守拖累** | 本机桌面进程占用 `~4.0 GB` + 双塔 `4.71 GB` 触发 WDDM 换页：`PE-L` 中位数仅 **`118.2 ms`**（干净均值 `122.6 ms`），但出现 `6–7` 次 **`2,638–3,903 ms`** 换页尖峰拉高均值至 `338–367 ms`，`bigG` 被拖慢至 `3,383–3,527 ms`。**注意**：此污染仅使实测加速比偏保守（论文已诚实标注桌面显存争用并保守写作 `2.9×–3.2×`，绝无虚高）；若后续需要更漂亮的干净测速，应等 `Host-Linux-GPU-A` 空闲后单卡零争用复测 |
