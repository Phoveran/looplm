# ProGen-Loop v0.1 环境盘点

盘点日期为 2026-12-08。以用户确认的 v0.1 实施方案为准，研究背景仅作参考。旧八页 HTML 尚未找到，架构图和 metrics 页待核对。

| 项目 | 已具备 | 待核实或补齐 |
|---|---|---|
| 本机与 Git | 项目路径 `/Users/wuyk/Documents/ChatGPT/loop_transformer`。Git 已初始化，`main` 无提交，无 remote。macOS 26.6（25G72），arm64，Apple M5 8 核 GPU，支持 Metal。`/usr/bin/python3` 为 3.9.6。 | 盘点时项目目录除 `.git` 外为空，待补源码、权重、数据、配置和测试。 |
| `dgx3` | SSH 实际登录成功。登录目录 `/home/wuy`。Ubuntu 24.04.4 LTS，内核 6.8.0-106-generic。8 张 NVIDIA A800-SXM4-80GB，驱动 580.126.20。根文件系统剩余约 726 GiB。 | 盘点时每张卡占用约 39–44 GiB 显存。运行前需确认可用卡与时段。 |
| 服务器 Python | `/usr/bin/python3` 为 3.12.3。发现 `/home/wuy/miniconda3/bin/python` 和 `opendde-1.2.0` 环境。 | 系统 Python 未发现 `torch`、`transformers` 或 `tokenizers`。Miniconda 包版本、PyTorch CUDA 和 BF16 待验证。 |
| 实验资产 | 已读取确认版方案和研究背景。模型采用中间 `L5–L6` 双 Block 循环。 | 项目和服务器已检查的位置未发现 ProGen2 资产。官方源码 commit、checkpoint、tokenizer 和数据仍待核对。 |

## 下一步

从「环境与原始基线」开始。先核对可复用环境，以及源码 commit、checkpoint 与 tokenizer 的 SHA-256。计划新增 `baseline` 入口，运行官方 sanity check，并保存固定输入和原始 FP32 logits。随后验证旁路一致性、`k=1/2` 梯度及 KV cache 正确性，再运行 smoke benchmark。

安装依赖、下载大文件或启动正式训练前，先列明环境、目标目录、下载规模或预计耗时，等待确认。

## 验证状态

- **计划创建**　原始 baseline 入口、固定输入和 FP32 logits 记录。
- **已经实现**　完成只读环境盘点，并写入本报告。
- **实际运行通过**　本机 Git、系统与 Python 查询，以及 `dgx3` SSH 登录、GPU、磁盘和系统 Python 查询。官方 sanity check 尚未运行，baseline 分数、参数量与 GPU-hours 尚未实测。
