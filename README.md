# ComfyUI-Finback

**让你自己的模型、分辨率和显卡决定加速方案。** Finback 提供一个可接入现有工作流的注意力节点、一组模型专用优化，以及一个用生成结果选配置的本地调优工具。

Finback benchmarks attention on the tensors your model actually uses. Its optional local tuner compares complete ComfyUI runs with paired seeds, image similarity and memory limits. Clone into `custom_nodes`, restart ComfyUI, and insert `FinbackAccelerator` between the last model patch and the sampler or guider. Start with `native` as the reference.

[加速原理与模型接法](METHODS.md) · [注意力实现](attention.py) · [整图调优](tune.py) · [配对比较](compare.py)

## 在现有工作流中试用

在 ComfyUI 的 `custom_nodes` 目录执行以下命令，重启 ComfyUI 并刷新页面。

```sh
git clone https://github.com/weixinlll/ComfyUI-Finback.git
```

1. 打开一张已经能出图的工作流。搜索 **Finback · 自适应加速**，接在最后一个修改 `MODEL` 的节点之后。
2. 固定提示词、尺寸和种子，用 `native` 跑一张参考图。关闭其他替换注意力的节点，避免上游补丁接管计算。
3. 在 NVIDIA CUDA 上先试 `quality`，再试 `auto`。查看控制台的 `[Finback]` 记录。首次遇到新张量形状时可能需要额外测速。
4. 比较连续出图时换种子的耗时。需要同种子对照或自动选出整张图的配置时，用下方调优命令。

```text
模型加载 → LoRA / 模型补丁 → FinbackAccelerator → KSampler.model
                                              ↳ 或 BasicGuider.model → SamplerCustomAdvanced.guider
```

| 模式 | 做什么 | 什么时候用 |
| --- | --- | --- |
| `native` | 直接传出输入模型 | 保留当前环境的参考结果 |
| `quality` | 在符合条件的 CUDA 张量上比较 PyTorch SDPA、Flash 和 xFormers | 希望优先控制数值偏差 |
| `auto` | 在 `quality` 基础上，为支持的头维度加入 Sage 和 comfy-kitchen INT8 候选 | 愿意用参考图检查低精度带来的变化 |
| `pytorch`、`flash`、`sage`、`xformers`、`comfy_kitchen_int8`、`sub_quad`、`split` | 指定后端，跳过自动竞速 | 做可重复的单后端对照 |
| `zimage_late`、`h3_sol`、`h3_reuse24`、`h3_reuse` | 采用特定模型的分层或跨步策略 | 仅用于对应的模型和采样条件 |
| `h3_fused`、`h3_fused_split`、`h3_fused_reuse` | 融合 H3 算子，可叠加分批预取或跨步复用 | 混合 NVFP4 视频模型，需 CUDA、Triton 和 Sage |

`auto` 负责注意力选型。步数、权重精度、缓存和解码由对应节点控制。`tune.py` 可以把这些选择放进一次整图实验，输出符合约束的配置。

## 环境

- 使用支持 `comfy_api.latest` 的 ComfyUI。开发验证环境为 Windows、ComfyUI 0.46.2、PyTorch 2.9.1+cu130、comfy-kitchen 0.2.41。模型专用节点会调用 ComfyUI 内部接口，版本差异可能影响可用性。
- 基础节点沿用 ComfyUI 的 Python 依赖。可选的 Flash、Sage、xFormers 等由 ComfyUI 注册，按实际可用性参与选择。启动插件无需另装这些后端。
- CUDA 自动测速主要面向 NVIDIA FP16 / BF16。CPU、MPS 和 ROCm 的 `auto`、`quality` 沿用原生路径。可在整图调优中比较可用的 `pytorch`、`sub_quad` 和 `split`。ROCm 还可尝试已注册的 comfy-kitchen INT8。其他平台的性能与兼容性需要在目标设备上验证。
- 模型、LoRA、VAE 和文本编码器沿用自己的 ComfyUI 安装。可选的 Windows Tela 适配器有独立的版本与硬件条件。[查看适用条件](METHODS.md#tela)

## 用自己的图跑一次对照

从可正常出图的工作流复制一份，选择 ComfyUI 的 **导出 API 格式**，以下用 `my-api.json` 代表你导出的文件。调优器要求单条输出链，普通单图工作流可以按下面连接。

```text
FinbackAccelerator → KSampler → VAEDecode → SaveImage
```

- 各保留一个加速节点、采样器、解码器和保存节点（`SaveImage` 或 `FinbackSavePNG`）。采样器的第一个输出直连解码器。普通图设批量 1，种子和步数使用节点上的固定数值。
- 高级采样可用 `SamplerCustom` 或 `SamplerCustomAdvanced`。后者把加速后的模型接入引导器，用 `RandomNoise` 提供种子。模型专用采样器与多种子接法见原理文档。
- 保持同机 ComfyUI 服务空闲。在插件目录用 ComfyUI 的 Python 执行命令。默认连接 `127.0.0.1:8188`，可用 `--port` 改端口。`--output` 指向一个新目录。

```sh
python tune.py my-api.json --reference-mode native --repeats 3 --max-mae 0.02 --output run-a
```

每组先预热一次，再用相同的一组种子正式生成。每个候选都实际执行采样、解码和保存。脚本按设备列出候选，也可以用 `--modes quality auto` 等参数缩小范围。

| 结果 | 如何使用 |
| --- | --- |
| `run-a/results.json` | 查看每组预热、正式耗时、图像偏差、内存采样、失败记录和选中配置 |
| `run-a/selected.api.json` | 有合格候选时生成。可以作为 ComfyUI `/prompt` 请求的 `prompt` 字段，也可以把选中的参数填回编辑器里的原图 |
| `ComfyUI/output/run-a/` | 默认输出位置，保存预热与正式 PNG。视频调优按帧保存，运行前留出相应空间 |

### 控制画质、显存和系统内存

默认按通过限制的候选中耗时中位数最短的一组选择。`--max-mae` 是归一化 RGB 平均绝对误差上限，`--min-ssim` 是亮度结构相似度下限。对每张图和每帧分别检查，采用最差值。相似度衡量与参考结果的接近程度，最终请检查文字、面部、编辑区域和视频运动。

以下演示怎样设置约束。根据自己的空闲内存和可接受偏差调整数值。`--prefer memory` 优先降低整卡峰值显存，`--prefer ram` 优先保留可用系统内存。

```sh
python tune.py my-api.json --reference-mode native --tiles 0 512 --max-mae 0.02 --min-ssim 0.95 --min-free-ram-mib 2048 --prefer memory --output run-b
```

SSIM 需要 `scikit-image`，NVIDIA 显存测量需要 `nvidia-ml-py`，系统内存测量使用 `psutil`。只在运行脚本的 Python 环境中安装所需项。`--gpu` 指定 NVML 监测编号，默认 0。GPU 的实际选择由 ComfyUI 启动配置决定。

透明图可以同时设置 `--min-subject-ssim 0.98 --min-transparent-fraction 0.10`。前者在黑、白背景上分别比较可见主体，后者要求至少 10% 的像素接近全透明。需要检查边缘保留程度时还可设置 `--min-edge-ratio`。

### 续跑、重选和比较设备

```sh
python tune.py my-api.json --reference-mode native --repeats 3 --max-mae 0.02 --resume run-a
python tune.py my-api.json --reselect run-a --within-percent 2
python compare.py run-a run-c
```

- 续跑时使用相同的 API 文件、系统、重复次数和限制，并保留原始 PNG。已完成的组合会跳过。
- 离线重选写出 `balanced.api.json`。在距离最快合格结果 2% 以内的候选中，先比较最差 SSIM，再比较最大 MAE 和耗时。
- `run-c` 代表用同一份 API 文件和参考设置在另一环境跑出的结果。可用 `--profile` 记录电源或显示模式。`compare.py` 按配置和种子配对，正的节省比例表示第二次更快。

完整参数可通过 `python tune.py --help` 查看。调优产生的 API 图可能包含提示词、模型文件名和输入素材引用，报告记录运行环境。把这些文件保存在本地。

### 复用调优历史

对调优器能识别的 Anima、MOSS、Qwen Image 2.1 和 MiniMax H3 固定尺寸工作流，可用原始 API 文件从已完成的实验导出历史。文件内容需与测量时逐字节一致。第二条命令演示在新一轮测量中读取历史。

```sh
python tune.py my-api.json --export-history run-a
python tune.py my-api.json --history run-a/history.json --output run-history
```

`history.json` 仅记录模型类别、任务尺寸与批量、系统类别、显卡厂商和显存档位，以及各组参数、相对速度、误差和显存峰值档位。匹配的历史用来调整候选顺序，最终选择依据本轮实测。[历史导出与匹配](tune_history.py)

## 按瓶颈选择方法

| 遇到的情况 | 先试什么 |
| --- | --- |
| 分辨率一变，之前的注意力后端变慢 | [按实际张量重新测速](METHODS.md#attention) |
| Turbo 模型继续减步时构图或文字变差 | [保留蒸馏轨迹上的关键采样点](METHODS.md#schedules) |
| 原版 MOSS 的双路引导计算耗时高 | [保留 25 次更新，减少分支计算](METHODS.md#moss-guidance) |
| MOSS、Qwen 或 H3 需要进一步降低端到端耗时 | [跨步采样、融合与流式保存](METHODS.md#specialized) |
| 模型和 LoRA 经常在内存、显存之间搬运 | [先合并，再按层量化](METHODS.md#weights) |
| 同一指令反复换种子 | [复用文本、编辑前缀或已载入的权重](METHODS.md#reuse) |
| MOSS 或 Qwen 出图后想保留当前种子继续计算 | [先预览，选中后继续算](METHODS.md#preview) |
| H3 视频耗时集中在中间层 | [稀疏注意力与跨步残差](METHODS.md#h3) |
| 采样已很快，解码仍然慢或显存紧张 | [单帧解码与分块](METHODS.md#decode) |

本项目依赖 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 的模型加载、采样与节点接口，使用 [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) 提供的量化和算子能力。可选引擎适配参考 [Tela v0.5.21](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21)。
