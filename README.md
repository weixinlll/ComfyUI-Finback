# ComfyUI-Finback

![ComfyUI-Finback · 队列入口与视频解码质量对照](docs/images/hero.jpg)

Finback 可以在原工作流排队时自动匹配加速方案，也提供独立的注意力节点和本地调优工具。

Clone into `custom_nodes`, restart ComfyUI, refresh the browser and click **Finback · 关** to enable automatic routing for full queue submissions. Hover over the button for execution details. Approximate sampling and persistent feature caches are opt-in. For manual attention tuning, insert `FinbackAccelerator` before the sampler or guider.

[加速原理与模型接法](METHODS.md) · [注意力实现](attention.py) · [整图调优](tune.py) · [配对比较](compare.py)

## 快速导航

- [选择使用方式](#选择使用方式)
- [原工作流一键加速](#原工作流一键加速)
- [可选的本地调优工具](#可选的本地调优工具)
- [在现有工作流中试用](#在现有工作流中试用)
- [环境](#环境)
- [用自己的图跑一次对照](#用自己的图跑一次对照)
- [验证与限制](#验证与限制)

## 选择使用方式

| 需求 | 入口 | 适合谁 |
|---|---|---|
| 保留现有工作流，只加一个开关 | 画布下方 **Finback · 关／开** | 普通 ComfyUI 用户 |
| 精细控制注意力后端 | `FinbackAccelerator` 节点 | 需要对比 PyTorch／Flash／Sage／INT8 的用户 |
| 自动选出满足画质、显存与能耗约束的整图配置 | `tune.py`／`quick.py` | 需要基准测试与可复现记录的用户 |

## 原工作流一键加速

在 ComfyUI 的 `custom_nodes` 目录执行以下命令，重启 ComfyUI 并刷新浏览器。

```sh
git clone https://github.com/weixinlll/ComfyUI-Finback.git
```

打开能正常运行的工作流，点击画布下方的 **Finback · 关** 切到 **开**，照常完整排队。插件只修改提交副本，局部排队保留原图。将鼠标悬停在按钮上查看实际执行、缓存命中或回退情况。需要恢复原版时关闭开关并重新排队。直接调用 API 的客户端可用下方独立调优工具。

```mermaid
flowchart LR
    A[原始 API 工作流] --> B{Finback 开关}
    B -->|关| C[原生队列]
    B -->|开| D[克隆提交图]
    D --> E[模型与设备识别]
    E --> F[候选后端与参数]
    F --> G[质量/显存/能耗门控]
    G -->|通过| H[加速执行]
    G -->|不满足| C
    H --> I[结果与调优记录]
```

| 工作流 | 自动路径及适用条件 |
|---|---|
| MOSS SFT 文生图 | 25 步、ER-SDE、simple、CFG 2.5，兼容时复用同一张图内的时间和文本投影。支持普通 KSampler、完整区间高级采样和部分拆分采样图 |
| Qwen Image 2.1 | 检查文本或参考图条件。双路交错针对 8 GB 级 NVIDIA 显卡、动态显存及兼容 INT8 模型，ComfyUI 实现变化时保留原生调度 |
| MiniMax H3 | 匹配文本和视频节点，按平台与输入条件预读或优化视频编码 |
| Anima Turbo v1.2 | 十步近似投影需在设置中单独开启 |

近似计算和跨重启缓存默认关闭。在 ComfyUI 设置中搜索 Finback 可分别开启。MOSS 和 Anima 的近似选项可能改变纹理和细线。跨重启缓存会在 ComfyUI 主机保存可能含提示词或参考图信息的特征，仅建议个人实例使用。速度和输出随设备、模型、ComfyUI 版本及工作流变化。

## 可选的本地调优工具

将 ZIP 中的 `ComfyUI-Finback` 文件夹解压到 `ComfyUI/custom_nodes`，重启 ComfyUI。从能正常出图的单采样、单输出工作流导出 API 格式。保持队列空闲，在插件目录用带有 Tk 的 ComfyUI Python 执行 `python quick.py`。选择工作流和偏好，点 **开始调优**。默认端口 8188。

启动器和命令行共用一个调优器。使用便携版或没有 Tk 时，可直接执行下例，替换文件路径和预计执行次数。

```sh
python tune.py my-api.json --preset balanced --expected-runs 100 --output run1
```

再次运行同一份 API 文件时，可以在启动器选择本机 `run1/results.json`，或执行 `python tune.py my-api.json --preset balanced --local-run run1 --output run2`。该选项检查 API 文件摘要、本机插件源码、设备、软件版本、测量次数和限制，通过后从当前模板重建推荐图，跳过出图。请只选择自己在本机测得的记录，确保服务端插件与客户端一致。覆盖同名权重、更换服务启动参数或调整电源策略后请重新校准。这些变化可能无法从记录识别。此前缺少插件摘要的结果可用下文的离线重选。使用匿名 `history.json` 时按匹配情况安排候选，仍需本地测量。

加载 `run1/selected.api.json` 复跑，恢复时加载 `run1/fallback.api.json` 原图。两份文件均为 API 格式，可用 ComfyUI 的 /prompt 提交。结果目录含原工作流和提示词，仅在本机保存。每次新测用新目录。低显存可加 `--prefer memory --max-vram-mib 7200`，需要本机 NVML 支持。上限用于测后筛选，实测可能超限。全部超限时仅保存回退图和记录，请检查资源后再运行。

| --preset | 校准样本上的默认限制 | 用途 |
|---|---|---|
| lossless 无损 | RGB 和 Alpha 逐像素相同 | 保留参考输出 |
| balanced 均衡 | MAE ≤ .001，局部 MAE ≤ .01，对比保留 ≥ .95 | 精细线条 |
| fast 极速 | MAE ≤ .02，局部 MAE ≤ .12，对比保留 ≥ .80 | 接受更大偏差 |

三档默认保留 Alpha，启用小预算校准，按速度选合格项。显式质量参数可覆盖均衡和极速默认值。新种子的文字、轮廓和透明度仍需核对。

预设下可用 `--expected-runs` 避免短任务的校准开销。仅按速度选、无资源和透明面积约束时，假设候选快一倍，基准预热两边抵消，候选预热一次，双方各测 r 次。收回试跑需约 3r+1 次后续生成。预计次数不超过该值（默认 7）时，直接保留原图并写入 `decision.json`，测量状态为 false。该估计忽略冷启动差异，省略次数即可强制校准。实测时 `results.json` 中的 `projected_net_seconds_saved` 按热态中位差扣除全部已记录校准成本，负值表示预计亏时。

| 本机已测路径 · RTX 5060 Laptop 8 GB | 实测范围与限制 |
|---|---|
| MOSS 四步普通 KSampler | 融合对照留出像素一致，时间有波动。组合分相解码两种子均值比原图慢 16.2% |
| Anima Turbo 专用八步 | 测过低显存偏好、融合解码。需要对应模型接法 |
| Qwen Image 2.1 专用七步 | CPU 融合前缀在两张换题图平均节时约 5%，校准约 115 秒 |
| MiniMax H3 | 专用视频路径受显存和系统内存限制，普通单图预设优先用于图像 |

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

## 验证与限制

- 自动路由只修改提交副本，不改变保存的画布。
- 近似采样、持久缓存和低精度候选默认关闭，需要主动开启。
- 速度与画质取决于模型、设备、ComfyUI 版本、工作流、采样步数和缓存状态；单次结果不能外推为普遍加速。
- 像素一致只用于同权重、同配置的保真度检查；SSIM／MAE 不等同完整的感知或提示词遵循等价。
- 不兼容模型、形状、编译失败或 OOM 时应回退原生路径。
- 持久缓存可能包含提示词或参考图特征，只建议在个人实例使用。

![视频解码质量对照：原图与 TAEH3 轻量解码](docs/images/tae-ship.jpg)

*定性对照示例，不是速度或精确性基准。*

## 环境

- 使用支持 `comfy_api.latest` 的 ComfyUI。开发验证环境为 Windows、ComfyUI 0.46.2、PyTorch 2.9.1+cu130、comfy-kitchen 0.2.41。模型专用节点会调用 ComfyUI 内部接口，版本差异可能影响可用性。
- 基础节点沿用 ComfyUI 的 Python 依赖。可选的 Flash、Sage、xFormers 等由 ComfyUI 注册，按实际可用性参与选择。启动插件无需另装这些后端。
- CUDA 自动测速主要面向 NVIDIA FP16 / BF16。CPU、MPS 和 ROCm 的 `auto`、`quality` 沿用原生路径。可在整图调优中比较可用的 `pytorch`、`sub_quad` 和 `split`。ROCm 还可尝试已注册的 comfy-kitchen INT8。其他平台的性能与兼容性需要在目标设备上验证。
- 模型、LoRA、VAE 和文本编码器沿用自己的 ComfyUI 安装。可选的 Windows Tela 适配器有独立的版本与硬件条件。[查看适用条件](METHODS.md#tela)

## 用自己的图跑一次对照

从可正常出图的工作流选择 ComfyUI 的 **导出 API 格式**，以下用 `my-api.json` 代表导出的文件。单输出链可以直接调优。没有 `FinbackAccelerator` 时，调优器在内存副本的模型路径上接入一个节点，以 `native` 开始比较，保留原文件。已有一个节点时沿用其设置。普通单图示例为

```text
CheckpointLoaderSimple → KSampler → VAEDecode → SaveImage
```

- 各保留一个采样器、解码器和保存节点（`SaveImage` 或 `FinbackSavePNG`）。采样器的第一个输出直连解码器。普通图设批量 1，种子和步数使用节点上的固定数值。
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

### 小预算自动校准

```sh
python tune.py my-api.json --quick --max-mae 0.001 --max-patch-mae 0.01 --min-local-contrast 0.95 --output run-quick
python tune.py anima-api.json --quick --prefer memory --within-percent 10 --max-mae 0.02 --max-patch-mae 0.12 --min-local-contrast 0.80 --output run-memory
```

`--quick` 默认测两组配置，每组预热一次再测两个种子。先测原配置，再按匹配的合格历史、模型与设备适用的组合、普通候选顺序选择。用 `--repeats` 和 `--max-configs` 可覆盖预算。续测保留 `--quick` 和质量限制，把 `--output` 换成 `--resume`。每次都在本机实测，合格者中按偏好选出 `selected.api.json`。若原配置合格而候选失败，保留原配置。

在 NVIDIA 单图工作流上，四步蒸馏 MOSS 优先尝试投影融合，1024×1024 整图可一并尝试分相解码。Anima 用 `--prefer memory` 时优先尝试 fused 解码。这两种自动解码候选要求原解码为 native、允许非零 MAE、关闭分块。显式指定 `--decoders` 可限制候选。其他工作流按现有的设备候选和指定选项校准。用 `--lossless` 要求每帧 RGB 和 Alpha 与基准像素一致，等价于 `--max-mae 0 --max-alpha-error 0`。校准只覆盖实测样本。

超过 8 帧时，客户端在相邻请求间只保留基准帧的尺寸和 SHA-256 摘要。候选帧有变化时，从本机 ComfyUI 重新读取对应基准图评分。校准和续测期间请保留原始 PNG。

第二条命令先筛出合格方案，再从中位时间最多比最快合格项慢 10% 的配置中选峰值显存最低者。每测完一组都重新确定时间范围。续测时沿用相同的 `--within-percent`。使用 `--prefer energy` 或 `--prefer ram` 可在时间范围内优化能耗或系统内存，默认速度偏好加此参数时按 SSIM、MAE、耗时顺序选优。时间限制适用于校准样本。

### Qwen Image 2.1 Turbo 固定提示词换种子

在 NVIDIA 上将 `FinbackAccelerator (native) → QwenImage21Cache (dtype=default) → BasicGuider` 接入 `SamplerCustomAdvanced`，使用 Euler、`FinbackQwenSigmas` 文生图七步和单张 1024×1024 的 `EmptyLatentImage`。导出 API 工作流。连续换种子时，可用下面的命令按能耗选优，同时限制时间和像素偏差。

```sh
python tune.py qwen-api.json --quick --prefer energy --within-percent 2 --max-mae 0 --max-alpha-error 0 --output run-qwen
```

按速度选优时可直接执行 `python tune.py qwen-api.json --quick --max-mae 0 --max-alpha-error 0 --output run-speed`。在同样的七步模板上，使用默认搜索范围会优先实测下述组合。手动指定注意力模式、参考后端、步数、分块、解码器或融合时，速度模式沿用手动搜索范围。

符合上述条件时，调优器自动加入 `FinbackQwenReuse (cpu_fused)`。它将最近一份前缀保存在主机内存，兼容的 INT8 ConvRot 模型在 ComfyUI 启动参数含 `--disable-comfy-compiler` 时可叠加图像投影融合。查看日志中的 `Prefix hit` 和 `Qwen fused INT8 image forward active` 确认两项生效。更换文本后需要重新填充前缀。融合不可用时可单独复用前缀，模型补丁或内存限制也会影响命中。显式指定 `--reuse` 或 `--kv-dtypes` 可自行设置缓存候选。

在一台 8 GB RTX 5060 Laptop 上，两张新种子的热态 PNG 与原配置逐像素一致，平均 13.551 → 12.820 秒、715 → 663 J，其中一张慢 0.356 秒。峰值显存从 7570 增到 7634 MiB。校准耗时约 121 秒，按这两张均值估算需约 166 张收回时间。

同一设备上另一次自动校准耗时约 115 秒。两张新题各自重新编码文本、重新填充前缀，交叉测试平均 22.414 → 21.272 秒、902 → 819 J，峰值显存均为 7539 MiB，RGBA 逐像素一致。按这两张均值约需 101 张收回时间。经常换提示词时请用实际工作负载复核，热缓存校准的收益可能不同。

### MOSS 四步蒸馏校准

普通四步 `KSampler` 图可直接运行 `python tune.py my-moss.api.json --quick --lossless --repeats 1 --output quick-moss`。当正向文本由 `CLIPLoader` 的 `moss_image` 类型直连 `CLIPTextEncode`，潜量为单张 `EmptyFlux2LatentImage`，采样配置为 Euler、simple、CFG 1 时，NVIDIA 校准优先试用同一采样表的投影融合。双臂各预热一次并测量一个种子，入选配置保留原解码。更多种子可提高比较的可靠性。

在四步 LoRA 的 API 图中，`FinbackAccelerator` 的模型直接接 `FinbackMossSigmas`，另一路接 `BasicGuider`。引导器这一路可带 `FinbackMossFusion`。用 `--fusion` 对比开启和关闭投影融合。融合面向 CUDA 上组宽 256 的 INT8 ConvRot 权重，启动 ComfyUI 时加 `--disable-comfy-compiler`，在服务日志中确认融合实际启用。下例还比较单张 1024×1024 NVIDIA 整图解码的两个选项。

```sh
python tune.py my-moss.api.json --modes native --fusion --decoders native polyphase --repeats 2 --max-mae 0.02 --min-local-contrast 0.8 --output run-moss
```

四步单张 1024×1024 可选有损实验模式 `guarded`。在服务器的 ComfyUI 用户目录下放置 `__finback/tiny/taef2.safetensors`，使用支持分相解码的 CUDA、FP16 Flux2 VAE 和 Triton，整图解码。保留原采样终态，先用 TAEF2 解码，按全图 2×2 纹理估计平均误差。高风险图从同一终态走分相解码。轻解码器缺失时尝试分相，分相不可用时回原解码。密线、文字和刻度仍可能有损失，要求像素一致时使用原解码。

```sh
python tune.py my-moss.api.json --modes native --decoders polyphase guarded --repeats 2 --max-mae 0.02 --max-patch-mae 0.12 --min-local-contrast 0.8 --output run-guarded
```

参考工作流的解码节点使用原解码或分相解码。`results.json` 中每个 guarded 样本的 `decode_path` 记录实际路径 tiny、polyphase 或 native。计时样本全部回退时该候选退出选优。校准只检查所测种子，推理时使用固定的 0.020 全图误差估计门槛。改变命令行限制仅影响校准筛选。

`--min-local-contrast` 检查最差 32 像素区域的局部对比度保留比例，允许小幅位置偏移。可从每个样本的 `local_contrast` 和最差位置复核细节。希望同时比较三步时加 `--steps 3`。参考配置也参与选优，若其余候选均越过画质限制，选择符合限制的参考配置。

遇到金属梳齿、刻度等局部密线，可同时加 `--max-patch-mae 0.12`。校准时逐帧对照同种子参考图，以 32 像素步距检查 64×64 窗口，纳入右边和底边，图像较小时按实有尺寸计算。透明图分别合成黑底和白底，取较差者。报告中的 `patch_mae` 和 `patch_region` 记录最差窗口的误差、帧号、左上角和背景，位置从零开始。阈值范围 0 到 1，示例值来自本机 MOSS 试验。旧历史缺少此项时，该组合按普通候选重新实测。校准门槛仅约束已测样本。

支持 NVML 累积能耗计数器的本机 NVIDIA 设备可安装 `nvidia-ml-py`，用 `--gpu` 指定对应的 NVML 序号。加 `--prefer energy` 按合格方案的整卡焦耳数中位数选优。计数窗口从提交请求到取回完成状态，包含同时使用 GPU 的其他程序。已有完整能耗记录时，`--reselect run-moss --within-percent 2 --prefer energy` 在最快合格方案的 2% 耗时范围内按能耗重选。

### 续跑、重选和比较设备

```sh
python tune.py my-api.json --reference-mode native --repeats 3 --max-mae 0.02 --resume run-a
python tune.py my-api.json --reselect run-a --within-percent 2
python compare.py run-a run-c
```

- 续跑时使用相同的 API 文件、系统、重复次数和限制，并保留原始 PNG。已完成的组合会跳过。
- 离线重选写出 `balanced.api.json`。在距离最快合格结果 2% 以内的候选中，先比较最差 SSIM，再比较最大 MAE 和耗时。
- 离线重选时可指定资源偏好。例如 `python tune.py my-api.json --reselect run-a --within-percent 10 --prefer memory` 在原质量及资源限制合格、比最快方案最多慢 10% 的配置中取峰值显存最低者。换成 `--prefer ram` 可使最低可用系统内存尽量高。两者均要求所选资源有完整测量，相同时取中位时间更短者。重选只读旧测量，结果写入同一个 `balanced.api.json`。
- `run-c` 代表用同一份 API 文件和参考设置在另一环境跑出的结果。可用 `--profile` 记录电源或显示模式。`compare.py` 按配置和种子配对，正的节省比例表示第二次更快。

完整参数可通过 `python tune.py --help` 查看。调优产生的 API 图可能包含提示词、模型文件名和输入素材引用，报告记录运行环境。把这些文件保存在本地。

### 复用调优历史

对调优器能识别的 Anima、MOSS、Qwen Image 2.1 和 MiniMax H3 固定尺寸工作流，可用原始 API 文件从已完成的实验导出历史。文件内容需与测量时逐字节一致。第二条命令演示在新一轮测量中读取历史。

普通四步 MOSS 的 KSampler 工作流可直接导出经验。Euler、simple、CFG 1 的这类工作流使用独立的 `moss-simple-4` 类别，与专用 FinbackMossSigmas 调度器分别匹配。尺寸取自采样器连接的潜量节点。

普通四步 MOSS 在 NVIDIA 上使用单张 1024×1024、原生整图解码时，可运行 `python tune.py my-moss.api.json --preset balanced --decoders polyphase --output quick-decode` 比较原配置和同调度融合加分相解码。分相解码依赖兼容的 Flux2 FP16 VAE 与 Triton。普通图默认优先比较融合。轻量试解与回退需显式指定 `--decoders guarded`。

```sh
python tune.py my-api.json --export-history run-a
python tune.py my-api.json --history run-a/history.json --output run-history
```

少量校准时，可限定每次调用实际尝试的配置数。下例对四步 MOSS 蒸馏工作流先测原配置，再测一个候选。历史匹配时按能耗和质量门槛排优先级，缺少匹配记录时按本轮候选顺序执行。两组都预热一次，再用相同的两个种子比较。配置失败也占一次名额。用同样的参数把 `--output run-small` 改为 `--resume run-small` 可继续比较，每次最多再尝试两组，已完成的组合跳过。

使用 `--max-configs` 续测时也会跳过上次记入 `failures` 的配置。修好相关后端后，移除这个数量限制并用 `--resume` 续测即可重新尝试失败配置。

### 校准成本与回本

计划运行 N 次时，先看每次至少要省多少秒才能抵消校准费。启动器用已记录校准秒数除以 N 得到这个门槛。净节时按校准样本外推，设备温度、缓存与执行顺序都会影响实际结果。可用未调过的两个种子各跑一对，先原图后入选图，再反过来，核对画质和从提交到保存的时间。环境及工作流相同时，直接使用已有的 `selected.api.json` 可以省去再次启动和检查历史的开销。

`results.json` 的 `calibration` 记录从客户端建立测量计数器到最近一次配置记账的秒数和可用的整卡焦耳数，包含预热、候选失败和评分。续跑累计已保存的测量窗口，排除两次运行之间的空闲时间。服务启动、客户端初始化和意外中断后尚未保存的工作另计。旧报告没有成本记录时沿用旧格式。

ComfyUI 返回 `execution_interrupted` 时，调优器保存已花费的校准成本，保留之前的选优结果并停止发送请求。用相同参数将 `--output` 换成 `--resume` 可从被中断的配置重新测量，包括首次基准。基准完成后才有可用的比较记录。

从第二组配置起，测量期间报告暂记 `incomplete: true`。若客户端在此期间意外退出，使用 `--resume` 续测仍可选优，累计成本仅含有记录的部分，调优器会省略回本估算。`--quick` 每次最多新增两组配置。若只需补一组，续测加 `--max-configs 1`。

`time_break_even_runs` 和 `energy_break_even_runs` 将累计成本分别除以基线与入选方案的热态中位差，再向上取整。一次指相同工作负载的一次执行。值为 `null` 表示没有测到相应节省，数据缺失时省略估算。回本以本次校准样本为依据，换题材、尺寸或硬件后应重新核对。

```bash
python tune.py my-api.json --modes native --fusion --decoders polyphase --steps 3 --max-mae 0.020 --min-local-contrast 0.80 --prefer energy --repeats 2 --history run-a/history.json --max-configs 2 --output run-small
```

`history.json` 记录模型类别、任务尺寸与批量、系统类别、显卡厂商和显存档位，以及各组参数、相对速度、误差和显存峰值档位。有测量值时还包含局部对比度保留比例和相对能耗。匹配的历史用来调整候选顺序，最终选择依据本轮实测。[历史导出与匹配](tune_history.py)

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
