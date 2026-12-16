# Finback 的加速原理与验证方法

[回到安装与调优命令](README.md)

一张图从接到请求到保存，时间花在文本编码、权重加载与搬运、迭代去噪、VAE 解码和写文件上。部分传输能与计算重叠。优化的价值取决于它能缩短多少实际等待时间。

例如，假设注意力占整次生成的 30%，替换后算子耗时减半，其他阶段耗时相同，整次生成耗时约为原来的 `0.70 + 0.30 / 2 = 0.85`。若新后端还增加了权重卸载，收益会进一步缩小。Finback 因此先在真实张量上筛选后端，再用完整工作流衡量收益。

<a id="attention"></a>
## 注意力如何选型

`FinbackAccelerator` 克隆当前模型，在该副本上安装注意力回调。遇到上游已有注意力覆盖时，节点会在控制台提示并直接传出模型。

1. **识别调用。** 路由表的键包含设备、数据类型、头数、Q/K 形状、Q/K/V 步幅、布局转换、缩放和保护状态。同样的分辨率也可能因文本长度或内存布局而走不同路径。
2. **缩小范围。** 自动模式以 PyTorch 为基准。NVIDIA CUDA 计算能力主版本至少为 8 时，加入已注册的 Flash 和 xFormers。`auto` 在头维度为 64 或 128 时还会考虑 INT8 和 Sage。
3. **测完整调用。** 有多个候选且显存允许时，每个后端先执行一次，再用 CUDA Event 记录五次调用，取耗时中位数。计时包含该后端内部的布局转换、量化与输出整理。
4. **控制偏差。** 检查形状、类型和有限值，沿 token 轴抽样，计算 `||候选 − SDPA||₂ / max(||SDPA||₂, 1e-8)`。相对误差超过 1.25% 的候选淘汰。在最快耗时的 1.07 倍以内，优先选误差更小者。这两个阈值是算子选择策略，最终图像偏差需要另测。
5. **复用选择。** 每个路由器最多记住 12 种调用签名，只保留选择与形状信息。超出上限的新形状、部分带掩码的调用、GQA、编译中的调用以及不支持的布局沿用原生路径。指定后端失败时，已捕获的算子错误会触发原生回退。

`quality` 限制自动候选的范围。`native` 则直接使用输入模型，实际后端会受 ComfyUI 启动参数影响。指定单后端适合隔离变量。控制台的 `[Finback]` 日志可以确认是否发生校准、拒绝或回退。[实现](attention.py)

<a id="schedules"></a>
## 为什么相同步数会得到不同结果

Euler 在相邻噪声水平之间用一次模型预测更新潜变量。删掉一个采样点后，下一次更新跨度会增大。早期预测偏差可能改变主体位置，末段预测偏差可能影响细线、文字和编辑边缘。每种蒸馏模型都有自己的噪声轨迹。

| 模型与节点 | 连接和参考条件 | 优化方向 |
| --- | --- | --- |
| Anima Turbo 1.1 / 1.2 · `FinbackAnimaSampler` | 替换文生图采样器，接正负条件和空潜空间。Euler、CFG 1、shift 3，以 10 步作参考 | 可选 4–10 步。以 8 步为例，从十步序列保留索引 `0,1,2,3,4,5,7,9,10`，末项为零。五步使用独立网格 |
| Qwen Image 2.1 Turbo · `FinbackQwenSigmas` | 输出接自定义采样器的 `sigmas`，Euler、CFG 1。文生图参考 8 步，编辑参考 9 步 | 可选 5–9 步。编辑时打开 `edit`，保留靠近结尾的 0.15 |
| MOSS Image SFT · `FinbackMossSigmas` | 使用四步蒸馏 LoRA、原始 shift 5、Euler、CFG 1。输出接 `sigmas` | 以 4 步作参考。3 步保留前两个噪声位置，`last_sigma` 控制最后一次预测的位置 |
| Z-Image Turbo · `FinbackZImageSigmas` | 模型接在 shift 节点之后，Euler、CFG 1、shift 3 | 从九步轨迹选 4–9 步。`zimage_late` 让早期与首尾层使用 PyTorch，仅在后段中间层尝试 INT8 |
| SD 1.5 · `FinbackSD15Sampler` | 标准单张文生图，固定 20 步 Euler、normal、CFG 7 | `full` 为参考。`quality` 在后半程交替预测负向分支，`fast` 提前开始预测并提前结束引导。重点检查负向提示词约束 |

Anima 的 `protect` 控制开头几次预测。受保护时，`auto` 优先使用 Flash 或 PyTorch，`fuse` 也延后启用。融合路径要求兼容的 INT8 线性层与 BF16 计算，使用融合 AdaLN 和近似 GELU。改变步数后可以重新比较保护长度。

Anima 采样器的 `trajectory` 默认值为 `original`。`refined` 只在六步、七步生效。六步保留原十步的前四次预测，再在 σ = 0.78、0.38 预测，七步保留前五次，再在 σ = 0.70、0.30 预测。最后一次更新使用 `v_last + c × (v_last − v_prev)`，六步系数 0.29，七步系数 0.21。前一次速度只在本次采样内复用。参数按 Anima Turbo 1.2、shift 3 的八步参考拟合。新权重和不同画幅需要重新验图。

以八步 API 工作流为参考，可运行 `python tune.py workflow.api.json --modes auto --steps 7 6 --trajectories original refined --protect 4 3 --repeats 3 --min-ssim 0.85 --max-mae 0.04`。请按实际画质要求设置阈值。续跑时用 `--resume` 指向原结果目录，离线重选使用 `--reselect`。

例如，将四步 MOSS 图导出为自己的 API 文件，保留 4 步为参考，再同时比较三步的不同末段采样点。

```sh
python tune.py moss.api.json --reference-mode native --modes native --steps 3 --last-sigmas 0.78 0.82 0.86 --output moss-test
```

[Anima](anima.py) · [Qwen](qwen.py) · [MOSS](moss.py) · [Z-Image](zimage.py) · [SD 1.5](sd.py)

<a id="weights"></a>
## 先合并，再决定哪些层使用低精度

LoRA 对线性层增加一项低秩更新。固定适配器和强度时，可以先计算 `W' = W + s × ΔW`，再把最终权重打包成后端支持的格式。这样能减少推理时重复应用补丁的工作，也避免先量化基座、合并后又做一次量化。首次转换、切换 LoRA 和低精度解包本身都有成本。

**Anima Turbo 1.2。** 用 `FinbackAnimaLoader → FinbackAccelerator → FinbackAnimaSampler`。从官方布局的 28 块 BF16 主干开始，最多选择三份主干线性层 LoRA 或 LoHa。每份只加一次。`source` 使用原生加载和模型 LoRA，适合做对照。其余模式在 NVIDIA CUDA 上逐层处理，转换结果保存在主机内存，改变强度后重新计算。

- `rot8` 使用 INT8 ConvRot，保留首尾块和早期部分 MLP 的原精度。
- `keepkv` 额外保留交叉注意力的 K/V 投影。`middle` 仅处理第 4–23 块，块号从 0 开始。
- `mlp` 将量化限制在符合条件的 MLP 层。对文字、细节或风格敏感时可与 `rot8` 配对比较。

**离线打包。** `pack.py` 支持指定布局的 Anima、FLUX.2 Klein 4B BF16 和 Qwen Image 2.1 Turbo INT8 ConvRot。Qwen 的 `fused` 沿输出维拼接 gate 与 up 权重和缩放向量，让后端一次完成两组投影。可用 `python pack.py --help` 查看各模型的方案。请指定新输出文件名，输出目录需要存在并支持硬链接。

```sh
python pack.py anima rot8 base.safetensors packed.safetensors --lora adapter.safetensors 0.8
python pack.py qwen fused qwen-int8.safetensors qwen-fused.safetensors
```

示例中的文件名代表你提供的输入与输出。包含 LoRA 时，脚本默认从标准 `custom_nodes` 目录定位 ComfyUI，也可传入 `--comfy-root`。使用已合并权重时移除对应 LoRA 节点。不同低位格式依赖硬件和内核支持，比较时同时记录首次加载和连续出图耗时。

[加载时转换](live.py) · [逐层权重打包](pack.py)

<a id="reuse"></a>
## 同一任务换种子，哪些计算可以复用

**文本编码。** MOSS 和 MiniMax 的原生 `CLIPLoader → CLIPTextEncode` 后接 `FinbackPromptCache`，再把条件送入引导器。H3 Image 使用 `MiniMaxH3ImageConditioning` 时，把它的条件与空潜空间一起接到缓存节点。支持的纯文本图会按编码器文件信息、版本和输入参数生成缓存键。跨重启缓存保存在 ComfyUI 用户目录的 `__finback/prompts`，目标上限为 64 MiB。缓存中有条件张量，清理后下次重新编码。[实现](prompt.py)

**Qwen Image 2.1 纯文生图。** CFG 1 时将原生 `CLIPLoader` 设为 `qwen_image`，接 `TextEncodeQwenImage21`，正向输出接 `FinbackPromptCache → BasicGuider`。使用静态文本并断开 VAE、图像输入。首次计算后，重启服务仍能复用同一提示词的编码。改变模型精度或运行环境后，清空缓存再做精度对照。用两个全新进程生成同一种子，核对控制台的 `Reused text conditioning` 与 PNG 解码像素。[实现](prompt.py)

**Qwen 编辑前缀。** 原版 Qwen Image 2.1 Turbo、CUDA、CFG 1 下，连接 `FinbackAccelerator → FinbackQwenReuse → BasicGuider`。固定参考图与编辑指令，连续换种子。`auto` 沿用原生缓存，`cpu` 保留原精度，`cpu_int8` 减少主机内存占用，`gpu_int4` 占用显存以减少传输。后两者可能改变编辑结果。模型补丁、前缀变化和可用空间会影响命中，查看 `Prefix hit` 与 `Prefix miss` 日志。[实现](qwen.py)

**H3 多种子。** 权重需要从主机逐块送入显卡时，可在同一块驻留期间依次处理多个种子，保持每个种子的注意力与激活缩放独立。增大组数会同时保留更多中间状态。衡量收益时让两组生成相同总数的图，再比较每张平均耗时和显存峰值。

```text
FinbackAccelerator + 单个空潜空间 → FinbackH3ImageBatch 或 FinbackH3VideoPair
    MODEL  → BasicGuider.model → SamplerCustomAdvanced.guider
    NOISE  → SamplerCustomAdvanced.noise
    LATENT → SamplerCustomAdvanced.latent_image
```

要求同一条纯文本条件、统一的采样时间表、原始 H3 主干和兼容的预取接口。图片支持 1–8 个连续种子。视频使用 `EmptyMiniMaxH3LatentAV`，产生相邻两个种子的两段结果。宽高取 32 的倍数。图片调优可用 `--group-sizes 1 2 4` 比较生成相同种子集合的总用时。[实现](h3.py)

<a id="preview"></a>
## 先预览，选中后继续算

适用于 MOSS Image SFT 四步蒸馏版（shift 5）和 Qwen Image 2.1 Turbo 的单张纯文生图，Euler，CFG 1。将 MODEL、正向 CONDITIONING、空 LATENT 和固定 seed 接到 `FinbackEulerPreview`，输出接 `FinbackEulerFinish → VAEDecode`。种子生成后操作选 fixed，先用 preview 出图，选中后只把定稿节点切到 final 再运行。

相同的噪声、条件、采样点和潜变量允许两条轨迹共用预测。最后一次共用预测处，分别按两条轨迹的步长更新，把完整轨迹的潜变量保存在 CPU。MOSS 用原四步的前三个采样点预览，定稿补一次。第三个采样点约为 0.8333，和单独三步的 0.82 有细微差异。Qwen 七步预览已算前四次，定稿补四次。恢复时直接用采样器内的状态，避免重复加噪和潜变量格式转换。重启服务、改动上游输入或清理图缓存会重算预览。只需要一张成图时直接使用完整步数更快。[实现](branch.py)

<a id="h3"></a>
## H3 视频的三种取舍

**静音视频输出。** 将 VAE 解码的偶数宽高 RGB 帧送至 `FinbackSilentVideo → SaveVideo`，选 MP4 和 auto。整段复用同一个 PyAV 色彩转换器，CPU 将浮点帧逐帧转成 8 位 sRGB，按 YUV420P 和 H.264 CRF 18 编码。可选 NVENC 需要驱动和 PyAV 支持，会改变压缩结果。测量时先固定解码帧单测保存，再强制重算采样与解码，核对输出帧数、时间戳和逐帧 RGB 差异。更换 VAE 时独立检查纹理和运动变化。[实现](video.py)

### 缩短每次注意力计算

`h3_sol` 调用 ComfyUI 的块稀疏注意力。它从采样进度 20% 开始筛选图像或视频 token 块，保留条件相关的精确注意力。需要设备和 comfy-kitchen 提供 Sol-Attn。短序列的筛选开销可能超过节省的计算时间。

### 连同预取一起跳过中间层

`h3_reuse24` 和 `h3_reuse` 适用于 50 块 H3 主干、单段纯文生视频、单条正向条件、`BasicGuider` 和四步 Euler。它们请求 Sage 注意力。想隔离复用本身的影响，可在已安装 Sage 时用 `sage` 作参考。

- 第二步记住中间区间的总变化量 `Δ₂ = h₂,out − h₂,in`。
- 第三步先正常计算前段，再用 `h₃,in + Δ₂` 近似该区间的输出，随后正常执行尾段。临时块列表也跳过对应的权重预取。
- 第一步和第四步仍执行完整主干。24 块方案在两端各保留 13 块，36 块方案各保留 7 块。

四步共 200 次主干块调用，跳过 24 或 36 次分别减少 12% 或 18% 的调用。文本、解码、保存和各块耗时都会影响整段视频的实际收益。复用假设相邻步的中间残差相近，动作、遮挡和细节可能改变。至少检查快速运动、镜头切换、纹理和最差帧。[实现](h3.py)

### 降低每层搬运的数据量

`pack_h3.py` 逐层还原指定的 H3 FL2VA pruned W6A8 权重，合入 FL2V Turbo v1.3 的 BF16 适配器，并按激活与权重的通道统计做平滑。对权重列乘以尺度，在输入端乘以倒数，平衡少量极值对低位量化的影响。

```sh
python pack_h3.py base-w6a8.safetensors turbo-bf16.safetensors h3-act-scales.safetensors h3-mixed.safetensors --mixed
```

`--mixed` 将首尾各四块设为 FP8，中间 42 块使用 NVFP4，适配器强度 0.8。省略该选项时主干使用 NVFP4，适配器强度 1.0。两个预设同时改变了精度与适配器强度，比较时应考虑两者的影响。需要兼容 CUDA、comfy-kitchen 和对应的 200 个校准向量。脚本要求输出盘至少有 14 GiB 可用空间。校准文件名为 `assets/h3-act-scales.safetensors`。[转换代码](pack_h3.py) · [校准文件来源](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21)

<a id="tela"></a>
### 可选 Tela 适配器

`FinbackH3FastVideo` 是一条单独的外部渲染路径。Windows 下检测到约定的引擎权重才注册。该适配器针对 Python 3.11+、RTX 50 系、Tela Windows cu134 v0.5.21 和 `imageio-ffmpeg`，运行前检查可执行文件与 CUDA 运行库的 SHA-256。

| 组件 | 放置方式 |
| --- | --- |
| 引擎 | 在 `models/finback_h3/tela-0.5.21/` 下保留发布包的 `bin` 和 `assets` 结构 |
| 权重 | 用 Tela 工具链单独准备已合入 Turbo 的 NVFP4 权重，放在与 `diffusion_models` 同级的 `finback_h3/finback-h3-turbo-nvfp4.safetensors`。上节脚本生成的是 ComfyUI 格式 |
| 编码器 | `text_encoders` 中的 `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |

连接 H3 的一条 Qwen3-VL 纯文本条件，视频输出接保存视频节点。渲染前卸载 ComfyUI 已加载模型，使用独立临时目录和离线引擎。条件张量通过临时缓存传入进程。需要临时盘至少 9 GiB 可用，显存预算至少 5900 MiB。此版本固定 640×384、124 帧、四步 Euler、静音。对比原生路径时，统一尺寸、帧数和音频条件，计入引擎启动和后续重载时间。[适配器代码](h3_fast.py) · [Tela](https://github.com/sfumato-ai/tela)

<a id="decode"></a>
## 单帧解码与分块

`FinbackDecode` 接收采样器的 `LATENT` 与原 VAE。支持 NVIDIA CUDA 上指定布局的 Anima 和 Qwen Image 2.1 单张 BF16 解码。单帧因果卷积没有历史图像可读，`spatial` 在适用的解码层只取当前时间片的卷积核，执行二维卷积。`fused` 额外尝试用 Triton 合并 RMS 归一化与 SiLU，减少中间张量读写。

`tile_size=0` 表示整图。显存不足时尝试分块，例如 512。较小分块需要重复处理重叠区域，请检查接缝和总耗时。控制台会记录单帧路径是否启用。布局不满足条件时沿用原生解码。[解码器](decode.py) · [Triton 实现](rms.py)

<a id="moss-guidance"></a>
## 原版 MOSS 的引导分支预测

将 `FinbackAccelerator → FinbackMossSFTSampler → VAEDecode → SaveImage` 接入原版 MOSS Image SFT。使用 shift 5、单张 1024×1024、空负向提示，移除蒸馏 LoRA。节点固定使用 25 步 ER-SDE、simple 调度和 CFG 2.5。

各模式保留 25 次随机更新。跳过负向计算时，采样器利用最近一次双路结果、正向变化和潜变量位移，分别预测低频和高频修正。`joint32` 在 5 次更新中同时预测两路。`mix32` 同样计算 32 次分支，在第 11 次更新补算负向，在第 14 次更新同时预测两路。

| 模式 | 正向次数 | 负向次数 | 平均整图耗时 | 平均亮度 SSIM |
| --- | ---: | ---: | ---: | ---: |
| `full` | 25 | 25 | 39.26 秒 | 1.0000 |
| `quality`（默认） | 25 | 16 | 30.78 秒 | 0.9909 |
| `fast` | 25 | 10 | 26.32 秒 | 0.9514 |
| `joint32`（实验） | 20 | 12 | 24.85 秒 | 0.9682 |
| `mix32`（实验，研究实现计时） | 19 | 13 | 24.22 秒 | 0.9735 |

在一张 RTX 5060 Laptop 8 GiB 上，用两个新题材各测一次，每个题材固定种子，预热后按相反顺序运行各模式。SSIM 衡量与同种子 `full` 图像的接近程度。两种 32 次分支方案都保留了怀表的一根细指针，`fast` 漏掉了这根指针。`mix32` 的整图数据来自研究实现，插件端整图复测待完成。两种方案相差约 0.63 秒，样本量不足以确定速度排名。

将节点设为 `full` 后导出 API 图，再用自己的内容对照。建议同时检查文字、细线和纹理。

```sh
python tune.py my-api.json --modes native --guidance quality fast joint32 mix32 --repeats 3 --max-mae 0.03 --output run-moss
```

[引导预测实现](moss_guidance.py)

<a id="specialized"></a>
## 跨步采样、融合与流式保存

### MOSS 四步 LoRA 和 Qwen Image 2.1 Turbo

- 将同一个模型接入 `BasicGuider`（CFG 1）和 `FinbackCalibratedFlow`，把后者的 `SAMPLER` 与 `SIGMAS` 同时接到同一个 `SamplerCustomAdvanced`。实验模式 `detail` 和 `fast` 在 MOSS 上分别调用模型 3 和 2 次，在 Qwen 上分别调用 5 和 4 次。Qwen 的 `band4`、`band5` 针对 1024 方图进行末步分频校正。检查文字、姿势和透明边缘。[跨步采样](flow.py)
- Qwen 分频预览使用 `FinbackQwenBandPreview → FinbackEulerFinish`。先选 `preview`，保持种子和上游参数，切到 `final` 后再次运行。缓存命中时复用前两步，再计算六步。[续算实现](branch.py)
- 批量选片可用 `FinbackProofs → FinbackShortlist → FinbackChoose → SaveImage`。在 ComfyUI 用户目录的 `__finback/tiny/` 下放置对应的小解码器，重启后注册节点。MOSS 用 `taef2.safetensors`，Qwen 用 `taeqi2_1.safetensors`。定稿编号 0 查看候选图，精看列表填 `2,6` 后，定稿编号 2 对应原第六张。[选片实现](proof.py)
- Qwen 的 `FinbackQwenReuse` 可比较 `cpu` 和 `cpu_fused`。后者与 `FinbackMossFusion` 的融合路径面向 CUDA 上组宽 256 的 INT8 ConvRot 权重，需兼容的 comfy-kitchen、CUTLASS 和运行时编译支持。用 `--disable-comfy-compiler` 启动 ComfyUI 并检查融合日志。Qwen 1024 方图透明输出的一组配对测试中，每种模式测两次，耗时从 6.23 秒降至 5.81 秒，最大 MAE 为 0。解码和保存可分别测试需要 Triton 的 `FinbackDecode` 的 `polyphase` 模式和并行保存节点 `FinbackSavePNG`。[Qwen 融合](qwen_fused.py) · [MOSS 融合](moss_fused.py)

### MiniMax H3 视频

在混合 NVFP4 视频模型上，`h3_fused` 需要 CUDA、Triton 和 Sage。`h3_fused_split` 在动态显存模式下按层分两批预取权重。两组不同题材的配对测试中，每组固定种子和解码器，只切换预取方式，总耗时降低约 7%，组内 MP4 的 SHA-256 相同。显存充足时应重新测量调度成本。`h3_fused_reuse` 复用 36 层的结果，可能改变画面。[融合](h3_fused.py) · [预取](h3_split.py)

将单段 640×384、124 帧潜变量和原版视频 VAE 接入 `FinbackH3Stream`，再连到 `SaveVideo`，选择 MP4 和自动编码。默认 24 fps，输出静音 H.264。先用 `native` 对照，再检查 `balanced` 或 `fast` 带来的画面变化。调优器仍采用逐帧 PNG 进行比较。[流式保存](h3_stream.py)

## 怎样读一轮结果

- 每个候选先预热，再比较相同的正式种子。`FinbackFreshLatent` 只在临时请求里让采样重新执行。调优器检查采样、解码、保存是否命中图缓存，上游模型与文本编码仍可复用。
- `median_s` 取 ComfyUI 服务端开始与成功事件之间的耗时中位数，包含保存。`warmup_s` 单列。只生成一张图的场景请同时查看首次开销。视频对照使用 `VAEDecode → SaveImage` 逐帧测量，实际 MP4 编码需单独计时。
- 显存和剩余 RAM 约每 100 ms 采样一次。数值包含系统中其他进程的影响，短时尖峰可能落在两次采样之间。内存限制用于筛选已经完成的测量，运行时仍可能发生显存不足。
- MAE 和 SSIM 比较的是同种子参考结果。尽量用接近原生质量的配置作为第一组。换几种题材和新种子重跑决赛候选，最后检查参考图与输出图。如果收益与重复测量的波动接近，可用 `--reselect` 在相近速度下优先保留更接近参考图的配置。
- 一次只增加少数候选。多组步数、量化、解码和后端参数会组合测试，预热和正式请求数随之相乘。先定位耗时阶段，再为有收益的组合复测。

[调优器](tune.py) · [配对比较](compare.py) · [返回 README](README.md)
