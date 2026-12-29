# ComfyUI-Finback · v2.1 Universal（全设备 × 全模型 · 导入即玩）

<p align="center">
  <img src="docs/images/hero_v21.png" alt="ComfyUI-Finback v2.1 Universal Accelerator" width="100%" />
</p>

<p align="center">
  <b>零外部依赖 · 零专用模板 · 不改原工作流 · 任何设备 + 任何模型解压装上即提速</b><br/>
  自动适配 <code>NVIDIA CUDA (4–80GB)</code> · <code>AMD ROCm</code> · <code>Apple Silicon MPS</code> · <code>Intel Arc XPU</code> · <code>DirectML</code> · <code>纯 CPU</code><br/>
  通吃 <code>DiT / MMDiT / NextDiT / 视频模型</code> · <code>SDXL / SD1.5 / Pony / ControlNet U-Net</code> · <code>6–10步蒸馏 Turbo</code> · <code>ODE / SDE 全采样器</code>
</p>

---

## 为什么做这个插件？

大多数扩散加速插件往往需要**安装编译复杂的第三方轮子**、**套用专用节点模板**，或者**只支持某一款特定 DiT 模型与特定大显存显卡**——换到 8GB 笔记本动态显存卸载（DynamicVRAM）、U-Net 模型、少步蒸馏模型或随机 SDE 采样器就会失效、掉速甚至崩溃。

**ComfyUI-Finback v2.1** 的目标只有一句话：**你什么额外环境都不用装，把插件放进 `custom_nodes` 重启 ComfyUI，打开你原本的任何工作流直接点运行，就能立刻获得稳定的真实提速。**

---

## 三步开玩（真正的「导入即玩」）

### 方式 A：Git 克隆（或 ComfyUI Manager 搜索安装）
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/weixinlll/ComfyUI-Finback.git
```
> **零额外 pip 依赖**：仅使用 ComfyUI 自带的 PyTorch 与 NumPy，不装任何容易冲突的编译包，Windows / Linux / macOS 100% 开箱即用。

### 方式 B：下载 Release 压缩包直接解压
从 [GitHub Releases](https://github.com/weixinlll/ComfyUI-Finback/releases) 下载 `ComfyUI-Finback-Universal-v2.1.0.zip`，解压到 `ComfyUI/custom_nodes/ComfyUI-Finback` 并重启 ComfyUI。

### 打开任意工作流直接点 `Run`
1. 插件启动后默认自动开启 **`⚡ Finback · 均衡`**，在提交任务时自动为工作流中的扩散模型挂载最优加速钩子，**绝不篡改你保存的 `.json / .png` 原工作流文件**。
2. 点击画布右下角的悬浮胶囊按钮，可随时一键循环切换四档模式：
   - **`⚡ Finback · 均衡`（默认开启）**：高画质稳妥提速。全设备、全模型（含 8–10 步 Turbo 与 8GB 动态卸载大模型）开箱提速 **`1.12× – 1.55×`**，视觉细节与原生几乎难辨。
   - **`🚀 Finback · 极速`（四层全开）**：拉满极限速度！融合「非相邻子网格抽稀 + 终点速度刷新 + 全模型双频带 `x0` 切线步复用 + 在线频带岭回归 `Vel-Ridge` CFG 加速」，实测提速 **`1.64× – 2.59×`（省时 `39% – 61%`）**。
   - **`💎 Finback · 无损`（0-bit 严格一致）**：启用在线风险证书稀疏修复注意力 + 多点指数间隔影子哨兵，**输出 RGBA 图像 SHA-256 与原生逐比特 100% 一致**（发现哪怕 1-bit 偏差立即自动回退原生）。
   - **`○ Finback · 关`**：100% 原生直通运行。

---

## 实机实测成绩单（同随机种子 · 预热后公平计时）

### 1. NVIDIA RTX 5060 Laptop (8 GiB CUDA 13.0, SM120) & 纯 CPU 设备实测

涵盖 **显存常驻 DiT**、**少步 `CFG=1.0` 蒸馏模型**、**8GB 动态显存卸载（DynamicVRAM / VBAR + PrefixCache / INT8 ConvRot）超显存大模型**、**随机微分方程 `er_sde` 采样器** 以及 **纯 CPU U-Net**：

| 模型与架构类型 | 运行设备 / 显存形态 | 采样配置 | 原生耗时 | `均衡`（默认开） | `极速`（最高速） |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Anima DiT** (4.0 GiB, 28层) | RTX 5060 8GB · 显存常驻 | 24步 · `CFG=3.0` · `euler` · 1024² | 32.87s | **21.20s (`1.55×`, -35.5%)** | **12.69s (`2.59×`, -61.4%)** |
| **SDXL-Style U-Net** (卷积跳跃连接) | **纯 CPU 设备** (零 GPU) | 20步 · `CFG=5.0` · `euler` | 0.557s | **0.371s (`1.50×`, -33.3%)** | **0.226s (`2.46×`, -59.4%)** |
| **MOSS-Image 10B INT8** (5.1 GiB, 42层) | RTX 5060 8GB · DynamicVRAM 卸载 | 25步 · `CFG=2.5` · **`er_sde`** · 1024² | 32.82s | **25.84s (`1.27×`, -21.3%)** | **17.31s (`1.90×`, -47.3%)** |
| **Anima Turbo** (4.0 GiB, 少步蒸馏) | RTX 5060 8GB · 显存常驻 | **10步 · `CFG=1.0`** · `euler` · 832×1216 | 6.31s | **5.63s (`1.12×`, -10.7%)** | **3.64s (`1.73×`, -42.3%)** |
| **Qwen-Image 2.1 Turbo** (6.8 GiB + PrefixCache) | RTX 5060 8GB · DynamicVRAM 卸载 | **8步 · `CFG=1.0`** · `euler` · 1024² | 13.87s | **11.61s (`1.20×`, -16.3%)** | **8.44s (`1.64×`, -39.2%)** |

<p align="center">
  <img src="docs/images/showcase_v21.jpg" alt="Native vs Balanced vs Fast Visual Comparison" width="100%" />
</p>

### 2. AMD Radeon PRO W7900 (48 GiB ROCm, gfx1100) 跨厂商实测

在 AMD ROCm 长序列注意力存在分派开销的场景下，**`无损 (exact)` 档**即可在不改变任何 1 个像素比特的前提下实现显著提速：

| 模型与架构类型 | 采样配置 | `无损 (exact)` 提速与比特一致性 | 多步协同加速（`均衡 / 极速`） |
| :--- | :--- | :---: | :---: |
| **Anima Base DiT** (28层) | 28步 · `CFG=4.0` · 1024² | **`1.17×` (-14.3%) · RGBA SHA-256 100% 一致 (0-bit 误差)** | **`1.28×` (-21.9%)** |
| **Z-Image NextDiT** (11.7 GiB, 30层) | 28步 · `CFG=4.0` · 1024² | **`1.05×` (-4.3%) · RGBA SHA-256 100% 一致 (0-bit 误差)** | **`1.27×` (-21.1%, SSIM 0.956)** |
| **MOSS-Image BF16** (9.7 GiB, 42层) | 25步 · `CFG=2.5` · `er_sde` | 容量守卫自动保留原生 (**0-bit 误差**) | **`1.22×` (-17.9%, SSIM 0.984)** |

---

## 核心技术架构（四层自适应加速引擎）

ComfyUI-Finback v2.1 将三篇系统与算法机制无缝融合为**零模板自发现管线**，自动感知硬件显存相态（`resident / tight / offload / cpu`）、模型拓扑结构与采样器随机性：

1. **广义精确注意力修复与零开销后端路由（Paper 1）**
   - 在 AMD ROCm 等长序列注意力受限平台上，通过 Triton 在线对数域间距风险证书（Log-Domain Margin Risk Certificate）、`Split-Tail` 任意序列长度拆尾与 `Peer-Packed` 同伴打包修复高风险查询行，并由指数间隔**多点影子哨兵**实时校验逐比特精确性。
   - 在 NVIDIA TensorCore GPU 上智能保留原生 C++ FlashAttention-2 / cuDNN SDPA 零包装直通，仅在超长序列（如 2K / 多帧视频）且实测收益 `>= 12%` 时切换外部加速核；自动识别并完整保留 `INT8 ConvRot` 等模型内置量化 `ComfyAttention`。
2. **复合空间漂移哨兵与轨迹相位状态机（Paper 2）**
   - 结合**相对 L1 + 高能量尾部块漂移（Tail Tile Drift）+ 5×5 Sobel 跨位置空间梯度漂移**，克服传统逐点误差对指针、齿轮、文字、手部等高频边缘位移的盲区。
   - 自动识别早中期结构成形锁窗（`18% – 40%`）收紧跳过预算并限制连续跳步，无需依赖不可靠的步计数器即可准确区分 `B=2` 批处理、拆批正负分支、二阶多子步采样器与新任务重置。
3. **零模板块残差复用 `TaBS` + 全架构/全设备双频带 `x0-Step` 步复用（Paper 3 升级）**
   - **常驻 DiT/MMDiT (`TaBS`)**：无需手工适配器，自动发现任意 DiT 主干同构块栈（支持单流、Flux/SD3/Wan 双流及末层 `pre_only=True` 空槽），用第 0 层真实激活探针驱动层栈残差切线外推。
   - **全模型/全设备通用 `x0-Step` 双频带复用**：针对所有 **U-Net（SD1.5/SDXL/ControlNet）**、**8GB DynamicVRAM / PCIe 权重流式卸载大模型**、**少步蒸馏模型**及 **CPU / MPS / XPU**，直接在 `model_function_wrapper` 干净预测空间 `E[x_0 | x_t]` 执行 `5×5` 低频余弦钳位切线 + 高频阻尼切线外推——**跳步时 100% 省去整网 PCIe 权重搬运与辅助文本编码器开销**，绝不触碰底层 `comfy_aimdo` VBAR 预取队列，且彻底隔离 `er_sde` 等随机采样器每步新增布朗噪声的泄露。
4. **在线频带拆分岭回归 `Vel-Ridge` CFG 加速 + 非相邻子网格抽稀与终点刷新（Paper 3）**
   - 在 `CFG > 1` 的中后期平滑区间跳过冗余负向条件评估，通过 `5×5` 低高频双通道在线 `3×3` 岭回归（带 `w0_min` 锚定下界与动态显存 `B=2` 批保持策略）重构条件引导项；`CFG <= 1` 时零开销自动旁路。
   - **`极速` 档自动子网格抽稀**：通过 `OUTER_SAMPLE` 钩子自动识别确定性 ODE 采样器（`euler / dpmpp_2m / uni_pc` 等），严格在模型原生离散 `sigmas` 子网格上进行非相邻中后期抽稀（保留前 `35%` 结构步与末步精修，纯 Euler 额外启用 `True-Endpoint Refresh` 终点速度刷新）；检测到 `er_sde / ancestral / s_churn > 0` 等随机采样器时自动保护完整步数与随机数序列。

---

## 可选手动节点与 Python API

虽然装上插件后无需拖入任何节点即可全局自动加速，右键菜单 `Finback` 分类下仍提供了极简手动控制节点，方便在复杂工作流中对某一路子模型单独指定档位：

- **`Finback · 一键加速` (`FinbackAutoAccelerate`)**：串在任意 `MODEL` 连线上，仅 1 个 `preset` 下拉选项（`balanced / fast / exact / off`）。
- **`Finback · 快速视频封装` (`FinbackAutoVideo`)**：将图像帧序列快速编码封装为静音或带音轨 H.264 / NVENC 视频（当环境装有 PyAV 时自动注册）。
- 高级独立实验节点：`FinbackExactAttention`、`FinbackBlockReuse`、`FinbackCFGAccel`、`FinbackSigmaThinning`。

也可以在独立 Python 脚本中一行调用：

```python
from finback_universal import apply_universal_acceleration

model, session = apply_universal_acceleration(model, preset="fast")  # "balanced" | "fast" | "exact" | "off"
# 采样完成后可随时读取加速遥测摘要：
print(session.format_status_line())
```

---

## 运行自检测试套件

插件内置覆盖 10+ 种异构模型拓扑（Anima / NextDiT / Flux 双流 / Qwen 4元组 / SD3 末层空槽 / SDXL U-Net / 量化预置注意力 / 随机与确定性采样器）的完整契约测试与前端工作流改写测试：

```bash
python tests/test_universal_suite.py
node tests/test_universal_web.mjs
```

---

## License

Released under the [MIT License](LICENSE).

---

## English Quick Start

**ComfyUI-Finback v2.1** is a **zero-dependency, zero-template universal one-click diffusion accelerator** for ComfyUI that delivers out-of-the-box wall-clock speedups on **any device** (`NVIDIA CUDA 4–80 GiB` including `8 GiB DynamicVRAM` laptops, `AMD ROCm`, `Apple Silicon MPS`, `Intel Arc XPU`, `DirectML`, and `pure CPU`) and **any diffusion architecture** (`DiT`, `MMDiT`, `NextDiT`, `Video-DiT`, `SDXL / SD1.5 / ControlNet U-Nets`, `6–10 step distilled Turbo models`, and `ODE / stochastic SDE samplers`).

1. **Install**: Clone into `ComfyUI/custom_nodes/ComfyUI-Finback` (no `pip install` needed — zero external dependencies) and restart ComfyUI.
2. **Run**: Open **any existing workflow** and click **Queue Prompt**. **`⚡ Finback · 均衡` (`balanced`, `1.12×–1.55×`)** is active by default without mutating your saved workflow JSON.
3. **Switch Presets**: Click the floating pill button at the bottom-right of the canvas to cycle between **`balanced`** (`1.12×–1.55×`), **`fast`** (4-layer supercharged engine, **`1.64×–2.59×`** measured speedup), **`exact`** (**`0-bit`** SHA-256 pixel-identical acceleration with Multi-Site Shadow Sentinel), and **`off`**.
