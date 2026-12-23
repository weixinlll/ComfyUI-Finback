"""Local desktop launcher for the same CLI used by Finback calibration."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time


PRESETS = {"无损": "lossless", "均衡": "balanced", "极速": "fast"}


def static_encoder(graph, link, kind, family, allowed):
    source, slot = link
    encoder = graph[source]
    inputs = encoder["inputs"]
    if slot != 0 or encoder["class_type"] != kind or inputs.keys() - allowed - {"clip"}:
        raise ValueError(f"需要直连纯文本 {kind}，请检查图片、VAE 或其他输入")
    loader_id, clip_slot = inputs["clip"]
    loader = graph[loader_id]
    args = loader["inputs"]
    if (clip_slot != 0 or loader["class_type"] != "CLIPLoader"
            or args.get("type") != family or not isinstance(args.get("clip_name"), str)
            or any(isinstance(v, (list, dict)) for v in args.values())):
        raise ValueError(f"请直连使用固定模型的 {family} CLIPLoader")
    for field in allowed.intersection(inputs):
        value = inputs[field]
        if isinstance(value, (list, dict)) or (isinstance(value, str) and "embedding:" in value.lower()):
            raise ValueError("请直接填写静态参数，移除外部嵌入或动态输入")
    if not isinstance(inputs.get("text", inputs.get("prompt")), str):
        raise ValueError("需要直接填写的提示词")


def connect_cache(graph, sampler):
    sampling = sampler["inputs"]
    next_id = max((int(k) for k in graph if k.isdecimal()), default=0) + 1

    def insert(conditioning, latent=None):
        nonlocal next_id
        key = str(next_id)
        next_id += 1
        inputs = {"conditioning": conditioning}
        if latent is not None:
            inputs["latent"] = latent
        graph[key] = {"class_type": "FinbackPromptCache", "inputs": inputs}
        return key

    if sampler["class_type"] == "SamplerCustomAdvanced":
        guider_id, slot = sampling["guider"]
        guider = graph[guider_id]
        if slot != 0 or guider["class_type"] != "BasicGuider":
            raise ValueError("Qwen 2.1 纯文生图需要 BasicGuider")
        inputs = guider["inputs"]
        link = inputs["conditioning"]
        static_encoder(graph, link, "TextEncodeQwenImage21", "qwen_image",
                       {"prompt", "negative_prompt", "resolution"})
        # The native Qwen encoder also provides a square empty latent. Leaving
        # that edge connected directly would still run the encoder on a hit.
        latent = sampling["latent_image"]
        if latent == [link[0], 2]:
            key = insert(link, latent)
            sampling["latent_image"] = [key, 1]
        else:
            key = insert(link)
        inputs["conditioning"] = [key, 0]
        return

    positive = sampling["positive"]
    if graph[positive[0]]["class_type"] == "MiniMaxH3ImageConditioning":
        if sampler["class_type"] != "KSampler":
            raise ValueError("H3 图片需要 KSampler")
        static_encoder(graph, positive, "MiniMaxH3ImageConditioning", "minimax",
                       {"prompt", "width", "height"})
        zero_id, slot = sampling["negative"]
        zero = graph[zero_id]
        if (slot != 0 or zero["class_type"] != "ConditioningZeroOut"
                or zero["inputs"]["conditioning"] != positive
                or sampling["latent_image"] != [positive[0], 1]):
            raise ValueError("H3 图片需要同源空潜空间和置零负向条件")
        key = insert(positive, sampling["latent_image"])
        sampling["positive"] = [key, 0]
        sampling["latent_image"] = [key, 1]
        zero["inputs"]["conditioning"] = [key, 0]
        return

    for name in ("positive", "negative"):
        link = sampling[name]
        static_encoder(graph, link, "CLIPTextEncode", "moss_image", {"text"})
        sampling[name] = [insert(link), 0]


def connect_pair(graph, sampler, second):
    if not second.strip() or "embedding:" in second.lower():
        raise ValueError("请填写第二条静态正向提示词")
    inputs = sampler["inputs"]
    latent_id, latent_slot = inputs["latent_image"]
    latent = graph[latent_id]
    if sampler["class_type"] == "SamplerCustomAdvanced":
        guider_id, slot = inputs["guider"]
        guider = graph[guider_id]
        noise_id, noise_slot = inputs["noise"]
        noise = graph[noise_id]
        if (slot != 0 or guider["class_type"] != "BasicGuider" or noise_slot != 0
                or noise["class_type"] != "RandomNoise"):
            raise ValueError("Qwen 双提示需要 BasicGuider 和 RandomNoise")
        link = guider["inputs"]["conditioning"]
        static_encoder(graph, link, "TextEncodeQwenImage21", "qwen_image",
                       {"prompt", "negative_prompt", "resolution"})
        if latent_id != link[0] or latent_slot != 2:
            raise ValueError("请用 Qwen 2.1 编码器的第三个输出提供空潜空间")
        seed_inputs, seed_key = noise["inputs"], "noise_seed"
        text_key = "prompt"
    else:
        if (sampler["class_type"] != "KSampler" or latent_slot != 0
                or latent["class_type"] != "EmptyFlux2LatentImage" or latent["inputs"]["batch_size"] != 1):
            raise ValueError("MOSS 双提示需要 KSampler 和批量为 1 的 EmptyFlux2LatentImage")
        link = inputs["positive"]
        static_encoder(graph, link, "CLIPTextEncode", "moss_image", {"text"})
        static_encoder(graph, inputs["negative"], "CLIPTextEncode", "moss_image", {"text"})
        if link == inputs["negative"]:
            raise ValueError("请将正负提示分开编码")
        seed_inputs, seed_key = inputs, "seed"
        text_key = "text"
    seed = seed_inputs[seed_key]
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("请先在工作流中填写固定种子")
    text = graph[link[0]]["inputs"]
    key = str(max((int(k) for k in graph if k.isdecimal()), default=0) + 1)
    graph[key] = {"class_type": "FinbackPromptPair",
                  "inputs": {"first": text[text_key], "second": second, "seed": seed}}
    text[text_key] = [key, 0]
    seed_inputs[seed_key] = [key, 1]


def export_workflow(source, folder, second=None):
    original = source.read_bytes()
    graph = json.loads(original.decode("utf-8-sig"))
    if not isinstance(graph, dict) or "nodes" in graph:
        raise ValueError("请选择从 ComfyUI 导出的 API 工作流")
    samplers = [node for node in graph.values()
                if node["class_type"] in ("KSampler", "FinbackMossSFTSampler", "SamplerCustomAdvanced")]
    if len(samplers) != 1:
        raise ValueError("需要一条 MOSS、H3 图片或 Qwen 2.1 文生图采样链")
    if second is None:
        connect_cache(graph, samplers[0])
    else:
        connect_pair(graph, samplers[0], second)
    folder.mkdir()
    (folder / "fallback.api.json").write_bytes(original)
    selected = folder / "selected.api.json"
    selected.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    return selected


def cache_moss_text(source, folder):
    return export_workflow(source, folder)


def command(source, folder, preset, port, runs, memory, previous):
    if not source.is_file():
        raise ValueError("请选择导出的 API 工作流文件")
    if not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError("端口范围为 1 到 65535")
    args = [sys.executable, "-X", "utf8", str(Path(__file__).with_name("tune.py")),
            str(source.resolve()), "--port", port, "--preset", PRESETS[preset], "--output", str(folder)]
    if runs:
        if not runs.isdecimal() or int(runs) < 1:
            raise ValueError("预计次数应为正整数")
        args.extend(["--expected-runs", runs])
    if memory:
        if not memory.isdecimal() or int(memory) < 1:
            raise ValueError("显存上限应为正整数，单位 MiB")
        args.extend(["--prefer", "memory", "--max-vram-mib", memory])
    if previous:
        path = Path(previous)
        if path.name == "history.json":
            args.extend(["--history", str(path.resolve())])
        elif path.name == "results.json":
            args.extend(["--local-run", str(path.resolve().parent)])
        else:
            raise ValueError("请选择 history.json 或本机测量的 results.json")
    return args


def cost_hint(runs, memory, previous):
    if memory or not runs.isdecimal() or len(runs) > 18 or int(runs) < 1:
        return ""
    if previous and Path(previous).name == "results.json":
        return "本机记录匹配时直接复用，免去再次出图校准。"
    count = int(runs)
    if count <= 7:
        return "按默认速度目标，这批会保留原工作流，跳过校准。"
    # Two baseline samples, two candidate samples and a candidate warm-up.
    # The common cold start cancels. Solve N*d > 2 + 3*(1-d).
    fraction = 5 / (count + 3)
    return (f"按默认两组各测两次，后续 {count} 次平均每次需节时约 {fraction:.1%} 才能回本。"
            "估算假设两边首次加载相同，未计切换和检查。")


def result(folder):
    if (folder / "decision.json").exists():
        decision = json.loads((folder / "decision.json").read_bytes())["decision"]
        if decision == "reuse_local":
            return "已复用本机记录，本次未测量。环境和工作流相同时，下次可直接加载下方文件。"
        return "预计难回本，已保留原图，本次未测量"
    data = json.loads((folder / "results.json").read_bytes())
    if not data.get("best"):
        return "没有配置满足限制。请先检查资源和画质要求。"
    cost = data["calibration"]
    detail = f"入选中位 {data['best']['median_s']:.2f} 秒，校准 {cost['seconds']:.1f} 秒"
    if cost.get("incomplete"):
        return detail + "（仅含已记录开销）"
    if "projected_net_seconds_saved" in cost and cost.get("expected_runs"):
        runs = cost["expected_runs"]
        detail += (f"。按校准样本外推净节时 {cost['projected_net_seconds_saved']:+.1f} 秒。"
                   f"后续 {runs} 次平均每次需实际省 {cost['seconds']/runs:.3f} 秒才回本。")
    return detail


def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    window = tk.Tk()
    window.title("Finback · 本机调优")
    pane = ttk.Frame(window, padding=16)
    pane.grid(sticky="nsew")
    window.columnconfigure(0, weight=1)
    pane.columnconfigure(1, weight=1)
    fields = []

    def choose(field):
        value = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if value:
            field.set(value)

    def entry(label, default="", browse=False):
        row = len(fields)
        value = tk.StringVar(value=default)
        fields.append(value)
        ttk.Label(pane, text=label).grid(row=row, column=0, sticky="w", padx=(0,10))
        ttk.Entry(pane, textvariable=value, width=46).grid(row=row, column=1, sticky="ew", pady=5)
        if browse:
            ttk.Button(pane, text="选择", command=lambda: choose(value)).grid(row=row, column=2, padx=(6,0))
        return value

    source = entry("API 工作流", browse=True)
    port = entry("ComfyUI 端口", "8188")
    runs = entry("预计次数（选填）")
    memory = entry("显存上限 MiB（选填）")
    previous = entry("历史或本机结果（选填）", browse=True)
    preset = tk.StringVar(value="均衡")
    modes = ttk.Frame(pane)
    modes.grid(row=5,column=1, sticky="w", pady=8)
    for label in PRESETS:
        ttk.Radiobutton(modes, text=label, value=label, variable=preset).pack(side="left", padx=4)
    status = tk.StringVar(value="请保持队列空闲。填写显存上限会优先选择低显存方案。")
    destination = tk.StringVar()
    ttk.Label(pane,textvariable=status,wraplength=520).grid(row=7,columnspan=3,sticky="w",pady=8)
    ttk.Entry(pane,textvariable=destination,state="readonly").grid(row=8,columnspan=3,sticky="ew")
    hint = tk.StringVar()
    ttk.Label(pane,textvariable=hint,wraplength=520).grid(row=9,columnspan=3,sticky="w",pady=4)

    def update_hint(*_):
        hint.set(cost_hint(runs.get(), memory.get(), previous.get()))

    for field in (runs, memory, previous):
        field.trace_add("write", update_hint)

    def launch():
        path = Path(source.get())
        folder = path.resolve().parent / time.strftime("finback-%Y%m%d-%H%M%S")
        try:
            args = command(path, folder, preset.get(), port.get(), runs.get(), memory.get(), previous.get())
            log = tempfile.TemporaryFile()
            proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法开始",str(exc))
            return
        button.state(["disabled"])
        cache_button.state(["disabled"])
        pair_button.state(["disabled"])
        status.set("正在调优。如需中断，请使用 ComfyUI 的停止按钮。")
        destination.set(str(folder))
        window.protocol("WM_DELETE_WINDOW", lambda: messagebox.showinfo("调优中","请等当前任务结束，或在 ComfyUI 中停止生成。"))

        def check():
            if proc.poll() is None:
                window.after(500,check)
                return
            button.state(["!disabled"])
            cache_button.state(["!disabled"])
            pair_button.state(["!disabled"])
            window.protocol("WM_DELETE_WINDOW", window.destroy)
            with log:
                if proc.returncode:
                    log.seek(0)
                    status.set("调优未完成")
                    messagebox.showerror("调优未完成",log.read().decode("utf8","replace")[-900:])
                    return
            try:
                status.set(result(folder))
                if (folder/"selected.api.json").exists():
                    destination.set(str(folder/"selected.api.json"))
            except (OSError,ValueError,KeyError) as exc:
                status.set(f"无法读取结果 {exc}")

        window.after(500,check)

    button = ttk.Button(pane,text="开始调优",command=launch)
    button.grid(row=6,columnspan=3,sticky="ew")

    def export_cache():
        path = Path(source.get())
        folder = path.resolve().parent / time.strftime("finback-cache-%Y%m%d-%H%M%S")
        try:
            selected = cache_moss_text(path, folder)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            messagebox.showerror("无法接入文本复用", str(exc))
            return
        destination.set(str(selected))
        status.set("已生成文本复用副本，未运行调优。首次出图将编码保存在本机。同目录 fallback.api.json 可回退。")

    cache_button = ttk.Button(pane, text="仅接入 MOSS / H3 图片 / Qwen 2.1 文本复用（编码存本机）", command=export_cache)
    cache_button.grid(row=10, columnspan=3, sticky="ew", pady=(6, 0))

    def export_pair():
        from tkinter import simpledialog
        second = simpledialog.askstring("双提示串行出图", "第二张正向提示词（种子自动加一）", parent=window)
        if second is None:
            return
        path = Path(source.get())
        folder = path.resolve().parent / time.strftime("finback-pair-%Y%m%d-%H%M%S")
        try:
            selected = export_workflow(path, folder, second)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            messagebox.showerror("无法生成双提示工作流", str(exc))
            return
        destination.set(str(selected))
        status.set("已生成双提示副本。提交一次将依次生成两张图。单图原件见同目录 fallback.api.json。")

    pair_button = ttk.Button(pane, text="生成双提示工作流（MOSS / Qwen 2.1，逐张采样）", command=export_pair)
    pair_button.grid(row=11, columnspan=3, sticky="ew", pady=(6, 0))
    window.mainloop()


if __name__ == "__main__":
    main()
