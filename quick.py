"""Local desktop launcher for the same CLI used by Finback calibration."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time


PRESETS = {"无损": "lossless", "均衡": "balanced", "极速": "fast"}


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
        status.set("正在调优。如需中断，请使用 ComfyUI 的停止按钮。")
        destination.set(str(folder))
        window.protocol("WM_DELETE_WINDOW", lambda: messagebox.showinfo("调优中","请等当前任务结束，或在 ComfyUI 中停止生成。"))

        def check():
            if proc.poll() is None:
                window.after(500,check)
                return
            button.state(["!disabled"])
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
    window.mainloop()


if __name__ == "__main__":
    main()
