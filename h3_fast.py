"""Local H3 FL2V text-only NVFP4 path for the Windows 0.5.21 runtime."""
from hashlib import sha256
from io import BytesIO
import logging
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import psutil
import torch

import comfy.model_management as mm
from comfy_api.latest import InputImpl, io
import folder_paths


ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
MODEL = "finback-h3-turbo-nvfp4.safetensors"
BINARIES = {
    "tela.exe": "c1f8bbd71c552f70a9c65b52ce8b8e51e65b854c9da73a7a59ac8a05de54831f",
    "cudart64_13.dll": "d26fd1c2629594759af569a5252f94e4568d4ebeca67dc323834deb141aa278a",
}


# See sfumato-ai/tela v0.5.21 native/src/models/h3/cache.cpp, prompt_blob_key.
def key_for(prompt, encoder, tokenizer):
    h = sha256()
    def string(text):
        data = text.encode("utf-8")
        h.update(struct.pack("<Q", len(data)) + data)
    def stamp(path):
        string(path.name)
        stat = path.stat()
        ticks = stat.st_mtime_ns // 100 + 116444736000000000
        h.update(struct.pack("<BQq", 1, stat.st_size, ticks))

    string("0.5.21")
    stamp(encoder)
    stamp(tokenizer / "vocab.json")
    stamp(tokenizer / "merges.txt")
    h.update(struct.pack("<BQB", 4, 0, 0))
    string("<Picture %d>: ")
    h.update(struct.pack("<Q", 0))
    string(prompt)
    h.update(struct.pack("<iQQ", 0, 0, 0))
    return h.digest()


def store_conditioning(cache, conditioning, encoder, tokenizer):
    if len(conditioning) != 1:
        raise ValueError("H3 仅支持单条纯文本条件")
    state, meta = conditioning[0]
    tags = meta.get("minimax_token_tags")
    if (state.ndim != 3 or state.shape[0] != 1 or state.shape[2] != 5120
            or tags is None or not state.shape[1] or tags.numel() != state.shape[1]
            or not (tags == 1).all()):
        raise ValueError("请连接 H3 Qwen3-VL 编码的单条纯文本条件，移除参考图和其他条件。")
    data = state.to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()
    count = tags.numel()
    payload = struct.pack("<QQQ", state.numel(), count, 0) + data + bytes([1]) * count
    # A per-job, content-addressed handle keeps user text out of process arguments.
    handle = "finback-" + sha256(payload).hexdigest()
    key = key_for(handle, encoder, tokenizer)
    header = b"TELABLOB" + struct.pack("<I", 1) + key + struct.pack("<Q", len(payload))
    (cache / "prompts").mkdir()
    (cache / "prompts" / (key.hex() + ".blob")).write_bytes(header + payload)
    return handle


def checkpoint():
    for folder in folder_paths.get_folder_paths("diffusion_models"):
        model = Path(folder).parent / "finback_h3" / MODEL
        if model.is_file():
            return model
    return None


def runtime():
    from hashlib import file_digest

    if os.name != "nt" or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        raise RuntimeError("该 NVFP4 预设供 Windows RTX 50 系显卡使用")
    engine = Path(folder_paths.models_dir) / "finback_h3" / "tela-0.5.21"
    for name, digest in BINARIES.items():
        path = engine / "bin" / name
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise RuntimeError(f"该适配器需要 Tela Windows cu134 v0.5.21，检查 {path}")
    model = checkpoint()
    if not model:
        raise FileNotFoundError(f"需要已合并 Turbo 的模型 models/finback_h3/{MODEL}")
    return engine, model


def launch(engine, cache, command):
    import imageio_ffmpeg

    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("TELA_")}
    env.update(TELA_CACHE=str(cache), TELA_OFFLINE="1", TELA_MODELS=str(cache / "models"),
               COMFYUI_MODELS=folder_paths.models_dir, TELA_FFMPEG=imageio_ffmpeg.get_ffmpeg_exe())
    env["PATH"] = os.pathsep.join([str(Path(torch.__file__).parent / "lib"), str(engine / "bin"), env["PATH"]])
    log = cache / "render.log"
    hit = "text_encoder prompt_cache=hit"
    with log.open("wb") as stream, subprocess.Popen(
        [str(engine / "bin/tela.exe"), *command], env=env, cwd=engine,
        stdout=stream, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
    ) as proc:
        try:
            while proc.poll() is None:
                mm.throw_exception_if_processing_interrupted()
                try:
                    proc.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    if "text_encoder prefix=miss" in log.read_text("utf8", errors="replace"):
                        raise RuntimeError("H3 文本条件未读入，请检查运行时版本")
        finally:
            if proc.poll() is None:
                proc.kill()
    trace = log.read_text("utf8", errors="replace")
    if proc.returncode or hit not in trace:
        raise RuntimeError("H3 推理失败或文本条件未读入\n" + trace[-900:])
    for line in trace.splitlines():
        if line.startswith((hit, "stages ", "dit_stream ")):
            logging.info("[Finback] %s", line)


class FinbackH3FastVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackH3FastVideo", display_name="Finback · H3 极速视频", category="Finback",
            description="Windows RTX 50 系，需本地 NVFP4 Turbo 权重及 Tela 0.5.21。纯文本，640×384，124 帧，静音。释放 ComfyUI 已加载模型后运行。",
            inputs=[io.Conditioning.Input("conditioning"),
                    io.Combo.Input("mode", options=["auto", "6gb"], default="auto",
                                   tooltip="auto 根据空闲内存选择主机预算。6gb 优先节省内存。"),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffff, control_after_generate=True)],
            outputs=[io.Video.Output()],
        )

    @classmethod
    def execute(cls, conditioning, mode, seed):
        engine, model = runtime()
        encoder = Path(folder_paths.get_full_path_or_raise("text_encoders", ENCODER))
        with tempfile.TemporaryDirectory(dir=folder_paths.get_temp_directory(), prefix="finback-h3-") as temp:
            cache = Path(temp)
            if shutil.disk_usage(cache).free < 9 * 2**30:
                raise RuntimeError("H3 流式加载需要临时目录所在分区有 9 GiB 可用空间")
            tokenizer = engine / "assets/qwen2-tokenizer"
            prompt = store_conditioning(cache, conditioning, encoder, tokenizer)
            mm.unload_all_models()
            mm.soft_empty_cache(force=True)
            free = psutil.virtual_memory().available / 2**30
            ram = "7gb" if mode == "auto" and free >= 9 else "6gb"
            vram = min(7350, int(torch.cuda.mem_get_info()[0] // 2**20) - 128)
            if vram < 5900:
                raise RuntimeError("释放约 6 GiB 可用显存后再运行 H3 极速视频")
            logging.info("[Finback] NVFP4 / dense FP8 · available %.2f GiB · RAM %s · VRAM %s MiB", free, ram, vram)
            output = cache / "video.mp4"
            command = ["render", "--checkpoint", str(model), "--text-encoder", str(encoder),
                       "--tokenizer", str(tokenizer), "--prompt", prompt, "--size", "640x384",
                       "--frames", "124", "--seed", str(seed), "--audio", "none",
                       "--sampler", "euler", "--cfg", "1.0", "--steps", "4", "--shift", "6/3",
                       "--quant", "attn=fp8", "--spark", "off", "--vram-budget", f"{vram}mb",
                       "--ram-budget", ram, "-o", str(output)]
            launch(engine, cache, command)
            return io.NodeOutput(InputImpl.VideoFromFile(BytesIO(output.read_bytes())))
