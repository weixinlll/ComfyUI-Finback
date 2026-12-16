"""Pipe finalized H3 temporal windows to one H.264 encoder."""
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue

import torch
from comfy_api.latest import io

from .h3_tiles import spatial_view
from .video import encode_frames


class FrameSink:
    """Accept sequential BCTHW writes from the causal H3 decoder."""

    def __init__(self, shape):
        self.shape = shape
        self.position = 0
        self.windows = SimpleQueue()

    def __getitem__(self, key):
        batch, channels, time, height, width = key
        if ((batch, channels, height, width) != (slice(None),) * 4
                or time.start != self.position or time.step is not None
                or not time.start < time.stop <= self.shape[2]):
            raise ValueError("H3 decoder requires sequential temporal output.")
        self.stop = time.stop
        return self

    def copy_(self, part):
        if part.shape != (1, 3, self.stop - self.position, *self.shape[3:]):
            raise ValueError("Unexpected H3 video window.")
        # H3 has already clamped these float32 pixels to [0, 1].
        pixels = part[0].permute(1, 2, 3, 0).mul(255).to(torch.uint8).contiguous()
        self.windows.put(pixels.cpu().numpy())
        self.position = self.stop

    def frames(self):
        while True:
            window = self.windows.get()
            if window is None:
                return
            yield from window


def stream(vae, latent, fps):
    from comfy import model_management as mm, model_prefetch

    vae.throw_exception_if_invalid()
    model = vae.first_stage_model
    if (type(model).__name__ != "MiniMaxH3VideoVAE" or model.noncausal
            or not getattr(model, "comfy_has_chunked_io", False)
            or latent.shape != (1, 24, 37, 24, 40)
            or model.decode_output_shape(latent.shape) != (1, 3, 124, 384, 640)):
        raise ValueError("请选择 H3 原版因果视频 VAE 和一段 640 × 384 × 124 帧的潜变量。")
    sink = FrameSink(model.decode_output_shape(latent.shape))
    with mm.cuda_device_context(vae.device):
        memory = vae.memory_used_decode(latent.shape, vae.vae_dtype)
        with model_prefetch.pause_malloc_graph():
            mm.load_models_gpu([vae.patcher], memory_required=memory, force_full_load=vae.disable_offload)
        z = latent.to(device=vae.device, dtype=vae.vae_dtype)
        with ThreadPoolExecutor(max_workers=1) as pool:
            video = pool.submit(encode_frames, sink.frames(), sink.shape[3:], fps, "h264")
            try:
                model.decode(z, output_buffer=sink)
            finally:
                sink.windows.put(None)
            if sink.position != sink.shape[2]:
                raise RuntimeError("H3 decoder returned an incomplete video.")
            return video.result()


class FinbackH3Stream(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackH3Stream", display_name="Finback · H3 流式静音视频", category="Finback",
            description="边解码边编码 H.264，接 SaveVideo 的 MP4 自动编码。仅支持 H3 原版视频 VAE 和 640 × 384 × 124 帧。balanced 和 fast 会改变画面。",
            inputs=[io.Latent.Input("samples"), io.Vae.Input("vae"),
                    io.Combo.Input("mode", options=["native", "balanced", "fast"]),
                    io.Float.Input("fps", default=24., min=1., max=120.)],
            outputs=[io.Video.Output()],
        )

    @classmethod
    def execute(cls, samples, vae, mode, fps):
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        if mode != "native":
            vae = spatial_view(vae, latent, 6 if mode == "balanced" else 0)
        return io.NodeOutput(stream(vae, latent, fps))
