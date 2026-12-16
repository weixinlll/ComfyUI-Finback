"""Low-resolution motion previews for MiniMax H3 text-to-video."""
import torch
import torch.nn.functional as F
from comfy.latent_formats import MiniMaxH3Video
from comfy.utils import unpack_latents
from comfy_api.latest import io
from safetensors import safe_open

from .branch import Selection, fork_preview
from .thumbnail import weight_path


def temporal_view(video, kernel):
    frames = video[0].transpose(0, 1).to("cpu", torch.float16).float()
    rgb = frames.permute(0, 2, 3, 1) @ frames.new_tensor(MiniMaxH3Video.latent_rgb_factors)
    rgb += frames.new_tensor(MiniMaxH3Video.latent_rgb_factors_bias)
    base = F.interpolate(rgb.permute(0, 3, 1, 2).clamp(-1, 1), scale_factor=4, mode="bilinear")
    left = torch.cat([frames[:1], frames[:-1]])
    right = torch.cat([frames[1:], frames[-1:]])
    features = torch.cat([frames, frames-left, frames-right], dim=1)
    residual = F.conv2d(F.pad(features, (1, 1, 1, 1), mode="replicate"), kernel)
    pixels = (base + F.pixel_shuffle(residual, 4)).add_(1).mul_(0.5).clamp_(0, 1)
    return pixels.permute(0, 2, 3, 1)


class FinbackH3Candidates(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackH3Candidates", category="Finback", display_name="Finback · H3 运动选片",
            description="四步 H3 纯文生视频。只跑前两步，编号从左到右、从上到下。固定种子后接构图定稿。请关闭跨步复用。",
            inputs=[io.Model.Input("model"), io.Conditioning.Input("conditioning"),
                    io.Latent.Input("latent_image"), io.Sigmas.Input("sigmas"),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                    io.Int.Input("count", default=2, min=1, max=4)],
            outputs=[Selection.Output()],
        )

    @classmethod
    def execute(cls, model, conditioning, latent_image, sigmas, seed, count):
        samples = latent_image["samples"]
        if (type(model.get_model_object("diffusion_model")).__name__ != "MiniMaxH3Model"
                or not samples.is_nested or len(sigmas) != 5 or len(conditioning) != 1
                or "noise_mask" in latent_image or seed + count > 2**64):
            raise ValueError("请使用 H3 四步、空音视频潜空间和一条正向文本条件，种子在 64 位范围内。")
        streams = samples.unbind()
        shapes = [stream.shape for stream in streams]
        if (len(shapes) != 2 or shapes[0][:3] != (1, 24, 37)
                or any(torch.count_nonzero(stream) for stream in streams)):
            raise ValueError("H3 运动选片需要单条 124 帧的空音视频潜空间。")
        with safe_open(weight_path("h3"), framework="pt", device="cpu") as source:
            kernel = source.get_tensor("temporal")
            if (source.metadata() or {}).get("format") != "finback-h3-motion-v1" or kernel.shape != (48, 72, 3, 3):
                raise ValueError("请加载匹配的 H3 运动预览权重。")

        def make_view(clean):
            return temporal_view(unpack_latents(clean, shapes)[0], kernel)

        quick = torch.cat([sigmas[:2], sigmas[-1:]])
        entries, clips = [], []
        for offset in range(count):
            entry, clip = fork_preview(model, conditioning, latent_image, seed+offset, quick, sigmas, 2, make_view)
            entries.append(entry)
            clips.append(clip)
        if count == 3:
            clips.append(torch.zeros_like(clips[0]))
        rows = [torch.cat(clips[i:i+2], dim=2) for i in range(0, len(clips), 2)]
        # Each five-token group covers 17 frames. Hold each view for its original duration.
        lengths = torch.tensor([1, 4, 4, 4, 4]*7 + [1, 4])
        mosaic = torch.cat(rows, dim=1).repeat_interleave(lengths, dim=0)
        return io.NodeOutput((entries, mosaic))
