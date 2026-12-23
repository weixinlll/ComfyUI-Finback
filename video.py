"""Encode sRGB image batches without a separate Torch thread pool launch per frame."""
from fractions import Fraction
from io import BytesIO

import numpy as np
from comfy_api.latest import InputImpl, io


def encode(images, fps, encoder, audio=None):
    def frames():
        for image in images:
            rgb = image.detach().float().cpu().numpy()
            scaled = rgb * 255
            yield scaled.clip(0, 255, out=scaled).astype(np.uint8)

    return encode_frames(frames(), images.shape[1:3], fps, encoder, audio=audio)


def encode_frames(frames, size, fps, encoder, *, audio=None):
    import av
    from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc, VideoReformatter

    def color(target):
        target.color_primaries = ColorPrimaries.BT709
        target.color_trc = ColorTrc.IEC61966_2_1
        target.colorspace = 1  # BT.709
        target.color_range = ColorRange.MPEG

    buffer = BytesIO()
    with av.open(buffer, mode="w", format="mp4") as output:
        stream = output.add_stream(encoder, rate=Fraction(round(fps * 1000), 1000))
        stream.height, stream.width = size
        stream.pix_fmt = "yuv420p"
        if encoder == "h264_nvenc":
            stream.options = {"preset": "p4", "rc": "constqp", "qp": "18"}
        else:
            stream.options = {"crf": "18"}
        color(stream.codec_context)
        if audio is not None:
            rate = int(audio["sample_rate"])
            waveform = audio["waveform"][0]
            layout = {1: "mono", 2: "stereo"}[waveform.shape[0]]
            soundtrack = output.add_stream("aac", rate=rate, layout=layout)
        # The size, source space and output format are fixed across this video.
        converter = VideoReformatter()
        count = 0
        for count, pixels in enumerate(frames, start=1):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame = converter.reformat(frame, format="yuv420p", dst_colorspace=1)
            color(frame)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
        if audio is not None:
            limit = (rate * count + int(fps) - 1) // int(fps)
            samples = waveform[:, :limit].detach().float().cpu().contiguous().numpy()
            sound = av.AudioFrame.from_ndarray(samples, format="fltp", layout=layout)
            sound.sample_rate = rate
            sound.pts = 0
            output.mux(soundtrack.encode(sound))
            output.mux(soundtrack.encode())
    buffer.seek(0)
    return InputImpl.VideoFromFile(buffer)


class FinbackSilentVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackSilentVideo", category="Finback", display_name="Finback · 快速静音视频",
            description="将 RGB 帧编码为 8 位 sRGB H.264，接保存视频节点的 MP4 自动编码。NVENC 需要支持的 NVIDIA 显卡、驱动和 PyAV。",
            inputs=[io.Image.Input("images"), io.Float.Input("fps", default=24., min=1., max=120.),
                    io.Combo.Input("encoder", options=["h264", "h264_nvenc"])],
            outputs=[io.Video.Output()],
        )

    @classmethod
    def execute(cls, images, fps, encoder):
        if (images.ndim != 4 or images.shape[-1] != 3 or not images.shape[0]
                or any(size == 0 or size % 2 for size in images.shape[1:3])):
            raise ValueError("请使用非空 RGB 图像序列，宽高均为偶数。")
        if encoder not in ("h264", "h264_nvenc"):
            raise ValueError("请选择 H.264 编码器。")
        return io.NodeOutput(encode(images, fps, encoder))
