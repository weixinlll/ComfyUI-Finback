"""Save standard ComfyUI images using parallel PNG compression."""
from pathlib import Path

import folder_paths
import numpy as np
from comfy_api.latest import io, ui

from .png_codec import save_png


class FinbackSavePNG(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackSavePNG", display_name="Finback · 并行保存 PNG", category="Finback",
            description="用 CPU 分条压缩 RGB 或 RGBA 图像，保留 8 位像素和 ComfyUI 元数据设置。文件可能变大。",
            inputs=[io.Image.Input("images"), io.String.Input("filename_prefix", default="ComfyUI")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True, outputs=[io.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, images, filename_prefix):
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), images.shape[2], images.shape[1]
        )
        metadata = ui.ImageSaveHelper._create_png_metadata(cls)
        results = []
        for index, image in enumerate(images):
            # Match SaveImage's truncation, including the unassociated alpha channel.
            scaled = image.cpu().numpy() * 255.0
            pixels = np.clip(scaled, 0, 255, out=scaled).astype(np.uint8)
            stem = name.replace("%batch_num%", str(index))
            while True:
                path = Path(folder) / f"{stem}_{counter:05}_.png"
                counter += 1
                try:
                    stream = path.open("xb")
                    break
                except FileExistsError:
                    continue
            try:
                with stream:
                    save_png(stream, pixels, metadata)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            results.append(ui.SavedResult(path.name, subfolder, io.FolderType.output))
        return io.NodeOutput(images, ui=ui.SavedImages(results))
