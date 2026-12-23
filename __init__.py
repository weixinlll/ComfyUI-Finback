import logging

from comfy_api.latest import ComfyExtension, io

from .attention import AttentionRouter, MODES, registered_backends
from .anima import FinbackAnimaSampler
from .auto_anima import FinbackAutoAnima
from .ahead import FinbackH3Text, FinbackH3Keyframe, FinbackH3Reference
from .auto import (FinbackAutoText, FinbackEmptyQwen, FinbackAutoVideo, FinbackAutoEdit,
                   FinbackAutoMoss, FinbackEditGuider)
from .branch import FinbackCandidates, FinbackChoose, FinbackEulerFinish, FinbackEulerPreview, FinbackQwenBandPreview
from .thumbnail import weight_path
from .decode import FinbackDecode
from .edit import FinbackLocalEdit, FinbackLocalEditPair, FinbackLocalTextPair
from .flow import FinbackCalibratedFlow
from .h3 import FinbackH3ImageBatch, FinbackH3VideoPair, reuse_video_blocks, sparse_video
from .h3_fast import FinbackH3FastVideo, checkpoint as h3_engine_checkpoint
from .h3_tiles import FinbackH3SpatialDecode
from .h3_stream import FinbackH3Stream
from .live import FinbackAnimaLoader
from .moss import FinbackMossFusion, FinbackMossSigmas
from .moss_guidance import FinbackMossSFTSampler
from .prompt import (FinbackCachedPair, FinbackPromptCache, FinbackPromptPair,
                     FinbackAutoLocal, FinbackQwenPositive)
from .proof import FinbackProofs, FinbackShortlist, WEIGHTS, proof_path
from .qwen import FinbackQwenReuse, FinbackQwenSigmas
from .sd import FinbackSD15Sampler
from .save_png import FinbackSavePNG
from .schedule import FinbackCFGSchedule
from .single import FinbackSingleSampler
from .video import FinbackSilentVideo
from .zimage import FinbackZImageSigmas, install_late_attention

WEB_DIRECTORY = "./web"


class FinbackAccelerator(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackAccelerator",
            display_name="Finback · 自适应加速",
            category="Finback",
            description="接在最后一个模型补丁与采样器之间。首次遇到新尺寸时，按真实张量测试可用的注意力后端。选择结果写入控制台。",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "mode", options=[*MODES, "zimage_late", "h3_sol", "h3_reuse24", "h3_reuse",
                                     "h3_fused", "h3_fused_split", "h3_fused_reuse"], default="auto",
                    extra_dict={"finback_backends": list(registered_backends())},
                    tooltip=("auto 实测同精度和量化注意力。quality 只比较同精度后端。native 沿用原模型。"
                             "zimage_late 用于 Z-Image Turbo，后半程中间层用 INT8。h3_sol 用于 H3 单段视频的稀疏注意力。"
                             "H3 四步 Euler 文生视频用 BasicGuider 时，h3_reuse24 在第三步复用 24 块，h3_reuse 复用 36 块。"
                             "两者用 Sage，动作与细节可能变化。h3_fused 用于 H3 混合 NVFP4 视频模型，保留所有层，"
                             "使用 Sage 和 Triton 融合输入量化前的运算。h3_fused_split 在动态显存下分两批预取每层权重。h3_fused_reuse 再复用 36 块，适合预览。"),
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, mode):
        if mode == "native":
            return io.NodeOutput(model)
        if "optimized_attention_override" in model.model_options["transformer_options"]:
            logging.warning("[Finback] Existing attention patch detected. Bypass the upstream attention node to enable Finback.")
            return io.NodeOutput(model)

        if mode == "h3_sol":
            return io.NodeOutput(sparse_video(model))
        patched = model.clone()
        if mode in ("h3_fused", "h3_fused_split", "h3_fused_reuse"):
            try:
                from .h3_fused import install
            except ImportError as exc:
                raise RuntimeError("h3_fused requires Triton with CUDA. Select sage to continue without fusion.") from exc
            install(patched)
            if mode == "h3_fused_split":
                from .h3_split import install_split
                install_split(patched)
            mode = "h3_reuse" if mode == "h3_fused_reuse" else "sage"
        if mode in ("h3_reuse24", "h3_reuse"):
            reuse_video_blocks(patched, 24 if mode == "h3_reuse24" else 36)
            mode = "sage"
        if mode == "zimage_late":
            install_late_attention(patched)
        else:
            patched.set_model_optimized_attention(AttentionRouter(mode))
        return io.NodeOutput(patched)


class FinbackFreshLatent(io.ComfyNode):
    """Only inserted in temporary API requests made by the benchmark."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackFreshLatent",
            category="Finback",
            is_dev_only=True,
            inputs=[io.Latent.Input("latent")],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, latent):
        return io.NodeOutput(latent)


class FinbackExtension(ComfyExtension):
    async def get_node_list(self):
        from nodes import NODE_CLASS_MAPPINGS

        nodes = [FinbackAccelerator, FinbackAnimaSampler, FinbackQwenSigmas, FinbackQwenReuse, FinbackZImageSigmas,
                FinbackSD15Sampler, FinbackDecode, FinbackAnimaLoader, FinbackPromptCache, FinbackPromptPair,
                FinbackCachedPair, FinbackH3ImageBatch,
                FinbackH3VideoPair, FinbackH3SpatialDecode, FinbackH3Stream, FinbackMossSigmas, FinbackMossFusion,
                FinbackMossSFTSampler, FinbackFreshLatent, FinbackSilentVideo,
                FinbackEulerPreview, FinbackEulerFinish, FinbackQwenBandPreview, FinbackCalibratedFlow, FinbackSavePNG]
        nodes.extend([FinbackSingleSampler, FinbackAutoLocal, FinbackQwenPositive,
                      FinbackAutoText, FinbackEmptyQwen, FinbackAutoVideo, FinbackAutoEdit,
                      FinbackAutoMoss, FinbackLocalEdit, FinbackLocalEditPair, FinbackLocalTextPair,
                      FinbackEditGuider, FinbackCFGSchedule, FinbackH3Text, FinbackAutoAnima])
        if "MiniMaxH3ImageToVideo" in NODE_CLASS_MAPPINGS:
            nodes.append(FinbackH3Keyframe)
        if "MiniMaxH3ReferenceToVideo" in NODE_CLASS_MAPPINGS:
            nodes.append(FinbackH3Reference)
        if h3_engine_checkpoint():
            nodes.append(FinbackH3FastVideo)
        if any(weight_path(name).is_file() for name in ("moss", "qwen")):
            nodes.append(FinbackCandidates)
        if weight_path("h3").is_file():
            from .cine import FinbackH3Candidates
            nodes.append(FinbackH3Candidates)
        if any(proof_path(name).is_file() for name in WEIGHTS):
            nodes.extend([FinbackProofs, FinbackShortlist])
        if any(node in nodes for node in (FinbackCandidates, FinbackProofs)) or weight_path("h3").is_file():
            nodes.append(FinbackChoose)
        return nodes


async def comfy_entrypoint():
    return FinbackExtension()
