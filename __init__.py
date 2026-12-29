"""ComfyUI-Finback — 零依赖、零模板、下载安装即一键加速的通用扩散插件 (v2.1 Universal).

兼容所有新旧版本 ComfyUI（同时支持 V3 `comfy_entrypoint` 与经典 V1 `NODE_CLASS_MAPPINGS`），
仅依赖 ComfyUI 自带的 PyTorch 与 NumPy，无需安装任何第三方编译包即可开箱自动加速。
"""

WEB_DIRECTORY = "./web"

try:
    from comfy_api.latest import ComfyExtension
    from .finback_universal import build_comfy_nodes

    class FinbackExtension(ComfyExtension):
        async def get_node_list(self):
            return list(build_comfy_nodes())

    async def comfy_entrypoint():
        return FinbackExtension()

except Exception:
    from .finback_universal.universal_nodes import build_legacy_v1_mappings

    NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = build_legacy_v1_mappings()
