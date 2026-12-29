"""ComfyUI-Finback — 零依赖、零模板、零连线、下载安装即自动加速的通用扩散插件 (v2.1.1 Universal).

兼容所有新旧版本 ComfyUI（同时支持 V3 `comfy_entrypoint` 与经典 V1 `NODE_CLASS_MAPPINGS`），
前端 + 后端 `PromptServer` 双重无痕自动挂载，无需手动连线、无需刷新旧标签页，开箱直接点运行即提速。
"""

from .finback_universal.auto_prompt_hook import install_prompt_server_hook

WEB_DIRECTORY = "./web"

# Install backend zero-wire `/prompt` auto-injector immediately if PromptServer is ready
install_prompt_server_hook()

try:
    from comfy_api.latest import ComfyExtension
    from .finback_universal import build_comfy_nodes

    class FinbackExtension(ComfyExtension):
        async def on_load(self) -> None:
            install_prompt_server_hook()

        async def get_node_list(self):
            install_prompt_server_hook()
            return list(build_comfy_nodes())

    async def comfy_entrypoint():
        install_prompt_server_hook()
        return FinbackExtension()

except Exception:
    from .finback_universal.universal_nodes import build_legacy_v1_mappings

    NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = build_legacy_v1_mappings()

