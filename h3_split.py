"""Overlap H3 dynamic VRAM transfers with dense attention and MLP compute."""
import logging
from threading import get_ident

from comfy import model_prefetch


def groups_for(blocks):
    # Only visit roots the current dense implementation actually calls.
    starts, groups = [], []
    for block in blocks:
        attn = block.attn
        early = [block.norm1, block.adaln_proj, attn.qkv_proj, attn.q_norm, attn.k_norm]
        if attn.to_gate_compress is not None:
            early.append(attn.to_gate_compress)
        late = [attn.out_proj, block.norm2, block.mlp]
        expected = {module for module in block.modules() if hasattr(module, "_v")}
        staged = [module for root in early + late for module in root.modules() if hasattr(module, "_v")]
        if not expected or set(staged) != expected or len(staged) != len(expected):
            return None
        starts.extend([block, attn.out_proj])
        groups.extend([early, late])
    return starts, groups


def install_split(patched):
    path = "diffusion_model._run_blocks"
    model = patched.get_model_object("diffusion_model")
    if (type(model).__name__ != "MiniMaxH3Model" or len(model.blocks) != 50
            or path in patched.object_patches or not hasattr(model, "_run_blocks")):
        logging.info("[Finback] Retaining the existing H3 block schedule.")
        return
    original = patched.get_model_object(path)
    active = False

    def run(h, t_emb, mod_segments, layout, transformer_options):
        nonlocal active
        options = transformer_options
        if (not h.is_cuda or not options.get("prefetch_dynamic_vbars")
                or options.get("patches_replace", {}).get("dit")):
            return original(h, t_emb, mod_segments, layout, options)
        try:
            plan = groups_for(model.blocks)
        except AttributeError:
            plan = None
        if plan is None:
            return original(h, t_emb, mod_segments, layout, options)
        starts, groups = plan
        queue = model_prefetch.make_prefetch_queue(groups, h.device, options)
        if queue is None:
            return original(h, t_emb, mod_segments, layout, options)

        index = 0
        owner = get_ident()
        handles = []

        def load_group(module, args):
            nonlocal index
            if get_ident() != owner:
                return
            if index >= len(starts) or module is not starts[index]:
                raise RuntimeError("Unexpected H3 block order. Select h3_fused.")
            model_prefetch.prefetch_queue_pop(queue, h.device, module)
            index += 1

        # Let the original loop handle RoPE, block order and compiler boundaries.
        # On interruption Comfy cleans up the active registered queue head.
        try:
            for module in starts:
                handles.append(module.register_forward_pre_hook(load_group))
            result = original(h, t_emb, mod_segments, layout, dict(options, prefetch_dynamic_vbars=False))
            if index != len(starts):
                raise RuntimeError("Incomplete H3 prefetch sequence. Select h3_fused.")
            model_prefetch.prefetch_queue_pop(queue, h.device, None)
            if not active:
                logging.info("[Finback] H3 split prefetch active in %d groups.", index)
                active = True
            return result
        finally:
            for handle in handles:
                handle.remove()

    patched.add_object_patch(path, run)
