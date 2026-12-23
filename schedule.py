"""Preserve each CFG branch's original matrix shapes, using one block residency window."""
import hashlib
import inspect
import logging
import threading
import weakref
from functools import partial

import torch
from comfy_api.latest import io

from .compatibility import nvidia_device


# Clones share this allocation. Unloading the model also forgets its layout.
_paired_allocations = weakref.WeakSet()


class UnsupportedPair(Exception):
    pass


def compatible(model):
    device = model.load_device
    if not nvidia_device(device):
        return False
    # We supply the block loop. An unrecognized native forward must keep its own loop.
    from comfy import model_base, model_management, model_prefetch, samplers
    from comfy.ldm.qwen_image21 import model as qwen
    if type(model.model) is not model_base.QwenImage21 or model.hook_patches or model.patches:
        return False
    if not model.is_dynamic() or not model_management.NUM_STREAMS:
        return False
    props = torch.cuda.get_device_properties(device)
    if props.major < 8 or not 7.5 <= props.total_memory / 2**30 <= 8.5:
        return False
    net = model.model.diffusion_model
    if type(net) is not qwen.QwenImage21Transformer2DModel or len(net.transformer_blocks) != 32:
        return False
    formats = {m.quant_format for m in net.modules() if getattr(m, "quant_format", None)}
    if formats != {"int8_tensorwise"}:
        logging.info("[Finback] CFG native precision %s", formats)
        return False
    if any(key.startswith("sampler_") or key in ("wrappers", "callbacks", "multigpu_clones",
           "model_function_wrapper") for key in model.model_options):
        return False
    options = model.model_options.get("transformer_options", {})
    if any(options.get(key) for key in ("patches", "patches_replace", "wrappers", "callbacks")):
        return False
    cache = options.get("qwen_image21_cache", {})
    if cache.get("device", "auto") != "auto" or cache.get("dtype", "default") != "default":
        return False
    if not all(hasattr(model_prefetch, key) for key in ("make_prefetch_queue", "prefetch_queue_pop")):
        return False
    for method, expected in (
        (net._forward, "969368558887e8cfb2d44a1fe627c208763884f3fe35c079668cae45060ccad5"),
        (model.model._apply_model, "1a8eb5c548f554136d53b9a462ee5c977029be297cb2150d5f92e83eaf0b4891"),
        (samplers._calc_cond_batch, "7a1acc5b9058222464c98d64158c16cb410508c7964ac7f2b8d6b01c1ecb978b"),
    ):
        actual = hashlib.sha256(inspect.getsource(method).strip().encode()).hexdigest()
        if actual != expected:
            logging.info("[Finback] CFG native implementation changed: %s", method.__name__)
            return False
    return True


class Branch:
    def __init__(self, net, x, t, context, refs, slots, options, prefix_cache, operand=None, **kwargs):
        from comfy.ldm.qwen_image21 import model as qwen
        self.qwen = qwen
        self.net = net
        self.device = x.device
        self.dtype = x.dtype
        self.shape = x.shape
        self.options = options
        self.slot, = prefix_cache[x.device]
        self.operand = operand
        if operand is not None:
            self.slot = operand.slot_for(self.slot)
        self.cache = qwen.PrefixCache([self.slot])
        refs = list(refs or [])
        slots = list(slots or [])
        self.key = qwen.prefix_cache_key(x, context, refs, slots)
        self.fresh = operand is not None and self.slot.key is None
        if not self.fresh and not self.cache.filled(self.key):
            raise UnsupportedPair("prefix changed")
        for layer in self.slot:
            layer.read_before_write = not self.fresh
        state, pe, segments = net.build_sequence(x, context, refs, slots)
        tokens = x.shape[-1]*x.shape[-2]
        if self.fresh:
            self.prefix = state[:, :-tokens]
            self.segments = segments[:-1]
            self.slot.rope = pe[:, :-tokens].contiguous().clone()
        self.state = state[:, -tokens:]
        self.pe = pe[:, -tokens:]
        t = ((t*1000).to(x.dtype)/1000).to(x.dtype)
        self.temb = net.time_text_embed(torch.cat([t,t.new_zeros(1)]), x.dtype)
        s1, g1, s2, g2 = net.modulation(self.temb).chunk(4, dim=-1)
        self.mod = (qwen._split_rows(s1), qwen._split_rows(g1.tanh()), qwen._split_rows(s2),
                    qwen._split_rows(g2.tanh()), torch.zeros_like(s1[:1, None]))
        self.options.update(total_blocks=len(net.transformer_blocks), block_type="single")

    def step(self, index, block):
        self.options["block_index"] = index
        with self.cache.layer(index, self.device, write=self.fresh):
            if self.operand is None:
                kv = self.cache.take(index, self.device, self.dtype, 1)
            else:
                kv = self.operand.materialize(self, index, block)
            k, v = kv.unbind(1)
            attn = self.qwen.prefix_cached_attention(k, v, self.options)
            self.state = block(self.state, self.mod, self.pe, attn, 0, self.options)

    def finish(self):
        if self.fresh:
            self.cache.finish(self.key)
        hidden = self.net.norm_out(self.state, self.temb[:-1])
        return self.net.proj_out(hidden).transpose(1,2).reshape(self.shape)


def paired(net, branches):
    from comfy import model_prefetch as prefetch
    a, b = branches
    units = []
    for i, block in enumerate(net.transformer_blocks):
        units.append((block, a.slot[i], b.slot[i]))
    queue = prefetch.make_prefetch_queue(units, a.device, a.options)
    if queue is None:
        raise UnsupportedPair('prefetch unavailable')
    for i, block in enumerate(net.transformer_blocks):
        prefetch.prefetch_queue_pop(queue, a.device, block, a.dtype)
        a.step(i, block)
        b.step(i, block)
    prefetch.prefetch_queue_pop(queue, a.device, None)
    return [a.finish(), b.finish()]


def ready(model, conds, x, text_only=False, operand=False):
    if x.shape[0] != 1:
        return False
    height, width = x.shape[-2:]
    dual = height == width == 28
    if text_only and (height, width) != (36, 36):
        return False
    if not dual and not 34**2 <= height * width <= 40**2:
        return False
    rectangular = height != width
    if rectangular and 2 * max(height, width) > 3 * min(height, width):
        return False
    if len(conds) != 2 or any(not group or len(group) != 1 for group in conds):
        return False
    contexts = []
    for group in conds:
        cond = group[0]
        if any(key in cond for key in ("area", "mask", "strength", "control", "hooks", "default",
                                       "timestep_start", "timestep_end", "gligen")):
            return False
        fields = cond["model_conds"]
        if "prefix_cache" not in fields or "c_crossattn" not in fields:
            return False
        slot = fields["prefix_cache"].cond.get(x.device)
        if slot is None or (slot.key is None and not operand) or slot.cache_dtype != "default":
            return False
        contexts.append(fields["c_crossattn"])
        if text_only:
            if "ref_latents" in fields or ("image_slots" in fields and fields["image_slots"].cond):
                return False
            if slot.cache_shape[2] > 64:
                return False
            continue
        if "ref_latents" not in fields or "image_slots" not in fields:
            return False
        refs = fields["ref_latents"].cond
        if len(refs) != (2 if dual else 1) or len(fields["image_slots"].cond) != len(refs):
            return False
        if refs[0].shape[-2:] != x.shape[-2:]:
            return False
        if dual and (refs[1].shape[-2:].numel() > 960 or slot.cache_shape[2] > 1664):
            return False
        if rectangular and slot.cache_shape[2] > 1664:
            return False
    if contexts[0].can_concat(contexts[1]):
        return False
    return model.current_patcher.get_free_memory(x.device) >= 512 * 2**20


def notify_paired(operand_status=None, *, paired=True):
    """Report a completed pair or a cache fallback to the submitting browser."""
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer
        context = get_executing_context()
        server = PromptServer.instance
        if context and server.client_id:
            event = {"prompt_id": context.prompt_id, "paired": paired}
            if operand_status:
                event["operand"] = operand_status
            server.send_sync("finback.paired", event, server.client_id)
    except (ImportError, AttributeError, RuntimeError, OSError):
        logging.debug("[Finback] No live queue status channel", exc_info=True)


def interleave(executor, model, conds, x, t, model_options, *, text_only=False, request=None):
    from comfy.patcher_extension import WrappersMP, add_wrapper, copy_nested_dicts
    operand = request.get() if request is not None else None
    if operand is not None and not operand.active:
        operand = None
    if not ready(model, conds, x, text_only, operand is not None):
        if operand is not None:
            operand.restore("conditioning")
            notify_paired("fallback", paired=False)
        return executor(model, conds, x, t, model_options)
    if operand is not None and not operand.accepts(model_options):
        operand.restore("step count")
        notify_paired("fallback", paired=False)
        return executor(model, conds, x, t, model_options)
    branches = []

    def prepare(inner, latent, timestep, context, refs, slots, opts, **kwargs):
        if opts.get("cond_or_uncond") != [len(branches)] or latent.shape != x.shape:
            raise UnsupportedPair("native batching")
        if kwargs.get("control") is not None or opts.get("patches") or opts.get("patches_replace"):
            raise UnsupportedPair("additional conditioning")
        branches.append(Branch(inner.class_obj, latent, timestep, context, refs, slots, opts,
                               operand=operand, **kwargs))
        # This scratch run prepares the native input conversions only. Its return is discarded.
        return torch.zeros_like(latent)

    options = copy_nested_dicts(model_options)
    add_wrapper(WrappersMP.DIFFUSION_MODEL, prepare, options, is_model_options=True)
    try:
        executor(model, conds, x, t, options)
        if len(branches) != 2:
            raise UnsupportedPair("missing branch")
        outputs = paired(model.diffusion_model, branches)
        operand_status = None
        if operand is not None:
            if branches[0].fresh:
                operand.verify()
                operand_status = "verified" if operand.active else "mismatch"
            else:
                operand_status = "rebuilt"
    except UnsupportedPair as reason:
        branches.clear()
        if operand is not None:
            operand.restore(str(reason))
            notify_paired("fallback", paired=False)
        logging.info("[Finback] CFG native fallback: %s", reason)
        return executor(model, conds, x, t, model_options)
    logging.info("[Finback] CFG paired 32 blocks")
    denoised = [model.model_sampling.calculate_denoised(t, y.float(), x) for y in outputs]
    notify_paired(operand_status)
    return denoised


def first_placement(executor, model, noise_shape, conds, *, planner=None, paired_prefix=False, **kwargs):
    """Use the allocator's declared units only while creating a fresh VBAR."""
    from .placement import initial_units

    base = model.model
    try:
        if paired_prefix:
            # Allocation precedes process_conds and writable_models. Check the raw references.
            dual = set(conds) == {"positive", "negative"} and all(
                len(group) == 1 and len(group[0].get("reference_latents", ())) == 2
                for group in conds.values()
            )
            units = initial_units(model, noise_shape, paired_prefix=True) if dual else None
        else:
            units = (planner or initial_units)(model, noise_shape)
    except (AttributeError, TypeError, ValueError, ImportError) as error:
        logging.info("[Finback] native placement: %s", type(error).__name__)
        units = None
    if units is None:
        return executor(model, noise_shape, conds, **kwargs)

    # A clone shares its weights with the original. Keep the override local to
    # this loader call, including failures, and never remap a live allocation.
    original = getattr(base, "get_dynamic_vram__units", None)
    owner = threading.get_ident()
    requested = False

    def selected():
        nonlocal requested
        if threading.get_ident() != owner:
            return original() if original is not None else ([], [])
        requested = True
        logging.info("[Finback] compact placement %d units", len(units))
        return units, []

    base.get_dynamic_vram__units = selected
    try:
        result = executor(model, noise_shape, conds, **kwargs)
        if paired_prefix and requested:
            allocation = getattr(base, "dynamic_vbars", {}).get(model.load_device)
            if allocation is not None:
                _paired_allocations.add(allocation)
        return result
    finally:
        if vars(base).get("get_dynamic_vram__units") is selected:
            del base.get_dynamic_vram__units


class FinbackCFGSchedule(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="FinbackCFGSchedule", category="Finback/internal", is_dev_only=True,
                         inputs=[io.Model.Input("model"),
                                 io.Boolean.Input("text_only", default=False, optional=True),
                                 io.Boolean.Input("compact", default=False, optional=True),
                                 io.Boolean.Input("operand", default=False, optional=True)],
                         outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model, text_only=False, compact=False, operand=False):
        label = "Qwen 文生图" if text_only else "Qwen 编辑"
        try:
            from comfy.cli_args import args
            from comfy.patcher_extension import WrappersMP
            # With small text prefixes the default budget already fits this model.
            if text_only and (getattr(args, "vram_headroom", 0) != 2 or args.reserve_vram is not None):
                return io.NodeOutput(model, ui={"finback_auto": [label + " · 原生显存调度"]})
            if compatible(model):
                clone = model.clone()
                wrapper = partial(interleave, text_only=True) if text_only else interleave
                if operand and not text_only and not compact:
                    from .operand import enable
                    request = enable(clone)
                    if request is not None:
                        wrapper = partial(interleave, request=request)
                        if hasattr(WrappersMP, "PREPARE_SAMPLING"):
                            prepare = partial(first_placement, paired_prefix=True)
                            clone.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, "finback_placement", prepare)
                clone.add_wrapper_with_key(WrappersMP.CALC_COND_BATCH, "finback_pair", wrapper)
                if compact and not text_only and hasattr(WrappersMP, "PREPARE_SAMPLING"):
                    clone.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, "finback_placement", first_placement)
                return io.NodeOutput(clone, ui={"finback_auto": [label + " · 已加载双路调度器"]})
        except (ImportError, AttributeError, TypeError, OSError, ValueError) as error:
            logging.info("[Finback] CFG native compatibility: %s", type(error).__name__)
        return io.NodeOutput(model, ui={"finback_auto": [label + " · 原生调度"]})
