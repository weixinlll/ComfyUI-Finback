"""Request-local reuse of invariant MOSS inputs, retaining native one-row GEMMs."""
import hashlib
import inspect

import torch
import torch.nn.functional as F


def compatible(model):
    from comfy import model_base, ops
    from comfy.cli_args import args
    from comfy.ldm.moss_image.model import MOSSImage, TextEmbedder
    from comfy.patcher_extension import WrappersMP

    if getattr(args, "vram_headroom", None) != 2 or args.reserve_vram is not None:
        return False
    if not args.disable_comfy_compiler or not model.is_dynamic():
        return False
    if model.hook_patches or model.object_patches or model.get_all_wrappers(WrappersMP.DIFFUSION_MODEL):
        return False
    if "model_function_wrapper" in model.model_options or not hasattr(ops, "CastBiasWeightContext"):
        return False
    if type(model.model) is not model_base.MOSSImage or model.model.get_dtype_inference() != torch.bfloat16:
        return False
    net = model.model.diffusion_model
    if type(net) is not MOSSImage or type(net.text_embedder) is not TextEmbedder:
        return False
    properties = torch.cuda.get_device_properties(model.load_device)
    if not 7.5 <= properties.total_memory / 2**30 <= 8.5:
        return False
    if "_forward" in vars(net) or any(m._forward_hooks or m._forward_pre_hooks
                                     for m in net.modules()):
        return False
    if not all(getattr(block.proj["ffn_down"], "quant_format", None) == "int8_tensorwise"
               for block in net.layers):
        return False
    layers = [net.time_embedding[0], net.time_embedding[2],
              net.shared_block_modulation, net.video_head_modulation]
    if any(getattr(layer, "quant_format", None) or layer.weight.dtype != torch.bfloat16
           for layer in layers):
        return False
    for method, expected in (
        (net._forward, "df0aff136c8c9ca8b6eac85445b5b31fa0dc6c3c3aef980e3f311a4bbca798e2"),
        (net.text_embedder.forward, "eb1b203c3cb29a83a224e6fd9b023b1a246b63ba862f8bfbae109bfa19ae91e1"),
    ):
        if hashlib.sha256(inspect.getsource(method).strip().encode()).hexdigest() != expected:
            return False
    return True


def initial_units(model, noise_shape):
    """Declare independent consumers only before the first weight allocation."""
    from comfy.cli_args import args
    from .placement import by_visits

    base = model.model
    net = base.diffusion_model
    if (tuple(noise_shape) != (1, 128, 32, 32) or hasattr(base, "get_dynamic_vram__units")
            or not args.disable_pinned_memory or args.disable_fast_disk
            or any(hasattr(layer, "_v") for layer in net.modules())):
        return None

    # Two native branches build text entries and one extra pass builds the time table.
    consumers = [(block, 50) for block in net.layers]
    consumers.extend([(net.video_embedder, 50), (net.final_linear_video, 50),
                      (net.time_embedding, 3), (net.shared_block_modulation, 3),
                      (net.video_head_modulation, 3), (net.text_embedder, 2)])
    sites = []
    for root, visits in consumers:
        weights = []
        for layer in root.modules():
            if hasattr(layer, "comfy_cast_weights"):
                size = sum(p.numel() * p.element_size() for p in layer.parameters(recurse=False))
                if size > 16384:
                    weights.append((layer, size))
        if weights:
            sites.append((visits, weights))
    order = by_visits(sites)
    if len(order) != 185 or len(set(order)) != 185:
        return None
    return order


def project(layer, rows):
    from comfy.ops import CastBiasWeightContext
    with CastBiasWeightContext(layer, rows[0], offloadable=True) as (weight, bias):
        return [F.linear(x, weight, bias) for x in rows]


def table(net, sampling, sigmas, dtype):
    from comfy.ldm.flux.layers import timestep_embedding
    # ER-SDE can shift the initial evaluation. The first pair runs as-is.
    inputs = [timestep_embedding(sampling.timestep(s).float(), 256).to(dtype)
              for s in sigmas[1:-1].split(1)]
    hidden = project(net.time_embedding[0], inputs)
    vec = project(net.time_embedding[2], [F.silu(x) for x in hidden])
    shared = project(net.shared_block_modulation, vec)
    head = project(net.video_head_modulation, vec)
    return list(zip(inputs, vec, shared, head, strict=True))


class ProjectionView:
    """Expose the original network to its own forward without modifying its modules."""

    def __init__(self, net, cache, branch, row):
        self.net = net
        self.cache = cache
        self.branch = branch
        self.row = row
        self.hit = False

    def __getattr__(self, name):
        return getattr(self.net, name)

    def time_embedding(self, x):
        if self.row is not None and torch.equal(x, self.row[0]):
            return self.row[1]
        self.row = None
        return self.net.time_embedding(x)

    def shared_block_modulation(self, x):
        return self.row[2] if self.row is not None else self.net.shared_block_modulation(x)

    def video_head_modulation(self, x):
        return self.row[3] if self.row is not None else self.net.video_head_modulation(x)

    def text_embedder(self, context, pe, options, mask):
        if mask is not None:
            return self.net.text_embedder(context, pe, options, mask)
        if self.branch in self.cache:
            prev, pos, value = self.cache[self.branch]
            if torch.equal(context, prev) and torch.equal(pe, pos):
                self.hit = True
                return value
        value = self.net.text_embedder(context, pe, options, mask)
        self.cache[self.branch] = (context.clone(), pe.clone(), value)
        return value


class Projections:
    def __init__(self, sampling):
        self.sampling = sampling
        self.calls = 0
        self.logical_step = None
        self.hits = 0
        self.text = {}
        self.rows = []
        self.disabled = False

    def clear(self):
        self.text.clear()
        self.rows.clear()

    def __call__(self, executor, x, timestep, context, options, **kwargs):
        net = executor.class_obj
        step, branch = divmod(self.calls, 2)
        # Sparse guidance can skip a branch or an entire sigma. The sampling
        # callback knows the logical step even when no forward was requested.
        if self.logical_step is not None:
            step = self.logical_step
            branch = 0 if options.get("cond_or_uncond") == [0] else 1
        sigmas = options.get("sample_sigmas")
        if (self.disabled or step >= 25 or (step > 0 and not self.rows)
                or executor.idx + 1 != len(executor.wrappers)
                or x.shape not in ((1, 128, 64, 64), (1, 128, 32, 32)) or x.dtype != torch.bfloat16
                or context.ndim != 3 or context.shape[1] > 256
                or options.get("cond_or_uncond") != [branch]
                or not isinstance(sigmas, torch.Tensor) or sigmas.shape != (26,)
                or len(kwargs.get("ref_latents", ())) or kwargs.get("ref_kv") is not None
                or kwargs.get("control") is not None or kwargs.get("context_attention_bias") is not None
                or options.get("patches") or options.get("patches_replace")):
            self.disabled = True
            self.clear()
            return executor(x, timestep, context, options, **kwargs)
        if self.calls == 1:
            self.rows = table(net, self.sampling, sigmas.to(x.device), x.dtype)
        view = ProjectionView(net, self.text, branch, self.rows[step-1] if step else None)
        result = type(net)._forward(view, x, timestep, context, options, **kwargs)
        self.calls += 1
        if view.hit and view.row is not None:
            self.hits += 1
        return result
