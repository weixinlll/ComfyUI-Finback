"""Generate a placement order independently of mathematical evaluation order."""


def rematerialization_margin(*, capacity, live, cached, operand, workspace,
                             absent_producer, windows, rebuild_ms, exposed_ms_per_mib):
    """Estimated exposed milliseconds saved. Count a first-use verification as a rebuild."""
    excess = max(0, live + cached - capacity)
    released = min(excess, cached - operand - workspace)
    saved_bytes = (released - absent_producer) * (windows - 1)
    return saved_bytes / 2**20 * exposed_ms_per_mib - windows * rebuild_ms


def dispersed(count):
    """Every complete power-of-two prefix covers equally spaced sites."""
    if count < 1:
        return []
    # Recursively interleave the sites of each half. No padding for partial levels.
    if count == 1:
        return [0]
    half = (count + 1) // 2
    left = dispersed(half)
    right = dispersed(count - half)
    order = []
    for i, item in enumerate(left):
        order.append(item)
        if i < len(right):
            order.append(half + right[i])
    return order


def placement(groups):
    """Order indivisible weight groups by reverse eviction priority.

    Input is a list per compute site of (identity, bytes). For a shrinking
    resident prefix, minimize the next peak of bytes evicted at any one site.
    """
    pending = [sorted(site, key=lambda pair: pair[1], reverse=True) for site in groups]
    lost = [0] * len(groups)
    tie = dispersed(len(groups))[::-1]
    evicted = []
    while any(pending):
        index = min((i for i in tie if pending[i]), key=lambda i: lost[i] + pending[i][-1][1])
        item, size = pending[index].pop()
        evicted.append(item)
        lost[index] += size
    return evicted[::-1]


def by_visits(sites):
    """Prefer repeated deliveries, then spread remaining misses across compute sites."""
    tiers = {}
    for visits, weights in sites:
        tiers.setdefault(visits, []).append(weights)
    order = []
    for visits in sorted(tiers, reverse=True):
        order.extend(placement(tiers[visits]))
    return order


def initial_units(model, noise_shape, *, paired_prefix=False):
    """Only the verified eager, non-pinned profile admits this grouping."""
    from comfy import model_management
    from comfy.cli_args import args

    base = model.model
    target = (28, 28) if paired_prefix else (34, 34)
    if (noise_shape[0] != 1 or tuple(noise_shape[-2:]) != target
            or not args.disable_comfy_compiler or not args.disable_pinned_memory
            or args.vram_headroom or args.reserve_vram is not None
            or args.disable_fast_disk or model_management.NUM_STREAMS != 2
            or model.object_patches or "get_dynamic_vram__units" in vars(base)):
        return None
    blocks, tail = base.get_dynamic_vram__units()
    if tail or list(blocks) != list(base.diffusion_model.transformer_blocks):
        return None
    sites = []
    if paired_prefix:
        net = base.diffusion_model
        outer = (net.txt_in, net.img_in, net.time_text_embed, net.modulation, net.norm_out, net.proj_out)
        for unit in outer:
            if any(hasattr(m, "_v") for m in unit.modules()):
                return None
            # The two branches run these projections outside the shared block window.
            sites.append((2, [(unit, sum(p.numel() * p.element_size() for p in unit.parameters()))]))
    for block in blocks:
        if any(hasattr(m, "_v") for m in block.modules()):
            return None
        units = (block.attn, block.img_mlp)
        # Both CFG branches consume the same block in one delivery window.
        weights = [(unit, sum(p.numel() * p.element_size() for p in unit.parameters()))
                   for unit in units]
        sites.append((1, weights))
    return by_visits(sites)
