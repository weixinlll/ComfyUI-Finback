"""Reduced Euler schedules for 10-step Anima Turbo, shift 3."""
import logging
from functools import partial

import torch
import comfy.ops
import comfy.samplers
from comfy.k_diffusion.sampling import sample_euler, to_d
from comfy_api.latest import io
from comfy_extras.nodes_custom_sampler import SamplerCustom


# Indices into the model's actual 10-step simple schedule, including terminal zero.
# Early velocity errors move the composition more than late errors of the same size.
GRIDS = {
    4: [0, 1, 3, 7, 10],
    6: [0, 1, 2, 4, 6, 8, 10],
    7: [0, 1, 2, 3, 4, 6, 8, 10],
    8: [0, 1, 2, 3, 4, 5, 7, 9, 10],
    9: [0, 1, 2, 3, 4, 5, 6, 8, 9, 10],
    10: list(range(11)),
}

# Last two noise levels and terminal velocity correction, fitted to v1.2's eight-step path.
REFINED = {
    6: (0.78, 0.38, 0.29),
    7: (0.70, 0.30, 0.21),
}


def _late_fusion(model):
    """Patch only this model clone, and leave the early Euler evaluations intact."""
    try:
        import comfy_kitchen as ck
    except (ImportError, OSError):
        return model

    blocks = model.get_model_object("diffusion_model").blocks
    if (len(blocks) != 28 or not hasattr(ck, "adaln") or not hasattr(comfy.ops, "linear_input_act")
            or not torch.version.cuda or not torch.cuda.is_available()):
        return model
    paths = [f"diffusion_model.blocks.{i}.forward" for i in range(len(blocks))]
    if any(path in model.object_patches for path in paths):
        return model
    # v1.1 keeps the first four and the last MLP in BF16.
    formats = {getattr(b.mlp.layer2, "quant_format", None) for b in blocks}
    if "int8_tensorwise" not in formats or formats - {None, "int8_tensorwise"}:
        return model
    if any(not b.use_adaln_lora or b.layer_norm_self_attn.eps != 1e-6 for b in blocks):
        return model
    patched = model.clone()
    enabled = True

    def forward(block, original, x, emb, ctx, rope_emb_L_1_1_D, adaln_lora_B_T_3D,
                extra_per_block_pos_emb, transformer_options):
        nonlocal enabled
        if (not enabled or transformer_options.get("finback_protect") or extra_per_block_pos_emb is not None
                or x.dtype != torch.bfloat16 or emb.dtype != x.dtype or x.shape[1] != 1
                or not x.is_cuda or transformer_options.get("patches", {}).get("mlp_patch")):
            return original(x, emb, ctx, rope_emb_L_1_1_D, adaln_lora_B_T_3D,
                            extra_per_block_pos_emb, transformer_options)

        def modulate(layer, image):
            shift, scale, gate = (layer(emb) + adaln_lora_B_T_3D).chunk(3, -1)
            normalized = ck.adaln(image.flatten(1, 3), scale, shift, 1.e-6)
            return normalized, gate[:, :, None, None]

        try:
            y, gate = modulate(block.adaln_modulation_self_attn, x)
            out = block.self_attn(y, None, rope_emb=rope_emb_L_1_1_D, transformer_options=transformer_options)
            image = torch.addcmul(x, gate, out.view_as(x))
            y, gate = modulate(block.adaln_modulation_cross_attn, image)
            out = block.cross_attn(y, ctx, rope_emb=rope_emb_L_1_1_D, transformer_options=transformer_options)
            image = torch.addcmul(image, gate, out.view_as(x))
            y, gate = modulate(block.adaln_modulation_mlp, image)
            out = comfy.ops.linear_input_act(block.mlp.layer2, block.mlp.layer1(y), "gelu_tanh")
            return torch.addcmul(image, gate, out.view_as(x))
        except torch.OutOfMemoryError:
            raise
        except (RuntimeError, NotImplementedError, ValueError, TypeError, AssertionError) as exc:
            enabled = False
            logging.warning("[Finback] Using standard Anima blocks after fusion failure: %s", exc)
        return original(x, emb, ctx, rope_emb_L_1_1_D, adaln_lora_B_T_3D,
                        extra_per_block_pos_emb, transformer_options)

    for path, block in zip(paths, blocks):
        patched.add_object_patch(path, partial(forward, block, model.get_model_object(path)))
    logging.info("[Finback] Installed late Anima AdaLN and GELU fusion.")
    return patched


def _sample(model, x, sigmas, extra_args, callback, disable, protect, correction=0.):
    # One Euler evaluation per interval. Keep the flag local to this sampler call.
    step = 0

    def predict(latent, sigma, **kwargs):
        nonlocal step
        if step < protect:
            options = kwargs["model_options"].copy()
            opts = options.get("transformer_options", {}).copy()
            opts["finback_protect"] = True
            options["transformer_options"] = opts
            kwargs["model_options"] = options
        step += 1
        return model(latent, sigma, **kwargs)

    if not correction:
        return sample_euler(predict, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)

    # Extrapolate only the final velocity. Reuse the preceding evaluation, with
    # no extra denoiser pass and no state shared between prompts.
    ones = x.new_ones([x.shape[0]])
    previous = None
    for i, sigma in enumerate(sigmas[:-1]):
        denoised = predict(x, sigma * ones, **extra_args)
        velocity = to_d(x, sigma, denoised)
        if i == len(sigmas) - 2:
            velocity = torch.lerp(velocity, previous, -correction)
        updated = x + velocity * (sigmas[i+1] - sigma)
        if callback is not None:
            preview = updated if i == len(sigmas) - 2 else denoised
            callback(dict(x=x, i=i, sigma=sigma, sigma_hat=sigma, denoised=preview))
        previous = velocity
        x = updated
    return x


class FinbackAnimaSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackAnimaSampler",
            display_name="Finback · Anima Turbo 采样",
            category="Finback",
            description="Anima Turbo v1.1 / v1.2 文生图，Euler、CFG 1、全程去噪。根据原十步轨迹选择采样点。适用于默认 shift 3。",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Latent.Input("latent_image"),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("steps", default=8, min=4, max=10),
                io.Int.Input("protect", default=2, min=0, max=10,
                             tooltip="auto 前几步优先使用 Flash 或 PyTorch。后段融合也在保护期结束时启用。"),
                io.Boolean.Input("fuse", optional=True, default=False,
                                 tooltip="后段使用融合 AdaLN 和近似 GELU。适用于自带的 INT8 ConvRot 布局与 BF16 计算。"),
                io.Combo.Input("trajectory", options=["original", "refined"], optional=True, default="original",
                               tooltip="refined 在 6、7 步重排末段并用前一步修正末步速度。按 Anima 1.2、shift 3 八步图校准。其他步数沿用原轨迹。"),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, positive, negative, latent_image, seed, steps, protect, fuse=False, trajectory="original"):
        config = model.model.model_config.unet_config
        if config.get("image_model") != "anima":
            raise ValueError("请选择 Anima Turbo 模型，其他模型请使用原采样器。")
        if fuse and protect < steps:
            model = _late_fusion(model)
        sampling = model.get_model_object("model_sampling")
        schedule = comfy.samplers.calculate_sigmas(sampling, "simple", 10)
        correction = 0.
        if trajectory == "refined" and steps in REFINED:
            penultimate, last, correction = REFINED[steps]
            sigmas = torch.cat((schedule[:steps-2], schedule.new_tensor([penultimate, last, 0.])))
        elif steps == 5:
            # Continuous grid selected on three prompts, checked on three more.
            sigmas = schedule.new_tensor([1., 0.9625582, 0.9081906, 0.7730445, 0.4908504, 0.])
        else:
            sigmas = schedule[GRIDS[steps]]
        sampler = comfy.samplers.KSAMPLER(_sample, extra_options={"protect": protect, "correction": correction})
        output = SamplerCustom.execute(model, True, seed, 1.0, positive, negative, sampler, sigmas, latent_image)
        return io.NodeOutput(output[0])
