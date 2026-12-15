"""Single-image SD 1.5 Euler sampler with sparse negative conditioning."""
import comfy.samplers
from comfy.supported_models import SD15
from comfy_api.latest import io
from comfy_extras.nodes_custom_sampler import SamplerCustom


def _predictor(mode):
    # The closure belongs to one sampler invocation, never the loaded model.
    start, stop, decay, slope = (10, 20, 0.95, 0.15) if mode == "quality" else (8, 17, 0.70, 0.0)
    index = 0
    last = previous = None

    def predict(args):
        nonlocal index, last, previous
        model, conds = args["model"], args["conds"]
        x, sigma, options = args["input"], args["sigma"], args["model_options"]
        i = index
        index += 1
        scale = sigma.reshape(-1, 1, 1, 1)
        if i < start or (i < stop and (i - start) % 2 == 0):
            pos, neg = comfy.samplers.calc_cond_batch(model, conds, x, sigma, options)
            previous, last = last, (pos - neg) / scale
            return [pos, neg]

        pos, = comfy.samplers.calc_cond_batch(model, conds[:1], x, sigma, options)
        if i >= stop:
            return [pos, pos]
        # Work in noise units. The first pair is one step apart, later pairs two.
        gap = 1 if i == start + 1 else 2
        delta = last + (last - previous) * (slope / gap) if slope else last
        return [pos, pos - scale * delta * decay]

    return predict


class FinbackSD15Sampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackSD15Sampler",
            display_name="Finback · SD 1.5 负向预测",
            category="Finback",
            description="单张文生图，20 步 Euler、normal、CFG 7。quality 预测后半段交替的负向分支，fast 还会提前结束引导。建议先与完整引导对照。",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Latent.Input("latent_image"),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Combo.Input("mode", options=["quality", "fast", "full"], default="quality"),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, positive, negative, latent_image, seed, mode):
        config = model.model.model_config
        if (type(config) is not SD15 or config.unet_config.get("in_channels", 4) != 4
                or latent_image["samples"].shape[0] != 1 or "noise_mask" in latent_image):
            raise ValueError("请选择标准 SD 1.5 模型和单张文生图潜空间。")
        if mode != "full":
            if "sampler_calc_cond_batch_function" in model.model_options:
                raise ValueError("模型已设置其他 CFG 批处理补丁。请先旁路该节点。")
            model = model.clone()
            model.set_model_sampler_calc_cond_batch_function(_predictor(mode))
        sampling = model.get_model_object("model_sampling")
        sigmas = comfy.samplers.calculate_sigmas(sampling, "normal", 20)
        sampler = comfy.samplers.sampler_object("euler")
        result = SamplerCustom.execute(model, True, seed, 7.0, positive, negative, sampler, sigmas, latent_image)
        return io.NodeOutput(result[0])
