"""Sparse guidance for the original 25-step MOSS Image SFT sampler."""
import comfy.samplers
import torch
from comfy_api.latest import io
from torch.nn.functional import avg_pool2d

# Missing indices run both branches. Each row predicts positive minus negative
# from the latest measured difference, positive change and latent displacement.
# Each feature contributes its 5x5 mean and high-frequency remainder, in order.
PREDICTIONS = {
    "quality": {
        12: (0.6468714694, 0.6534872941, 0.06978787546, 0.1045708334, -0.01982427159, -0.009964402772),
        15: (0.6250107548, 0.5887561713, 0.07418890924, 0.0918320865, -0.01696186477, -0.01264408049),
        17: (0.5899671804, 0.5641809522, 0.07171308939, 0.07816394319, -0.01599737087, -0.01371844193),
        19: (0.5033259507, 0.4494410691, 0.06170808816, 0.06397075739, -0.009170606453, -0.01172819901),
        20: (0.2821005168, 0.2758787163, 0.021619413, 0.0228102203, 0.0003556280914, -0.002748178504),
        21: (0.1610897939, 0.1416746133, 0.004395165821, 0.008316421138, -0.00186576501, 0.0002549173291),
        22: (0.07081664497, 0.06942617205, 0.004538711036, 0.004657928239, -0.0005619601362, 0.001227106125),
        23: (0.0306627883, 0.02422891626, 0.004347279556, 0.005057255483, 0.0003971729697, 0.0009397048399),
        24: (0.007046198609, 0.004712276761, 0.0009568360382, 0.0003738039068, 0.0001928645746, 0.0003956722156),
    },
    "fast": {
        7: (0.5131864501, 0.5541770605, 0.06859794217, 0.1940437671, -0.01647861136, -0.008014110496),
        9: (0.6185358329, 0.6274183633, 0.1166866805, 0.1739224431, -0.02425362218, -0.0104619982),
        10: (0.4335847698, 0.4624989784, 0.04137923003, 0.08494973697, -0.003644460699, -0.005036211105),
        12: (0.6468714694, 0.6534872941, 0.06978787546, 0.1045708334, -0.01982427159, -0.009964402772),
        13: (0.458583642, 0.4499578785, 0.02062548521, 0.04620487722, -0.006269433884, -0.003929355105),
        14: (0.3612296096, 0.3522625605, 0.02635269727, 0.04006424656, -0.004940827886, -0.002872744542),
        15: (0.2833449031, 0.2647736506, 0.00670576555, 0.01945568966, 0.0009414753462, -0.001301809636),
        16: (0.1884821633, 0.1856539776, 0.00264399065, 0.0125298567, 0.002115645437, -0.0001100360326),
        17: (0.1368676604, 0.1357205155, -0.0001653620866, 0.009367083132, 0.000923672276, -0.0002851453758),
        19: (0.5033259507, 0.4494410691, 0.06170808816, 0.06397075739, -0.009170606453, -0.01172819901),
        20: (0.2821005168, 0.2758787163, 0.021619413, 0.0228102203, 0.0003556280914, -0.002748178504),
        21: (0.1610897939, 0.1416746133, 0.004395165821, 0.008316421138, -0.00186576501, 0.0002549173291),
        22: (0.07081664497, 0.06942617205, 0.004538711036, 0.004657928239, -0.0005619601362, 0.001227106125),
        23: (0.0306627883, 0.02422891626, 0.004347279556, 0.005057255483, 0.0003971729697, 0.0009397048399),
        24: (0.007046198609, 0.004712276761, 0.0009568360382, 0.0003738039068, 0.0001928645746, 0.0003956722156),
    },
}


# Shared rows use the same last measured pair as fast. At index 10 the last
# measured pair is 9 instead of 8, so the coefficients differ.
PREDICTIONS["joint32"] = {
    10: (0.6092292276, 0.6226396551, 0.09771222831, 0.1418587519, -0.0175163417, -0.01082895308),
    **{i: PREDICTIONS["fast"][i] for i in (12, 13, 14, 16, 20, 22, 24)},
}

# Reallocate one forward from step 13 to step 10 (zero-based). The last
# measured pair at each remaining positive-only step is unchanged.
PREDICTIONS["mix32"] = {i: PREDICTIONS["fast"][i] for i in (12, 14, 16, 20, 22, 24)}

# Predict both branches' combined result from the most recent positive step.
SKIP_BOTH = {
    15: (0.2156244566, 0.1341795741, 0.01987368526, 0.01400521249, -0.4919838707, -0.5700211701, 0.01941057743, 0.03918504487),
    17: (0.2566429164, 0.1778351077, 0.02175282199, 0.0177377798, -0.5427507876, -0.6755466225, 0.0162672917, 0.04437889799),
    19: (0.3208602515, 0.2383470127, 0.02611917238, 0.02419443596, -0.6385414193, -0.8482962154, 0.01677167538, 0.04357830334),
    21: (0.4263726201, 0.3528476055, 0.04908548332, 0.045610389, -0.9285327005, -1.045261256, 0.02590859926, 0.05226739084),
    23: (0.6869021294, 0.6086208895, 0.09302744556, 0.09642508955, -0.9484532658, -1.0875675, 0.03886433003, 0.0632627062),
}


SKIPS = {
    "joint32": SKIP_BOTH,
    "mix32": {
        **SKIP_BOTH,
        13: (0.1860383014, 0.1041687351, 0.02104595082, 0.01100409193, -0.4796458815, -0.6082346062, 0.01561182103, 0.05156466987),
    },
}
PREDICTIONS["early36"] = PREDICTIONS["mix32"]
SKIPS["early36"] = SKIPS["mix32"]


def combine(fields, weights):
    delta = torch.zeros_like(fields[0])
    for field, low, high in zip(fields, weights[::2], weights[1::2], strict=True):
        smooth = avg_pool2d(field, 5, stride=1, padding=2, count_include_pad=False)
        delta.add_(smooth, alpha=low)
        delta.add_(field-smooth, alpha=high)
    return delta


def predictor(mode, tracker=None):
    plan = PREDICTIONS[mode]
    skipped = SKIPS.get(mode, {})
    step = 0
    anchor = None
    previous = None

    def evaluate(args):
        nonlocal step, anchor, previous
        current = step
        if tracker is not None:
            tracker.logical_step = current
        skip = skipped.get(current)
        weights = plan.get(current)
        step += 1
        state, sigma = args["input"], args["sigma"]
        if mode == "early36" and current in (13, 15):
            # Keep the trained negative-branch anchor for the following predictions.
            return comfy.samplers.calc_cond_batch(args["model"], args["conds"], state, sigma, args["model_options"])
        if skip is not None:
            clean, old_state, direction, old_sigma = previous
            change = old_state - clean
            innovation = state - clean - change * (sigma / old_sigma)
            predicted = clean + combine((innovation, change, direction, clean), skip)
            return [predicted, predicted]

        model, conds, options = args["model"], args["conds"], args["model_options"]
        if weights is None:
            positive, negative = comfy.samplers.calc_cond_batch(model, conds, state, sigma, options)
            direction = positive - negative
            anchor = (positive, state, direction)
        else:
            positive, = comfy.samplers.calc_cond_batch(model, conds[:1], state, sigma, options)
            old_positive, old_state, old_direction = anchor
            direction = combine((old_direction, positive-old_positive, state-old_state), weights)
            negative = positive - direction
        if step in skipped:
            previous = (negative + (positive-negative)*2.5, state, direction, sigma)
        return [positive, negative]

    return evaluate


class FinbackMossSFTSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FinbackMossSFTSampler",
            display_name="Finback · MOSS SFT 分频引导（实验）",
            category="Finback",
            description="原版 MOSS SFT 单张 1024×1024 文生图，空负向提示，25 步 er_sde，CFG 2.5。"
                        "quality、fast、full 分别计算 16、10、25 次负向分支。实验模式 joint32、mix32 和 early36 "
                        "分别计算 20+12、19+13、21+15 次正向与负向分支。预测可能改变细节。",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Latent.Input("latent_image"),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Combo.Input("mode", options=["quality", "fast", "full", "joint32", "mix32", "early36"], default="quality"),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, positive, negative, latent_image, seed, mode):
        from nodes import common_ksampler

        sampling = model.get_model_object("model_sampling")
        if (model.model.model_config.unet_config.get("image_model") != "moss_image"
                or getattr(sampling, "shift", None) != 5
                or latent_image["samples"].shape != (1, 128, 64, 64) or "noise_mask" in latent_image):
            raise ValueError("请选择原版 MOSS Image SFT、shift 5 和单张 1024×1024 空潜空间。")
        if mode != "full":
            if "sampler_calc_cond_batch_function" in model.model_options:
                raise ValueError("模型已有 CFG 批处理补丁。请先旁路该节点。")
            model = model.clone()
            model.set_model_sampler_calc_cond_batch_function(predictor(mode))
        result = common_ksampler(model, seed, 25, 2.5, "er_sde", "simple", positive, negative, latent_image)
        return io.NodeOutput(result[0])
