def nvidia_device(device):
    # PyTorch also exposes ROCm GPUs through torch.cuda and device.type == "cuda".
    import torch
    return device.type == "cuda" and not torch.version.hip and torch.version.cuda is not None


def moss_sft_25(graph, sampling):
    """Match the fixed mix32 schedule and a plain, unmodified SFT model path."""
    fixed = {"steps": 25, "cfg": 2.5, "sampler_name": "er_sde", "scheduler": "simple"}
    if any(sampling.get(k) != v for k, v in fixed.items()) or sampling.get("denoise", 1) != 1:
        return False
    links = {"model", "positive", "negative", "latent_image"}
    if sampling.keys() - links - fixed.keys() - {"seed", "denoise"}:
        return False

    def source(link):
        if isinstance(link, list) and len(link) == 2 and link[1] == 0:
            return graph.get(link[0], {})
        return {}

    model = source(sampling.get("model"))
    if model.get("class_type") == "FinbackAccelerator":
        if model["inputs"].get("mode") != "native":
            return False
        model = source(model["inputs"].get("model"))
    if model.get("class_type") != "UNETLoader":
        return False
    weights = model["inputs"]
    if (weights.get("unet_name") != "moss_image_sft_int8_convrot.safetensors"
            or weights.get("weight_dtype", "default") != "default"):
        return False
    latent = source(sampling.get("latent_image"))
    if (latent.get("class_type") != "EmptyFlux2LatentImage"
            or latent["inputs"] != {"width": 1024, "height": 1024, "batch_size": 1}):
        return False
    def encoder(link):
        node = source(link)
        if node.get("class_type") == "FinbackPromptCache":
            inputs = node.get("inputs", {})
            if set(inputs) != {"conditioning"}:
                return {}
            node = source(inputs["conditioning"])
        return node

    pos, neg = (encoder(sampling.get(key)) for key in ("positive", "negative"))
    if any(n.get("class_type") != "CLIPTextEncode" for n in (pos, neg)):
        return False
    positive, negative = pos["inputs"], neg["inputs"]
    clip = source(positive.get("clip"))
    return (isinstance(positive.get("text"), str) and negative.get("text") == ""
            and positive.get("clip") == negative.get("clip")
            and clip.get("class_type") == "CLIPLoader" and clip["inputs"].get("type") == "moss_image")
