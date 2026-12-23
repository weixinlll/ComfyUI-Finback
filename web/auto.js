import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

function supportedEditSize(resolution, dual) {
    return dual ? resolution === 448 : resolution >= 544 && resolution <= 640;
}

function directEditGuide(graph, guide, samplers) {
    if (guide.cfg !== 2 || samplers.length !== 1) return false;
    const {sigmas, sampler, noise} = samplers[0];
    if (![sigmas, sampler, noise].every(link => Array.isArray(link) && link[1] === 0)) return false;
    if (graph[noise[0]]?.class_type !== "RandomNoise") return false;
    const schedule = graph[sigmas[0]];
    if (schedule?.class_type !== "BasicScheduler") return false;
    const {model, steps, denoise, scheduler} = schedule.inputs;
    return Array.isArray(model) && model[0] === guide.model[0] && model[1] === 0 &&
        steps === 8 && denoise === 1 && scheduler === "simple";
}

function cfgEdit(graph, id, guiderId, latentSwitch = null) {
    const src = graph[id].inputs;
    const guide = graph[guiderId].inputs;
    const isLink = (link, node, slot) => Array.isArray(link) && String(link[0]) === node && link[1] === slot;
    const image = src["images.image_1"];
    const dual = Array.isArray(src["images.image_2"]);
    const pair = typeof guide.cfg === "number" && guide.cfg > 1 && guide.cfg <= 2 &&
        supportedEditSize(src.resolution, dual);
    if (!Array.isArray(image) || !Array.isArray(src.vae) || (guide.cfg !== 1 && !pair)) return;
    if (!isLink(guide.positive, id, 0) || !isLink(guide.negative, id, 1)) return;
    if (Object.keys(guide).some(k => !["model", "positive", "negative", "cfg"].includes(k))) return;
    let source = guide.model;
    if (!Array.isArray(source) || source[1] !== 0) return;
    if (graph[source[0]]?.class_type === "QwenImage21Cache") source = graph[source[0]].inputs.model;
    if (!Array.isArray(source) || source[1] !== 0 || graph[source[0]]?.class_type !== "UNETLoader") return;
    const samplers = [];
    for (const [key, node] of Object.entries(graph)) {
        if (key === guiderId) continue;
        for (const [field, link] of Object.entries(node.inputs)) {
            if (!Array.isArray(link) || ![id, guiderId, latentSwitch].includes(String(link[0]))) continue;
            if (key === latentSwitch && field === "on_false" && isLink(link, id, 2)) continue;
            if (node.class_type !== "SamplerCustomAdvanced") return;
            if (field !== "guider" && field !== "latent_image") return;
            if (!isLink(node.inputs.guider, guiderId, 0)) return;
            if (!isLink(node.inputs.latent_image, latentSwitch ?? id, latentSwitch ? 0 : 2)) return;
            const sampler = graph[node.inputs.sampler?.[0]];
            if (sampler?.class_type !== "KSamplerSelect" || sampler.inputs.sampler_name !== "euler") return;
            if (field === "guider") samplers.push(node.inputs);
        }
    }
    if (!samplers.length || (latentSwitch && samplers.length !== 1)) return;
    if (pair) {
        const schedule = "finback_cfg_" + guiderId;
        const options = graph[guide.model[0]];
        if (graph[schedule]) return;
        if (options.class_type === "UNETLoader") {
            if (dual || !directEditGuide(graph, guide, samplers)) return;
        } else if (options.class_type !== "QwenImage21Cache" ||
                   options.inputs.device !== "auto" || options.inputs.dtype !== "default") return;
        const inputs = {model: guide.model};
        if (dual && guide.cfg === 2 && samplers.length === 1) {
            const scheduleNode = graph[samplers[0].sigmas?.[0]];
            const manual = scheduleNode?.class_type === "ManualSigmas" && scheduleNode.inputs.sigmas;
            if (directEditGuide(graph, guide, samplers) ||
                (typeof manual === "string" && manual.trim().split(/[,\s]+/).length === 9)) {
                inputs.operand = true;
            }
        }
        graph[schedule] = {class_type: "FinbackCFGSchedule", inputs};
        guide.model = [schedule, 0];
        if (!dual && app.ui.settings.getSettingValue("Finback.Local.EditPair") === true &&
            graph[image[0]]?.class_type === "LoadImage" && image[1] === 0 &&
            graph[src.vae[0]]?.class_type === "VAELoader" && src.vae[1] === 0 &&
            !/embedding:/i.test(src.prompt) && !/embedding:/i.test(src.negative_prompt)) {
            const {clip, prompt, negative_prompt, vae, resolution} = src;
            graph[id] = {class_type: "FinbackLocalEditPair",
                         inputs: {clip, prompt, negative_prompt, vae, resolution, image}};
            return "Qwen 双路调度 · 检查本机正负图文复用";
        }
        return dual ? "Qwen 双参考双路调度" : "Qwen 单参考双路调度";
    }
    const {clip, prompt, negative_prompt, vae, resolution} = src;
    const inputs = {clip, prompt, negative_prompt, vae, resolution, image, model: guide.model, cfg: guide.cfg};
    if (src["images.image_2"]) inputs.image_2 = src["images.image_2"];
    graph[id] = {class_type: "FinbackEditGuider", inputs};
    delete graph[guiderId];
    if (latentSwitch) graph[latentSwitch].inputs.on_false = [id, 1];
    for (const sampler of samplers) {
        sampler.guider = [id, 0];
        if (!latentSwitch) sampler.latent_image = [id, 1];
    }
    return "Qwen 编辑 CFG 1";
}

// The Turbo subgraph selects the original prompt and the reference-sized latent.
// Keep both lazy switches intact, including the unselected enhancement branch.
function turboEdit(graph, id, prompt) {
    const output = (link, type) => {
        if (!Array.isArray(link) || link[1] !== 0) return;
        const node = graph[link[0]];
        if (node?.class_type === type) return node.inputs;
    };
    const preview = output(prompt, "PreviewAny");
    const text = output(preview?.source, "ComfySwitchNode");
    if (text?.switch !== false || !("on_false" in text)) return;
    let latentSwitch, guider;
    for (const [key, node] of Object.entries(graph)) {
        const {positive, on_false, on_true} = node.inputs;
        if (node.class_type === "CFGGuider" && node.inputs.cfg === 1 &&
            Array.isArray(positive) && String(positive[0]) === id) guider = key;
        if (node.class_type === "ComfySwitchNode" && node.inputs.switch === false &&
            Array.isArray(on_false) && String(on_false[0]) === id && on_false[1] === 2 &&
            output(on_true, "EmptyLatentImage")) latentSwitch = key;
    }
    if (guider && latentSwitch) return cfgEdit(graph, id, guider, latentSwitch);
}

function scheduleGuidedText(graph, id, guiderId, targets) {
    if (graph[id].inputs.resolution !== 576 || targets.length !== 1) return;
    const target = targets[0];
    const guide = graph[guiderId].inputs;
    const schedule = "finback_cfg_" + guiderId;
    if (graph[schedule] || guide.cfg !== 2 || target.guider?.[0] !== guiderId ||
        target.guider[1] !== 0 || guide.positive?.[1] !== 0 || guide.negative?.[1] !== 1) return;
    // A shared guider would also change sampling on unverified branches.
    for (const node of Object.values(graph)) {
        if (node.inputs === target) continue;
        if (Object.values(node.inputs || {}).some(link => Array.isArray(link) &&
                String(link[0]) === guiderId)) return;
    }
    const sampler = graph[target.sampler?.[0]];
    if (sampler?.class_type !== "KSamplerSelect" || sampler.inputs.sampler_name !== "euler") return;
    const sigmas = graph[target.sigmas?.[0]];
    if (sigmas?.class_type !== "ManualSigmas" || typeof sigmas.inputs.sigmas !== "string") return;
    const values = sigmas.inputs.sigmas.split(",").map(Number);
    if (values.length !== 9 || values[0] !== 1 || values[8] !== 0 ||
        !values.every((v, i) => Number.isFinite(v) && (!i || v < values[i-1]))) return;
    const cache = graph[guide.model?.[0]];
    if (cache?.class_type !== "QwenImage21Cache" || guide.model[1] !== 0 ||
        cache.inputs.device !== "auto" || cache.inputs.dtype !== "default" ||
        cache.inputs.model?.[1] !== 0 || graph[cache.inputs.model[0]]?.class_type !== "UNETLoader") return;
    graph[schedule] = {class_type: "FinbackCFGSchedule", inputs: {model: guide.model, text_only: true}};
    guide.model = [schedule, 0];
}

function splitGuidedSize(graph, id) {
    const src = graph[id].inputs;
    const latent = "finback_latent_" + id;
    if (graph[latent] || "vae" in src || "images.image_1" in src) return;
    const targets = [];
    const guiders = new Set();
    let paired = true;
    for (const [key, node] of Object.entries(graph)) {
        for (const [field, link] of Object.entries(node.inputs)) {
            if (!Array.isArray(link) || String(link[0]) !== id) continue;
            if (node.class_type === "CFGGuider" && ((field === "positive" && link[1] === 0) ||
                    (field === "negative" && link[1] === 1))) {
                guiders.add(key);
                const {positive, negative} = node.inputs;
                paired &&= positive?.[0] === id && negative?.[0] === id;
            } else if (node.class_type === "SamplerCustomAdvanced" && field === "latent_image" && link[1] === 2) {
                targets.push(node.inputs);
            } else {
                return;
            }
        }
    }
    if (!guiders.size || !targets.length) return;
    if (paired && guiders.size === 1) scheduleGuidedText(graph, id, [...guiders][0], targets);
    // Without references, resolution only sets output 2. Keep both native encodings
    // and give their unused latent the smallest valid constant shape.
    graph[latent] = {class_type: "FinbackEmptyQwen", inputs: {resolution: src.resolution || 1024}};
    for (const target of targets) target.latent_image = [latent, 0];
    const {clip, prompt, negative_prompt} = src;
    if (paired && app.ui.settings.getSettingValue("Finback.Local.TextPair") === true &&
            !/embedding:/i.test(prompt) && !/embedding:/i.test(negative_prompt)) {
        graph[id] = {class_type: "FinbackLocalTextPair", inputs: {clip, prompt, negative_prompt}};
        return "Qwen 本机双路文本复用";
    }
    src.resolution = 32;
    return "Qwen 双向文本与尺寸分离";
}

function scheduleOrdinaryQwen(graph, id, samplerId) {
    const src = graph[id].inputs;
    const sampler = graph[samplerId];
    const inputs = fullSamplerInputs(sampler);
    if (!inputs || inputs.steps !== 8 || inputs.cfg !== 2 || inputs.denoise !== 1 ||
        inputs.sampler_name !== "euler" || inputs.scheduler !== "simple") return;
    const dual = Array.isArray(src["images.image_2"]);
    const textOnly = !("images.image_1" in src) && !("vae" in src);
    if (textOnly) {
        if (src.resolution !== 576) return;
    } else if (!Array.isArray(src["images.image_1"]) || !Array.isArray(src.vae) ||
               !supportedEditSize(src.resolution, dual)) return;
    const slots = ["positive", "negative", "latent_image"];
    for (const [slot, field] of slots.entries()) {
        const link = inputs[field];
        if (!Array.isArray(link) || String(link[0]) !== id || link[1] !== slot) return;
    }
    const allowed = [...slots, "model", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"];
    if (Object.keys(inputs).some(field => !allowed.includes(field))) return;
    const model = inputs.model;
    if (!Array.isArray(model) || model[1] !== 0) return;
    const upstream = graph[model[0]];
    if (upstream?.class_type === "QwenImage21Cache") {
        const cache = upstream.inputs;
        if (cache.device !== "auto" || cache.dtype !== "default" ||
            !Array.isArray(cache.model) || cache.model[1] !== 0 ||
            graph[cache.model[0]]?.class_type !== "UNETLoader") return;
    } else if (upstream?.class_type !== "UNETLoader") return;
    const schedule = "finback_cfg_" + samplerId;
    if (graph[schedule]) return;
    const options = textOnly ? {model, text_only: true} : {model};
    if (dual) options.operand = true;
    if (!dual && !textOnly && src.resolution === 544 && upstream.class_type === "UNETLoader" &&
        sampler.class_type === "KSampler") options.compact = true;
    graph[schedule] = {class_type: "FinbackCFGSchedule", inputs: options};
    sampler.inputs.model = [schedule, 0];
    if (textOnly) return "Qwen 文生图双路调度";
    return dual ? "Qwen 双参考双路调度" : "Qwen 单参考双路调度";
}

function splitText(graph, id) {
    const inputs = graph[id].inputs;
    const { clip, prompt, negative_prompt, resolution } = inputs;
    if (typeof negative_prompt !== "string" || !Array.isArray(clip)) return;
    if (!Number.isInteger(resolution) || resolution < 0 || resolution > 4096 || resolution % 32) return;
    const loader = graph[clip[0]];
    if (loader?.class_type !== "CLIPLoader" || loader.inputs.type !== "qwen_image" || clip[1] !== 0) return;
    const allowed = ["clip", "prompt", "negative_prompt", "resolution", "vae", "images.image_1", "images.image_2"];
    if (Object.keys(inputs).some(key => !allowed.includes(key))) return;
    const second = inputs["images.image_2"];
    if ("images.image_2" in inputs && (!Array.isArray(second) || !("images.image_1" in inputs))) return;
    if (typeof prompt !== "string") {
        if (!second && "images.image_1" in inputs) return turboEdit(graph, id, prompt);
        return;
    }

    const samplers = [];
    let used = false;
    for (const [consumer, node] of Object.entries(graph)) {
        for (const [field, link] of Object.entries(node.inputs)) {
            if (!Array.isArray(link) || String(link[0]) !== id) continue;
            if (node.class_type === "CFGGuider") {
                return "images.image_1" in inputs ? cfgEdit(graph, id, consumer) : splitGuidedSize(graph, id);
            }
            if (node.class_type === "KSampler" || node.class_type === "KSamplerAdvanced") {
                return scheduleOrdinaryQwen(graph, id, consumer);
            }
            if (link[1] === 0 && node.class_type === "BasicGuider" && field === "conditioning") {
                used = true;
            } else if (link[1] === 2 && node.class_type === "SamplerCustomAdvanced" && field === "latent_image") {
                samplers.push(consumer);
            } else {
                return;
            }
        }
    }
    const latent = "finback_latent_" + id;
    if (!used || !samplers.length || graph[latent]) return;
    if ("images.image_1" in inputs) {
        const image = inputs["images.image_1"];
        if (!Array.isArray(image) || !Array.isArray(inputs.vae)) return;
        const editInputs = {clip, prompt, image, vae: inputs.vae, resolution};
        if (second) editInputs.image_2 = second;
        if (negative_prompt) editInputs.negative_prompt = negative_prompt;
        const local = !second && app.ui.settings.getSettingValue("Finback.Local.Edit") === true &&
            graph[image[0]]?.class_type === "LoadImage" && image[1] === 0 &&
            graph[inputs.vae[0]]?.class_type === "VAELoader" && inputs.vae[1] === 0 &&
            !/embedding:/i.test(prompt);
        graph[id] = {class_type: local ? "FinbackLocalEdit" : "FinbackAutoEdit", inputs: editInputs};
        for (const sampler of samplers) graph[sampler].inputs.latent_image = [id, 1];
        if (second) return "Qwen 双参考编辑";
        return local ? "Qwen 单图编辑 · 检查本机图文复用" : "Qwen 单图编辑";
    }

    const textInputs = {clip, prompt};
    if (negative_prompt) textInputs.negative_prompt = negative_prompt;
    graph[id] = {class_type: "FinbackAutoText", inputs: textInputs};
    graph[latent] = {class_type: "FinbackEmptyQwen", inputs: {resolution: resolution || 1024}};
    for (const sampler of samplers) graph[sampler].inputs.latent_image = [latent, 0];
    return "Qwen 文生图";
}

function fullSamplerInputs(node) {
    if (node.class_type === "KSampler") return node.inputs;
    const {add_noise, noise_seed, start_at_step, end_at_step, return_with_leftover_noise, ...rest} = node.inputs;
    if (add_noise !== "enable" || start_at_step !== 0 || return_with_leftover_noise !== "disable") return;
    if (!Number.isInteger(end_at_step) || end_at_step < rest.steps || end_at_step > 10000) return;
    if ("seed" in rest || "denoise" in rest || noise_seed == null) return;
    return {...rest, seed: noise_seed, denoise: 1};
}

function splitMossInputs(graph, id) {
    const source = graph[id].inputs;
    if (Object.keys(source).length !== 5 || !source.latent_image) return;
    // A regular full sampler has no separate denoised_output.
    for (const node of Object.values(graph)) {
        for (const link of Object.values(node.inputs)) {
            if (Array.isArray(link) && String(link[0]) === id && link[1] !== 0) return;
        }
    }
    function upstream(link, type, fields) {
        if (!Array.isArray(link) || link[1] !== 0) return;
        const node = graph[link[0]];
        if (node?.class_type !== type) return;
        if (Object.keys(node.inputs).length !== fields.length) return;
        if (fields.every(key => Object.hasOwn(node.inputs, key))) return node.inputs;
    }
    const guide = upstream(source.guider, "CFGGuider", ["model","positive","negative","cfg"]);
    const schedule = upstream(source.sigmas, "BasicScheduler", ["model","scheduler","steps","denoise"]);
    const sampler = upstream(source.sampler, "KSamplerSelect", ["sampler_name"]);
    const noise = upstream(source.noise, "RandomNoise", ["noise_seed"]);
    if (!guide || !schedule || !sampler || !Number.isSafeInteger(noise?.noise_seed) || noise.noise_seed < 0) return;
    if (JSON.stringify(guide.model) !== JSON.stringify(schedule.model)) return;
    return {...guide, ...schedule, ...sampler, seed: noise.noise_seed, latent_image: source.latent_image};
}

function animaSampler(graph, id) {
    const {inputs} = graph[id];
    const fields = ["model","positive","negative","latent_image","seed","steps","cfg","sampler_name","scheduler","denoise"];
    if (Object.keys(inputs).length !== fields.length || !fields.every(key => key in inputs)) return;
    if (inputs.steps !== 10 || inputs.cfg !== 1 || inputs.sampler_name !== "euler"
        || inputs.scheduler !== "simple" || inputs.denoise !== 1) return;
    const source = (link, type) => {
        if (!Array.isArray(link) || link[1] !== 0) return;
        const node = graph[link[0]];
        if (node?.class_type === type) return node.inputs;
    };
    const loader = source(inputs.model, "UNETLoader");
    if (loader?.weight_dtype !== "default" || !/(^|[\\/])anima-turbo-v1\.2\.safetensors$/i.test(loader.unet_name)) return;
    const shape = source(inputs.latent_image, "EmptyLatentImage");
    if (shape?.width !== 832 || shape.height !== 1216 || shape.batch_size !== 1) return;
    for (const link of [inputs.positive, inputs.negative]) {
        const text = source(link, "CLIPTextEncode");
        if (typeof text?.text !== "string" || /embedding:/i.test(text.text)
            || source(text.clip, "CLIPLoader")?.type !== "stable_diffusion") return;
    }
    graph[id].class_type = "FinbackAutoAnima";
    return "Anima Turbo 近似投影";
}

// Inspect only the active branches of the stock SFT template. Keep its lazy
// switches, preview and resolution links in the submitted graph.
function mossTemplatePrompt(graph, model, text, width, height) {
    const source = (link, type) => {
        if (!Array.isArray(link) || link[1] !== 0) return;
        const node = graph[link[0]];
        if (node?.class_type === type) return node.inputs;
    };
    const modelSwitch = source(model, "ComfySwitchNode");
    if (modelSwitch?.switch !== false) return;
    const loader = source(modelSwitch.on_false, "UNETLoader");
    if (loader?.weight_dtype !== "default") return;
    const size = source(width, "ResolutionSelector");
    if (size?.aspect_ratio !== "1:1 (Square)" || size.megapixels !== 1 || size.multiple !== 16) return;
    if (!Array.isArray(height) || height[0] !== width[0] || height[1] !== 1) return;
    const preview = source(text, "PreviewAny");
    const promptSwitch = source(preview?.source, "ComfySwitchNode");
    if (promptSwitch?.switch !== false) return;
    return source(promptSwitch.on_false, "PrimitiveStringMultiline")?.value;
}

function mossSampler(graph, id, approximate) {
    const node = graph[id];
    const inputs = node.class_type === "SamplerCustomAdvanced" ? splitMossInputs(graph, id) : fullSamplerInputs(node);
    if (!inputs) return;
    const allowed = ["model","positive","negative","latent_image","seed","steps","cfg","sampler_name","scheduler","denoise"];
    if (Object.keys(inputs).some(key => !allowed.includes(key))) return;
    if (inputs.steps !== 25 || inputs.cfg !== 2.5 || inputs.sampler_name !== "er_sde" || inputs.scheduler !== "simple" || inputs.denoise !== 1) return;
    const model = inputs.model;
    if (!Array.isArray(model) || model[1] !== 0) return;
    const upstream = graph[model[0]];
    let loader = upstream;
    if (upstream?.class_type === "FinbackAccelerator") {
        if (upstream.inputs.mode !== "native") return;
        loader = graph[upstream.inputs.model[0]];
    }
    const template = !approximate && node.class_type === "KSampler" && upstream?.class_type === "ComfySwitchNode";
    if (!template && loader?.class_type !== "UNETLoader") return;
    const condition = link => {
        if (!Array.isArray(link) || link[1] !== 0) return null;
        const node = graph[link[0]];
        if (node?.class_type !== "CLIPTextEncode") return null;
        if (Object.keys(node.inputs).some(key => !["clip","text"].includes(key))) return null;
        const clip = node.inputs.clip;
        if (!Array.isArray(clip) || clip[1] !== 0) return null;
        const encoder = graph[clip[0]];
        if (encoder?.class_type !== "CLIPLoader" || encoder.inputs.type !== "moss_image") return null;
        return node;
    };
    const positive = condition(inputs.positive);
    const negative = condition(inputs.negative);
    if (!positive || !negative) return;
    if (JSON.stringify(positive.inputs.clip) !== JSON.stringify(negative.inputs.clip)) return;
    const latent = inputs.latent_image;
    if (!Array.isArray(latent) || latent[1] !== 0) return;
    const empty = graph[latent[0]];
    if (empty?.class_type !== "EmptyFlux2LatentImage" || empty.inputs.batch_size !== 1) return;
    const {width, height} = empty.inputs;
    let prompt = positive.inputs.text;
    if (template) {
        prompt = mossTemplatePrompt(graph, model, prompt, width, height);
    } else if (width !== height || (width !== 1024 && (approximate || width !== 512))) return;
    const defects = negative.inputs.text;
    if (typeof prompt !== "string" || typeof defects !== "string") return;
    if (!approximate) {
        if (upstream !== loader || defects === prompt) return;
        if (/embedding:/i.test(defects) || /embedding:/i.test(prompt)) return;
    } else if (defects !== "") {
        const terms = defects.split(",").map(term => term.trim().toLowerCase());
        const allowed = ["blurry", "watermark", "low quality"];
        if (terms.length > allowed.length || new Set(terms).size !== terms.length) return;
        if (terms.some(term => !allowed.includes(term))) return;
    }
    if (defects !== "") inputs.defect_filter = true;
    if (!approximate) inputs.exact_projection = true;
    graph[id] = {class_type: "FinbackAutoMoss", inputs};
    return approximate ? "MOSS SFT 25 近似" : "MOSS SFT 25 投影复用";
}

function h3SoundSource(graph, images, audio, fps) {
    if (fps !== 24 || images[1] !== 0 || !Array.isArray(audio) || audio[1] !== 0) return;
    const video = graph[images[0]];
    const sound = graph[audio[0]];
    if (video?.class_type !== "VAEDecode" || sound?.class_type !== "VAEDecodeAudio") return;
    const vae = graph[sound.inputs.vae?.[0]];
    if (vae?.class_type !== "VAELoader" || vae.inputs.vae_name !== "minimax_h3_audio_vae_fp32.safetensors") return;
    const samples = video.inputs.samples;
    const other = sound.inputs.samples;
    if (!Array.isArray(samples) || !Array.isArray(other) || samples[1] !== 0 ||
        other[1] !== 0 || samples[0] !== other[0]) return;
    const sampler = graph[samples[0]];
    if (sampler?.class_type !== "SamplerCustomAdvanced") return;
    const latent = sampler.inputs.latent_image;
    if (!Array.isArray(latent) || latent[1] !== 1) return;
    const source = graph[latent[0]];
    const reference = source?.class_type === "MiniMaxH3ReferenceToVideo";
    if (!reference && source?.class_type !== "MiniMaxH3ImageToVideo") return;
    const {first_frame, last_frame, length, prompt} = source.inputs;
    if (length !== 124 || typeof prompt !== "string") return;
    if (reference) {
        const keys = Object.keys(source.inputs).filter(key => key.startsWith("ref_") && key !== "ref_image_size");
        if (source.inputs.ref_image_size !== "match" || keys.length < 1 || keys.length > 2) return;
        const loaders = new Set();
        for (let index = 0; index < keys.length; index++) {
            const image = source.inputs[`ref_images.ref_image_${index}`];
            if (!Array.isArray(image) || image[1] !== 0 || graph[image[0]]?.class_type !== "LoadImage") return;
            if (loaders.has(String(image[0]))) return;
            loaders.add(String(image[0]));
        }
    }
    if (last_frame != null) {
        if (first_frame == null || !Array.isArray(last_frame) || last_frame[1] !== 0 ||
            graph[last_frame[0]]?.class_type !== "LoadImage") return;
    }
    if (first_frame != null || reference) {
        if (!reference && (!Array.isArray(first_frame) || first_frame[1] !== 0 ||
            graph[first_frame[0]]?.class_type !== "LoadImage")) return;
        const {width, height, vae: frameVae} = source.inputs;
        const decoder = video.inputs.vae;
        if (width !== 448 || height !== 256 || !Array.isArray(frameVae) || !Array.isArray(decoder) ||
            frameVae[0] !== decoder[0] || frameVae[1] !== 0 || decoder[1] !== 0) return;
        const loader = graph[frameVae[0]];
        if (loader?.class_type !== "VAELoader" || loader.inputs.vae_name !== "minimax_h3_video_vae_int8_convrot.safetensors") return;
        const scheduler = graph[sampler.inputs.sigmas?.[0]];
        if (scheduler?.class_type !== "BasicScheduler" || scheduler.inputs.steps !== 4) return;
    }
    const guide = graph[sampler.inputs.guider?.[0]];
    const link = guide?.inputs.conditioning;
    if (guide?.class_type !== "BasicGuider" || !Array.isArray(link) || link[0] !== latent[0] || link[1] !== 0) return;
    return String(latent[0]);
}

function fastVideo(graph, id) {
    const inputs = graph[id].inputs;
    const { images, fps, audio } = inputs;
    if (!Array.isArray(images) || !Number.isInteger(fps) || fps < 1 || fps > 120) return;
    const defaults = { bit_depth: "auto", color_space: "sRGB", chroma_subsampling: "auto", codec: "none" };
    for (const [key, value] of Object.entries(inputs)) {
        if (key !== "images" && key !== "fps" && key !== "audio" && value !== defaults[key]) return;
    }
    let output;
    for (const [consumer, node] of Object.entries(graph)) {
        for (const [name, link] of Object.entries(node.inputs)) {
            if (!Array.isArray(link) || String(link[0]) !== id) continue;
            if (link[1] !== 0 || name !== "video" || node.class_type !== "SaveVideo") return;
            if (!["auto", "mp4"].includes(node.inputs.format) || node.inputs["format.codec"] !== "auto") return;
            if ("codec" in node.inputs && node.inputs.codec !== "auto") return;
            if (Object.keys(node.inputs).some(k => !["video", "filename_prefix", "format", "format.codec", "codec"].includes(k))) return;
            if (output) return;
            output = consumer;
        }
    }
    if (!output) return;
    for (const node of Object.values(graph)) {
        if (Object.values(node.inputs).some(link => Array.isArray(link) && String(link[0]) === output)) return;
    }
    if (audio != null) {
        const source = h3SoundSource(graph, images, audio, fps);
        if (!source || !h3Text(graph, source)) return;
        graph[id] = {class_type: "FinbackAutoVideo", inputs: {images, fps, audio}};
        return "H3 文本预读、带声 MP4";
    }
    graph[id] = {class_type: "FinbackAutoVideo", inputs: {images, fps}};
    return "静音 MP4";
}

function h3Text(graph, id) {
    const {clip, text} = graph[id].inputs;
    const reference = graph[id].class_type === "MiniMaxH3ReferenceToVideo";
    const av = reference || graph[id].class_type === "MiniMaxH3ImageToVideo";
    if (!Array.isArray(clip) || clip[1] !== 0) return false;
    if (!av && (typeof text !== "string" ||
        Object.keys(graph[id].inputs).some(key => key !== "clip" && key !== "text"))) return false;
    const loader = graph[clip[0]];
    if (loader?.class_type !== "CLIPLoader" || loader.inputs.type !== "minimax" ||
        loader.inputs.device === "cpu") return false;
    const guide = Object.values(graph).some(node => {
        const link = node.inputs.conditioning;
        return node.class_type === "BasicGuider" && Array.isArray(link) &&
               String(link[0]) === id && link[1] === 0;
    });
    if (!guide) return false;
    graph[id].class_type = av ? "FinbackH3Keyframe" : "FinbackH3Text";
    if (reference) graph[id].class_type = "FinbackH3Reference";
    return true;
}

function cacheText(graph, id) {
    const {class_type, inputs} = graph[id];
    const text = class_type === "FinbackAutoText" ? inputs.prompt : inputs.text;
    if (typeof text !== "string" || /embedding:/i.test(text)) return false;
    if (!Array.isArray(inputs.clip) || inputs.clip[1] !== 0) return false;
    const loader = graph[inputs.clip[0]];
    if (loader?.class_type !== "CLIPLoader") return false;
    if (class_type === "CLIPTextEncode" || class_type === "FinbackH3Text") {
        if (class_type === "FinbackH3Text" && loader.inputs.type !== "minimax") return false;
        if (!["moss_image", "minimax", "stable_diffusion"].includes(loader.inputs.type)) return false;
        // Anima uses the generic loader. The backend checks the actual Qwen3-0.6B header.
        if (loader.inputs.type === "stable_diffusion" && !/\.safetensors$/i.test(loader.inputs.clip_name)) return false;
        if (Object.keys(inputs).some(k => k !== "clip" && k !== "text")) return false;
    } else if (class_type !== "FinbackAutoText") return false;
    const key = "finback_local_" + id;
    if (graph[key]) return false;
    const targets = [];
    for (const node of Object.values(graph)) {
        for (const [name, link] of Object.entries(node.inputs)) {
            if (!Array.isArray(link) || String(link[0]) !== id) continue;
            if (link[1] !== 0 || !["KSampler", "FinbackAutoMoss", "FinbackAutoAnima", "BasicGuider"].includes(node.class_type)) return false;
            if (!["conditioning", "positive", "negative"].includes(name)) return false;
            targets.push([node, name]);
        }
    }
    if (!targets.length) return false;
    for (const [node, name] of targets) node.inputs[name] = [key, 0];
    graph[key] = {class_type: "FinbackAutoLocal", inputs: {conditioning: [id, 0]}};
    return true;
}

// ComfyUI also sends "executed" for cached nodes, including their original UI.
// Use the request's cache list. Some frontends only send node IDs for "executing".
function watchQueue(button) {
    let latest;
    function receive(job, type, id, message) {
        if (type === "finback.paired") {
            if (message.paired) job.paired++;
            if (message.operand === "verified") job.verified = true;
            if (message.operand === "rebuilt") job.rebuilt++;
            if (message.operand === "mismatch") job.mismatch = true;
            if (message.operand === "fallback") job.fallback = true;
            if (message.operand === "native") job.native = true;
        } else if (type === "execution_cached") {
            job.cached = id;
        } else if (type === "executed") {
            job.outputs.set(id, message);
        } else {
            if (type === "execution_success") {
                const details = new Set();
                if (job.cached) {
                    for (const [node, text] of job.outputs) {
                        if (!job.cached.includes(node)) details.add(text);
                    }
                    if (job.cached.length) details.add("命中 ComfyUI 节点缓存");
                }
                if (job.paired) details.add("Qwen 双路交错已执行 " + job.paired + " 次");
                if (job.verified) details.add("前驱校验通过 64/64");
                if (job.verified || job.rebuilt) details.add("实际重建 " + job.rebuilt + " 步");
                if (job.mismatch) details.add("前驱校验失败，已回退完整缓存");
                else if (job.fallback) details.add("已回退完整缓存");
                if (job.native) details.add("Qwen 条件可合批，沿用原生调度");
                button.title = [...details].join("\n") || "本次完成，未收到加速执行记录";
            } else {
                button.title = type === "execution_error" ? "本次执行失败" : "本次执行中断";
            }
            latest = null;
        }
    }
    for (const type of ["execution_cached", "executed", "finback.paired", "execution_success", "execution_error", "execution_interrupted"]) {
        api.addEventListener(type, ({detail}) => {
            const job = latest;
            if (!job || !detail?.prompt_id) return;
            const id = type === "execution_cached"
                ? detail.nodes.map(String).filter(node => job.nodes.has(node))
                : String(detail.node);
            const message = type === "finback.paired"
                ? {paired: detail.paired !== false, operand: detail.operand}
                : detail.output?.finback_auto?.[0];
            if (type === "executed" && (!message || !job.nodes.has(id))) return;
            // A short cached job can finish before the HTTP acknowledgement.
            if (!job.prompt) job.early.push([detail.prompt_id, type, id, message]);
            else if (job.prompt === detail.prompt_id) receive(job, type, id, message);
        });
    }
    return {
        reset() { latest = null; },
        submit(result, graph) {
            if (!result?.then) return;
            const nodes = new Set(Object.keys(graph).filter(id => graph[id].class_type?.startsWith("Finback")));
            const job = {nodes, outputs: new Map(), early: [], paired: 0, rebuilt: 0};
            latest = job;
            result.then(reply => {
                if (job !== latest) return;
                job.prompt = reply?.prompt_id;
                if (!job.prompt) {
                    latest = null;
                    button.title = "未收到排队编号";
                    return;
                }
                for (const [prompt, type, id, message] of job.early) {
                    if (job === latest && job.prompt === prompt) receive(job, type, id, message);
                }
                job.early.length = 0;
            }, () => {
                if (job === latest) {
                    latest = null;
                    button.title = "排队失败";
                }
            });
        },
    };
}

app.registerExtension({
    name: "Finback.Auto",
    settings: [{
        id: "Finback.MOSS.Approximate",
        name: "允许 MOSS SFT 25 步近似采样（可能损失纹理和细线）",
        type: "boolean",
        defaultValue: false,
    }, {
        id: "Finback.Anima.Approximate",
        name: "允许 Anima Turbo v1.2 十步近似投影（可能改变局部细节）",
        type: "boolean",
        defaultValue: false,
    }, {
        id: "Finback.Local.Text",
        name: "允许在 ComfyUI 主机保存文本编码以跨重启复用（可能含提示信息，仅限个人实例）",
        type: "boolean",
        defaultValue: false,
    }, {
        id: "Finback.Local.TextPair",
        name: "允许在本机保存 Qwen 文生图的正负文本编码（可能泄露正负提示，仅限个人实例）",
        type: "boolean",
        defaultValue: false,
    }, {
        id: "Finback.Local.Edit",
        name: "允许在本机保存 Qwen 单图编辑的图文特征（可能泄露参考图和提示内容，仅限个人实例）",
        type: "boolean",
        defaultValue: false,
    }, {
        id: "Finback.Local.EditPair",
        name: "允许在本机保存 Qwen 单参考双路编辑的正负图文特征（可能泄露图片和正负提示，仅限个人实例）",
        type: "boolean",
        defaultValue: false,
    }],
    setup() {
        if (document.getElementById("finback-auto")) return;
        const button = document.createElement("button");
        button.id = "finback-auto";
        button.type = "button";
        button.style.cssText = "position:fixed;right:min(256px,30vw);bottom:16px;z-index:1001;padding:7px 13px;border:1px solid #78848d;border-radius:8px;font:500 14px system-ui;color:white;cursor:pointer";
        let enabled = false;
        function render() {
            button.setAttribute("aria-pressed", String(enabled));
            button.textContent = enabled ? "Finback · 开" : "Finback · 关";
            button.style.background = enabled ? "#116652" : "#29313b";
            button.title = enabled ? "下次完整排队时自动判断" : "点击开启自动加速";
        }
        const status = watchQueue(button);
        button.onclick = () => {
            status.reset();
            enabled = !enabled;
            render();
        };
        render();
        document.body.append(button);
        const submit = api.queuePrompt;
        api.queuePrompt = function(number, payload, options) {
            status.reset();
            let matched = false;
            if (enabled && options?.partialExecutionTargets) button.title = "局部排队使用原工作流";
            if (enabled && !options?.partialExecutionTargets) {
                try {
                    const graph = structuredClone(payload.output);
                    const matches = [];
                    const localText = app.ui.settings.getSettingValue("Finback.Local.Text") === true;
                    for (const id of Object.keys(graph)) {
                        const kind = graph[id]?.class_type;
                        if (kind === "KSampler" && app.ui.settings.getSettingValue("Finback.Anima.Approximate") === true) {
                            const route = animaSampler(graph, id);
                            if (route) {
                                matches.push(route);
                                continue;
                            }
                        }
                        if (kind === "CLIPTextEncode" && h3Text(graph, id)) matches.push("H3 文本预读");
                        if (kind === "TextEncodeQwenImage21") {
                            const route = splitText(graph, id);
                            if (route) matches.push(route);
                        }
                        if (["KSampler", "KSamplerAdvanced", "SamplerCustomAdvanced"].includes(kind)) {
                            const approximate = app.ui.settings.getSettingValue("Finback.MOSS.Approximate") === true;
                            const route = mossSampler(graph, id, approximate);
                            if (route) matches.push(route);
                        }
                        if (kind === "CreateVideo") {
                            const route = fastVideo(graph, id);
                            if (route) matches.push(route);
                        }
                    }
                    if (localText) {
                        const cached = Object.keys(graph).filter(id => cacheText(graph, id));
                        if (cached.length) matches.push("本机文本复用");
                    }
                    if (matches.length) {
                        payload = {...payload, output: graph};
                        matched = true;
                        button.title = "已匹配 " + matches.join("、") + "，等待运行时检查或内存缓存";
                    } else {
                        button.title = "本次使用原工作流";
                    }
                } catch (error) {
                    button.title = "检查失败，已保留原工作流";
                    console.warn("[Finback] Workflow check failed", error);
                }
            }
            const result = submit.call(this, number, payload, options);
            if (matched) status.submit(result, payload.output);
            return result;
        };
    },
});
