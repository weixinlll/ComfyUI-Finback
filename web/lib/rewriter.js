/**
 * Zero-template ComfyUI prompt-graph rewriter for Finback Universal v2.0.
 *
 * Pure ES module (no DOM or ComfyUI globals) so it can be shared directly between
 * the browser extension (`../finback_universal.js`) and automated Node.js contract tests.
 *
 * Design principles:
 *   1. ZERO model-name / resolution / step-count whitelists or workflow templates.
 *   2. Operates strictly on a cloned prompt graph (`structuredClone`) — never mutates the canvas.
 *   3. Intercepts ANY model wire feeding ANY sampler or guider (`KSampler`, `KSamplerAdvanced`,
 *      `SamplerCustom`, `CFGGuider`, `BasicGuider`, `DualCFGGuider`, `PerpNegGuider`, or custom
 *      sampler/guider nodes) and injects ONE `FinbackAutoAccelerate` per unique upstream wire.
 *   4. Respects manual Finback nodes already present upstream (never double-patches).
 */

const EXACT_SAMPLER_GUIDER_TYPES = new Set([
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "CFGGuider",
    "BasicGuider",
    "DualCFGGuider",
    "PerpNegGuider",
    "UltimateSDUpscale",
    "UltimateSDUpscaleNoUpscale",
    "UltimateSDUpscaleCustomSample",
    "FaceDetailer",
    "DetailerForEach",
    "DetailerForEachDebug",
    "ToBasicPipe",
]);

const FINBACK_MODEL_PATCH_TYPES = new Set([
    "FinbackAutoAccelerate",
    "FinbackAccelerator",
    "FinbackExactAttention",
    "FinbackBlockReuse",
    "FinbackCFGAccel",
    "FinbackSigmaThinning",
    "FinbackAutoMoss",
    "FinbackAutoAnima",
    "FinbackCFGSchedule",
    "FinbackEditGuider",
]);

const NON_CONSUMER_PATTERNS = [
    /loader$/i,
    /lora/i,
    /scheduler/i,
    /patch/i,
    /compile/i,
    /cache/i,
    /sage/i,
    /sampling/i,
    /^Finback/i,
    /save/i,
    /export/i,
    /merge/i,
    /extract/i,
];

function isLink(value) {
    return Array.isArray(value) && value.length === 2 && (typeof value[0] === "string" || typeof value[0] === "number") && Number.isInteger(value[1]);
}

export function isModelConsumerNode(node) {
    if (!node || typeof node !== "object" || typeof node.class_type !== "string" || !node.inputs) {
        return false;
    }
    const kind = node.class_type;
    if (!isLink(node.inputs.model)) {
        return false;
    }
    if (EXACT_SAMPLER_GUIDER_TYPES.has(kind)) {
        return true;
    }
    if (NON_CONSUMER_PATTERNS.some((re) => re.test(kind))) {
        return false;
    }
    // Generic custom sampler / guider / upscaler / detailer / pipe support
    return /(sampler|guider|upscale|detailer|inpaint|pipe)/i.test(kind);
}

function hasUpstreamFinbackNode(graph, startLink) {
    const visited = new Set();
    const stack = [startLink];
    while (stack.length > 0) {
        const link = stack.pop();
        if (!isLink(link)) continue;
        const id = String(link[0]);
        if (visited.has(id)) continue;
        visited.add(id);
        const node = graph[id];
        if (!node || typeof node !== "object") continue;
        const ctype = String(node.class_type || "");
        if (FINBACK_MODEL_PATCH_TYPES.has(ctype) || ctype.startsWith("Finback")) {
            return true;
        }
        const inputs = node.inputs || {};
        for (const key of ["model", "unet", "diffusion_model", "basic_pipe", "pipe"]) {
            if (isLink(inputs[key])) {
                stack.push(inputs[key]);
            }
        }
    }
    return false;
}

function allocateNodeId(graph, base) {
    if (!Object.prototype.hasOwnProperty.call(graph, base)) {
        return base;
    }
    let suffix = 1;
    while (Object.prototype.hasOwnProperty.call(graph, `${base}_${suffix}`)) {
        suffix += 1;
    }
    return `${base}_${suffix}`;
}

function tryUpgradeCreateVideo(graph, id) {
    const node = graph[id];
    if (!node || node.class_type !== "CreateVideo" || !node.inputs) return false;
    const { images, fps, audio } = node.inputs;
    if (!isLink(images) || typeof fps !== "number" || !Number.isFinite(fps) || fps < 1 || fps > 120) {
        return false;
    }
    const defaults = {
        bit_depth: "auto",
        color_space: "sRGB",
        chroma_subsampling: "auto",
        codec: "none",
    };
    for (const [k, v] of Object.entries(node.inputs)) {
        if (k === "images" || k === "fps" || k === "audio") continue;
        if (v !== defaults[k]) return false;
    }
    // Only upgrade when consumed strictly by SaveVideo with default MP4/auto settings
    let saveNodeId = null;
    for (const [consumerId, consumer] of Object.entries(graph)) {
        if (!consumer?.inputs) continue;
        for (const [field, link] of Object.entries(consumer.inputs)) {
            if (!isLink(link) || String(link[0]) !== id) continue;
            if (link[1] !== 0 || field !== "video" || consumer.class_type !== "SaveVideo") return false;
            const ci = consumer.inputs;
            if (!["auto", "mp4"].includes(ci.format)) return false;
            if ("format.codec" in ci && ci["format.codec"] !== "auto") return false;
            if ("codec" in ci && ci.codec !== "auto") return false;
            if (saveNodeId !== null) return false;
            saveNodeId = consumerId;
        }
    }
    if (saveNodeId === null) return false;

    const newInputs = { images, fps };
    if (audio != null) newInputs.audio = audio;
    graph[id] = { class_type: "FinbackAutoVideo", inputs: newInputs };
    return true;
}

/**
 * Rewrite a ComfyUI prompt API graph cleanly in-place (caller should pass a deep clone).
 *
 * @param {Record<string, any>} graph
 * @param {{
 *   preset?: "exact" | "balanced" | "fast" | "ultra" | "off",
 *   enable_attention?: boolean,
 *   enable_block_reuse?: boolean,
 *   enable_cfg_accel?: boolean,
 *   history_device?: "auto" | "cpu" | "gpu",
 *   fast_video?: boolean,
 * }} config
 * @returns {{ changed: boolean, injectedNodes: string[], upgradedVideos: string[], summary: string }}
 */
export function rewriteUniversalGraph(graph, config = {}) {
    const preset = config.preset || "balanced";
    if (preset === "off" || !graph || typeof graph !== "object") {
        return { changed: false, injectedNodes: [], upgradedVideos: [], summary: "" };
    }

    const enable_attention = config.enable_attention !== false;
    const enable_block_reuse = config.enable_block_reuse !== false;
    const enable_cfg_accel = config.enable_cfg_accel !== false;
    const history_device = config.history_device || "auto";
    const fast_video = config.fast_video !== false;

    // 1. Collect all sampler/guider model consumer links (sorted deterministically)
    const wireToConsumers = new Map();
    const nodeIds = Object.keys(graph);
    for (const id of nodeIds) {
        const node = graph[id];
        if (!isModelConsumerNode(node)) continue;
        const modelLink = node.inputs.model;
        if (hasUpstreamFinbackNode(graph, modelLink)) continue;
        const wireKey = `${String(modelLink[0])}:${modelLink[1]}`;
        if (!wireToConsumers.has(wireKey)) {
            wireToConsumers.set(wireKey, { link: [String(modelLink[0]), modelLink[1]], consumers: [] });
        }
        wireToConsumers.get(wireKey).consumers.push(id);
    }

    // 2. Inject ONE FinbackAutoAccelerate per unique upstream model wire
    const injectedNodes = [];
    for (const [wireKey, entry] of wireToConsumers.entries()) {
        const safeKey = wireKey.replace(/[^a-zA-Z0-9_]/g, "_");
        const accelId = allocateNodeId(graph, `finback_univ_${safeKey}`);
        const nodeInputs = {
            model: entry.link,
            preset,
        };
        if (config.enable_attention !== undefined) nodeInputs.enable_attention = enable_attention;
        if (config.enable_block_reuse !== undefined) nodeInputs.enable_block_reuse = enable_block_reuse;
        if (config.enable_cfg_accel !== undefined) nodeInputs.enable_cfg_accel = enable_cfg_accel;
        if (config.history_device !== undefined) nodeInputs.history_device = history_device;
        graph[accelId] = {
            class_type: "FinbackAutoAccelerate",
            inputs: nodeInputs,
        };
        for (const consumerId of entry.consumers) {
            graph[consumerId].inputs.model = [accelId, 0];
        }
        injectedNodes.push(accelId);
    }

    // 3. Optional zero-template fast video upgrade
    const upgradedVideos = [];
    if (fast_video) {
        for (const id of nodeIds) {
            if (tryUpgradeCreateVideo(graph, id)) {
                upgradedVideos.push(id);
            }
        }
    }

    const parts = [];
    if (injectedNodes.length > 0) {
        parts.push(`全能加速(${preset})×${injectedNodes.length}路模型`);
    }
    if (upgradedVideos.length > 0) {
        parts.push(`快速视频编码×${upgradedVideos.length}`);
    }
    return {
        changed: injectedNodes.length > 0 || upgradedVideos.length > 0,
        injectedNodes,
        upgradedVideos,
        summary: parts.join(" · "),
    };
}
