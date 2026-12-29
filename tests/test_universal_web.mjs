import assert from "node:assert/strict";
import { rewriteUniversalGraph } from "../web/lib/rewriter.js";

function clone(obj) {
    return JSON.parse(JSON.stringify(obj));
}

// 1. Standard KSampler (any checkpoint / UNETLoader / LoRA chain)
{
    const g = {
        "1": { class_type: "UNETLoader", inputs: { unet_name: "any_future_model_2027.safetensors" } },
        "2": { class_type: "LoraLoaderModelOnly", inputs: { model: ["1", 0], lora_name: "x.safetensors" } },
        "3": { class_type: "KSampler", inputs: { model: ["2", 0], steps: 28, cfg: 4.0 } },
    };
    const orig = clone(g);
    const res = rewriteUniversalGraph(g, { preset: "balanced" });
    assert.equal(res.changed, true);
    assert.equal(res.injectedNodes.length, 1);
    const accelId = res.injectedNodes[0];
    assert.equal(g[accelId].class_type, "FinbackAutoAccelerate");
    assert.deepEqual(g[accelId].inputs, { model: ["2", 0], preset: "balanced" });
    assert.deepEqual(g["3"].inputs.model, [accelId, 0]);
    // Loader & LoRA untouched
    assert.deepEqual(g["1"], orig["1"]);
    assert.deepEqual(g["2"], orig["2"]);
}

// 2. CFGGuider + BasicScheduler + SamplerCustomAdvanced (must patch CFGGuider, NOT BasicScheduler!)
{
    const g = {
        "10": { class_type: "UNETLoader", inputs: { unet_name: "z_image_6b.safetensors" } },
        "11": { class_type: "BasicScheduler", inputs: { model: ["10", 0], steps: 28 } },
        "12": { class_type: "CFGGuider", inputs: { model: ["10", 0], cfg: 4.0 } },
        "13": { class_type: "SamplerCustomAdvanced", inputs: { guider: ["12", 0], sigmas: ["11", 0] } },
    };
    const res = rewriteUniversalGraph(g, { preset: "exact" });
    assert.equal(res.injectedNodes.length, 1);
    const accelId = res.injectedNodes[0];
    assert.deepEqual(g["12"].inputs.model, [accelId, 0]);
    assert.deepEqual(g["11"].inputs.model, ["10", 0], "BasicScheduler must remain directly wired to model");
    assert.equal(g[accelId].inputs.preset, "exact");
}

// 3. Shared upstream model feeding TWO samplers -> injects ONLY ONE deduplicated FinbackAutoAccelerate
{
    const g = {
        "1": { class_type: "CheckpointLoaderSimple", inputs: { ckpt_name: "sdxl.safetensors" } },
        "2": { class_type: "KSampler", inputs: { model: ["1", 0], steps: 20 } },
        "3": { class_type: "KSamplerAdvanced", inputs: { model: ["1", 0], steps: 10 } },
    };
    const res = rewriteUniversalGraph(g, { preset: "fast" });
    assert.equal(res.injectedNodes.length, 1);
    const accelId = res.injectedNodes[0];
    assert.deepEqual(g["2"].inputs.model, [accelId, 0]);
    assert.deepEqual(g["3"].inputs.model, [accelId, 0]);
}

// 4. Respects manual Finback node upstream (no double-patching!)
{
    const g = {
        "1": { class_type: "UNETLoader", inputs: { unet_name: "anima.safetensors" } },
        "2": { class_type: "FinbackExactAttention", inputs: { model: ["1", 0], mode: "exact" } },
        "3": { class_type: "LoraLoaderModelOnly", inputs: { model: ["2", 0] } },
        "4": { class_type: "KSampler", inputs: { model: ["3", 0], steps: 28 } },
    };
    const orig = clone(g);
    const res = rewriteUniversalGraph(g, { preset: "balanced" });
    assert.equal(res.changed, false);
    assert.deepEqual(g, orig);
}

// 5. Custom third-party sampler node (zero hardcoding!)
{
    const g = {
        "1": { class_type: "DiffusersLoader", inputs: {} },
        "2": { class_type: "MyCustomFancySampler", inputs: { model: ["1", 0], steps: 25 } },
    };
    const res = rewriteUniversalGraph(g, { preset: "balanced" });
    assert.equal(res.changed, true);
    assert.equal(res.injectedNodes.length, 1);
    assert.deepEqual(g["2"].inputs.model, [res.injectedNodes[0], 0]);
}

// 6. CreateVideo + SaveVideo safe upgrade (mp4/auto) vs custom codec bypass
{
    const gOk = {
        "1": { class_type: "VAEDecode", inputs: {} },
        "2": { class_type: "CreateVideo", inputs: { images: ["1", 0], fps: 24, codec: "none", color_space: "sRGB" } },
        "3": { class_type: "SaveVideo", inputs: { video: ["2", 0], format: "mp4", "format.codec": "auto" } },
    };
    const rOk = rewriteUniversalGraph(gOk, { preset: "balanced", fast_video: true });
    assert.equal(rOk.upgradedVideos.length, 1);
    assert.equal(gOk["2"].class_type, "FinbackAutoVideo");

    const gCustom = {
        "1": { class_type: "VAEDecode", inputs: {} },
        "2": { class_type: "CreateVideo", inputs: { images: ["1", 0], fps: 24, codec: "vp9" } },
        "3": { class_type: "SaveVideo", inputs: { video: ["2", 0], format: "webm" } },
    };
    const rCustom = rewriteUniversalGraph(gCustom, { preset: "balanced", fast_video: true });
    assert.equal(rCustom.upgradedVideos.length, 0);
    assert.equal(gCustom["2"].class_type, "CreateVideo");
}

// 7. preset="off" does nothing
{
    const g = { "1": { class_type: "KSampler", inputs: { model: ["0", 0] } } };
    const res = rewriteUniversalGraph(g, { preset: "off" });
    assert.equal(res.changed, false);
}

// 8. Non-*Sampler* terminal consumers (FaceDetailer, UltimateSDUpscale, ToBasicPipe) vs ModelSave/Scheduler exclusion
{
    const g = {
        "1": { class_type: "CheckpointLoaderSimple", inputs: { ckpt_name: "juggernaut_xl.safetensors" } },
        "2": { class_type: "AlignYourStepsScheduler", inputs: { model: ["1", 0], steps: 20 } },
        "3": { class_type: "ModelSave", inputs: { model: ["1", 0], filename_prefix: "out" } },
        "4": { class_type: "FaceDetailer", inputs: { model: ["1", 0], steps: 15 } },
        "5": { class_type: "UltimateSDUpscale", inputs: { model: ["1", 0], steps: 20 } },
        "6": { class_type: "ToBasicPipe", inputs: { model: ["1", 0] } },
    };
    const res = rewriteUniversalGraph(g, { preset: "fast" });
    assert.equal(res.changed, true);
    assert.equal(res.injectedNodes.length, 1);
    const aid = res.injectedNodes[0];
    assert.deepEqual(g["4"].inputs.model, [aid, 0]);
    assert.deepEqual(g["5"].inputs.model, [aid, 0]);
    assert.deepEqual(g["6"].inputs.model, [aid, 0]);
    assert.deepEqual(g["2"].inputs.model, ["1", 0], "Schedulers must never be rewritten");
    assert.deepEqual(g["3"].inputs.model, ["1", 0], "ModelSave must never be rewritten");

    // Second pass is strictly idempotent (zero double-injection)
    const res2 = rewriteUniversalGraph(g, { preset: "fast" });
    assert.equal(res2.changed, false);
}

console.log("ALL_JS_UNIVERSAL_TESTS_PASSED");
