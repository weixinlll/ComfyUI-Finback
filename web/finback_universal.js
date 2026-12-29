import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { rewriteUniversalGraph } from "./lib/rewriter.js";

const STORAGE_KEY = "finback.universal.preset.v21";
const MODES = [
    { id: "balanced", label: "⚡ Finback · 均衡", bg: "#0d5c8c", tip: "已开启一键自动加速（默认推荐：任意模型直接点运行即加速）\n点击切换：极速 → 无损 → 关" },
    { id: "fast", label: "⚡ Finback · 极速", bg: "#9c4b14", tip: "极速全开（非相邻子网格精简 + TaBS 切线跳块 + Vel-Ridge 速度场引导 + 最快注意力核，提速约 1.5x–2.5x+）\n点击切换：无损 → 关 → 均衡" },
    { id: "exact", label: "⚡ Finback · 无损", bg: "#0f6b56", tip: "严格 0-bit 逐像素无损加速 + 影子哨兵\n点击切换：关 → 均衡 → 极速" },
    { id: "off", label: "Finback · 关", bg: "#29313b", tip: "已关闭加速（原生运行）\n点击一键开启加速" },
];

function loadSavedMode() {
    try {
        const val = window.localStorage?.getItem(STORAGE_KEY);
        if (MODES.some((m) => m.id === val)) return val;
    } catch (_) {}
    // Default ON ("balanced") right after install: user downloads & installs -> clicks Run -> immediately accelerated!
    return "balanced";
}

function saveMode(modeId) {
    try {
        window.localStorage?.setItem(STORAGE_KEY, modeId);
    } catch (_) {}
    syncServerPreset(modeId);
}

function syncServerPreset(modeId) {
    try {
        if (typeof api?.fetchApi === "function") {
            api.fetchApi("/finback/preset", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ preset: modeId }),
            }).catch(() => {});
        }
    } catch (_) {}
}

function getSettingBool(id, fallback) {
    try {
        const v = app.ui?.settings?.getSettingValue(id);
        return typeof v === "boolean" ? v : fallback;
    } catch (_) {
        return fallback;
    }
}

function hasBackendNode(nodeName) {
    try {
        if (window.LiteGraph?.registered_node_types?.[nodeName]) return true;
    } catch (_) {}
    return false;
}

app.registerExtension({
    name: "Finback.Universal",
    settings: [
        {
            id: "Finback.Universal.FastVideo",
            name: "Finback：可用时自动将默认 MP4 视频输出升级为快速编码",
            type: "boolean",
            defaultValue: true,
        },
    ],
    setup() {
        if (document.getElementById("finback-universal-toggle")) return;

        let modeIndex = Math.max(0, MODES.findIndex((m) => m.id === loadSavedMode()));
        const button = document.createElement("button");
        button.id = "finback-universal-toggle";
        button.type = "button";
        button.style.cssText = [
            "position:fixed",
            "right:min(256px,30vw)",
            "bottom:16px",
            "z-index:99999",
            "padding:7px 14px",
            "border:1px solid rgba(255,255,255,0.32)",
            "border-radius:999px",
            "font:600 13px system-ui,-apple-system,sans-serif",
            "color:#ffffff",
            "cursor:pointer",
            "box-shadow:0 4px 12px rgba(0,0,0,0.32)",
            "transition:background 140ms ease,transform 100ms ease",
        ].join(";");

        let lastTelemetry = "";

        function renderButton() {
            const mode = MODES[modeIndex];
            button.setAttribute("aria-pressed", String(mode.id !== "off"));
            button.textContent = mode.label;
            button.style.background = mode.bg;
            button.title = lastTelemetry ? `${mode.tip}\n\n最近运行：${lastTelemetry}` : mode.tip;
        }

        button.onclick = () => {
            modeIndex = (modeIndex + 1) % MODES.length;
            saveMode(MODES[modeIndex].id);
            renderButton();
        };
        renderButton();
        syncServerPreset(MODES[modeIndex].id);
        document.body.append(button);

        api.addEventListener("finback.universal.status", ({ detail }) => {
            if (detail?.status) {
                lastTelemetry = detail.hardware ? `${detail.status}\n${detail.hardware}` : detail.status;
                renderButton();
            }
        });
        api.addEventListener("executed", ({ detail }) => {
            const msg = detail?.output?.finback_universal?.[0];
            if (msg) {
                lastTelemetry = msg;
                renderButton();
            }
        });

        // Intercept standard Run / Queue Prompt on a deep clone without ever dirtying canvas or PNG workflow metadata
        const origQueuePrompt = api.queuePrompt;
        api.queuePrompt = function (number, payload, options) {
            const mode = MODES[modeIndex];
            if (payload && typeof payload === "object") {
                payload = {
                    ...payload,
                    extra_data: {
                        ...(payload.extra_data || {}),
                        finback_preset: mode.id,
                    },
                };
            }
            const rawGraph = payload?.output || payload?.prompt;
            if (mode.id !== "off" && rawGraph && typeof rawGraph === "object") {
                try {
                    const graph = structuredClone(rawGraph);
                    const allowVideo = getSettingBool("Finback.Universal.FastVideo", true) && hasBackendNode("FinbackAutoVideo");
                    const result = rewriteUniversalGraph(graph, {
                        preset: mode.id,
                        fast_video: allowVideo,
                    });
                    if (result.changed) {
                        payload = payload?.output
                            ? { ...payload, output: graph }
                            : { ...payload, prompt: graph };
                        lastTelemetry = `已自动加速 ${result.summary}`;
                        renderButton();
                    }
                } catch (err) {
                    console.warn("[Finback] Graph rewrite skipped, falling back to backend hook:", err);
                }
            }
            return origQueuePrompt.call(this, number, payload, options);
        };
    },
});
