import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Basic
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// Load a model: which engine, how much context, how much on the GPU, an optional draft model for
// speculative decoding; with a memory estimate. Settings can be remembered for the model.
Popup {
    id: dlg
    property var app
    property var model: null
    property var info: null
    anchors.centerIn: Overlay.overlay
    width: 560
    height: Math.min(680, (parent ? parent.height : 700) - 60)
    modal: true
    focus: true
    padding: 18
    background: Rectangle { color: Theme.panel; radius: Theme.radius + 2; border.color: Theme.borderStrong }

    function open(m) {
        model = m;
        info = null;
        alias.text = m.name;
        embedding.checked = m.kind === "embedding";
        draft.currentIndex = 0;
        draftMax.value = 0;
        remember.checked = false;
        saved = ({});
        visible = true;
        app.api("models.info", { path: m.path }, r => {
            info = r;
            ctx.value = Math.min(r.gguf.context_length || 4096, 8192);
            gpu.to = Math.max(1, r.gguf.layers || 1);
            gpu.value = gpu.to;
            app.api("models.defaults", { model: m.path }, d => { saved = d || ({}); applySaved(); });
            refreshEstimate();
        });
    }
    // This model's remembered settings, over the defaults just set.
    property var saved: ({})
    function applySaved() {
        var d = saved;
        if (!d || Object.keys(d).length === 0) return;
        remember.checked = true;
        if (d.context) ctx.value = d.context;
        if (d.gpu_layers !== undefined) gpu.value = d.gpu_layers < 0 ? gpu.to : d.gpu_layers;
        if (d.threads !== undefined) threads.value = d.threads;
        if (d.flash_attn) flash.currentIndex = Math.max(0, ["auto", "on", "off"].indexOf(d.flash_attn));
        if (d.cache_type_k) kvType.currentIndex = Math.max(0, ["f16", "q8_0", "q4_0"].indexOf(d.cache_type_k));
        if (d.mmap !== undefined) mmap.checked = d.mmap;
        if (d.mlock !== undefined) mlock.checked = d.mlock;
        if (d.draft) draft.currentIndex = Math.max(0, draft.paths.indexOf(d.draft));
        if (d.draft_max !== undefined) draftMax.value = d.draft_max;
        refreshEstimate();
    }
    readonly property bool strife: engine.ready.length > 0 && engine.ready[engine.currentIndex].kind === "strife"
    function refreshEstimate() {
        if (!model) return;
        app.api("models.info", { path: model.path, context: Math.round(ctx.value) }, r => info = r);
    }
    Timer { id: estimateTimer; interval: 300; onTriggered: dlg.refreshEstimate() }

    Flickable {
        anchors.fill: parent
        contentHeight: col.implicitHeight
        clip: true
        ColumnLayout {
            id: col
            width: parent.width
            spacing: 12

            LLabel { text: dlg.model ? dlg.model.name : ""; kind: "title"; Layout.fillWidth: true }
            Flow {
                Layout.fillWidth: true
                spacing: 6
                LBadge { text: dlg.model ? (dlg.model.arch || "?") : "" }
                LBadge { text: dlg.model ? (dlg.model.quant || "GGUF") : "" }
                LBadge { text: dlg.model ? dlg.model.size : "" }
                LBadge { visible: !!dlg.info; text: dlg.info ? Theme.count(dlg.info.gguf.parameters) + " params" : "" }
                LBadge { visible: !!dlg.info; text: dlg.info ? (dlg.info.gguf.layers + " layers") : "" }
                LBadge { visible: !!dlg.info; text: dlg.info ? ("trained to " + dlg.info.gguf.context_length + " tokens") : "" }
            }

            LCard {
                Layout.fillWidth: true
                ColumnLayout {
                    width: parent.width
                    spacing: 4
                    LLabel { text: "Estimated memory"; kind: "dim" }
                    LLabel {
                        kind: "heading"
                        text: dlg.info ? dlg.info.estimate.total_human + "  ·  " + Theme.fitLabel(dlg.info.estimate.fit) : "Reading the model..."
                    }
                    LLabel {
                        kind: "faint"
                        visible: !!dlg.info
                        text: dlg.info ? "weights " + Theme.bytes(dlg.info.estimate.weights) + " + context cache "
                                         + Theme.bytes(dlg.info.estimate.kv_cache) + " at " + dlg.info.estimate.context + " tokens" : ""
                    }
                }
            }

            LLabel { text: "Engine"; kind: "dim" }
            LCombo {
                id: engine
                Layout.fillWidth: true
                property var ready: dlg.app ? dlg.app.engines.filter(e => e.state === "ready") : []
                model: ready.length ? ready.map(e => e.name + "  " + e.version + (e.default ? "  (default)" : "")) : ["No engine ready: add one in Engines"]
                // HyperNix0xV4 needs Strife or the HyperNix llama.cpp fork; stock llama.cpp cannot load it.
                currentIndex: {
                    var arch = dlg.model ? (dlg.model.arch || "") : "";
                    var strifeAt = ready.findIndex(e => e.kind === "strife");
                    if (arch.indexOf("hnx0xv4") === 0 && strifeAt >= 0) return strifeAt;
                    return Math.max(0, ready.findIndex(e => e.default));
                }
            }

            ParamRow {
                id: ctxRow
                label: "Context length"
                from: 512; to: dlg.info ? Math.max(512, dlg.info.gguf.context_length || 4096) : 32768; step: 256; decimals: 0; suffix: " tokens"
                value: ctx.value
                onMoved: (v) => { ctx.value = v; estimateTimer.restart(); }
                QtObject { id: ctx; property real value: 4096 }
            }
            LLabel {
                visible: dlg.strife
                Layout.fillWidth: true
                kind: "faint"
                wrapMode: Text.WordWrap
                text: "Strife runs every layer on the CPU and has no draft models, flash attention or KV cache types: those settings are not used."
            }
            ParamRow {
                visible: !dlg.strife
                label: "GPU offload"
                hint: gpu.value >= gpu.to ? "Every layer on the GPU (if there is one)" : gpu.value === 0 ? "CPU only" : "Later layers in system memory"
                from: 0; to: gpu.to; step: 1; decimals: 0; suffix: " / " + gpu.to + " layers"
                value: gpu.value
                onMoved: (v) => gpu.value = v
                QtObject { id: gpu; property real value: 999; property real to: 32 }
            }
            ParamRow {
                label: "CPU threads"
                hint: "0 lets the engine decide"
                from: 0; to: dlg.app && dlg.app.hardware.threads ? dlg.app.hardware.threads : 16; step: 1; decimals: 0
                value: threads.value
                onMoved: (v) => threads.value = v
                QtObject { id: threads; property real value: 0 }
            }
            RowLayout {
                visible: !dlg.strife
                Layout.fillWidth: true
                LLabel { text: "Flash attention"; Layout.fillWidth: true }
                LCombo { id: flash; Layout.preferredWidth: 120; model: ["auto", "on", "off"] }
            }
            RowLayout {
                visible: !dlg.strife
                Layout.fillWidth: true
                LLabel { text: "KV cache type"; Layout.fillWidth: true }
                LCombo { id: kvType; Layout.preferredWidth: 120; model: ["f16", "q8_0", "q4_0"] }
            }
            LSwitch { id: mmap; text: "Memory-map the file"; checked: true }
            LSwitch { id: mlock; text: "Keep the model in memory (mlock)" }
            LSwitch { id: embedding; text: "Embeddings model (for datasets)"; visible: !dlg.strife }

            LLabel { text: "Speculative decoding"; kind: "dim"; visible: !dlg.strife && !embedding.checked }
            LLabel {
                visible: !dlg.strife && !embedding.checked
                Layout.fillWidth: true
                kind: "faint"
                wrapMode: Text.WordWrap
                text: "A small model with the same vocabulary drafts tokens the main model checks in one pass. The answer is the same; it can come faster."
            }
            LCombo {
                id: draft
                visible: !dlg.strife && !embedding.checked
                Layout.fillWidth: true
                property var choices: dlg.app && dlg.model
                    ? dlg.app.models.filter(m => m.path !== dlg.model.path && m.kind !== "embedding" && m.kind !== "projector") : []
                property var paths: [""].concat(choices.map(m => m.path))
                model: ["No draft model"].concat(choices.map(m => m.name + "  " + (m.quant || "") + "  " + m.size))
            }
            ParamRow {
                visible: !dlg.strife && !embedding.checked && draft.currentIndex > 0
                label: "Draft tokens per step"
                hint: "0 lets the engine decide"
                from: 0; to: 32; step: 1; decimals: 0
                value: draftMax.value
                onMoved: (v) => draftMax.value = v
                QtObject { id: draftMax; property real value: 0 }
            }
            LSwitch { id: remember; text: "Remember these settings for this model" }
            LLabel { text: "Identifier"; kind: "dim" }
            LField { id: alias; Layout.fillWidth: true; placeholderText: "The name the API and chats use" }

            RowLayout {
                Layout.alignment: Qt.AlignRight
                Layout.topMargin: 6
                LButton { text: "Cancel"; kind: "ghost"; onClicked: dlg.close() }
                LButton {
                    text: "Load model"
                    kind: "primary"
                    enabled: engine.ready.length > 0
                    onClicked: {
                        var e = engine.ready[engine.currentIndex];
                        var params = { context: Math.round(ctx.value), gpu_layers: gpu.value >= gpu.to ? -1 : Math.round(gpu.value),
                                       threads: Math.round(threads.value), flash_attn: flash.currentText, mmap: mmap.checked,
                                       mlock: mlock.checked, embedding: embedding.checked, pooling: embedding.checked ? "mean" : "" };
                        if (kvType.currentText !== "f16") { params.cache_type_k = kvType.currentText; params.cache_type_v = kvType.currentText; }
                        if (!dlg.strife && !embedding.checked && draft.currentIndex > 0) {
                            params.draft = draft.paths[draft.currentIndex];
                            params.draft_max = Math.round(draftMax.value);
                        }
                        if (dlg.strife) { delete params.embedding; delete params.pooling; }
                        var saveIt = Object.assign({}, params);
                        delete saveIt.embedding; delete saveIt.pooling;
                        dlg.app.api("models.setDefaults", { model: dlg.model.path, params: remember.checked ? saveIt : null }, () => {});
                        dlg.app.api("runtime.load", { model: dlg.model.path, engine: e.id, alias: alias.text, params: params }, r => {
                            dlg.app.notify("Loading " + r.alias);
                            dlg.app.refreshRuntimes();
                        });
                        dlg.close();
                    }
                }
            }
        }
    }
}
