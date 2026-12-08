import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Basic
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// Load a model: which engine, how much context, how much on the GPU; with a memory estimate.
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
        visible = true;
        app.api("models.info", { path: m.path }, r => {
            info = r;
            ctx.value = Math.min(r.gguf.context_length || 4096, 8192);
            gpu.to = Math.max(1, r.gguf.layers || 1);
            gpu.value = gpu.to;
            refreshEstimate();
        });
    }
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
                currentIndex: Math.max(0, ready.findIndex(e => e.default))
            }

            ParamRow {
                id: ctxRow
                label: "Context length"
                from: 512; to: dlg.info ? Math.max(512, dlg.info.gguf.context_length || 4096) : 32768; step: 256; decimals: 0; suffix: " tokens"
                value: ctx.value
                onMoved: (v) => { ctx.value = v; estimateTimer.restart(); }
                QtObject { id: ctx; property real value: 4096 }
            }
            ParamRow {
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
                Layout.fillWidth: true
                LLabel { text: "Flash attention"; Layout.fillWidth: true }
                LCombo { id: flash; Layout.preferredWidth: 120; model: ["auto", "on", "off"] }
            }
            RowLayout {
                Layout.fillWidth: true
                LLabel { text: "KV cache type"; Layout.fillWidth: true }
                LCombo { id: kvType; Layout.preferredWidth: 120; model: ["f16", "q8_0", "q4_0"] }
            }
            LSwitch { id: mmap; text: "Memory-map the file"; checked: true }
            LSwitch { id: mlock; text: "Keep the model in memory (mlock)" }
            LSwitch { id: embedding; text: "Embeddings model (for datasets)" }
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
