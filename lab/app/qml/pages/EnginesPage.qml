import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// Engines: any llama.cpp (or fork) from a GitHub URL or a folder; built here, probed, chosen per model.
Item {
    id: page
    property var app
    property var selected: null
    property string log: ""

    function select(e) {
        selected = e;
        log = page.app.engineLogs[e.id] || "";
        app.api("engines.log", { id: e.id }, t => { if (page.selected && page.selected.id === e.id) page.log = t; });
    }
    Connections {
        target: page.app
        function onEngineLine(id, line) {
            if (page.selected && page.selected.id === id) { page.log = (page.log + line + "\n").slice(-80000); logView.toEnd(); }
        }
        function onEnginesChanged() {
            if (page.selected) page.selected = page.app.engines.find(e => e.id === page.selected.id) || null;
        }
    }
    FolderDialog {
        id: folderDialog
        title: "A llama.cpp folder: a build with llama-server, or the source to build"
        onAccepted: source.text = decodeURIComponent(selectedFolder.toString().replace(/^file:\/\//, ""))
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 18
        spacing: 12

        LLabel { text: "Engines"; kind: "title" }
        LLabel {
            kind: "dim"
            Layout.fillWidth: true
            text: "Any llama.cpp works: the official one, a fork (ik_llama.cpp, a HyperNix build), a branch or a pinned release. "
                  + "Give a GitHub URL (a /tree/<branch> or #<tag> picks the version) and it is cloned and built here, "
                  + "or a folder: a build that has llama-server is used as it is, a source tree is built. "
                  + "Type strife (or strife:/path/to/python) for Strife, HyperNix's own runtime: it runs models no llama.cpp does, such as HyperNix0xV4."
        }

        LCard {
            Layout.fillWidth: true
            ColumnLayout {
                width: parent.width
                spacing: 8
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    LField { id: source; Layout.fillWidth: true; placeholderText: "https://github.com/ggml-org/llama.cpp   or   /path/to/llama.cpp" }
                    LButton { text: "Browse"; onClicked: folderDialog.open() }
                    LButton { text: "Strife"; kind: "ghost"; onClicked: source.text = "strife" }
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    LLabel { kind: "dim"; text: "Backend" }
                    LCombo { id: backend; Layout.preferredWidth: 130; model: ["cpu", "cuda", "vulkan", "metal", "hip", "sycl", "opencl"] }
                    LLabel { kind: "dim"; text: "Name" }
                    LField { id: name; Layout.preferredWidth: 200; placeholderText: "optional" }
                    LField { id: cmakeArgs; Layout.fillWidth: true; placeholderText: "extra CMake options, e.g. -DGGML_CUDA_F16=ON" }
                    LButton {
                        text: "Add engine"
                        kind: "primary"
                        enabled: source.text.trim() !== ""
                        onClicked: page.app.api("engines.add", { source: source.text, backend: backend.currentText, name: name.text,
                                                                 cmake_args: cmakeArgs.text.trim() === "" ? [] : cmakeArgs.text.trim().split(/\s+/) },
                                                e => { source.text = ""; name.text = ""; page.app.refreshEngines(); page.select(e); })
                    }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 12

            LCard {
                Layout.preferredWidth: 460
                Layout.fillHeight: true
                padding: 6
                LList {
                    id: list
                    anchors.fill: parent
                    model: page.app.engines
                    delegate: Rectangle {
                        required property var modelData
                        width: list.width
                        height: 64
                        radius: Theme.radius
                        color: page.selected && page.selected.id === modelData.id ? Theme.selected : em.containsMouse ? Theme.hover : "transparent"
                        MouseArea { id: em; anchors.fill: parent; hoverEnabled: true; onClicked: page.select(modelData) }
                        RowLayout {
                            anchors.fill: parent
                            anchors.margins: 10
                            spacing: 10
                            Rectangle {
                                width: 9; height: 9; radius: 5
                                color: modelData.state === "ready" ? Theme.white : "transparent"
                                border.color: Theme.textDim; border.width: modelData.state === "ready" ? 0 : 1
                            }
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 2
                                RowLayout {
                                    LLabel { text: modelData.name; elide: Text.ElideRight; wrapMode: Text.NoWrap }
                                    LBadge { visible: modelData.default; text: "default"; solid: true }
                                    LBadge { text: modelData.backend }
                                }
                                LLabel { kind: "faint"; text: modelData.source; elide: Text.ElideMiddle; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                                LLabel {
                                    kind: "dim"
                                    text: modelData.state === "ready" ? "ready  ·  " + modelData.version
                                          : modelData.state === "failed" ? "failed: " + modelData.error : modelData.state + "..."
                                    elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true
                                }
                            }
                        }
                        LProgress {
                            anchors.bottom: parent.bottom
                            width: parent.width
                            visible: ["queued", "cloning", "configuring", "building"].indexOf(modelData.state) >= 0
                            busy: true
                        }
                    }
                    LLabel { anchors.centerIn: parent; kind: "dim"; visible: list.count === 0; text: "No engines yet. Add one above." }
                }
            }

            LCard {
                Layout.fillWidth: true
                Layout.fillHeight: true
                ColumnLayout {
                    anchors.fill: parent
                    spacing: 8
                    LLabel { visible: !page.selected; kind: "dim"; text: "Pick an engine to see its build and what it supports." }
                    RowLayout {
                        visible: !!page.selected
                        Layout.fillWidth: true
                        LLabel { text: page.selected ? page.selected.name : ""; kind: "heading"; Layout.fillWidth: true }
                        LButton { text: "Make default"; compact: true; enabled: page.selected && !page.selected.default && page.selected.state === "ready"
                                  onClicked: page.app.api("engines.setDefault", { id: page.selected.id }, r => page.app.engines = r) }
                        LButton { text: "Update"; compact: true; visible: page.selected && page.selected.kind === "git"
                                  onClicked: page.app.api("engines.update", { id: page.selected.id }, () => page.app.refreshEngines()) }
                        LButton { text: "Rebuild"; compact: true; visible: page.selected && !page.selected.prebuilt
                                  onClicked: page.app.api("engines.rebuild", { id: page.selected.id }, () => { page.log = ""; page.app.refreshEngines(); }) }
                        LButton { text: "Stop"; compact: true; visible: page.selected && ["cloning", "configuring", "building"].indexOf(page.selected.state) >= 0
                                  onClicked: page.app.api("engines.cancel", { id: page.selected.id }) }
                        LButton { text: "Remove"; compact: true; kind: "ghost"
                                  onClicked: page.app.api("engines.remove", { id: page.selected.id }, () => { page.selected = null; page.app.refreshEngines(); }) }
                    }
                    Flow {
                        visible: !!page.selected && page.selected.state === "ready"
                        Layout.fillWidth: true
                        spacing: 6
                        Repeater {
                            model: page.selected && page.selected.capabilities
                                   ? ["flash_attn", "jinja", "embeddings", "mmproj", "reranking", "reasoning", "cache_type", "metrics"]
                                     .filter(k => page.selected.capabilities[k]) : []
                            delegate: LBadge { required property string modelData; text: modelData.replace("_", " ") }
                        }
                    }
                    LLabel { visible: !!page.selected; kind: "faint"; text: page.selected ? "llama-server: " + (page.selected.server || "not built yet") : ""; Layout.fillWidth: true; wrapMode: Text.WrapAnywhere }
                    Rectangle {
                        visible: !!page.selected
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        color: Theme.bg
                        radius: Theme.radius
                        border.color: Theme.border
                        ScrollView {
                            id: logView
                            anchors.fill: parent
                            anchors.margins: 8
                            function toEnd() { ScrollBar.vertical.position = 1.0 - ScrollBar.vertical.size; }
                            TextArea {
                                readOnly: true
                                text: page.log === "" ? "(no build output yet)" : page.log
                                color: Theme.textDim
                                font.family: Theme.mono
                                font.pixelSize: Theme.fontSmall
                                wrapMode: TextArea.WrapAnywhere
                                selectByMouse: true
                                background: null
                            }
                        }
                    }
                }
            }
        }
    }
}
