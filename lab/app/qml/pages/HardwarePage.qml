import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// What this machine has, and what that means for the models it can run.
Item {
    id: page
    property var app
    readonly property var hw: app.hardware || ({})

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 18
        spacing: 14
        RowLayout {
            Layout.fillWidth: true
            LLabel { text: "Hardware"; kind: "title"; Layout.fillWidth: true }
            LButton { text: "Refresh"; kind: "ghost"; onClicked: page.app.api("hardware.info", {}, r => page.app.hardware = r) }
        }
        GridLayout {
            Layout.fillWidth: true
            columns: 3
            columnSpacing: 14
            rowSpacing: 14
            LCard {
                Layout.fillWidth: true
                Layout.fillHeight: true
                ColumnLayout {
                    width: parent.width
                    spacing: 4
                    LLabel { text: "Processor"; kind: "dim" }
                    LLabel { text: page.hw.cpu || "unknown"; kind: "heading"; Layout.fillWidth: true }
                    LLabel { text: (page.hw.cores || 0) + " cores, " + (page.hw.threads || 0) + " threads"; kind: "dim" }
                    LLabel { text: (page.hw.cpu_features || []).join("  ") || "no vector extensions found"; kind: "faint"; Layout.fillWidth: true }
                }
            }
            LCard {
                Layout.fillWidth: true
                Layout.fillHeight: true
                ColumnLayout {
                    width: parent.width
                    spacing: 6
                    LLabel { text: "Memory"; kind: "dim" }
                    LLabel { text: Theme.bytes(page.hw.ram_total || 0); kind: "heading" }
                    LProgress { Layout.fillWidth: true; value: page.hw.ram_total ? 1 - page.hw.ram_available / page.hw.ram_total : 0 }
                    LLabel { text: Theme.bytes(page.hw.ram_available || 0) + " available"; kind: "dim" }
                }
            }
            LCard {
                Layout.fillWidth: true
                Layout.fillHeight: true
                ColumnLayout {
                    width: parent.width
                    spacing: 4
                    LLabel { text: "System"; kind: "dim" }
                    LLabel { text: page.hw.os || ""; kind: "heading"; Layout.fillWidth: true }
                    LLabel { text: "Engines ready: " + page.app.engines.filter(e => e.state === "ready").length; kind: "dim" }
                }
            }
        }
        LLabel { text: "Graphics"; kind: "heading" }
        Repeater {
            model: page.hw.gpus || []
            delegate: LCard {
                required property var modelData
                Layout.fillWidth: true
                RowLayout {
                    width: parent.width
                    LLabel { text: modelData.name; kind: "heading"; Layout.fillWidth: true }
                    LBadge { text: modelData.vendor }
                    LLabel { kind: "dim"; text: Theme.bytes(modelData.vram_free) + " free of " + Theme.bytes(modelData.vram_total) }
                }
            }
        }
        LLabel {
            visible: !page.hw.gpus || page.hw.gpus.length === 0
            kind: "dim"
            Layout.fillWidth: true
            text: "No GPU found (NVIDIA through nvidia-smi, AMD through the kernel driver). Models run on the CPU; "
                  + "build an engine with the CUDA, Vulkan, Metal or HIP backend to use a GPU."
        }
        Item { Layout.fillHeight: true }
    }
}
