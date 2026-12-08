import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// My Models: every GGUF in the model folders; load, inspect, delete; manage the folders.
Item {
    id: page
    property var app
    property var selected: null
    property var info: null
    property var folders: []

    function refresh() { app.refreshModels(); app.api("models.folders", {}, r => folders = r); }
    Component.onCompleted: refresh()

    FolderDialog {
        id: folderDialog
        title: "Add a folder of models"
        onAccepted: page.app.api("models.addFolder", { path: decodeURIComponent(selectedFolder.toString().replace(/^file:\/\//, "")) },
                                 r => { page.folders = r; page.app.refreshModels(); })
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 18
        spacing: 12

        RowLayout {
            Layout.fillWidth: true
            LLabel { text: "My Models"; kind: "title"; Layout.fillWidth: true }
            LField { id: filter; Layout.preferredWidth: 260; placeholderText: "Filter" }
            LButton { text: "Add folder"; onClicked: folderDialog.open() }
            LButton { text: "Refresh"; kind: "ghost"; onClicked: page.refresh() }
        }
        LLabel {
            kind: "faint"
            text: page.app.models.length + " models, " + Theme.bytes(page.app.models.reduce((a, m) => a + m.bytes, 0))
                  + "  ·  folders: " + page.folders.join(", ")
            elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 12

            LCard {
                Layout.fillWidth: true
                Layout.fillHeight: true
                padding: 6
                ColumnLayout {
                    anchors.fill: parent
                    spacing: 0
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.leftMargin: 10
                        Layout.rightMargin: 10
                        Layout.preferredHeight: 28
                        LLabel { kind: "faint"; text: "Model"; Layout.fillWidth: true }
                        LLabel { kind: "faint"; text: "Arch"; Layout.preferredWidth: 90 }
                        LLabel { kind: "faint"; text: "Params"; Layout.preferredWidth: 60 }
                        LLabel { kind: "faint"; text: "Quant"; Layout.preferredWidth: 80 }
                        LLabel { kind: "faint"; text: "Size"; Layout.preferredWidth: 70 }
                        Item { Layout.preferredWidth: 60 }
                    }
                    LList {
                        id: list
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        model: page.app.models.filter(m => filter.text === "" || (m.name + m.repo).toLowerCase().indexOf(filter.text.toLowerCase()) >= 0)
                        delegate: Rectangle {
                            required property var modelData
                            width: list.width
                            height: 44
                            radius: Theme.radius
                            color: page.selected && page.selected.path === modelData.path ? Theme.selected : mm.containsMouse ? Theme.hover : "transparent"
                            MouseArea {
                                id: mm; anchors.fill: parent; hoverEnabled: true
                                onClicked: { page.selected = modelData; page.info = null; page.app.api("models.info", { path: modelData.path }, r => page.info = r); }
                                onDoubleClicked: page.app.openLoad(modelData)
                            }
                            RowLayout {
                                anchors.fill: parent
                                anchors.leftMargin: 10
                                anchors.rightMargin: 10
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 1
                                    LLabel { text: modelData.name; elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                                    LLabel { kind: "faint"; text: modelData.repo; elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                                }
                                LLabel { kind: "dim"; text: modelData.arch || "?"; Layout.preferredWidth: 90; elide: Text.ElideRight; wrapMode: Text.NoWrap }
                                LLabel { kind: "dim"; text: modelData.parameters ? Theme.count(modelData.parameters) : ""; Layout.preferredWidth: 60 }
                                LLabel { kind: "dim"; text: modelData.quant || "-"; Layout.preferredWidth: 80 }
                                LLabel { kind: "dim"; text: modelData.size; Layout.preferredWidth: 70 }
                                LButton { text: "Load"; compact: true; Layout.preferredWidth: 60; enabled: modelData.kind !== "projector"
                                          onClicked: page.app.openLoad(modelData) }
                            }
                        }
                        LLabel { anchors.centerIn: parent; kind: "dim"; visible: list.count === 0; text: "No models yet. Find one in Discover, or add a folder." }
                    }
                }
            }

            LCard {
                visible: !!page.selected
                Layout.preferredWidth: 340
                Layout.fillHeight: true
                Flickable {
                    anchors.fill: parent
                    contentHeight: infoCol.implicitHeight
                    clip: true
                    ColumnLayout {
                        id: infoCol
                        width: parent.width
                        spacing: 8
                        LLabel { text: page.selected ? page.selected.name : ""; kind: "heading"; Layout.fillWidth: true }
                        LLabel { kind: "faint"; text: page.selected ? page.selected.path : ""; Layout.fillWidth: true; wrapMode: Text.WrapAnywhere }
                        Repeater {
                            model: page.info ? [
                                ["Architecture", page.info.gguf.architecture],
                                ["Parameters", Theme.count(page.info.gguf.parameters)],
                                ["Layers", page.info.gguf.layers],
                                ["Trained context", page.info.gguf.context_length],
                                ["Heads / KV heads", page.info.gguf.heads + " / " + page.info.gguf.kv_heads],
                                ["Vocabulary", page.info.gguf.vocab_size],
                                ["Chat template", page.info.gguf.has_chat_template ? "yes" : "no"],
                                ["Memory at " + page.info.estimate.context, page.info.estimate.total_human],
                                ["Fits", Theme.fitLabel(page.info.estimate.fit)]
                            ] : []
                            delegate: RowLayout {
                                required property var modelData
                                Layout.fillWidth: true
                                LLabel { kind: "dim"; text: modelData[0]; Layout.preferredWidth: 130 }
                                LLabel { text: "" + modelData[1]; Layout.fillWidth: true }
                            }
                        }
                        RowLayout {
                            Layout.topMargin: 8
                            LButton { text: "Load"; kind: "primary"; onClicked: page.app.openLoad(page.selected) }
                            LButton {
                                text: confirm ? "Delete for good" : "Delete"
                                property bool confirm: false
                                onClicked: {
                                    if (!confirm) { confirm = true; return; }
                                    page.app.api("models.delete", { path: page.selected.path }, () => { page.selected = null; page.refresh(); });
                                    confirm = false;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
