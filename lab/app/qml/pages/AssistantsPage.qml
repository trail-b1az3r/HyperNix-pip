import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// Assistants: a name, instructions, a model and the datasets it answers from.
Item {
    id: page
    property var app
    property var editing: null
    property var chosen: []

    function edit(a) {
        editing = a || { name: "", description: "", system_prompt: "", model: "", datasets: [], top_k: 4 };
        name.text = editing.name;
        description.text = editing.description;
        prompt.text = editing.system_prompt;
        topK.value = editing.top_k || 4;
        chosen = (editing.datasets || []).slice();
        var opts = modelPick.options;
        modelPick.currentIndex = Math.max(0, opts.findIndex(o => o.value === editing.model));
    }
    Component.onCompleted: { app.refreshAssistants(); app.refreshDatasets(); }

    RowLayout {
        anchors.fill: parent
        anchors.margins: 18
        spacing: 14

        ColumnLayout {
            Layout.preferredWidth: 340
            Layout.maximumWidth: 340
            Layout.fillWidth: false
            Layout.fillHeight: true
            spacing: 10
            RowLayout {
                Layout.fillWidth: true
                LLabel { text: "Assistants"; kind: "title"; Layout.fillWidth: true }
                LButton { text: "New"; kind: "primary"; onClicked: page.edit(null) }
            }
            LLabel { kind: "dim"; Layout.fillWidth: true
                     text: "An assistant keeps its instructions and model, and answers from its datasets with sources cited." }
            LCard {
                Layout.fillWidth: true
                Layout.fillHeight: true
                padding: 6
                LList {
                    id: list
                    anchors.fill: parent
                    model: page.app.assistants
                    delegate: Rectangle {
                        required property var modelData
                        width: list.width
                        height: 54
                        radius: Theme.radius
                        color: page.editing && page.editing.id === modelData.id ? Theme.selected : am.containsMouse ? Theme.hover : "transparent"
                        MouseArea { id: am; anchors.fill: parent; hoverEnabled: true; onClicked: page.edit(modelData) }
                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 2
                            LLabel { text: modelData.name; elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                            LLabel { kind: "faint"; text: (modelData.description || "no description") + "  ·  " + modelData.datasets.length + " datasets"
                                     elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                        }
                    }
                    LLabel { anchors.centerIn: parent; kind: "dim"; visible: list.count === 0; text: "No assistants yet." }
                }
            }
        }

        LCard {
            Layout.fillWidth: true
            Layout.fillHeight: true
            LLabel { visible: !page.editing; kind: "dim"; text: "Pick an assistant, or make a new one." }
            Flickable {
                visible: !!page.editing
                anchors.fill: parent
                contentHeight: form.implicitHeight
                clip: true
                ColumnLayout {
                    id: form
                    width: parent.width
                    spacing: 10
                    LLabel { text: page.editing && page.editing.id ? "Edit assistant" : "New assistant"; kind: "heading" }
                    LLabel { text: "Name"; kind: "dim" }
                    LField { id: name; Layout.fillWidth: true }
                    LLabel { text: "Description"; kind: "dim" }
                    LField { id: description; Layout.fillWidth: true }
                    LLabel { text: "Instructions"; kind: "dim" }
                    LArea { id: prompt; Layout.fillWidth: true; maxHeight: 260; placeholderText: "What it does, how it answers" }
                    LLabel { text: "Model"; kind: "dim" }
                    LCombo {
                        id: modelPick
                        Layout.fillWidth: true
                        property var options: [{ label: "Any loaded model", value: "" }]
                            .concat(page.app.chatRuntimes.map(r => ({ label: r.alias + "  (loaded)", value: r.alias })))
                            .concat(page.app.models.filter(m => m.kind === "llm").map(m => ({ label: m.name, value: m.path })))
                        model: options
                        textRole: "label"
                    }
                    LLabel { text: "Datasets it answers from"; kind: "dim" }
                    Flow {
                        Layout.fillWidth: true
                        spacing: 6
                        Repeater {
                            model: page.app.datasets
                            delegate: LButton {
                                required property var modelData
                                compact: true
                                text: modelData.name + "  (" + modelData.documents + ")"
                                kind: page.chosen.indexOf(modelData.id) >= 0 ? "primary" : "default"
                                onClicked: {
                                    var c = page.chosen.slice();
                                    var i = c.indexOf(modelData.id);
                                    if (i >= 0) c.splice(i, 1); else c.push(modelData.id);
                                    page.chosen = c;
                                }
                            }
                        }
                        LLabel { visible: page.app.datasets.length === 0; kind: "faint"; text: "No datasets yet: make one in Datasets." }
                    }
                    ParamRow { id: topK; label: "Excerpts per answer"; from: 1; to: 12; step: 1; decimals: 0; value: 4; onMoved: (v) => value = v }
                    RowLayout {
                        Layout.topMargin: 6
                        LButton {
                            text: "Save"
                            kind: "primary"
                            enabled: name.text.trim() !== ""
                            onClicked: {
                                var a = { name: name.text, description: description.text, system_prompt: prompt.text,
                                          model: modelPick.options[modelPick.currentIndex].value, datasets: page.chosen, top_k: Math.round(topK.value) };
                                if (page.editing && page.editing.id) a.id = page.editing.id;
                                page.app.api("assistants.save", a, saved => { page.app.refreshAssistants(); page.editing = saved; page.app.notify("Saved " + saved.name); });
                            }
                        }
                        LButton {
                            text: "Chat with it"
                            enabled: page.editing && !!page.editing.id
                            onClicked: page.app.api("chat.create", { assistant_id: page.editing.id }, () => page.app.go("chat"))
                        }
                        Item { Layout.fillWidth: true }
                        LButton {
                            text: "Delete"; kind: "ghost"
                            visible: page.editing && !!page.editing.id
                            onClicked: page.app.api("assistants.delete", { id: page.editing.id }, () => { page.editing = null; page.app.refreshAssistants(); })
                        }
                    }
                }
            }
        }
    }
}
