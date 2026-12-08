import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// Datasets: documents for assistants to answer from, chunked and embedded here.
Item {
    id: page
    property var app
    property var current: null
    property var documents: []
    property var hits: []

    function select(d) {
        current = d;
        hits = [];
        app.api("datasets.documents", { dataset: d.id }, r => documents = r);
    }
    function addPaths(paths) {
        app.api("datasets.ingest", { dataset: current.id, paths: paths }, () => select(current));
    }
    Component.onCompleted: app.refreshDatasets()
    Connections {
        target: page.app
        function onIngestProgress(e) { if (page.current && e.dataset === page.current.id) page.app.api("datasets.documents", { dataset: e.dataset }, r => page.documents = r); }
    }
    FileDialog {
        id: fileDialog
        fileMode: FileDialog.OpenFiles
        title: "Add documents"
        onAccepted: page.addPaths(selectedFiles.map(u => decodeURIComponent(u.toString().replace(/^file:\/\//, ""))))
    }
    FolderDialog {
        id: folderDialog
        title: "Add a folder of documents"
        onAccepted: page.addPaths([decodeURIComponent(selectedFolder.toString().replace(/^file:\/\//, ""))])
    }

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
            LLabel { text: "Datasets"; kind: "title" }
            LCard {
                Layout.fillWidth: true
                ColumnLayout {
                    width: parent.width
                    spacing: 8
                    LField { id: newName; Layout.fillWidth: true; placeholderText: "New dataset name" }
                    LCombo {
                        id: embedPick
                        Layout.fillWidth: true
                        property var options: [{ label: "Keyword search (no embedding model)", value: "" }]
                            .concat(page.app.models.filter(m => m.kind !== "projector").map(m => ({ label: "Embed with " + m.name, value: m.path })))
                        model: options
                        textRole: "label"
                    }
                    LButton {
                        text: "Create dataset"; kind: "primary"; Layout.fillWidth: true
                        enabled: newName.text.trim() !== ""
                        onClicked: page.app.api("datasets.create", { name: newName.text, embed_model: embedPick.options[embedPick.currentIndex].value },
                                                d => { newName.text = ""; page.app.refreshDatasets(); page.select(d); })
                    }
                }
            }
            LCard {
                Layout.fillWidth: true
                Layout.fillHeight: true
                padding: 6
                LList {
                    id: list
                    anchors.fill: parent
                    model: page.app.datasets
                    delegate: Rectangle {
                        required property var modelData
                        width: list.width
                        height: 52
                        radius: Theme.radius
                        color: page.current && page.current.id === modelData.id ? Theme.selected : dm.containsMouse ? Theme.hover : "transparent"
                        MouseArea { id: dm; anchors.fill: parent; hoverEnabled: true; onClicked: page.select(modelData) }
                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 2
                            LLabel { text: modelData.name; elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                            LLabel { kind: "faint"; text: modelData.documents + " documents  ·  " + modelData.chunks + " chunks  ·  "
                                     + (modelData.embed_model ? "embeddings" : "keywords"); Layout.fillWidth: true; elide: Text.ElideRight; wrapMode: Text.NoWrap }
                        }
                    }
                    LLabel { anchors.centerIn: parent; kind: "dim"; visible: list.count === 0; text: "No datasets yet." }
                }
            }
        }

        LCard {
            Layout.fillWidth: true
            Layout.fillHeight: true
            LLabel { visible: !page.current; kind: "dim"; text: "Pick a dataset, or make one." }
            ColumnLayout {
                visible: !!page.current
                anchors.fill: parent
                spacing: 10
                RowLayout {
                    Layout.fillWidth: true
                    LLabel { text: page.current ? page.current.name : ""; kind: "heading"; Layout.fillWidth: true }
                    LButton { text: "Add files"; onClicked: fileDialog.open() }
                    LButton { text: "Add folder"; onClicked: folderDialog.open() }
                    LButton { text: "Delete"; kind: "ghost"
                              onClicked: page.app.api("datasets.delete", { id: page.current.id }, () => { page.current = null; page.app.refreshDatasets(); }) }
                }
                RowLayout {
                    Layout.fillWidth: true
                    LField { id: pathField; Layout.fillWidth: true; placeholderText: "or type a file or folder path"; onAccepted: addPath.clicked() }
                    LButton { id: addPath; text: "Add"; compact: true; enabled: pathField.text.trim() !== ""
                              onClicked: { page.addPaths([pathField.text.trim()]); pathField.text = ""; } }
                }
                LList {
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.min(260, Math.max(60, page.documents.length * 34))
                    model: page.documents
                    delegate: RowLayout {
                        required property var modelData
                        width: ListView.view.width
                        height: 32
                        LLabel { text: modelData.name; Layout.fillWidth: true; elide: Text.ElideMiddle; wrapMode: Text.NoWrap }
                        LLabel { kind: "faint"; text: Theme.bytes(modelData.bytes) }
                        LLabel { kind: "dim"; text: modelData.status === "ready" ? modelData.chunks + " chunks" : modelData.status + (modelData.error ? ": " + modelData.error : "")
                                 Layout.preferredWidth: 220; elide: Text.ElideRight; wrapMode: Text.NoWrap }
                        LButton { text: "Remove"; compact: true; kind: "ghost"
                                  onClicked: page.app.api("datasets.removeDocument", { id: modelData.id }, () => page.select(page.current)) }
                    }
                    LLabel { anchors.centerIn: parent; kind: "dim"; visible: page.documents.length === 0; text: "No documents yet." }
                }
                Rectangle { Layout.fillWidth: true; height: 1; color: Theme.border }
                LLabel { text: "Try a search"; kind: "heading" }
                RowLayout {
                    Layout.fillWidth: true
                    LField { id: q; Layout.fillWidth: true; placeholderText: "What would someone ask?"; onAccepted: go.clicked() }
                    LButton { id: go; text: "Search"; enabled: q.text.trim() !== ""
                              onClicked: page.app.api("datasets.search", { datasets: [page.current.id], query: q.text, k: 5 }, r => page.hits = r) }
                }
                LList {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8
                    model: page.hits
                    delegate: Rectangle {
                        required property var modelData
                        width: ListView.view.width
                        height: hitCol.implicitHeight + 16
                        radius: Theme.radius
                        color: Theme.raised
                        ColumnLayout {
                            id: hitCol
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 4
                            LLabel { kind: "dim"; text: modelData.name + "  ·  score " + modelData.score.toFixed(3) }
                            LLabel { text: modelData.text; Layout.fillWidth: true; maximumLineCount: 5; elide: Text.ElideRight }
                        }
                    }
                }
            }
        }
    }
}
