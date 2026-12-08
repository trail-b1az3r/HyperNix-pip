import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// Discover: search the Hugging Face hub for GGUF models, see what fits, download.
Item {
    id: page
    property var app
    property var results: []
    property var repo: null
    property var files: null
    property string readme: ""
    property bool searching: false

    function search() {
        searching = true;
        app.api("hub.search", { query: query.text, sort: sort.currentText.toLowerCase() }, r => { results = r; searching = false; },
                e => { searching = false; app.notify(e); });
    }
    function pick(r) {
        repo = r;
        files = null;
        readme = "";
        app.api("hub.files", { repo: r.repo }, f => files = f);
        app.api("hub.readme", { repo: r.repo }, d => readme = d.markdown.replace(/^---[\s\S]*?---\s*/, ""));
    }
    Component.onCompleted: search()

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 18
        spacing: 12

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            LField { id: query; Layout.fillWidth: true; placeholderText: "Search models on Hugging Face (GGUF)"; onAccepted: page.search() }
            LCombo { id: sort; Layout.preferredWidth: 140; model: ["Downloads", "Likes", "Trending", "Recent"]; onActivated: page.search() }
            LButton { text: "Search"; kind: "primary"; onClicked: page.search() }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 12

            LCard {
                Layout.preferredWidth: 380
                Layout.fillHeight: true
                padding: 6
                LList {
                    id: resultList
                    anchors.fill: parent
                    model: page.results
                    delegate: Rectangle {
                        required property var modelData
                        width: resultList.width
                        height: 54
                        radius: Theme.radius
                        color: page.repo && page.repo.repo === modelData.repo ? Theme.selected : m.containsMouse ? Theme.hover : "transparent"
                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 2
                            LLabel { text: modelData.name; elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                            LLabel {
                                kind: "faint"
                                text: modelData.author + "  ·  " + Theme.count(modelData.downloads) + " downloads  ·  " + Theme.count(modelData.likes) + " likes"
                                      + (modelData.gated ? "  ·  gated" : "")
                                elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true
                            }
                        }
                        MouseArea { id: m; anchors.fill: parent; hoverEnabled: true; onClicked: page.pick(modelData) }
                    }
                    LLabel { anchors.centerIn: parent; kind: "dim"; visible: resultList.count === 0; text: page.searching ? "Searching..." : "Nothing found." }
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 12

                LLabel { visible: !page.repo; text: "Pick a model to see its files."; kind: "dim" }
                LLabel { visible: !!page.repo; text: page.repo ? page.repo.repo : ""; kind: "title" }

                LCard {
                    visible: !!page.repo
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.min(320, fileList.contentHeight + 24)
                    padding: 6
                    LList {
                        id: fileList
                        anchors.fill: parent
                        model: page.files ? page.files.models : []
                        delegate: Rectangle {
                            required property var modelData
                            width: fileList.width
                            height: 44
                            radius: Theme.radius
                            color: fm.containsMouse ? Theme.hover : "transparent"
                            MouseArea { id: fm; anchors.fill: parent; hoverEnabled: true }
                            RowLayout {
                                anchors.fill: parent
                                anchors.leftMargin: 10
                                anchors.rightMargin: 8
                                spacing: 8
                                LLabel { text: modelData.name; elide: Text.ElideMiddle; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                                LBadge { text: modelData.quant || "GGUF"; solid: true }
                                LBadge { visible: modelData.shards > 0; text: modelData.shards + " parts" }
                                LLabel { kind: "dim"; text: modelData.size; Layout.preferredWidth: 70; horizontalAlignment: Text.AlignRight }
                                LLabel { kind: "faint"; text: Theme.fitLabel(modelData.fit); Layout.preferredWidth: 130 }
                                LButton {
                                    text: "Download"; compact: true
                                    onClicked: page.app.api("downloads.start", { repo: page.repo.repo, files: modelData.files, bytes: modelData.bytes },
                                                            d => page.app.notify("Downloading " + modelData.name))
                                }
                            }
                        }
                        LLabel { anchors.centerIn: parent; kind: "dim"; visible: fileList.count === 0; text: page.files ? "No GGUF files in this repo." : "Listing files..." }
                    }
                }

                LCard {
                    visible: page.readme !== ""
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    padding: 12
                    Flickable {
                        anchors.fill: parent
                        contentHeight: readmeText.implicitHeight
                        clip: true
                        TextEdit {
                            id: readmeText
                            width: parent.width
                            readOnly: true
                            selectByMouse: true
                            wrapMode: TextEdit.Wrap
                            textFormat: TextEdit.RichText
                            color: Theme.text
                            font.pixelSize: Theme.fontBody
                            text: page.readme === "" ? "" : page.app.markdownOf(page.readme.slice(0, 20000))
                            onLinkActivated: (l) => Qt.openUrlExternally(l)
                        }
                    }
                }
                Item { Layout.fillHeight: true; visible: page.readme === "" }
            }
        }

        // Downloads
        LCard {
            visible: page.app.downloads.length > 0
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(200, 44 + page.app.downloads.length * 40)
            padding: 10
            ColumnLayout {
                anchors.fill: parent
                spacing: 6
                RowLayout {
                    Layout.fillWidth: true
                    LLabel { text: "Downloads"; kind: "heading"; Layout.fillWidth: true }
                    LButton { text: "Clear finished"; kind: "ghost"; compact: true; onClicked: page.app.api("downloads.clear", {}, r => page.app.downloads = r) }
                }
                LList {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    model: page.app.downloads
                    delegate: RowLayout {
                        required property var modelData
                        width: ListView.view.width
                        height: 36
                        spacing: 10
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            RowLayout {
                                Layout.fillWidth: true
                                LLabel { text: modelData.files[0].split("/").pop(); elide: Text.ElideMiddle; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                                LLabel {
                                    kind: "faint"
                                    text: modelData.state === "downloading"
                                          ? Theme.bytes(modelData.done) + " / " + Theme.bytes(modelData.total) + "  ·  " + Theme.bytes(modelData.speed) + "/s"
                                          : modelData.state + (modelData.error ? ": " + modelData.error : "")
                                }
                            }
                            LProgress { Layout.fillWidth: true; value: modelData.total ? modelData.done / modelData.total : 0
                                        busy: modelData.state === "downloading" && !modelData.total }
                        }
                        LButton {
                            visible: modelData.state === "downloading" || modelData.state === "queued"
                            text: "Cancel"; compact: true; kind: "ghost"
                            onClicked: page.app.api("downloads.cancel", { id: modelData.id })
                        }
                    }
                }
            }
        }
    }
}
