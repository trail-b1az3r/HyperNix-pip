import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// Developer: the local OpenAI-compatible server, API keys, the request log, loaded models and their logs.
Item {
    id: page
    property var app
    property var keys: []
    property var usage: []
    property string newKey: ""
    property var logRuntime: null
    property string runtimeLog: ""

    function refresh() {
        app.refreshGateway();
        app.api("keys.list", {}, r => keys = r);
        app.api("gateway.usage", {}, r => usage = r);
        app.api("gateway.log", { limit: 200 }, r => page.app.requests = r);
    }
    Component.onCompleted: refresh()
    Connections {
        target: page.app
        function onRuntimeLine(id, line) {
            if (page.logRuntime && page.logRuntime.id === id) page.runtimeLog = (page.runtimeLog + line + "\n").slice(-60000);
        }
    }
    TextEdit { id: clip; visible: false }
    function copy(t) { clip.text = t; clip.selectAll(); clip.copy(); app.notify("Copied"); }

    ScrollView {
        anchors.fill: parent
        contentWidth: availableWidth
        ColumnLayout {
            width: parent.width - 36
            x: 18
            y: 18
            spacing: 14

            LLabel { text: "Developer"; kind: "title" }

            LCard {
                Layout.fillWidth: true
                ColumnLayout {
                    width: parent.width
                    spacing: 10
                    RowLayout {
                        Layout.fillWidth: true
                        LLabel { text: "Local API server"; kind: "heading"; Layout.fillWidth: true }
                        LLabel { kind: "dim"; text: page.app.gateway.running ? "running at " + page.app.gateway.url : "stopped" }
                        LButton {
                            text: page.app.gateway.running ? "Stop" : "Start"
                            kind: page.app.gateway.running ? "default" : "primary"
                            onClicked: {
                                if (page.app.gateway.running) page.app.api("gateway.stop", {}, r => page.app.gateway = r);
                                else page.app.api("gateway.start", { host: host.currentText, port: parseInt(port.text) || 4848,
                                                                     cors: cors.checked, require_key: requireKey.checked },
                                                  r => page.app.gateway = r);
                            }
                        }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10
                        LLabel { kind: "dim"; text: "Listen on" }
                        LCombo { id: host; Layout.preferredWidth: 150; model: ["127.0.0.1", "0.0.0.0"]
                                 currentIndex: (page.app.settings.gateway || {}).host === "0.0.0.0" ? 1 : 0 }
                        LLabel { kind: "dim"; text: "Port" }
                        LField { id: port; Layout.preferredWidth: 90; text: "" + ((page.app.settings.gateway || {}).port || 4848) }
                        LSwitch { id: cors; text: "CORS"; checked: !!(page.app.settings.gateway || {}).cors }
                        LSwitch { id: requireKey; text: "Require an API key"; checked: !!(page.app.settings.gateway || {}).require_key }
                        LSwitch {
                            text: "Load models on request"
                            checked: page.app.settings.jit_load !== false
                            onToggled: page.app.settings = page.app.sync("settings.set", { jit_load: checked })
                        }
                        Item { Layout.fillWidth: true }
                    }
                    LLabel { kind: "faint"; visible: host.currentIndex === 1; Layout.fillWidth: true
                             text: "0.0.0.0 serves every network this machine is on: turn on \"Require an API key\" first." }
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: example.implicitHeight + 20
                        color: Theme.bg
                        radius: Theme.radius
                        border.color: Theme.border
                        Text {
                            id: example
                            anchors.fill: parent
                            anchors.margins: 10
                            color: Theme.textDim
                            font.family: Theme.mono
                            font.pixelSize: Theme.fontSmall + 1
                            wrapMode: Text.WrapAnywhere
                            text: "curl http://" + host.currentText.replace("0.0.0.0", "127.0.0.1") + ":" + port.text + "/v1/chat/completions \\\n"
                                  + (requireKey.checked ? "  -H \"Authorization: Bearer $HNX_API_KEY\" \\\n" : "")
                                  + "  -H \"Content-Type: application/json\" \\\n"
                                  + "  -d '{\"model\": \"" + (page.app.chatRuntimes.length ? page.app.chatRuntimes[0].alias : "MODEL") + "\", "
                                  + "\"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}], \"stream\": true}'"
                        }
                        Text {
                            anchors.right: parent.right; anchors.top: parent.top; anchors.margins: 8
                            text: "copy"; color: cm.containsMouse ? Theme.white : Theme.textFaint; font.pixelSize: Theme.fontSmall
                            MouseArea { id: cm; anchors.fill: parent; hoverEnabled: true; onClicked: page.copy(example.text) }
                        }
                    }
                    LLabel { kind: "faint"; Layout.fillWidth: true; wrapMode: Text.Wrap; text: "Endpoints: GET /v1/models, POST /v1/chat/completions, /v1/completions, /v1/embeddings, and Anthropic's /v1/messages (and /v1/messages/count_tokens), which takes the key as x-api-key too" }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 14

                LCard {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 300
                    ColumnLayout {
                        anchors.fill: parent
                        spacing: 8
                        RowLayout {
                            Layout.fillWidth: true
                            LLabel { text: "API keys"; kind: "heading"; Layout.fillWidth: true }
                            LField { id: keyName; Layout.preferredWidth: 140; placeholderText: "name" }
                            LField { id: keyRate; Layout.preferredWidth: 80; placeholderText: "per min" }
                            LButton {
                                text: "Create"; compact: true; enabled: keyName.text.trim() !== ""
                                onClicked: page.app.api("keys.create", { name: keyName.text, rate_per_minute: parseInt(keyRate.text) || 0 },
                                                        k => { page.newKey = k.key; keyName.text = ""; keyRate.text = ""; page.refresh(); })
                            }
                        }
                        Rectangle {
                            visible: page.newKey !== ""
                            Layout.fillWidth: true
                            implicitHeight: 52
                            radius: Theme.radius
                            color: Theme.raised
                            border.color: Theme.borderStrong
                            ColumnLayout {
                                anchors.fill: parent
                                anchors.margins: 8
                                spacing: 2
                                LLabel { kind: "faint"; text: "Copy it now: it is shown once." }
                                RowLayout {
                                    LLabel { kind: "mono"; text: page.newKey; Layout.fillWidth: true; elide: Text.ElideMiddle; wrapMode: Text.NoWrap }
                                    LButton { text: "Copy"; compact: true; onClicked: { page.copy(page.newKey); page.newKey = ""; } }
                                }
                            }
                        }
                        LList {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            model: page.keys
                            delegate: RowLayout {
                                required property var modelData
                                width: ListView.view.width
                                height: 30
                                LLabel { text: modelData.name; Layout.preferredWidth: 110; elide: Text.ElideRight; wrapMode: Text.NoWrap }
                                LLabel { kind: "mono"; text: modelData.prefix + "..."; Layout.preferredWidth: 110 }
                                LLabel { kind: "faint"; text: modelData.rate_per_minute ? modelData.rate_per_minute + "/min" : "no limit"; Layout.preferredWidth: 70 }
                                LLabel { kind: "faint"; text: modelData.revoked ? "revoked" : modelData.last_used ? "used " + Theme.ago(modelData.last_used) : "never used"; Layout.fillWidth: true }
                                LButton { visible: !modelData.revoked; text: "Revoke"; compact: true; kind: "ghost"
                                          onClicked: page.app.api("keys.revoke", { id: modelData.id }, r => page.keys = r) }
                            }
                        }
                    }
                }

                LCard {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 300
                    ColumnLayout {
                        anchors.fill: parent
                        spacing: 8
                        RowLayout {
                            Layout.fillWidth: true
                            LLabel { text: "Requests"; kind: "heading"; Layout.fillWidth: true }
                            LButton { text: "Refresh"; compact: true; kind: "ghost"; onClicked: page.refresh() }
                        }
                        LList {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            model: page.app.requests
                            delegate: RowLayout {
                                required property var modelData
                                width: ListView.view.width
                                height: 24
                                LLabel { kind: "mono"; text: "" + modelData.status; Layout.preferredWidth: 34 }
                                LLabel { kind: "dim"; text: modelData.method + " " + modelData.path; Layout.preferredWidth: 190; elide: Text.ElideRight; wrapMode: Text.NoWrap }
                                LLabel { kind: "dim"; text: modelData.model || "-"; Layout.fillWidth: true; elide: Text.ElideRight; wrapMode: Text.NoWrap }
                                LLabel { kind: "faint"; text: (modelData.key_name || modelData.key || "") }
                                LLabel { kind: "faint"; text: (modelData.completion_tokens || 0) + " tok  " + modelData.ms + " ms" }
                            }
                            LLabel { anchors.centerIn: parent; kind: "dim"; visible: parent.count === 0; text: "No requests yet." }
                        }
                        LLabel {
                            kind: "faint"
                            text: page.usage.length ? "Totals: " + page.usage.map(u => (u.key_name || "no key") + " " + u.requests + " req, "
                                                      + (u.completion_tokens || 0) + " tokens").join("  ·  ") : ""
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                            wrapMode: Text.NoWrap
                        }
                    }
                }
            }

            LCard {
                Layout.fillWidth: true
                Layout.preferredHeight: 280
                ColumnLayout {
                    anchors.fill: parent
                    spacing: 8
                    RowLayout {
                        Layout.fillWidth: true
                        LLabel { text: "Loaded models"; kind: "heading"; Layout.fillWidth: true }
                        LButton { text: "Eject all"; compact: true; kind: "ghost"; enabled: page.app.runtimes.length > 0
                                  onClicked: page.app.api("runtime.unloadAll", {}, () => page.app.refreshRuntimes()) }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 10
                        LList {
                            Layout.preferredWidth: 380
                            Layout.fillHeight: true
                            model: page.app.runtimes
                            delegate: Rectangle {
                                required property var modelData
                                width: ListView.view.width
                                height: 46
                                radius: Theme.radius
                                color: page.logRuntime && page.logRuntime.id === modelData.id ? Theme.selected : rm.containsMouse ? Theme.hover : "transparent"
                                MouseArea {
                                    id: rm; anchors.fill: parent; hoverEnabled: true
                                    onClicked: { page.logRuntime = modelData; page.app.api("runtime.logs", { id: modelData.id }, l => page.runtimeLog = l.join("\n") + "\n"); }
                                }
                                ColumnLayout {
                                    anchors.fill: parent
                                    anchors.margins: 8
                                    spacing: 1
                                    LLabel { text: modelData.alias + "  ·  " + modelData.state; elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                                    LLabel { kind: "faint"; text: modelData.engine_name + "  ·  " + modelData.url + "  ·  ctx " + modelData.params.context; elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                                }
                            }
                            LLabel { anchors.centerIn: parent; kind: "dim"; visible: parent.count === 0; text: "Nothing loaded." }
                        }
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            color: Theme.bg
                            radius: Theme.radius
                            border.color: Theme.border
                            ScrollView {
                                anchors.fill: parent
                                anchors.margins: 8
                                TextArea {
                                    readOnly: true
                                    text: page.logRuntime ? page.runtimeLog : "Pick a loaded model to see its llama-server log."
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
            Item { height: 18 }
        }
    }
}
