import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// One message: who, the text (Markdown), the model's reasoning folded away, its tool calls
// (with Allow / Decline while one waits), stats, sources.
Item {
    id: root
    property var app
    property int messageId
    property string role
    property string content
    property string reasoning
    property var meta: ({})
    property bool streaming: false
    property var tools: []               // [{id, server, tool, name, arguments, result, is_error, state}]
    property bool last: false
    signal edit(int messageId, string content)
    signal regenerate()

    implicitHeight: column.implicitHeight + 18
    width: ListView.view ? ListView.view.width : 600

    TextEdit { id: clipboard; visible: false }
    function copy(text) { clipboard.text = text; clipboard.selectAll(); clipboard.copy(); app.notify("Copied"); }

    ColumnLayout {
        id: column
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.topMargin: 8
        anchors.rightMargin: 14
        anchors.leftMargin: role === "user" ? Math.max(24, parent.width * 0.18) : 0
        spacing: 6

        RowLayout {
            spacing: 8
            Layout.alignment: root.role === "user" ? Qt.AlignRight : Qt.AlignLeft
            LLabel { text: root.role === "user" ? "You" : (root.meta.model || "Assistant"); kind: "dim"; font.weight: Font.DemiBold }
            LLabel {
                kind: "faint"
                visible: root.streaming
                text: "generating"
                SequentialAnimation on opacity { running: root.streaming; loops: Animation.Infinite
                    NumberAnimation { to: 0.3; duration: 600 } NumberAnimation { to: 1; duration: 600 } }
            }
        }

        // Reasoning: shown while it streams, folded after.
        Rectangle {
            id: thought
            property bool open: root.streaming && root.content === ""
            visible: root.reasoning !== ""
            Layout.fillWidth: true
            implicitHeight: thoughtCol.implicitHeight + 16
            radius: Theme.radius
            color: "transparent"
            border.color: Theme.border
            ColumnLayout {
                id: thoughtCol
                anchors.fill: parent
                anchors.margins: 8
                LLabel {
                    kind: "dim"
                    text: (thought.open ? "Hide reasoning" : "Show reasoning") + "  (" + root.reasoning.length + " chars)"
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: thought.open = !thought.open }
                }
                LLabel { visible: thought.open; kind: "dim"; text: root.reasoning; Layout.fillWidth: true }
            }
        }

        // Tool calls: what ran, with what, and what came back.
        Repeater {
            model: root.tools
            delegate: Rectangle {
                id: call
                required property var modelData
                property bool open: modelData.state === "asking"
                Layout.fillWidth: true
                implicitHeight: callCol.implicitHeight + 16
                radius: Theme.radius
                color: "transparent"
                border.color: modelData.state === "asking" ? Theme.borderStrong : Theme.border
                ColumnLayout {
                    id: callCol
                    anchors.fill: parent
                    anchors.margins: 8
                    spacing: 6
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        LLabel { text: "Tool"; kind: "faint" }
                        LLabel {
                            text: (call.modelData.server ? call.modelData.server + " · " : "") + (call.modelData.tool || call.modelData.name)
                            font.weight: Font.DemiBold
                        }
                        LLabel {
                            Layout.fillWidth: true
                            kind: "faint"
                            elide: Text.ElideRight
                            text: JSON.stringify(call.modelData.arguments || {})
                        }
                        LBadge {
                            text: ({ asking: "waiting for you", running: "running", done: call.modelData.is_error ? "error" : "done",
                                     declined: "declined" })[call.modelData.state] || call.modelData.state
                        }
                        LLabel {
                            visible: call.modelData.state === "done" || call.modelData.state === "declined"
                            kind: "dim"
                            text: call.open ? "Hide" : "Show"
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: call.open = !call.open }
                        }
                    }
                    LLabel {
                        visible: call.open && call.modelData.state === "asking"
                        Layout.fillWidth: true
                        kind: "dim"
                        wrapMode: Text.Wrap
                        text: "The model wants to run this tool with these arguments:\n" + JSON.stringify(call.modelData.arguments || {}, null, 2)
                    }
                    RowLayout {
                        visible: call.modelData.state === "asking"
                        spacing: 8
                        LButton {
                            text: "Allow"; kind: "primary"; compact: true
                            onClicked: root.app.api("chat.toolDecision", { call: call.modelData.id, allow: true }, () => {})
                        }
                        LButton {
                            text: "Decline"; compact: true
                            onClicked: root.app.api("chat.toolDecision", { call: call.modelData.id, allow: false }, () => {})
                        }
                    }
                    TextEdit {
                        visible: call.open && !!call.modelData.result
                        Layout.fillWidth: true
                        readOnly: true
                        selectByMouse: true
                        wrapMode: TextEdit.Wrap
                        color: Theme.textDim
                        font.family: "monospace"
                        font.pixelSize: Theme.fontSmall + 1
                        text: call.modelData.result || ""
                    }
                }
            }
        }

        Rectangle {
            Layout.fillWidth: root.role !== "user"
            Layout.alignment: root.role === "user" ? Qt.AlignRight : Qt.AlignLeft
            Layout.maximumWidth: column.width
            implicitWidth: root.role === "user" ? Math.min(column.width, body.implicitWidth + 24) : column.width
            implicitHeight: body.implicitHeight + (root.role === "user" ? 18 : 4)
            radius: Theme.radius + 2
            color: root.role === "user" ? Theme.userBubble : "transparent"
            TextEdit {
                id: body
                anchors.fill: parent
                anchors.margins: root.role === "user" ? 9 : 2
                readOnly: true
                selectByMouse: true
                wrapMode: TextEdit.Wrap
                color: Theme.text
                selectionColor: "#3a3a3a"
                font.pixelSize: Theme.fontBody + 1
                textFormat: root.role === "user" ? TextEdit.PlainText : TextEdit.RichText
                text: root.role === "user" ? root.content
                      : root.app.markdownCache(root.messageId, root.content)
                onLinkActivated: (link) => Qt.openUrlExternally(link)
            }
        }

        LLabel {
            visible: !!root.meta.error
            text: "Error: " + (root.meta.error || "")
            kind: "dim"
            Layout.fillWidth: true
        }

        // Sources an assistant answered from.
        Flow {
            visible: !!root.meta.citations && root.meta.citations.length > 0
            Layout.fillWidth: true
            spacing: 6
            Repeater {
                model: root.meta.citations || []
                delegate: LBadge {
                    required property var modelData
                    required property int index
                    text: "[" + (index + 1) + "] " + modelData.name
                    ToolTip.visible: hov.containsMouse
                    ToolTip.text: modelData.text
                    MouseArea { id: hov; anchors.fill: parent; hoverEnabled: true }
                }
            }
        }

        RowLayout {
            visible: !root.streaming
            spacing: 12
            Layout.alignment: root.role === "user" ? Qt.AlignRight : Qt.AlignLeft
            LLabel {
                kind: "faint"
                visible: root.role !== "user" && !!root.meta.tokens_per_second
                text: (root.meta.tokens_per_second || 0).toFixed(1) + " tok/s  ·  " + (root.meta.completion_tokens || 0)
                      + " tokens  ·  " + ((root.meta.ttft_ms || 0) / 1000).toFixed(2) + " s to first token"
                      + (root.meta.finish_reason ? "  ·  " + root.meta.finish_reason : "")
            }
            Repeater {
                model: root.role === "user" ? ["Copy", "Edit"] : (root.last ? ["Copy", "Regenerate"] : ["Copy"])
                delegate: Text {
                    required property string modelData
                    text: modelData
                    color: act.containsMouse ? Theme.white : Theme.textFaint
                    font.pixelSize: Theme.fontSmall + 1
                    MouseArea {
                        id: act
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            if (modelData === "Copy") root.copy(root.content);
                            else if (modelData === "Edit") root.edit(root.messageId, root.content);
                            else root.regenerate();
                        }
                    }
                }
            }
        }
    }
}
