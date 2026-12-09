import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// Chats: conversations on the left, the thread in the middle, settings on the right.
Item {
    id: page
    property var app

    function localPath(u) { return decodeURIComponent(u.toString().replace(/^file:\/\//, "")); }
    FileDialog {
        id: presetOpen
        title: "Import a preset"
        nameFilters: ["Presets (*.json)"]
        onAccepted: page.app.api("presets.import", { path: page.localPath(selectedFile) }, p => {
            page.presets = page.app.sync("presets.list", {}) || [];
            page.app.notify("Imported " + p.name);
        })
    }
    FileDialog {
        id: presetSave
        title: "Export the preset"
        fileMode: FileDialog.SaveFile
        nameFilters: ["Presets (*.json)"]
        onAccepted: {
            var p = page.presets[presetPick.currentIndex - 1];
            var path = page.localPath(selectedFile);
            if (!path.endsWith(".json")) path += ".json";
            page.app.api("presets.export", { id: p.id, path: path }, () => page.app.notify("Exported " + p.name));
        }
    }
    property var conversations: []
    property var current: null              // the open conversation
    property var params: ({})
    property var attachments: []
    property bool busy: false
    property bool showSettings: true
    property var presets: []
    property var mdCache: ({})
    property bool split: false           // a second chat beside this one
    property bool sendBoth: true         // with split on, a message goes to both chats
    onSplitChanged: if (split) showSettings = false     // room for two chats

    ListModel { id: thread }
    property var liveTools: ({})        // message id -> its tool calls while the reply streams

    function reloadConversations(selectId, then) {
        app.api("chat.conversations", { search: search.text }, r => {
            conversations = r;
            if (selectId !== undefined) open(r.find(c => c.id === selectId) || null);
            else if (!current && r.length) open(r[0]);
            if (then) then();
        });
    }
    function open(c) {
        current = c;
        thread.clear();
        if (!c) return;
        app.api("chat.update", { id: c.id }, full => {
            current = full;
            params = JSON.parse(full.params || "{}");
            systemPrompt.text = full.system_prompt;
            modelPick.select(full.model);
        });
        app.api("chat.messages", { conversation: c.id }, rows => {
            thread.clear();
            for (var m of rows)
                thread.append({ mid: m.id, mrole: m.role, mtext: m.content, mreason: (m.meta && m.meta.reasoning) || "",
                                mmeta: JSON.stringify(m.meta || {}), mstream: !!(m.meta && m.meta.streaming),
                                mtools: JSON.stringify(m.meta && m.meta.streaming && page.liveTools[m.id] ? page.liveTools[m.id]
                                    : ((m.meta && m.meta.tool_calls) || []).map(c => Object.assign({ state: "done" }, c))) });
            busy = rows.length > 0 && !!rows[rows.length - 1].meta.streaming;
            list.positionViewAtEnd();
        });
    }
    function newChat(assistantId, then) {
        var defaults = app.settings.chat_defaults || {};
        app.api("chat.create", { assistant_id: assistantId === undefined ? null : assistantId,
                                 model: modelPick.chosen(), params: defaults,
                                 system_prompt: assistantId === undefined ? (app.settings.default_system_prompt || "") : "" },
                c => reloadConversations(c.id, then));
    }
    function saveSettings() {
        if (!current) return;
        app.api("chat.update", { id: current.id, system_prompt: systemPrompt.text, params: params, model: modelPick.chosen() },
                c => current = c);
    }
    function setParam(k, v) { var p = Object.assign({}, params); p[k] = v; params = p; saveTimer.restart(); }
    function send() {
        var text = input.text.trim();
        if (text === "" && attachments.length === 0) return;
        if (!current) { newChat(undefined, () => { if (current) send(); }); return; }
        busy = true;
        saveSettings();
        if (split && sendBoth && splitPane.item) splitPane.item.sendText(text, attachments);
        app.api("chat.send", { conversation: current.id, text: text, attachments: attachments }, r => {
            input.text = ""; attachments = [];
            open(current);
        }, err => { busy = false; app.notify(err); });
    }
    function demoSend(text) { input.text = text; send(); }
    function indexOfMessage(id) {
        for (var i = thread.count - 1; i >= 0; --i) if (thread.get(i).mid === id) return i;
        return -1;
    }
    Timer { id: saveTimer; interval: 500; onTriggered: page.saveSettings() }

    Component.onCompleted: {
        app.markdownCache = function(id, text) {
            var hit = page.mdCache[id];
            if (hit && hit.text === text) return hit.html;
            var html = text === "" ? "" : app_lab_markdown(text);
            page.mdCache[id] = { text: text, html: html };
            return html;
        };
        reloadConversations();
        presets = app.sync("presets.list", {}) || [];
    }
    function app_lab_markdown(text) { return app.markdownOf(text); }

    Connections {
        target: page.app
        function onChatToken(e) {
            if (!page.current || e.conversation !== page.current.id) return;
            var i = page.indexOfMessage(e.message);
            if (i < 0) return;
            var m = thread.get(i);
            thread.setProperty(i, "mtext", m.mtext + e.delta);
            if (e.reasoning) thread.setProperty(i, "mreason", m.mreason + e.reasoning);
            if (list.atYEnd || list.contentHeight - list.contentY - list.height < 120) list.positionViewAtEnd();
        }
        function onChatDone(e) {
            if (!page.current || e.conversation !== page.current.id) { page.reloadConversations(page.current ? page.current.id : undefined); return; }
            var i = page.indexOfMessage(e.message);
            if (i >= 0) {
                thread.setProperty(i, "mtext", e.content);
                thread.setProperty(i, "mmeta", JSON.stringify(e.meta || {}));
                thread.setProperty(i, "mstream", false);
                if (e.meta && e.meta.reasoning) thread.setProperty(i, "mreason", e.meta.reasoning);
            }
            page.busy = false;
            if (e.meta.error) page.app.notify(e.meta.error);
            page.reloadConversations(page.current.id);
        }
        function onChatTool(e) {
            // Kept for every reply (a chat opened later shows its calls so far), shown if it is open.
            var live = page.liveTools;
            var calls = (live[e.message] || []).slice();
            var c = Object.assign({}, e.call, { state: e.call.declined ? "declined" : e.state });
            var j = calls.findIndex(x => x.id === c.id);
            if (j >= 0) calls[j] = c; else calls.push(c);
            live[e.message] = calls;
            page.liveTools = live;
            if (!page.current || e.conversation !== page.current.id) {
                // A call waiting for approval needs you: open its chat (unless the split shows it).
                var right = page.split && splitPane.item && splitPane.item.current;
                if (e.state === "asking" && !(right && right.id === e.conversation)) page.reloadConversations(e.conversation);
                return;
            }
            var i = page.indexOfMessage(e.message);
            if (i < 0) return;
            thread.setProperty(i, "mtools", JSON.stringify(calls));
            list.positionViewAtEnd();
        }
        function onChatStatus(e) {
            if (page.current && e.conversation === page.current.id) statusLine.text = e.status === "generating" ? "" : e.status + "...";
        }
    }

    FileDialog {
        id: attachDialog
        title: "Attach files"
        fileMode: FileDialog.OpenFiles
        onAccepted: {
            var list = page.attachments.slice();
            for (var u of selectedFiles) list.push(decodeURIComponent(u.toString().replace(/^file:\/\//, "")));
            page.attachments = list;
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ---- conversations -----------------------------------------------------------
        Rectangle {
            Layout.fillHeight: true
            Layout.preferredWidth: 258
            color: Theme.bg
            Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: Theme.border }
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 12
                spacing: 8
                RowLayout {
                    Layout.fillWidth: true
                    LButton { text: "New chat"; kind: "primary"; Layout.fillWidth: true; onClicked: page.newChat() }
                    LCombo {
                        id: assistantNew
                        Layout.preferredWidth: 112
                        model: ["Assistant"].concat(page.app.assistants.map(a => a.name))
                        onActivated: (i) => { if (i > 0) page.newChat(page.app.assistants[i - 1].id); currentIndex = 0; }
                    }
                }
                LField { id: search; Layout.fillWidth: true; placeholderText: "Search chats"; onTextChanged: searchTimer.restart() }
                Timer { id: searchTimer; interval: 250; onTriggered: page.reloadConversations(page.current ? page.current.id : undefined) }
                LList {
                    id: convList
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    model: page.conversations
                    delegate: Rectangle {
                        required property var modelData
                        width: convList.width
                        height: 48
                        radius: Theme.radius
                        color: page.current && page.current.id === modelData.id ? Theme.selected
                             : rowMouse.containsMouse ? Theme.hover : "transparent"
                        ColumnLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            anchors.topMargin: 6
                            anchors.bottomMargin: 6
                            spacing: 1
                            LLabel { text: (modelData.pinned ? "· " : "") + modelData.title; elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                            LLabel { kind: "faint"; text: Theme.ago(modelData.updated) + (modelData.model ? "  ·  " + modelData.model : ""); elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true }
                        }
                        MouseArea {
                            id: rowMouse
                            anchors.fill: parent
                            hoverEnabled: true
                            acceptedButtons: Qt.LeftButton | Qt.RightButton
                            onClicked: (m) => { if (m.button === Qt.RightButton) { convMenu.target = modelData; convMenu.popup(); } else page.open(modelData); }
                        }
                    }
                }
            }
        }

        Menu {
            id: convMenu
            property var target
            background: Rectangle { implicitWidth: 180; color: Theme.raised; border.color: Theme.borderStrong; radius: Theme.radius }
            delegate: MenuItem {
                id: mi
                contentItem: Text { text: mi.text; color: Theme.text; font.pixelSize: Theme.fontBody }
                background: Rectangle { color: mi.highlighted ? Theme.hover : "transparent" }
            }
            MenuItem { text: "Rename"; onTriggered: { renameField.text = convMenu.target.title; renameDialog.open(); } }
            MenuItem { text: convMenu.target && convMenu.target.pinned ? "Unpin" : "Pin"
                       onTriggered: page.app.api("chat.update", { id: convMenu.target.id, pinned: convMenu.target.pinned ? 0 : 1 }, () => page.reloadConversations(page.current ? page.current.id : undefined)) }
            MenuItem { text: "Copy as Markdown"; onTriggered: page.app.api("chat.export", { conversation: convMenu.target.id }, md => { clip.text = md; clip.selectAll(); clip.copy(); page.app.notify("Copied"); }) }
            MenuItem { text: "Duplicate"
                       onTriggered: page.app.api("chat.duplicate", { id: convMenu.target.id }, c => page.reloadConversations(c.id)) }
            MenuItem { text: "Delete"; onTriggered: page.app.api("chat.delete", { id: convMenu.target.id }, () => { if (page.current && page.current.id === convMenu.target.id) page.current = null; thread.clear(); page.reloadConversations(); }) }
        }
        TextEdit { id: clip; visible: false }
        Popup {
            id: renameDialog
            anchors.centerIn: Overlay.overlay
            width: 380
            modal: true
            padding: 16
            background: Rectangle { color: Theme.panel; radius: Theme.radius + 2; border.color: Theme.borderStrong }
            ColumnLayout {
                anchors.fill: parent
                spacing: 10
                LLabel { text: "Rename chat"; kind: "heading" }
                LField { id: renameField; Layout.fillWidth: true; onAccepted: renameOk.clicked() }
                RowLayout {
                    Layout.alignment: Qt.AlignRight
                    LButton { text: "Cancel"; kind: "ghost"; onClicked: renameDialog.close() }
                    LButton { id: renameOk; text: "Rename"; kind: "primary"
                              onClicked: { page.app.api("chat.update", { id: convMenu.target.id, title: renameField.text }, () => page.reloadConversations(page.current ? page.current.id : undefined)); renameDialog.close(); } }
                }
            }
        }

        // ---- the thread --------------------------------------------------------------
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.preferredWidth: 400       // the same as the split pane's: the two share the room
            spacing: 0

            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 46
                color: Theme.bg
                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.border }
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 18
                    anchors.rightMargin: 12
                    LLabel { text: page.current ? page.current.title : "No chat open"; kind: "heading"; elide: Text.ElideRight; wrapMode: Text.NoWrap; Layout.fillWidth: true; Layout.minimumWidth: 60 }
                    LLabel { kind: "faint"; text: "Model"; visible: !page.split }
                    LCombo {
                        id: modelPick
                        Layout.preferredWidth: page.split ? 170 : 240
                        property var options: [{ label: "Any loaded model", value: "" }]
                            .concat(page.app.chatRuntimes.map(r => ({ label: r.alias + "  (loaded)", value: r.alias })))
                            .concat(page.app.models.filter(m => m.kind === "llm").map(m => ({ label: m.name, value: m.path })))
                        model: options
                        textRole: "label"
                        function chosen() { return currentIndex >= 0 && currentIndex < options.length ? options[currentIndex].value : ""; }
                        function select(v) { var i = options.findIndex(o => o.value === v); currentIndex = i >= 0 ? i : 0; }
                        onActivated: page.saveSettings()
                    }
                    LButton {
                        text: page.split ? "Unsplit" : "Split"; kind: "ghost"; compact: true
                        ToolTip.visible: hovered; ToolTip.text: "Another chat beside this one, to compare models"
                        onClicked: page.split = !page.split
                    }
                    LButton { text: page.showSettings ? "Hide settings" : "Settings"; kind: "ghost"; compact: true; onClicked: page.showSettings = !page.showSettings }
                }
            }

            LList {
                id: list
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.leftMargin: 28
                Layout.rightMargin: 28
                spacing: 6
                model: thread
                delegate: MessageItem {
                    required property int index
                    required property int mid
                    required property string mrole
                    required property string mtext
                    required property string mreason
                    required property string mmeta
                    required property bool mstream
                    required property string mtools
                    app: page.app
                    tools: { try { return JSON.parse(mtools || "[]"); } catch (e) { return []; } }
                    messageId: mid
                    role: mrole
                    content: mtext
                    reasoning: mreason
                    meta: { try { return JSON.parse(mmeta || "{}"); } catch (e) { return {}; } }
                    streaming: mstream
                    last: index === thread.count - 1
                    onEdit: (id, text) => { input.text = text; editTarget.id = id; input.area.forceActiveFocus(); }
                    onRegenerate: page.app.api("chat.regenerate", { conversation: page.current.id }, () => { page.busy = true; page.open(page.current); })
                }
                header: Item { width: 1; height: 14 }
                footer: Item { width: 1; height: 14 }
                ColumnLayout {
                    anchors.centerIn: parent
                    visible: thread.count === 0
                    spacing: 8
                    LLabel { text: page.app.chatRuntimes.length ? "Ask anything." : "Load a model to start."; kind: "title"; Layout.alignment: Qt.AlignHCenter }
                    LLabel {
                        kind: "dim"
                        Layout.alignment: Qt.AlignHCenter
                        text: page.app.chatRuntimes.length ? "Enter sends, Shift+Enter adds a line." : "Pick one at the top (Ctrl+L), or find one in Discover."
                    }
                }
            }

            QtObject { id: editTarget; property int id: -1 }

            // ---- the input ---------------------------------------------------------------
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: inputCol.implicitHeight + 24
                color: Theme.bg
                Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: Theme.border }
                ColumnLayout {
                    id: inputCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 28
                    anchors.rightMargin: 28
                    spacing: 6
                    LLabel { id: statusLine; kind: "faint"; visible: text !== ""; text: "" }
                    LSwitch {
                        visible: page.split
                        text: "Send to both chats"
                        checked: page.sendBoth
                        onToggled: page.sendBoth = checked
                    }
                    Flow {
                        visible: page.attachments.length > 0
                        Layout.fillWidth: true
                        spacing: 6
                        Repeater {
                            model: page.attachments
                            delegate: LBadge {
                                required property string modelData
                                required property int index
                                text: modelData.split("/").pop() + "  x"
                                MouseArea { anchors.fill: parent; onClicked: { var a = page.attachments.slice(); a.splice(index, 1); page.attachments = a; } }
                            }
                        }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        LButton { text: "+"; compact: true; onClicked: attachDialog.open(); ToolTip.visible: hovered; ToolTip.text: "Attach files" }
                        LArea {
                            id: input
                            Layout.fillWidth: true
                            placeholderText: editTarget.id >= 0 ? "Edit your message" : "Send a message"
                            onSubmitted: sendButton.clicked()
                        }
                        LButton {
                            id: sendButton
                            text: page.busy ? "Stop" : (editTarget.id >= 0 ? "Resend" : "Send")
                            kind: "primary"
                            onClicked: {
                                if (page.busy) { page.app.api("chat.stop", { conversation: page.current.id }); return; }
                                if (editTarget.id >= 0) {
                                    page.busy = true;
                                    page.app.api("chat.edit", { message: editTarget.id, content: input.text }, () => { input.text = ""; editTarget.id = -1; page.open(page.current); });
                                    return;
                                }
                                page.send();
                            }
                        }
                    }
                }
            }
        }

        // ---- the split view: a second chat ---------------------------------------------
        Loader {
            id: splitPane
            active: page.split
            visible: active
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.preferredWidth: 400
            sourceComponent: SplitPane {
                app: page.app
                leftId: page.current ? page.current.id : -1
                onCloseRequested: page.split = false
            }
            // At first, a loaded model other than the left chat's, so the two can be compared.
            onLoaded: {
                var left = page.current ? page.current.model : "";
                var other = page.app.chatRuntimes.find(r => r.alias !== left);
                if (other) item.preferModel(other.alias);
            }
        }

        // ---- settings for this chat ----------------------------------------------------
        Rectangle {
            visible: page.showSettings
            Layout.fillHeight: true
            Layout.preferredWidth: 300
            color: Theme.sidebar
            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: Theme.border }
            Flickable {
                anchors.fill: parent
                anchors.margins: 14
                contentHeight: settingsCol.implicitHeight
                clip: true
                ColumnLayout {
                    id: settingsCol
                    width: parent.width
                    spacing: 12
                    LLabel { text: "System prompt"; kind: "heading" }
                    LArea { id: systemPrompt; Layout.fillWidth: true; maxHeight: 180; placeholderText: "How the model should behave"
                            area.onTextChanged: if (area.activeFocus) saveTimer.restart() }
                    RowLayout {
                        Layout.fillWidth: true
                        LCombo {
                            id: presetPick
                            Layout.fillWidth: true
                            model: ["Presets"].concat(page.presets.map(p => p.name))
                            onActivated: (i) => {
                                if (i === 0) return;
                                var b = page.presets[i - 1].body;
                                systemPrompt.text = b.system_prompt || "";
                                page.params = Object.assign({}, b.params || {});
                                page.saveSettings();
                            }
                        }
                        LButton {
                            text: "Save"; compact: true
                            onClicked: {
                                var name = "Preset " + (page.presets.length + 1);
                                page.app.api("presets.save", { name: name, body: { system_prompt: systemPrompt.text, params: page.params } },
                                             () => { page.presets = page.app.sync("presets.list", {}) || []; page.app.notify("Saved " + name); });
                            }
                        }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        LButton { text: "Import..."; compact: true; kind: "ghost"; onClicked: presetOpen.open() }
                        LButton {
                            text: "Export..."; compact: true; kind: "ghost"
                            enabled: presetPick.currentIndex > 0
                            onClicked: presetSave.open()
                        }
                        Item { Layout.fillWidth: true }
                    }
                    Rectangle { Layout.fillWidth: true; height: 1; color: Theme.border }
                    LLabel { text: "Sampling"; kind: "heading" }
                    ParamRow { label: "Temperature"; from: 0; to: 2; value: page.params.temperature ?? 0.7; onMoved: (v) => page.setParam("temperature", v) }
                    ParamRow { label: "Top P"; from: 0; to: 1; value: page.params.top_p ?? 0.95; onMoved: (v) => page.setParam("top_p", v) }
                    ParamRow { label: "Top K"; from: 0; to: 200; step: 1; decimals: 0; value: page.params.top_k ?? 40; onMoved: (v) => page.setParam("top_k", Math.round(v)) }
                    ParamRow { label: "Min P"; from: 0; to: 0.5; value: page.params.min_p ?? 0.05; onMoved: (v) => page.setParam("min_p", v) }
                    ParamRow { label: "Repeat penalty"; from: 1; to: 2; value: page.params.repeat_penalty ?? 1.1; onMoved: (v) => page.setParam("repeat_penalty", v) }
                    ParamRow { label: "Response limit"; hint: "0 is no limit"; from: 0; to: 8192; step: 64; decimals: 0; suffix: " tokens"
                               value: page.params.max_tokens ?? 0; onMoved: (v) => page.setParam("max_tokens", Math.round(v)) }
                    Rectangle { Layout.fillWidth: true; height: 1; color: Theme.border }
                    LSwitch {
                        visible: page.app.mcpTools > 0
                        text: "Tools (" + page.app.mcpTools + " from MCP servers)"
                        checked: page.params.tools !== false
                        onToggled: page.setParam("tools", checked)
                    }
                    LSwitch {
                        id: structured
                        text: "Structured output"
                        checked: !!page.params.response_format
                        onToggled: {
                            if (!checked) { var p = Object.assign({}, page.params); delete p.response_format; page.params = p; saveTimer.restart(); }
                            else schema.area.forceActiveFocus();
                        }
                    }
                    LArea {
                        id: schema
                        visible: structured.checked
                        Layout.fillWidth: true
                        monospace: true
                        placeholderText: "{ \"type\": \"object\", \"properties\": { ... } }"
                        text: page.params.response_format ? JSON.stringify(page.params.response_format.json_schema.schema, null, 2) : ""
                        area.onEditingFinished: {
                            try {
                                page.setParam("response_format", { type: "json_schema", json_schema: { name: "output", schema: JSON.parse(text) } });
                            } catch (e) { page.app.notify("The schema is not valid JSON"); }
                        }
                    }
                }
            }
        }
    }
}
