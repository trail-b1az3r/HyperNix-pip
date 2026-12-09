import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

// The second chat of the split view: any chat, beside the one on the left, with its own model
// and its own input. With "send to both" on the left, one message goes to both (to compare
// two models on the same prompt).
Rectangle {
    id: pane
    property var app
    property int leftId: -1               // the chat open on the left (not offered here)
    property var current: null
    property bool busy: false
    property var conversations: []
    property var liveTools: ({})
    signal closeRequested()
    color: Theme.bg

    ListModel { id: thread }

    function reload(selectId) {
        app.api("chat.conversations", {}, r => {
            conversations = r;
            if (selectId !== undefined) open(r.find(c => c.id === selectId) || null);
        });
    }
    function open(c) {
        current = c;
        thread.clear();
        if (!c) return;
        app.api("chat.update", { id: c.id }, full => { current = full; modelPick.select(full.model); });
        app.api("chat.messages", { conversation: c.id }, rows => {
            thread.clear();
            for (var m of rows)
                thread.append({ mid: m.id, mrole: m.role, mtext: m.content, mreason: (m.meta && m.meta.reasoning) || "",
                                mmeta: JSON.stringify(m.meta || {}), mstream: !!(m.meta && m.meta.streaming),
                                mtools: JSON.stringify(m.meta && m.meta.streaming && pane.liveTools[m.id] ? pane.liveTools[m.id]
                                    : ((m.meta && m.meta.tool_calls) || []).map(t => Object.assign({ state: "done" }, t))) });
            busy = rows.length > 0 && !!rows[rows.length - 1].meta.streaming;
            list.positionViewAtEnd();
        });
    }
    // A new chat here, on the model picked here (or, at first, a loaded model other than the
    // left chat's, so the two can be compared).
    function newChat(model, then) {
        app.api("chat.create", { model: model, params: app.settings.chat_defaults || {},
                                 system_prompt: app.settings.default_system_prompt || "" },
                c => { reload(c.id); if (then) then(c); });
    }
    function sendText(text, attachments) {
        if (text === "" && (!attachments || attachments.length === 0)) return;
        var go = c => {
            busy = true;
            app.api("chat.send", { conversation: c.id, text: text, attachments: attachments || [] },
                    () => open(c), err => { busy = false; app.notify(err); });
        };
        if (current) go(current); else newChat(modelPick.chosen(), go);
    }
    function preferModel(v) { if (!current) modelPick.select(v); }
    function indexOf(id) {
        for (var i = thread.count - 1; i >= 0; --i) if (thread.get(i).mid === id) return i;
        return -1;
    }
    Component.onCompleted: reload()

    Connections {
        target: pane.app
        function onChatToken(e) {
            if (!pane.current || e.conversation !== pane.current.id) return;
            var i = pane.indexOf(e.message);
            if (i < 0) return;
            var m = thread.get(i);
            thread.setProperty(i, "mtext", m.mtext + e.delta);
            if (e.reasoning) thread.setProperty(i, "mreason", m.mreason + e.reasoning);
            if (list.atYEnd || list.contentHeight - list.contentY - list.height < 120) list.positionViewAtEnd();
        }
        function onChatDone(e) {
            if (!pane.current || e.conversation !== pane.current.id) return;
            var i = pane.indexOf(e.message);
            if (i >= 0) {
                thread.setProperty(i, "mtext", e.content);
                thread.setProperty(i, "mmeta", JSON.stringify(e.meta || {}));
                thread.setProperty(i, "mstream", false);
                if (e.meta && e.meta.reasoning) thread.setProperty(i, "mreason", e.meta.reasoning);
            }
            pane.busy = false;
            pane.reload();
        }
        function onChatTool(e) {
            var live = pane.liveTools;
            var calls = (live[e.message] || []).slice();
            var c = Object.assign({}, e.call, { state: e.call.declined ? "declined" : e.state });
            var j = calls.findIndex(x => x.id === c.id);
            if (j >= 0) calls[j] = c; else calls.push(c);
            live[e.message] = calls;
            pane.liveTools = live;
            if (!pane.current || e.conversation !== pane.current.id) return;
            var i = pane.indexOf(e.message);
            if (i >= 0) thread.setProperty(i, "mtools", JSON.stringify(calls));
        }
    }

    Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: Theme.border }

    ColumnLayout {
        anchors.fill: parent
        anchors.leftMargin: 1
        spacing: 0

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 46
            color: Theme.bg
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.border }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 8
                spacing: 6
                LCombo {
                    id: chatPick
                    Layout.fillWidth: true
                    Layout.minimumWidth: 110
                    property var options: [{ label: "New chat", value: -1 }]
                        .concat(pane.conversations.filter(c => c.id !== pane.leftId).map(c => ({ label: c.title, value: c.id })))
                    model: options
                    textRole: "label"
                    currentIndex: {
                        if (!pane.current) return 0;
                        var i = options.findIndex(o => o.value === pane.current.id);
                        return i >= 0 ? i : 0;
                    }
                    onActivated: (i) => {
                        var v = options[i].value;
                        if (v === -1) { pane.current = null; thread.clear(); }
                        else pane.open(pane.conversations.find(c => c.id === v));
                    }
                }
                LCombo {
                    id: modelPick
                    Layout.fillWidth: true
                    Layout.maximumWidth: 200
                    Layout.minimumWidth: 110
                    property var options: [{ label: "Any loaded model", value: "" }]
                        .concat(pane.app.chatRuntimes.map(r => ({ label: r.alias + "  (loaded)", value: r.alias })))
                        .concat(pane.app.models.filter(m => m.kind === "llm").map(m => ({ label: m.name, value: m.path })))
                    model: options
                    textRole: "label"
                    function chosen() { return currentIndex >= 0 && currentIndex < options.length ? options[currentIndex].value : ""; }
                    function select(v) { var i = options.findIndex(o => o.value === v); currentIndex = i >= 0 ? i : 0; }
                    onActivated: if (pane.current) pane.app.api("chat.update", { id: pane.current.id, model: chosen() }, c => pane.current = c)
                }
                LButton { text: "Close"; kind: "ghost"; compact: true; onClicked: pane.closeRequested() }
            }
        }

        LList {
            id: list
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.leftMargin: 18
            Layout.rightMargin: 18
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
                app: pane.app
                tools: { try { return JSON.parse(mtools || "[]"); } catch (e) { return []; } }
                messageId: mid
                role: mrole
                content: mtext
                reasoning: mreason
                meta: { try { return JSON.parse(mmeta || "{}"); } catch (e) { return {}; } }
                streaming: mstream
                last: index === thread.count - 1
                onEdit: (id, text) => { input.text = text; }
                onRegenerate: pane.app.api("chat.regenerate", { conversation: pane.current.id }, () => { pane.busy = true; pane.open(pane.current); })
            }
            header: Item { width: 1; height: 14 }
            footer: Item { width: 1; height: 14 }
            LLabel {
                anchors.centerIn: parent
                visible: thread.count === 0
                kind: "dim"
                text: "A second chat. Pick a model above to compare."
            }
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: row.implicitHeight + 24
            color: Theme.bg
            Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: Theme.border }
            RowLayout {
                id: row
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                anchors.leftMargin: 18
                anchors.rightMargin: 18
                spacing: 8
                LArea {
                    id: input
                    Layout.fillWidth: true
                    placeholderText: "Send a message here"
                    onSubmitted: send.clicked()
                }
                LButton {
                    id: send
                    text: pane.busy ? "Stop" : "Send"
                    kind: "primary"
                    onClicked: {
                        if (pane.busy && pane.current) { pane.app.api("chat.stop", { conversation: pane.current.id }); return; }
                        var t = input.text.trim();
                        input.text = "";
                        pane.sendText(t, []);
                    }
                }
            }
        }
    }
}
