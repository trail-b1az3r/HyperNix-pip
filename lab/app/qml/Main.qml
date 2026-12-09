import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import QtQuick.Window
import HyperNixLab
import "controls"
import "pages"
import "Theme.js" as Theme

ApplicationWindow {
    id: root
    visible: true
    width: 1360
    height: 860
    minimumWidth: 980
    minimumHeight: 620
    title: "HyperNix Lab"
    color: Theme.bg

    // ---- state shared by the pages --------------------------------------------------
    property var models: []
    property var runtimes: []
    property var engines: []
    property var downloads: []
    property var settings: ({})
    property var gateway: ({})
    property var assistants: []
    property var datasets: []
    property var mcp: []                 // MCP servers: [{name, kind, state, error, tools, trusted, disabled}]
    readonly property int mcpTools: mcp.reduce((n, s) => n + (s.state === "ready" ? s.tools.length : 0), 0)
    property var hardware: ({})
    property var requests: []
    property var engineLogs: ({})
    property var runtimeLogs: ({})
    property int page: 0
    property var pending: ({})
    property int nextId: 1
    readonly property var chatRuntimes: runtimes.filter(r => !r.embedding)
    readonly property string labVersion: lab.version
    // Markdown rendered by the Rust side; the chat page swaps in a cached version.
    property var markdownCache: function(id, text) { return lab.markdown(text); }
    function markdownOf(text) { return lab.markdown(text); }
    readonly property int activeDownloads: downloads.filter(d => d.state === "downloading" || d.state === "queued").length

    signal chatToken(var e)
    signal chatDone(var e)
    signal chatStatus(var e)
    signal chatTool(var e)
    signal ingestProgress(var e)
    signal engineLine(string id, string line)
    signal runtimeLine(string id, string line)

    // An async call: cb(result) on success; errors become a notice unless onError handles them.
    function api(method, args, cb, onError) {
        var id = nextId++;
        pending[id] = { ok: cb, err: onError };
        lab.request(id, method, JSON.stringify(args || {}));
    }
    // A quick call answered at once (settings, small lists).
    function sync(method, args) {
        var r = JSON.parse(lab.call(method, JSON.stringify(args || {})));
        if (!r.ok) { notify(r.error); return null; }
        return r.result;
    }
    function notify(text) { toast.show(text); }
    function go(name) {
        var pages = ["chat", "discover", "models", "engines", "developer", "assistants", "datasets", "hardware", "settings"];
        page = Math.max(0, pages.indexOf(name));
    }
    function refreshModels() { api("models.list", {}, r => models = r); }
    function refreshRuntimes() { api("runtime.list", {}, r => runtimes = r); }
    function refreshEngines() { api("engines.list", {}, r => engines = r); }
    function refreshDownloads() { api("downloads.list", {}, r => downloads = r); }
    function refreshAssistants() { api("assistants.list", {}, r => assistants = r); }
    function refreshDatasets() { api("datasets.list", {}, r => datasets = r); }
    function refreshMcp() { api("mcp.status", {}, r => mcp = r); }
    function refreshGateway() { api("gateway.status", {}, r => gateway = r); }
    function loadModel(model, params, alias) {
        api("runtime.load", { model: model, params: params || {}, alias: alias || "" }, r => {
            notify("Loading " + r.alias);
            refreshRuntimes();
        });
    }
    function openLoad(model) { loadDialog.open(model); }

    Lab {
        id: lab
        onReplied: (id, json) => {
            var p = root.pending[id];
            delete root.pending[id];
            if (!p) return;
            var r = JSON.parse(json);
            if (r.ok) { if (p.ok) p.ok(r.result); }
            else if (p.err) p.err(r.error);
            else root.notify(r.error);
        }
        onLabEvent: (kind, json) => {
            var e = JSON.parse(json);
            switch (kind) {
            case "chat.token": root.chatToken(e); break;
            case "chat.done": root.chatDone(e); break;
            case "chat.status": root.chatStatus(e); break;
            case "chat.tool":
                root.chatTool(e);
                if (e.state === "asking") root.notify("A tool call is waiting for you in the chat");
                break;
            case "mcp.state": root.refreshMcp(); break;
            case "engine.log":
                var logs = root.engineLogs;
                logs[e.id] = ((logs[e.id] || "") + e.line + "\n").slice(-60000);
                root.engineLogs = logs;
                root.engineLine(e.id, e.line);
                break;
            case "engine.state": case "engine.removed": root.refreshEngines(); break;
            case "download.progress":
                var list = root.downloads.slice();
                var i = list.findIndex(d => d.id === e.id);
                if (i >= 0) list[i] = e; else list.unshift(e);
                root.downloads = list;
                if (e.state === "done") root.notify("Downloaded " + e.files[0]);
                if (e.state === "failed") root.notify("Download failed: " + e.error);
                break;
            case "library.changed": root.refreshModels(); break;
            case "runtime.state":
                root.refreshRuntimes();
                if (e.state === "ready") root.notify(e.alias + " is ready");
                if (e.state === "failed") root.notify("Could not load " + e.alias + ": " + (e.error || "").split("\n")[0]);
                break;
            case "runtime.unloaded": root.refreshRuntimes(); break;
            case "runtime.log": root.runtimeLine(e.id, e.line); break;
            case "gateway.request":
                root.requests = [e].concat(root.requests).slice(0, 300);
                break;
            case "gateway.state": root.gateway = e; break;
            case "ingest.progress": root.ingestProgress(e); break;
            case "dataset.changed": root.refreshDatasets(); break;
            }
        }
    }

    Component.onCompleted: {
        if (lab.error !== "") notify(lab.error);
        lab.start();
        settings = sync("settings.get", {}) || {};
        refreshMcp();
        refreshModels(); refreshRuntimes(); refreshEngines(); refreshDownloads();
        refreshAssistants(); refreshDatasets(); refreshGateway();
        api("hardware.info", {}, r => hardware = r);
        var shots = lab.env("HNXLAB_SCREENSHOTS");
        if (shots !== "") screenshots.start(shots);
    }

    // ---- layout ---------------------------------------------------------------------
    RowLayout {
        id: shell
        anchors.fill: parent
        spacing: 0

        Rectangle {
            Layout.fillHeight: true
            Layout.preferredWidth: 208
            color: Theme.sidebar
            Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: Theme.border }

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 12
                spacing: 4

                RowLayout {
                    Layout.bottomMargin: 14
                    Layout.topMargin: 4
                    spacing: 8
                    Rectangle {
                        width: 22; height: 22; radius: 5; color: Theme.white
                        Text { anchors.centerIn: parent; text: "H"; font.bold: true; font.pixelSize: 13; color: Theme.black }
                    }
                    LLabel { text: "HyperNix Lab"; kind: "heading" }
                }
                NavItem { Layout.fillWidth: true; label: "Chat"; glyph: ">_"; current: root.page === 0; onClicked: root.page = 0 }
                NavItem { Layout.fillWidth: true; label: "Discover"; glyph: "/?"; current: root.page === 1; onClicked: root.page = 1
                          badge: root.activeDownloads }
                NavItem { Layout.fillWidth: true; label: "My Models"; glyph: "[]"; current: root.page === 2; onClicked: root.page = 2 }
                NavItem { Layout.fillWidth: true; label: "Engines"; glyph: "{}"; current: root.page === 3; onClicked: root.page = 3 }
                NavItem { Layout.fillWidth: true; label: "Developer"; glyph: "<>"; current: root.page === 4; onClicked: root.page = 4 }
                Rectangle { Layout.fillWidth: true; Layout.topMargin: 8; Layout.bottomMargin: 8; height: 1; color: Theme.border }
                NavItem { Layout.fillWidth: true; label: "Assistants"; glyph: "@"; current: root.page === 5; onClicked: root.page = 5 }
                NavItem { Layout.fillWidth: true; label: "Datasets"; glyph: "#"; current: root.page === 6; onClicked: root.page = 6 }
                Item { Layout.fillHeight: true }
                NavItem { Layout.fillWidth: true; label: "Hardware"; glyph: "~"; current: root.page === 7; onClicked: root.page = 7 }
                NavItem { Layout.fillWidth: true; label: "Settings"; glyph: "*"; current: root.page === 8; onClicked: root.page = 8 }

                Rectangle { Layout.fillWidth: true; Layout.topMargin: 6; height: 1; color: Theme.border }
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.topMargin: 6
                    spacing: 2
                    LLabel {
                        kind: "faint"
                        text: root.chatRuntimes.length + " model" + (root.chatRuntimes.length === 1 ? "" : "s") + " loaded"
                    }
                    LLabel {
                        kind: "faint"
                        text: root.gateway.running ? "API on :" + root.gateway.port : "API off"
                    }
                }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // The model bar: what is loaded, and a picker to load another.
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 52
                color: Theme.bg
                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.border }
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 16
                    anchors.rightMargin: 16
                    spacing: 8

                    Rectangle {
                        id: picker
                        Layout.preferredWidth: 420
                        Layout.preferredHeight: 34
                        radius: Theme.radius
                        color: pickerMouse.containsMouse ? Theme.hover : Theme.raised
                        border.color: Theme.border
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 12
                            anchors.rightMargin: 12
                            LLabel {
                                Layout.fillWidth: true
                                elide: Text.ElideRight
                                wrapMode: Text.NoWrap
                                text: root.chatRuntimes.length ? "Load another model" : "Select a model to load"
                                kind: root.chatRuntimes.length ? "dim" : "body"
                            }
                            LLabel { kind: "faint"; text: "Ctrl+L" }
                        }
                        MouseArea { id: pickerMouse; anchors.fill: parent; hoverEnabled: true; onClicked: modelMenu.open() }
                    }

                    Repeater {
                        model: root.runtimes
                        delegate: Rectangle {
                            required property var modelData
                            Layout.preferredHeight: 30
                            Layout.preferredWidth: chip.implicitWidth + 20
                            radius: Theme.radius
                            color: Theme.panel
                            border.color: Theme.borderStrong
                            RowLayout {
                                id: chip
                                anchors.centerIn: parent
                                spacing: 8
                                Rectangle {
                                    width: 7; height: 7; radius: 4
                                    color: modelData.state === "ready" ? Theme.white : "transparent"
                                    border.color: Theme.textDim; border.width: modelData.state === "ready" ? 0 : 1
                                }
                                LLabel { text: modelData.alias + (modelData.embedding ? " (embeddings)" : ""); wrapMode: Text.NoWrap }
                                LLabel { kind: "faint"; text: modelData.state === "ready" ? "" : modelData.state; visible: text !== "" }
                                Text {
                                    text: "eject"
                                    color: ejectMouse.containsMouse ? Theme.white : Theme.textFaint
                                    font.pixelSize: Theme.fontSmall
                                    MouseArea {
                                        id: ejectMouse; anchors.fill: parent; hoverEnabled: true
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: root.api("runtime.unload", { id: modelData.id }, () => root.refreshRuntimes())
                                    }
                                }
                            }
                        }
                    }
                    Item { Layout.fillWidth: true }
                }
            }

            StackLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: root.page
                ChatPage { id: chatPage; app: root }
                DiscoverPage { app: root }
                ModelsPage { app: root }
                EnginesPage { app: root }
                DeveloperPage { app: root }
                AssistantsPage { app: root }
                DatasetsPage { app: root }
                HardwarePage { app: root }
                SettingsPage { app: root }
            }
        }
    }

    Shortcut { sequence: "Ctrl+L"; onActivated: modelMenu.open() }

    // ---- the model picker ---------------------------------------------------------------
    Popup {
        id: modelMenu
        x: 224
        y: 48
        width: 560
        height: Math.min(460, root.height - 80)
        padding: 8
        modal: true
        focus: true
        onOpened: { filter.text = ""; filter.forceActiveFocus(); root.refreshModels(); }
        background: Rectangle { color: Theme.panel; radius: Theme.radius + 2; border.color: Theme.borderStrong }
        ColumnLayout {
            anchors.fill: parent
            spacing: 8
            LField { id: filter; Layout.fillWidth: true; placeholderText: "Filter your models" }
            LList {
                Layout.fillWidth: true
                Layout.fillHeight: true
                model: root.models.filter(m => m.kind !== "projector" &&
                    (filter.text === "" || (m.name + " " + m.repo).toLowerCase().indexOf(filter.text.toLowerCase()) >= 0))
                delegate: Rectangle {
                    required property var modelData
                    width: ListView.view.width
                    height: 46
                    radius: Theme.radius
                    color: rowMouse.containsMouse ? Theme.hover : "transparent"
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
                        LBadge { text: modelData.arch || "?" }
                        LBadge { text: modelData.quant || "GGUF"; visible: true }
                        LLabel { kind: "dim"; text: modelData.size }
                    }
                    MouseArea {
                        id: rowMouse; anchors.fill: parent; hoverEnabled: true
                        onClicked: { modelMenu.close(); root.openLoad(modelData); }
                    }
                }
                LLabel {
                    anchors.centerIn: parent
                    visible: parent.count === 0
                    kind: "dim"
                    text: root.models.length ? "Nothing matches." : "No models yet: find one in Discover."
                }
            }
        }
    }

    LoadDialog { id: loadDialog; app: root }

    // ---- notices ------------------------------------------------------------------------
    Rectangle {
        id: toast
        property string message: ""
        function show(text) { message = text; opacity = 1; hide.restart(); }
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 24
        width: Math.min(640, toastText.implicitWidth + 32)
        height: toastText.implicitHeight + 20
        radius: Theme.radius
        color: Theme.selected
        border.color: Theme.borderStrong
        opacity: 0
        visible: opacity > 0
        Behavior on opacity { NumberAnimation { duration: 160 } }
        Text {
            id: toastText
            anchors.centerIn: parent
            width: Math.min(608, implicitWidth)
            text: toast.message
            color: Theme.text
            font.pixelSize: Theme.fontBody
            wrapMode: Text.WordWrap
        }
        Timer { id: hide; interval: 4200; onTriggered: toast.opacity = 0 }
    }

    // ---- screenshots for checking the look (HNXLAB_SCREENSHOTS=dir) ----------------------
    // HNXLAB_DEMO_PROMPT: first load the newest model, start the API server and ask it this.
    Timer {
        id: screenshots
        property string dir: ""
        property int index: 0
        property bool shoot: false
        property int warmup: 0
        function start(d) {
            dir = d; index = 0; shoot = false;
            var prompt = lab.env("HNXLAB_DEMO_PROMPT");
            if (prompt !== "") {
                warmup = 40;
                root.api("models.list", {}, ms => {
                    var m = ms.find(x => x.kind === "llm");
                    if (!m) return;
                    root.api("runtime.load", { model: m.path, alias: m.name, params: { context: 4096, gpu_layers: 0 } }, () => {});
                    root.api("gateway.start", { port: 4848 }, g => root.gateway = g);
                    demoAsk.prompt = prompt;
                    demoAsk.start();
                });
            }
            running = true;
        }
        interval: 700
        repeat: true
        onTriggered: {
            if (warmup > 0) { warmup -= 1; return; }
            if (index > 9) { running = false; Qt.quit(); return; }
            if (!shoot) {
                if (index === 9) { root.page = 2; if (root.models.length) root.openLoad(root.models[0]); warmup = 3; }
                else root.page = index;
                shoot = true;
                return;
            }
            var n = index;
            (n === 9 ? root.contentItem.parent : shell).grabToImage(function(result) { result.saveToFile(dir + "/page-" + n + ".png"); });
            index += 1;
            shoot = false;
        }
    }
    Timer {
        id: demoAsk
        property string prompt: ""
        interval: 500
        repeat: true
        onTriggered: {
            if (!root.runtimes.some(r => r.state === "ready")) return;
            running = false;
            var alias = root.runtimes[0].alias;
            // HNXLAB_DEMO_SPLIT: the split view, the prompt sent to both chats.
            if (lab.env("HNXLAB_DEMO_SPLIT") !== "") { chatPage.split = true; chatPage.demoSend(prompt); return; }
            root.api("chat.create", { model: alias, params: { temperature: 0.3, max_tokens: 160 } }, c => {
                root.api("chat.send", { conversation: c.id, text: prompt }, () => {});
            });
        }
    }
}
