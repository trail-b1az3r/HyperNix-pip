import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import QtQuick.Layouts
import "../controls"
import "../Theme.js" as Theme

Item {
    id: page
    property var app
    readonly property var s: app.settings || ({})

    function save(patch) { var r = app.sync("settings.set", patch); if (r) app.settings = r; }

    FolderDialog {
        id: dlDialog
        onAccepted: page.save({ download_dir: decodeURIComponent(selectedFolder.toString().replace(/^file:\/\//, "")) })
    }

    ScrollView {
        anchors.fill: parent
        contentWidth: availableWidth
        ColumnLayout {
            x: 18
            y: 18
            width: Math.min(760, parent.width - 36)
            spacing: 14

            LLabel { text: "Settings"; kind: "title" }

            LCard {
                Layout.fillWidth: true
                ColumnLayout {
                    width: parent.width
                    spacing: 8
                    LLabel { text: "Hugging Face"; kind: "heading" }
                    LLabel { kind: "dim"; Layout.fillWidth: true
                             text: page.s.hf_token === "set" ? "A token is saved (it is never shown again)."
                                 : page.s.hf_token_from_env ? "Using HF_TOKEN from the environment."
                                 : "A token lets you download gated models. It is stored in the data folder, readable only by you." }
                    RowLayout {
                        Layout.fillWidth: true
                        LField { id: token; Layout.fillWidth: true; echoMode: TextInput.Password; placeholderText: "hf_..." }
                        LButton { text: "Save token"; enabled: token.text !== ""; onClicked: { page.save({ hf_token: token.text }); token.text = ""; } }
                        LButton { text: "Forget"; kind: "ghost"; visible: page.s.hf_token === "set"; onClicked: page.save({ hf_token: "" }) }
                    }
                }
            }

            LCard {
                Layout.fillWidth: true
                ColumnLayout {
                    width: parent.width
                    spacing: 8
                    LLabel { text: "Storage"; kind: "heading" }
                    LLabel { kind: "dim"; text: "Downloads go to " + (page.s.models_dir || ""); Layout.fillWidth: true; wrapMode: Text.WrapAnywhere }
                    RowLayout {
                        LButton { text: "Change"; onClicked: dlDialog.open() }
                        LButton { text: "Default"; kind: "ghost"; onClicked: page.save({ download_dir: "" }) }
                    }
                    LLabel { kind: "faint"; text: "Data folder: " + (page.s.data_dir || ""); Layout.fillWidth: true; wrapMode: Text.WrapAnywhere }
                }
            }

            LCard {
                Layout.fillWidth: true
                ColumnLayout {
                    width: parent.width
                    spacing: 8
                    LLabel { text: "New chats"; kind: "heading" }
                    LLabel { text: "Default system prompt"; kind: "dim" }
                    LArea { id: sys; Layout.fillWidth: true; text: page.s.default_system_prompt || ""; area.onEditingFinished: page.save({ default_system_prompt: text }) }
                    ParamRow { label: "Temperature"; from: 0; to: 2; value: (page.s.chat_defaults || {}).temperature ?? 0.7
                               onMoved: (v) => page.save({ chat_defaults: { temperature: v } }) }
                    ParamRow { label: "Top P"; from: 0; to: 1; value: (page.s.chat_defaults || {}).top_p ?? 0.95
                               onMoved: (v) => page.save({ chat_defaults: { top_p: v } }) }
                    ParamRow { label: "Response limit"; hint: "0 is no limit"; from: 0; to: 8192; step: 64; decimals: 0
                               value: (page.s.chat_defaults || {}).max_tokens ?? 0; onMoved: (v) => page.save({ chat_defaults: { max_tokens: Math.round(v) } }) }
                }
            }

            LCard {
                Layout.fillWidth: true
                ColumnLayout {
                    width: parent.width
                    spacing: 8
                    LLabel { text: "Loading"; kind: "heading" }
                    LSwitch { text: "Load a model when a chat or API request names it"; checked: page.s.jit_load !== false
                              onToggled: page.save({ jit_load: checked }) }
                    ParamRow { label: "Unload an idle model after"; hint: "Models loaded on demand; 0 keeps them"
                               enabled: page.s.jit_load !== false; from: 0; to: 240; step: 5; decimals: 0; suffix: " min"
                               value: page.s.jit_ttl_minutes ?? 60; onMoved: (v) => page.save({ jit_ttl_minutes: Math.round(v) }) }
                    LSwitch { text: "Keep one on-demand model: loading another unloads it"; checked: page.s.jit_auto_evict !== false
                              enabled: page.s.jit_load !== false; onToggled: page.save({ jit_auto_evict: checked }) }
                    LSwitch { text: "Start the API server when the app opens"; checked: !!(page.s.gateway || {}).autostart
                              onToggled: page.save({ gateway: { autostart: checked } }) }
                    ParamRow { label: "Default context length"; hint: "0 uses the model's, up to 8192"; from: 0; to: 32768; step: 512; decimals: 0
                               value: (page.s.load_defaults || {}).context || 0; onMoved: (v) => page.save({ load_defaults: { context: Math.round(v) } }) }
                }
            }

            LCard {
                Layout.fillWidth: true
                ColumnLayout {
                    width: parent.width
                    spacing: 8
                    LLabel { text: "Tools (MCP servers)"; kind: "heading" }
                    LLabel {
                        kind: "dim"
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: "MCP servers give the model tools in chats. A server listed here runs on this computer with your "
                              + "permissions, so add only ones you trust. The model asks before each call unless the server "
                              + "has \"trusted\": true. Local: {\"command\", \"args\", \"env\"}. Remote: {\"url\", \"headers\"}."
                    }
                    LSwitch { text: "Offer the tools in chats"; checked: page.s.tools_in_chat !== false
                              onToggled: page.save({ tools_in_chat: checked }) }
                    LSwitch { text: "Ask before each tool call (servers marked trusted never ask)"; checked: page.s.tools_confirm !== false
                              onToggled: page.save({ tools_confirm: checked }) }
                    Repeater {
                        model: page.app.mcp
                        delegate: RowLayout {
                            required property var modelData
                            Layout.fillWidth: true
                            spacing: 8
                            LLabel { text: modelData.name; font.weight: Font.DemiBold }
                            LBadge { text: modelData.kind }
                            LBadge { text: modelData.state }
                            LBadge { visible: modelData.trusted; text: "trusted" }
                            LLabel {
                                Layout.fillWidth: true
                                kind: "faint"
                                elide: Text.ElideRight
                                text: modelData.state === "ready" ? modelData.tools.map(t => t.name).join(", ")
                                                                 : (modelData.error || "").split("\n")[0]
                            }
                        }
                    }
                    LLabel { visible: page.app.mcp.length === 0; kind: "faint"; text: "No servers yet." }
                    LLabel { text: "mcp.json"; kind: "dim" }
                    LArea {
                        id: mcpText
                        Layout.fillWidth: true
                        maxHeight: 260
                        monospace: true
                        Component.onCompleted: text = JSON.stringify(page.app.sync("mcp.config", {}) || { mcpServers: {} }, null, 2)
                    }
                    RowLayout {
                        LButton {
                            text: "Save and restart servers"; kind: "primary"
                            onClicked: {
                                var cfg;
                                try { cfg = JSON.parse(mcpText.text); } catch (e) { page.app.notify("mcp.json is not valid JSON: " + e.message); return; }
                                page.app.api("mcp.setConfig", { config: cfg }, r => { page.app.mcp = r; page.app.notify("Saved; servers are starting"); });
                            }
                        }
                        LButton { text: "Restart"; kind: "ghost"; onClicked: page.app.api("mcp.reload", {}, r => page.app.mcp = r) }
                    }
                }
            }

            LCard {
                Layout.fillWidth: true
                ColumnLayout {
                    width: parent.width
                    spacing: 4
                    LLabel { text: "About"; kind: "heading" }
                    LLabel { kind: "dim"; text: "HyperNix Lab " + page.app.labVersion + ": a C++ core, Rust, Qt and QML. Dark theme only." }
                }
            }
            Item { height: 18 }
        }
    }
}
