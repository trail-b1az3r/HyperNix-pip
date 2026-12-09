//! Everything the terminal app knows and does: the session, the prompt, the pickers, the keys.
//!
//! The model of it is opencode's terminal UI: one session at a time, a transcript, a prompt at
//! the bottom, a status line, a leader key (ctrl+x) in front of most actions, slash commands
//! with a filtered menu, a command palette (ctrl+p) and filtered pickers for sessions, models
//! and engines. All of the work is the Lab's core, through the same calls the desktop app makes.

use crate::core::Core;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::{Duration, Instant};

pub const LEADER_TIMEOUT: Duration = Duration::from_millis(1500);

/// A slash command: name, argument hint, what it does.
pub struct Command {
    pub name: &'static str,
    pub args: &'static str,
    pub about: &'static str,
    pub keys: &'static str,
}

pub const COMMANDS: &[Command] = &[
    Command { name: "new", args: "", about: "start a new session", keys: "ctrl+x n" },
    Command { name: "sessions", args: "", about: "switch session", keys: "ctrl+x l" },
    Command { name: "models", args: "", about: "pick a model (it is loaded)", keys: "ctrl+x m" },
    Command { name: "engines", args: "", about: "pick the engine new loads use", keys: "ctrl+x g" },
    Command { name: "ps", args: "", about: "loaded models", keys: "ctrl+x s" },
    Command { name: "unload", args: "[all]", about: "unload the session's model, or all", keys: "" },
    Command { name: "system", args: "<prompt>", about: "set the session's system prompt", keys: "" },
    Command { name: "tools", args: "[on|off]", about: "MCP tools: list them, or turn them on or off here", keys: "ctrl+x t" },
    Command { name: "set", args: "<param> <value>", about: "temperature, top_p, top_k, min_p, max_tokens...", keys: "" },
    Command { name: "rename", args: "<title>", about: "rename the session", keys: "" },
    Command { name: "delete", args: "", about: "delete the session", keys: "" },
    Command { name: "undo", args: "", about: "take back the last message", keys: "ctrl+x u" },
    Command { name: "retry", args: "", about: "answer the last message again", keys: "ctrl+x r" },
    Command { name: "export", args: "[file]", about: "write the session as Markdown", keys: "ctrl+x x" },
    Command { name: "editor", args: "", about: "write the prompt in $EDITOR", keys: "ctrl+x e" },
    Command { name: "sidebar", args: "", about: "show or hide the session panel", keys: "ctrl+x b" },
    Command { name: "help", args: "", about: "keys and commands", keys: "ctrl+x ?" },
    Command { name: "quit", args: "", about: "leave", keys: "ctrl+x q" },
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PickerKind {
    Palette,
    Sessions,
    Models,
    Engines,
    Loaded,
    Tools,
    Help,
}

pub struct Item {
    pub label: String,
    pub detail: String,
    pub value: Value,
}

pub struct Picker {
    pub kind: PickerKind,
    pub title: String,
    pub items: Vec<Item>,
    pub filter: String,
    pub selected: usize,
    pub hint: String,
}

impl Picker {
    pub fn visible(&self) -> Vec<usize> {
        let words: Vec<String> = self.filter.to_lowercase().split_whitespace().map(str::to_string).collect();
        (0..self.items.len())
            .filter(|&i| {
                let hay = format!("{} {}", self.items[i].label, self.items[i].detail).to_lowercase();
                words.iter().all(|w| hay.contains(w.as_str()))
            })
            .collect()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Msg {
    pub id: i64,
    pub role: String,
    pub content: String,
    pub reasoning: String,
    pub meta: Value,
    pub streaming: bool,
}

/// What the main loop must do outside the app (it owns the terminal).
pub enum Effect {
    None,
    Quit,
    Editor,
}

pub struct App {
    pub core: Core,
    pub sessions: Vec<Value>,
    pub current: Option<i64>,
    pub title: String,
    pub session_model: String,
    pub system_prompt: String,
    pub params: Value,
    pub messages: Vec<Msg>,
    pub input: String,
    pub cursor: usize,
    pub history: Vec<String>,
    pub history_at: Option<usize>,
    pub scroll: usize,
    pub leader: Option<Instant>,
    pub picker: Option<Picker>,
    pub slash_selected: usize,
    pub sidebar: bool,
    pub notice: Option<(String, Instant)>,
    pub status: String,
    pub runtimes: Vec<Value>,
    pub engines: Vec<Value>,
    pub engine: Option<String>,
    pub streaming: Option<i64>,
    pub version: String,
    /// Tool calls of answers being written, by message, as the core reports them.
    pub live_tools: HashMap<i64, Vec<Value>>,
    /// Tool calls waiting for a yes or no: {conversation, message, call}.
    pub asking: Vec<Value>,
}

pub fn ok(reply: &str) -> Result<Value, String> {
    let v: Value = serde_json::from_str(reply).map_err(|e| e.to_string())?;
    if v["ok"] == true {
        Ok(v["result"].clone())
    } else {
        Err(v["error"].as_str().unwrap_or("the core said no").to_string())
    }
}

fn text(v: &Value, k: &str) -> String {
    v[k].as_str().unwrap_or("").to_string()
}

impl App {
    pub fn new(core: Core) -> App {
        let mut app = App {
            core,
            sessions: vec![],
            current: None,
            title: String::new(),
            session_model: String::new(),
            system_prompt: String::new(),
            params: json!({}),
            messages: vec![],
            input: String::new(),
            cursor: 0,
            history: vec![],
            history_at: None,
            scroll: 0,
            leader: None,
            picker: None,
            slash_selected: 0,
            sidebar: false,
            notice: None,
            status: String::new(),
            runtimes: vec![],
            engines: vec![],
            engine: None,
            streaming: None,
            version: String::new(),
            live_tools: HashMap::new(),
            asking: vec![],
        };
        app.version = app.call("app.info", json!({})).map(|v| text(&v, "version")).unwrap_or_default();
        app.refresh();
        // Start with the model the newest session used, as the desktop app's last pick carries over.
        app.session_model = app.sessions.iter().map(|s| text(s, "model")).find(|m| !m.is_empty()).unwrap_or_default();
        app
    }

    pub fn call(&self, method: &str, args: Value) -> Result<Value, String> {
        ok(&self.core.call(method, &args.to_string()))
    }

    pub fn notify(&mut self, s: impl Into<String>) {
        self.notice = Some((s.into(), Instant::now()));
    }

    /// The tool call of this session that waits for an answer, if any.
    pub fn waiting_call(&self) -> Option<&Value> {
        self.asking.iter().find(|a| a["conversation"].as_i64() == self.current).map(|a| &a["call"])
    }

    /// The tool calls to show under a message: live ones while it is written, then the saved ones.
    pub fn tools_of(&self, m: &Msg) -> Vec<Value> {
        if let Some(t) = self.live_tools.get(&m.id) {
            return t.clone();
        }
        m.meta["tool_calls"].as_array().cloned().unwrap_or_default().into_iter()
            .map(|mut c| {
                c["state"] = json!("done");
                c
            })
            .collect()
    }

    /// Answers the waiting tool call.
    pub fn decide(&mut self, allow: bool) {
        let Some(call) = self.waiting_call().cloned() else { return };
        let id = text(&call, "id");
        self.asking.retain(|a| a["call"]["id"] != call["id"]);
        let _ = self.try_call("chat.toolDecision", json!({ "call": id, "allow": allow }));
        self.notify(if allow { format!("running {}", text(&call, "tool")) } else { format!("declined {}", text(&call, "tool")) });
    }

    fn try_call(&mut self, method: &str, args: Value) -> Option<Value> {
        match self.call(method, args) {
            Ok(v) => Some(v),
            Err(e) => {
                self.notify(format!("error: {e}"));
                None
            }
        }
    }

    pub fn refresh(&mut self) {
        self.sessions = self.call("chat.conversations", json!({})).ok().and_then(|v| v.as_array().cloned()).unwrap_or_default();
        self.runtimes = self.call("runtime.list", json!({})).ok().and_then(|v| v.as_array().cloned()).unwrap_or_default();
        self.engines = self.call("engines.list", json!({})).ok().and_then(|v| v.as_array().cloned()).unwrap_or_default();
    }

    // ---- sessions ---------------------------------------------------------------------------

    pub fn open_session(&mut self, id: i64) {
        let Some(c) = self.try_call("chat.update", json!({ "id": id })) else { return };
        self.current = Some(id);
        self.title = text(&c, "title");
        self.session_model = text(&c, "model");
        self.system_prompt = text(&c, "system_prompt");
        self.params = serde_json::from_str(c["params"].as_str().unwrap_or("{}")).unwrap_or(json!({}));
        self.reload_messages();
        self.scroll = 0;
    }

    pub fn reload_messages(&mut self) {
        let Some(id) = self.current else {
            self.messages.clear();
            return;
        };
        let rows = self.call("chat.messages", json!({ "conversation": id })).ok().and_then(|v| v.as_array().cloned());
        self.messages = rows
            .unwrap_or_default()
            .iter()
            .map(|m| Msg {
                id: m["id"].as_i64().unwrap_or(0),
                role: text(m, "role"),
                content: text(m, "content"),
                reasoning: m["meta"]["reasoning"].as_str().unwrap_or("").to_string(),
                meta: m["meta"].clone(),
                streaming: m["meta"].get("streaming").is_some(),
            })
            .collect();
        self.streaming = self.messages.iter().rev().find(|m| m.streaming).map(|m| m.id);
    }

    pub fn new_session(&mut self) {
        self.current = None;
        self.title.clear();
        self.system_prompt.clear();
        self.params = json!({});
        self.messages.clear();
        self.streaming = None;
        self.scroll = 0;
        // The model carries over: a new session talks to the same one.
    }

    fn ensure_session(&mut self, first_text: &str) -> Option<i64> {
        if let Some(id) = self.current {
            return Some(id);
        }
        let first_line = first_text.lines().next().unwrap_or("New chat");
        let mut title: String = first_line.chars().take(60).collect();
        if first_line.chars().count() > 60 {
            title = format!("{}…", title.trim_end());
        }
        if title.trim().is_empty() {
            title = "New chat".into();
        }
        let c = self.try_call("chat.create", json!({ "title": title, "model": self.session_model,
                                                     "system_prompt": self.system_prompt, "params": self.params }))?;
        let id = c["id"].as_i64()?;
        self.current = Some(id);
        self.title = text(&c, "title");
        self.refresh();
        Some(id)
    }

    fn save_session(&mut self) {
        if let Some(id) = self.current {
            let _ = self.try_call("chat.update", json!({ "id": id, "model": self.session_model,
                                                         "system_prompt": self.system_prompt, "params": self.params }));
        }
    }

    // ---- models -----------------------------------------------------------------------------

    /// The runtime serving the session's model, if it is loaded.
    pub fn session_runtime(&self) -> Option<&Value> {
        if self.session_model.is_empty() {
            return self.runtimes.iter().find(|r| r["state"] == "ready" && r["embedding"] != true);
        }
        self.runtimes.iter().find(|r| r["alias"] == self.session_model.as_str() || r["model"] == self.session_model.as_str())
    }

    pub fn engine_for(&self, arch: &str) -> Option<String> {
        if let Some(e) = &self.engine {
            return Some(e.clone());
        }
        // HyperNix0xV4 runs on Strife (or the HyperNix fork); stock llama.cpp cannot load it.
        if arch.starts_with("hnx0xv4") {
            if let Some(s) = self.engines.iter().find(|e| e["kind"] == "strife" && e["state"] == "ready") {
                return s["id"].as_str().map(str::to_string);
            }
        }
        None
    }

    pub fn use_model(&mut self, model: &Value) {
        let path = text(model, "path");
        self.refresh();
        if let Some(r) = self.runtimes.iter().find(|r| r["model"] == path.as_str()) {
            self.session_model = text(r, "alias");
            self.save_session();
            self.notify(format!("using {}", self.session_model));
            return;
        }
        let mut args = json!({ "model": path });
        if let Some(e) = self.engine_for(&text(model, "arch")) {
            args["engine"] = json!(e);
        }
        if let Some(r) = self.try_call("runtime.load", args) {
            self.session_model = text(&r, "alias");
            self.save_session();
            self.status = format!("loading {}", self.session_model);
            self.refresh();
        }
    }

    // ---- sending ----------------------------------------------------------------------------

    pub fn submit(&mut self) -> Effect {
        let raw = self.input.clone();
        if raw.trim().is_empty() {
            return Effect::None;
        }
        if raw.starts_with('/') && !raw.starts_with("//") {
            let line = raw.trim().to_string();
            let (name, rest) = line[1..].split_once(char::is_whitespace).unwrap_or((&line[1..], ""));
            // A partial name runs the command the menu has selected.
            let matches = slash_matches(name);
            let name = if COMMANDS.iter().any(|c| c.name == name) {
                name.to_string()
            } else if let Some(c) = matches.get(self.slash_selected.min(matches.len().saturating_sub(1))) {
                c.name.to_string()
            } else {
                self.notify(format!("no command /{name}: /help lists them"));
                return Effect::None;
            };
            self.set_input(String::new());
            return self.run(&name, rest.trim());
        }
        let message = raw.strip_prefix('/').map(str::to_string).unwrap_or(raw);
        if self.streaming.is_some() {
            self.notify("still answering: esc stops it");
            return Effect::None;
        }
        if let Some(r) = self.session_runtime() {
            if r["state"] == "loading" {
                self.notify(format!("{} is still loading", text(r, "alias")));
                return Effect::None;
            }
        }
        let Some(id) = self.ensure_session(&message) else { return Effect::None };
        if self.history.last() != Some(&message) {
            self.history.push(message.clone());
        }
        self.history_at = None;
        self.set_input(String::new());
        if let Some(r) = self.try_call("chat.send", json!({ "conversation": id, "text": message })) {
            self.reload_messages();
            self.streaming = r["message"].as_i64();
            self.scroll = 0;
        }
        Effect::None
    }

    pub fn run(&mut self, name: &str, arg: &str) -> Effect {
        match name {
            "new" => self.new_session(),
            "sessions" => self.open_picker(PickerKind::Sessions),
            "models" => self.open_picker(PickerKind::Models),
            "engines" => self.open_picker(PickerKind::Engines),
            "ps" => self.open_picker(PickerKind::Loaded),
            "help" => self.open_picker(PickerKind::Help),
            "sidebar" => self.sidebar = !self.sidebar,
            "tools" => match arg {
                "on" | "off" => {
                    if arg == "on" {
                        if let Some(o) = self.params.as_object_mut() {
                            o.remove("tools");
                        }
                    } else {
                        self.params["tools"] = json!(false);
                    }
                    self.save_session();
                    self.notify(format!("tools {arg} for this session"));
                }
                _ => self.open_picker(PickerKind::Tools),
            },
            "quit" => return Effect::Quit,
            "editor" => return Effect::Editor,
            "unload" => {
                if arg == "all" {
                    let _ = self.try_call("runtime.unloadAll", json!({}));
                    self.notify("unloaded every model");
                } else if let Some(id) = self.session_runtime().map(|r| text(r, "id")) {
                    let _ = self.try_call("runtime.unload", json!({ "id": id }));
                    self.notify("unloaded");
                } else {
                    self.notify("the session's model is not loaded");
                }
                self.refresh();
            }
            "system" => {
                self.system_prompt = arg.to_string();
                self.save_session();
                self.notify(if arg.is_empty() { "system prompt cleared" } else { "system prompt set" });
            }
            "set" => {
                let mut parts = arg.split_whitespace();
                match (parts.next(), parts.next()) {
                    (Some(k), Some(v)) => {
                        let value = v.parse::<f64>().map(|f| json!(f)).unwrap_or(json!(v));
                        self.params[k] = value;
                        self.save_session();
                        self.notify(format!("{k} = {v}"));
                    }
                    (Some(k), None) => {
                        if let Some(o) = self.params.as_object_mut() {
                            o.remove(k);
                        }
                        self.save_session();
                        self.notify(format!("{k} back to the default"));
                    }
                    _ => self.notify("usage: /set <param> <value>"),
                }
            }
            "rename" => {
                if let (Some(id), false) = (self.current, arg.is_empty()) {
                    if self.try_call("chat.update", json!({ "id": id, "title": arg })).is_some() {
                        self.title = arg.to_string();
                        self.refresh();
                    }
                } else {
                    self.notify("usage: /rename <title> (in a session)");
                }
            }
            "delete" => {
                if let Some(id) = self.current {
                    let _ = self.try_call("chat.delete", json!({ "id": id }));
                    self.new_session();
                    self.refresh();
                    self.notify("session deleted");
                }
            }
            "undo" => self.undo(),
            "retry" => {
                if let Some(id) = self.current {
                    if self.streaming.is_some() {
                        self.notify("still answering: esc stops it");
                    } else if let Some(r) = self.try_call("chat.regenerate", json!({ "conversation": id })) {
                        self.reload_messages();
                        self.streaming = r["message"].as_i64();
                    }
                }
            }
            "export" => self.export(arg),
            _ => self.notify(format!("no command /{name}")),
        }
        Effect::None
    }

    fn undo(&mut self) {
        if self.streaming.is_some() {
            self.notify("still answering: esc stops it");
            return;
        }
        let Some(last) = self.messages.iter().rev().find(|m| m.role == "user").cloned() else {
            self.notify("nothing to undo");
            return;
        };
        if self.try_call("chat.truncate", json!({ "message": last.id })).is_some() {
            self.reload_messages();
            self.set_input(last.content);
            self.notify("undone: the message is back in the prompt");
        }
    }

    fn export(&mut self, arg: &str) {
        let Some(id) = self.current else {
            self.notify("nothing to export yet");
            return;
        };
        let Some(md) = self.try_call("chat.export", json!({ "conversation": id })) else { return };
        let name = if arg.is_empty() {
            let safe: String = self.title.chars().map(|c| if c.is_alphanumeric() { c } else { '-' }).collect();
            format!("{}.md", safe.trim_matches('-').chars().take(48).collect::<String>())
        } else {
            arg.to_string()
        };
        match std::fs::write(&name, md.as_str().unwrap_or("")) {
            Ok(()) => self.notify(format!("wrote {name}")),
            Err(e) => self.notify(format!("error: {name}: {e}")),
        }
    }

    pub fn interrupt(&mut self) {
        if let (Some(id), Some(_)) = (self.current, self.streaming) {
            let _ = self.try_call("chat.stop", json!({ "conversation": id }));
            self.notify("stopped");
        }
    }

    // ---- core events ------------------------------------------------------------------------

    pub fn on_core_event(&mut self, kind: &str, payload: &str) {
        let v: Value = serde_json::from_str(payload).unwrap_or(Value::Null);
        match kind {
            "chat.done" if v["conversation"].as_i64() != self.current => {
                let id = v["message"].as_i64().unwrap_or(0);
                self.live_tools.remove(&id);
                self.asking.retain(|a| a["message"].as_i64() != Some(id));
            }
            "chat.token" | "chat.status" if v["conversation"].as_i64() != self.current => {}
            "chat.token" => {
                let id = v["message"].as_i64().unwrap_or(0);
                if let Some(m) = self.messages.iter_mut().find(|m| m.id == id) {
                    m.content.push_str(v["delta"].as_str().unwrap_or(""));
                    m.reasoning.push_str(v["reasoning"].as_str().unwrap_or(""));
                }
                self.status.clear();
            }
            "chat.status" => self.status = text(&v, "status"),
            "chat.tool" => {
                let message = v["message"].as_i64().unwrap_or(0);
                let mut call = v["call"].clone();
                let state = text(&v, "state");
                call["state"] = json!(state);
                let list = self.live_tools.entry(message).or_default();
                match list.iter_mut().find(|c| c["id"] == call["id"]) {
                    Some(c) => *c = call.clone(),
                    None => list.push(call.clone()),
                }
                self.asking.retain(|a| a["call"]["id"] != call["id"]);
                if state == "asking" {
                    self.asking.push(json!({ "conversation": v["conversation"], "message": message, "call": call }));
                    if v["conversation"].as_i64() != self.current {
                        let title = self.sessions.iter().find(|s| s["id"] == v["conversation"]).map(|s| text(s, "title")).unwrap_or_default();
                        self.notify(format!("a tool call in \"{title}\" waits for you: ctrl+x l"));
                    } else {
                        self.scroll = 0;
                    }
                }
            }
            "chat.done" => {
                let id = v["message"].as_i64().unwrap_or(0);
                if let Some(m) = self.messages.iter_mut().find(|m| m.id == id) {
                    m.content = text(&v, "content");
                    m.meta = v["meta"].clone();
                    m.reasoning = v["meta"]["reasoning"].as_str().unwrap_or("").to_string();
                    m.streaming = false;
                }
                if self.streaming == Some(id) {
                    self.streaming = None;
                }
                self.live_tools.remove(&id);
                self.asking.retain(|a| a["message"].as_i64() != Some(id));
                self.status.clear();
                self.refresh();
            }
            "runtime.state" => {
                if v["alias"] == self.session_model.as_str() {
                    match v["state"].as_str() {
                        Some("ready") => {
                            self.status.clear();
                            self.notify(format!("{} is ready", self.session_model));
                        }
                        Some("failed") => {
                            self.status.clear();
                            let first = text(&v, "error").lines().last().unwrap_or("").to_string();
                            self.notify(format!("error: {} did not load: {first}", self.session_model));
                        }
                        _ => {}
                    }
                }
                self.refresh();
            }
            "runtime.unloaded" | "runtime.expired" | "engine.state" => self.refresh(),
            _ => {}
        }
    }

    // ---- pickers ----------------------------------------------------------------------------

    pub fn open_picker(&mut self, kind: PickerKind) {
        self.refresh();
        let (title, hint, items): (&str, &str, Vec<Item>) = match kind {
            PickerKind::Palette => ("Commands", "enter run", COMMANDS
                .iter()
                .map(|c| Item { label: format!("/{} {}", c.name, c.args).trim_end().to_string(),
                                detail: format!("{}{}", c.about, if c.keys.is_empty() { String::new() } else { format!("  {}", c.keys) }),
                                value: json!(c.name) })
                .collect()),
            PickerKind::Sessions => ("Sessions", "enter open · ctrl+d delete · ctrl+f pin", self.sessions
                .iter()
                .map(|s| Item { label: format!("{}{}", if s["pinned"].as_i64().unwrap_or(0) != 0 { "· " } else { "" }, text(s, "title")),
                                detail: format!("{}  {}", ago(s["updated"].as_i64().unwrap_or(0)), text(s, "model")),
                                value: s.clone() })
                .collect()),
            PickerKind::Models => {
                let models = self.call("models.list", json!({})).ok().and_then(|v| v.as_array().cloned()).unwrap_or_default();
                ("Models", "enter load and use", models
                    .into_iter()
                    .filter(|m| m["kind"] != "projector")
                    .map(|m| {
                        let loaded = self.runtimes.iter().any(|r| r["model"] == m["path"]);
                        Item { label: format!("{}{}", if loaded { "● " } else { "  " }, text(&m, "name")),
                               detail: [text(&m, "arch"), text(&m, "quant"), text(&m, "size")].iter()
                                   .filter(|s| !s.is_empty()).cloned().collect::<Vec<_>>().join(" · "),
                               value: m }
                    })
                    .collect())
            }
            PickerKind::Engines => ("Engines", "enter use for new loads", std::iter::once(Item {
                    label: "automatic".into(), detail: "the default engine; Strife for HyperNix0xV4".into(), value: Value::Null })
                .chain(self.engines.iter().filter(|e| e["state"] == "ready").map(|e| Item {
                    label: format!("{}{}", text(e, "name"), if e["default"] == true { "  (default)" } else { "" }),
                    detail: format!("{} · {}", text(e, "kind"), text(e, "version")),
                    value: e["id"].clone() }))
                .collect()),
            PickerKind::Loaded => ("Loaded models", "enter use · ctrl+d unload", self.runtimes
                .iter()
                .map(|r| Item { label: text(r, "alias"),
                                detail: format!("{} · {} · {}", text(r, "state"), text(r, "engine_name"),
                                                if r["jit"] == true { "on demand" } else { "loaded" }),
                                value: r.clone() })
                .collect()),
            PickerKind::Tools => {
                let servers = self.call("mcp.status", json!({})).ok().and_then(|v| v.as_array().cloned()).unwrap_or_default();
                let off = self.params["tools"] == false;
                let title = if off { "Tools (off in this session: /tools on)" } else { "Tools" };
                let mut items = vec![];
                for s in &servers {
                    let state = if s["disabled"] == true { "disabled".to_string() } else { text(s, "state") };
                    let err = text(s, "error");
                    items.push(Item { label: text(s, "name"),
                                      detail: format!("{} · {}{}{}", text(s, "kind"), state,
                                                      if s["trusted"] == true { " · trusted" } else { "" },
                                                      if err.is_empty() { String::new() } else { format!(" · {err}") }),
                                      value: Value::Null });
                    for t in s["tools"].as_array().into_iter().flatten() {
                        items.push(Item { label: format!("  {}", text(t, "name")), detail: text(t, "description"), value: Value::Null });
                    }
                }
                if items.is_empty() {
                    items.push(Item { label: "no MCP servers".into(),
                                      detail: "add them to mcp.json in the Lab's data folder, or in the desktop app's settings".into(),
                                      value: Value::Null });
                }
                (title, "type to filter", items)
            }
            PickerKind::Help => ("Help", "type to filter", help_items()),
        };
        self.picker = Some(Picker { kind, title: title.into(), items, filter: String::new(), selected: 0, hint: hint.into() });
    }

    fn pick(&mut self) -> Effect {
        let Some(p) = self.picker.take() else { return Effect::None };
        let vis = p.visible();
        let Some(&i) = vis.get(p.selected) else { return Effect::None };
        let v = p.items[i].value.clone();
        match p.kind {
            PickerKind::Palette => return self.run(v.as_str().unwrap_or(""), ""),
            PickerKind::Sessions => {
                if let Some(id) = v["id"].as_i64() {
                    self.open_session(id);
                }
            }
            PickerKind::Models => self.use_model(&v),
            PickerKind::Engines => {
                self.engine = v.as_str().map(str::to_string);
                self.notify(format!("new loads use {}", p.items[i].label));
            }
            PickerKind::Loaded => {
                self.session_model = text(&v, "alias");
                self.save_session();
                self.notify(format!("using {}", self.session_model));
            }
            PickerKind::Help | PickerKind::Tools => {}
        }
        Effect::None
    }

    fn picker_key(&mut self, key: KeyEvent) -> Effect {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let Some(p) = self.picker.as_mut() else { return Effect::None };
        let n = p.visible().len();
        match key.code {
            KeyCode::Esc => self.picker = None,
            KeyCode::Enter => return self.pick(),
            KeyCode::Up => p.selected = p.selected.saturating_sub(1),
            KeyCode::Down => p.selected = (p.selected + 1).min(n.saturating_sub(1)),
            KeyCode::Char('p') if ctrl => p.selected = p.selected.saturating_sub(1),
            KeyCode::Char('n') if ctrl => p.selected = (p.selected + 1).min(n.saturating_sub(1)),
            KeyCode::PageUp => p.selected = p.selected.saturating_sub(10),
            KeyCode::PageDown => p.selected = (p.selected + 10).min(n.saturating_sub(1)),
            KeyCode::Home => p.selected = 0,
            KeyCode::End => p.selected = n.saturating_sub(1),
            KeyCode::Char('d') if ctrl => {
                let kind = p.kind;
                if let Some(&i) = p.visible().get(p.selected) {
                    let v = p.items[i].value.clone();
                    match kind {
                        PickerKind::Sessions => {
                            let _ = self.try_call("chat.delete", json!({ "id": v["id"] }));
                            if self.current == v["id"].as_i64() {
                                self.new_session();
                            }
                        }
                        PickerKind::Loaded => {
                            let _ = self.try_call("runtime.unload", json!({ "id": v["id"] }));
                        }
                        _ => return Effect::None,
                    }
                    self.open_picker(kind);
                }
            }
            KeyCode::Char('f') if ctrl => {
                if p.kind == PickerKind::Sessions {
                    if let Some(&i) = p.visible().get(p.selected) {
                        let v = p.items[i].value.clone();
                        let pinned = v["pinned"].as_i64().unwrap_or(0) != 0;
                        let _ = self.try_call("chat.update", json!({ "id": v["id"], "pinned": if pinned { 0 } else { 1 } }));
                        self.open_picker(PickerKind::Sessions);
                    }
                }
            }
            KeyCode::Backspace => {
                p.filter.pop();
                p.selected = 0;
            }
            KeyCode::Char(c) if !ctrl => {
                p.filter.push(c);
                p.selected = 0;
            }
            _ => {}
        }
        Effect::None
    }

    // ---- the prompt -------------------------------------------------------------------------

    pub fn set_input(&mut self, s: String) {
        self.cursor = s.len();
        self.input = s;
        self.slash_selected = 0;
    }

    fn insert(&mut self, s: &str) {
        self.input.insert_str(self.cursor, s);
        self.cursor += s.len();
        self.slash_selected = 0;
    }

    fn prev_boundary(&self, i: usize) -> usize {
        self.input[..i].char_indices().last().map(|(p, _)| p).unwrap_or(0)
    }

    fn next_boundary(&self, i: usize) -> usize {
        self.input[i..].chars().next().map(|c| i + c.len_utf8()).unwrap_or(i)
    }

    fn line_start(&self) -> usize {
        self.input[..self.cursor].rfind('\n').map(|p| p + 1).unwrap_or(0)
    }

    fn line_end(&self) -> usize {
        self.input[self.cursor..].find('\n').map(|p| self.cursor + p).unwrap_or(self.input.len())
    }

    /// The slash menu is open while the prompt is a bare "/name".
    pub fn slash_open(&self) -> bool {
        self.input.starts_with('/') && !self.input.contains(char::is_whitespace) && self.picker.is_none()
    }

    fn history_move(&mut self, back: bool) {
        if self.history.is_empty() {
            return;
        }
        let at = match (self.history_at, back) {
            (None, true) => self.history.len() - 1,
            (None, false) => return,
            (Some(0), true) => 0,
            (Some(i), true) => i - 1,
            (Some(i), false) if i + 1 >= self.history.len() => {
                self.history_at = None;
                self.set_input(String::new());
                return;
            }
            (Some(i), false) => i + 1,
        };
        self.history_at = Some(at);
        self.set_input(self.history[at].clone());
    }

    // ---- keys -------------------------------------------------------------------------------

    pub fn on_mouse(&mut self, m: MouseEvent) {
        match m.kind {
            MouseEventKind::ScrollUp => self.scroll += 3,
            MouseEventKind::ScrollDown => self.scroll = self.scroll.saturating_sub(3),
            _ => {}
        }
    }

    pub fn on_paste(&mut self, s: &str) {
        if let Some(p) = self.picker.as_mut() {
            p.filter.push_str(s.lines().next().unwrap_or(""));
            return;
        }
        self.insert(&s.replace("\r\n", "\n").replace('\r', "\n"));
    }

    pub fn on_key(&mut self, key: KeyEvent) -> Effect {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);

        // The leader: ctrl+x, then one key.
        if let Some(t) = self.leader.take() {
            if t.elapsed() <= LEADER_TIMEOUT {
                let cmd = match key.code {
                    KeyCode::Char('n') => "new",
                    KeyCode::Char('l') => "sessions",
                    KeyCode::Char('m') => "models",
                    KeyCode::Char('g') => "engines",
                    KeyCode::Char('s') => "ps",
                    KeyCode::Char('b') => "sidebar",
                    KeyCode::Char('t') => "tools",
                    KeyCode::Char('u') => "undo",
                    KeyCode::Char('r') => "retry",
                    KeyCode::Char('x') => "export",
                    KeyCode::Char('e') => "editor",
                    KeyCode::Char('?') | KeyCode::Char('h') => "help",
                    KeyCode::Char('q') => "quit",
                    _ => "",
                };
                if !cmd.is_empty() {
                    self.picker = None;
                    return self.run(cmd, "");
                }
                return Effect::None;
            }
        }
        if ctrl && key.code == KeyCode::Char('x') {
            self.leader = Some(Instant::now());
            return Effect::None;
        }
        if ctrl && key.code == KeyCode::Char('p') && self.picker.is_none() {
            self.open_picker(PickerKind::Palette);
            return Effect::None;
        }
        if self.picker.is_some() {
            return self.picker_key(key);
        }
        // A tool call waits: the prompt is a yes or no until it is answered.
        if self.waiting_call().is_some() {
            match key.code {
                KeyCode::Enter | KeyCode::Char('y') | KeyCode::Char('a') if !ctrl => self.decide(true),
                KeyCode::Esc | KeyCode::Char('n') | KeyCode::Char('d') if !ctrl => self.decide(false),
                KeyCode::Char('c') if ctrl => {
                    self.decide(false);
                    self.interrupt();
                }
                KeyCode::PageUp | KeyCode::PageDown => {}
                _ => return Effect::None,
            }
            if !matches!(key.code, KeyCode::PageUp | KeyCode::PageDown) {
                return Effect::None;
            }
        }
        if self.slash_open() {
            let n = slash_matches(&self.input[1..]).len();
            match key.code {
                KeyCode::Up => {
                    self.slash_selected = self.slash_selected.saturating_sub(1);
                    return Effect::None;
                }
                KeyCode::Down => {
                    self.slash_selected = (self.slash_selected + 1).min(n.saturating_sub(1));
                    return Effect::None;
                }
                KeyCode::Tab => {
                    if let Some(c) = slash_matches(&self.input[1..]).get(self.slash_selected) {
                        let s = format!("/{} ", c.name);
                        self.set_input(s);
                    }
                    return Effect::None;
                }
                KeyCode::Esc => {
                    self.set_input(String::new());
                    return Effect::None;
                }
                _ => {}
            }
        }
        match key.code {
            KeyCode::Enter if shift || alt || ctrl => self.insert("\n"),
            KeyCode::Char('j') if ctrl => self.insert("\n"),
            KeyCode::Enter => return self.submit(),
            KeyCode::Esc => {
                if self.streaming.is_some() {
                    self.interrupt();
                }
            }
            KeyCode::Char('c') if ctrl => {
                if self.input.is_empty() {
                    return Effect::Quit;
                }
                self.set_input(String::new());
            }
            KeyCode::Char('d') if ctrl => {
                if self.input.is_empty() {
                    return Effect::Quit;
                }
            }
            KeyCode::Char('a') if ctrl => self.cursor = self.line_start(),
            KeyCode::Char('e') if ctrl => self.cursor = self.line_end(),
            KeyCode::Char('u') if ctrl => {
                let s = self.line_start();
                self.input.replace_range(s..self.cursor, "");
                self.cursor = s;
            }
            KeyCode::Char('k') if ctrl => {
                let e = self.line_end();
                self.input.replace_range(self.cursor..e, "");
            }
            KeyCode::Char('w') if ctrl => {
                let before = &self.input[..self.cursor];
                let trimmed = before.trim_end_matches(' ');
                let start = trimmed.rfind([' ', '\n']).map(|p| p + 1).unwrap_or(0);
                self.input.replace_range(start..self.cursor, "");
                self.cursor = start;
            }
            KeyCode::Char('g') if ctrl => self.scroll = usize::MAX / 2,
            KeyCode::Char(c) if !ctrl => {
                let mut b = [0u8; 4];
                self.insert(c.encode_utf8(&mut b));
                self.history_at = None;
            }
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    let p = self.prev_boundary(self.cursor);
                    self.input.replace_range(p..self.cursor, "");
                    self.cursor = p;
                }
            }
            KeyCode::Delete => {
                if self.cursor < self.input.len() {
                    let n = self.next_boundary(self.cursor);
                    self.input.replace_range(self.cursor..n, "");
                }
            }
            KeyCode::Left => self.cursor = self.prev_boundary(self.cursor),
            KeyCode::Right => self.cursor = self.next_boundary(self.cursor),
            KeyCode::Home => self.cursor = self.line_start(),
            KeyCode::End if !self.input.is_empty() => self.cursor = self.line_end(),
            KeyCode::End => self.scroll = 0,
            KeyCode::Up => {
                // Up moves within a multi-line prompt; on its first line it walks the history.
                if self.input[..self.cursor].contains('\n') {
                    let col = self.input[self.line_start()..self.cursor].chars().count();
                    let prev_end = self.line_start() - 1;
                    let prev_start = self.input[..prev_end].rfind('\n').map(|p| p + 1).unwrap_or(0);
                    self.cursor = column_at(&self.input, prev_start, prev_end, col);
                } else {
                    self.history_move(true);
                }
            }
            KeyCode::Down => {
                if self.input[self.cursor..].contains('\n') {
                    let col = self.input[self.line_start()..self.cursor].chars().count();
                    let next_start = self.line_end() + 1;
                    let next_end = self.input[next_start..].find('\n').map(|p| next_start + p).unwrap_or(self.input.len());
                    self.cursor = column_at(&self.input, next_start, next_end, col);
                } else {
                    self.history_move(false);
                }
            }
            KeyCode::PageUp => self.scroll += 10,
            KeyCode::PageDown => self.scroll = self.scroll.saturating_sub(10),
            _ => {}
        }
        Effect::None
    }

    /// Drop notices after a while; true when something changed on screen.
    pub fn tick(&mut self) -> bool {
        if let Some((_, t)) = &self.notice {
            if t.elapsed() > Duration::from_secs(4) {
                self.notice = None;
                return true;
            }
        }
        if let Some(t) = self.leader {
            if t.elapsed() > LEADER_TIMEOUT {
                self.leader = None;
                return true;
            }
        }
        false
    }
}

/// The byte offset of character column *col* in s[start..end] (its end when the line is shorter).
fn column_at(s: &str, start: usize, end: usize, col: usize) -> usize {
    s[start..end].char_indices().nth(col).map(|(i, _)| start + i).unwrap_or(end)
}

pub fn slash_matches(prefix: &str) -> Vec<&'static Command> {
    let p = prefix.to_lowercase();
    let mut out: Vec<&Command> = COMMANDS.iter().filter(|c| c.name.starts_with(&p)).collect();
    if out.is_empty() {
        out = COMMANDS.iter().filter(|c| c.name.contains(&p)).collect();
    }
    out
}

fn help_items() -> Vec<Item> {
    let keys = [
        ("enter", "send"),
        ("shift+enter · alt+enter · ctrl+j", "new line"),
        ("esc", "stop the reply"),
        ("up · down", "prompt history (and lines of a long prompt)"),
        ("ctrl+p", "command palette"),
        ("ctrl+x", "leader: then n l m g s b t u r x e ? q"),
        ("y · enter / n · esc", "allow or decline a tool call that waits"),
        ("/", "slash commands; tab completes"),
        ("pageup · pagedown · wheel", "scroll the transcript"),
        ("end · ctrl+g", "newest · oldest"),
        ("ctrl+a · ctrl+e · ctrl+u · ctrl+k · ctrl+w", "line start, end, delete to start, to end, word"),
        ("ctrl+c", "clear the prompt; on an empty prompt, quit"),
    ];
    keys.iter()
        .map(|(k, v)| Item { label: k.to_string(), detail: v.to_string(), value: Value::Null })
        .chain(COMMANDS.iter().map(|c| Item {
            label: format!("/{} {}", c.name, c.args).trim_end().to_string(),
            detail: format!("{}{}", c.about, if c.keys.is_empty() { String::new() } else { format!("  ({})", c.keys) }),
            value: Value::Null,
        }))
        .collect()
}

pub fn ago(ms: i64) -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0);
    let s = ((now - ms) / 1000).max(0);
    match s {
        0..=59 => "just now".into(),
        60..=3599 => format!("{}m ago", s / 60),
        3600..=86399 => format!("{}h ago", s / 3600),
        _ => format!("{}d ago", s / 86400),
    }
}
