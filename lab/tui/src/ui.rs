//! Drawing: the transcript (or the home screen), the prompt, the status line, the slash menu,
//! the pickers and the sidebar.

use crate::app::{slash_matches, App, Msg, PickerKind};
use crate::markdown::{self, hard_split};
use crate::theme;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph};
use ratatui::Frame;
use serde_json::Value;
use unicode_width::UnicodeWidthStr;

pub fn draw(f: &mut Frame, app: &App) {
    let area = f.area();
    let (prompt_lines, _) = prompt_layout(app, area.width.saturating_sub(4) as usize);
    let prompt_h = (prompt_lines.len().clamp(1, 8) + 2) as u16;
    let [body, prompt, hints, status] = Layout::vertical([
        Constraint::Min(3),
        Constraint::Length(prompt_h),
        Constraint::Length(1),
        Constraint::Length(1),
    ])
    .areas(area);
    let (main, side) = if app.sidebar && body.width > 70 {
        let [m, s] = Layout::horizontal([Constraint::Min(30), Constraint::Length(36)]).areas(body);
        (m, Some(s))
    } else {
        (body, None)
    };
    if app.messages.is_empty() && app.current.is_none() {
        draw_home(f, app, main);
    } else {
        draw_transcript(f, app, main);
    }
    if let Some(s) = side {
        draw_sidebar(f, app, s);
    }
    draw_prompt(f, app, prompt);
    draw_hints(f, app, hints);
    draw_status(f, app, status);
    if app.slash_open() {
        draw_slash(f, app, body, prompt);
    }
    if app.picker.is_some() {
        draw_picker(f, app, area);
    }
}

fn model_label(app: &App) -> String {
    if let Some(r) = app.session_runtime() {
        let alias = r["alias"].as_str().unwrap_or("");
        let state = r["state"].as_str().unwrap_or("");
        let engine = r["engine_name"].as_str().unwrap_or("");
        return if state == "ready" { format!("{alias} · {engine}") } else { format!("{alias} · {state}") };
    }
    if !app.session_model.is_empty() {
        return format!("{} · not loaded", app.session_model);
    }
    "no model".into()
}

fn draw_home(f: &mut Frame, app: &App, area: Rect) {
    let mut lines = vec![
        Line::from(Span::styled("hypernix lab", theme::strong())),
        Line::from(Span::styled(format!("local models on any llama.cpp engine or Strife  ·  {}", app.version), theme::faint())),
        Line::default(),
    ];
    let model = model_label(app);
    lines.push(Line::from(vec![Span::styled("model  ", theme::faint()), Span::styled(model, theme::text())]));
    lines.push(Line::default());
    for (k, v) in [
        ("enter", "send a message"),
        ("ctrl+x m", "pick a model"),
        ("ctrl+x l", "sessions"),
        ("ctrl+p", "every command"),
        ("ctrl+x ?", "help"),
    ] {
        lines.push(Line::from(vec![
            Span::styled(format!("{k:>10}  "), theme::text().add_modifier(Modifier::BOLD)),
            Span::styled(v, theme::dim()),
        ]));
    }
    let h = lines.len() as u16;
    let w = 56.min(area.width);
    let r = Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h) / 2,
        width: w,
        height: h.min(area.height),
    };
    f.render_widget(Paragraph::new(lines).alignment(ratatui::layout::Alignment::Left), r);
}

/// Every line of the transcript at *width*.
pub fn transcript_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    if !app.title.is_empty() {
        out.push(Line::from(Span::styled(format!("  {}", app.title), theme::strong())));
        if !app.system_prompt.is_empty() {
            for l in markdown::wrap(vec![(app.system_prompt.clone(), theme::faint())], width.saturating_sub(12), "  ", "system  ", "        ") {
                out.push(l);
            }
        }
    }
    for m in &app.messages {
        out.push(Line::default());
        if m.role == "user" {
            for l in markdown::wrap(vec![(m.content.clone(), theme::text())], width.saturating_sub(2), "", "▌ ", "▌ ") {
                out.push(restyle_bar(l));
            }
            continue;
        }
        out.extend(assistant_lines(app, m, width));
    }
    out
}

fn restyle_bar(mut l: Line<'static>) -> Line<'static> {
    for s in l.spans.iter_mut() {
        if s.content == "▌ " {
            s.style = theme::border_strong();
        }
    }
    l
}

fn assistant_lines(app: &App, m: &Msg, width: usize) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    if !m.reasoning.trim().is_empty() {
        let italic = theme::faint().add_modifier(Modifier::ITALIC);
        out.extend(markdown::wrap(vec![(m.reasoning.trim().to_string(), italic)], width.saturating_sub(2), "  ", "thinking  ", "          "));
        out.push(Line::default());
    }
    // The text and the tool calls in the order they came: each call knows where in the text it was made.
    let mut tools = app.tools_of(m);
    tools.sort_by_key(|c| c["at"].as_u64().unwrap_or(0));
    let mut from = 0;
    for c in &tools {
        let at = (c["at"].as_u64().unwrap_or(0) as usize).clamp(from, m.content.len());
        if at > from && m.content.is_char_boundary(at) {
            let part = m.content[from..at].trim();
            if !part.is_empty() {
                out.extend(markdown::render(part, width, theme::text(), "  "));
                out.push(Line::default());
            }
            from = at;
        }
        out.extend(tool_lines(c, width));
    }
    let rest = m.content[from..].trim_start().to_string();
    if rest.is_empty() && m.streaming && app.waiting_call().is_none() {
        let what = if app.status.is_empty() { "…".to_string() } else { format!("{}…", app.status) };
        out.push(Line::from(Span::styled(format!("  {what}"), theme::faint())));
    } else if !rest.is_empty() {
        out.extend(markdown::render(&rest, width, theme::text(), "  "));
    }
    let meta = &m.meta;
    if let Some(err) = meta["error"].as_str() {
        // The core's wording names the desktop app's picker; here it is a key.
        let err = if err.starts_with("no model is loaded") { "no model is loaded: ctrl+x m picks one" } else { err };
        out.extend(markdown::wrap(vec![(format!("error: {err}"), theme::strong())], width.saturating_sub(2), "  ", "", ""));
    } else if !m.streaming {
        let mut parts = vec![];
        if let Some(model) = meta["model"].as_str() {
            parts.push(model.to_string());
        }
        if let Some(t) = meta["tokens_per_second"].as_f64().filter(|t| *t > 0.0) {
            parts.push(format!("{t:.1} tok/s"));
        }
        let toks = meta["completion_tokens"].as_i64().or_else(|| meta["usage"]["completion_tokens"].as_i64());
        if let Some(n) = toks {
            parts.push(format!("{n} tokens"));
        }
        if let Some(ms) = meta["ttft_ms"].as_i64().filter(|v| *v > 0) {
            parts.push(format!("{:.2} s to first token", ms as f64 / 1000.0));
        }
        if meta["finish_reason"] == "stopped" {
            parts.push("stopped".into());
        }
        if let Some(c) = meta["citations"].as_array().filter(|c| !c.is_empty()) {
            let names: Vec<&str> = c.iter().filter_map(|x| x["name"].as_str()).collect();
            parts.push(format!("sources: {}", names.join(", ")));
        }
        if !parts.is_empty() {
            out.push(Line::from(Span::styled(format!("  {}", parts.join(" · ")), theme::faint())));
        }
    }
    out
}

/// A tool call: what ran with what, how it went, and the start of what came back.
fn tool_lines(c: &Value, width: usize) -> Vec<Line<'static>> {
    let state = match c["state"].as_str().unwrap_or("done") {
        "asking" => "waiting for you",
        "running" => "running",
        _ if c["declined"] == true => "declined",
        _ if c["is_error"] == true => "error",
        _ => "done",
    };
    let s = |v: &Value, k: &str| v[k].as_str().unwrap_or("").to_string();
    let name = if s(c, "server").is_empty() { s(c, "name") } else { format!("{} · {}", s(c, "server"), s(c, "tool")) };
    let args = match &c["arguments"] {
        Value::String(a) => serde_json::from_str::<Value>(a).map(|v| v.to_string()).unwrap_or(a.clone()),
        Value::Null => String::new(),
        v => v.to_string(),
    };
    let room = width.saturating_sub(name.width() + state.width() + 12).max(8);
    let args = if args.width() > room { format!("{}…", hard_split(&args, room - 1).into_iter().next().unwrap_or_default()) } else { args };
    let state_style = if state == "waiting for you" { theme::selected() } else { theme::dim() };
    let mut out = vec![Line::from(vec![
        Span::styled("  ⚙ ", theme::dim()),
        Span::styled(name, theme::strong()),
        Span::styled(format!(" {args}  "), theme::faint()),
        Span::styled(format!(" {state} "), state_style),
    ])];
    let result = s(c, "result");
    if !result.trim().is_empty() && state != "declined" {
        let lines: Vec<&str> = result.trim().lines().collect();
        let mut shown: Vec<String> = lines.iter().take(3).map(|l| l.to_string()).collect();
        if lines.len() > 3 {
            shown.push(format!("… {} more lines", lines.len() - 3));
        }
        for l in markdown::wrap(vec![(shown.join("\n"), theme::faint())], width.saturating_sub(6), "    ", "└ ", "  ") {
            out.push(l);
        }
    }
    out.push(Line::default());
    out
}

fn draw_transcript(f: &mut Frame, app: &App, area: Rect) {
    let inner = Rect { x: area.x + 1, width: area.width.saturating_sub(2), ..area };
    let lines = transcript_lines(app, inner.width as usize);
    let h = inner.height as usize;
    let max_scroll = lines.len().saturating_sub(h);
    let scroll = app.scroll.min(max_scroll);
    let top = max_scroll - scroll;
    let shown: Vec<Line> = lines.into_iter().skip(top).take(h).collect();
    f.render_widget(Paragraph::new(shown), inner);
    if scroll > 0 {
        let tag = format!(" ↓ {scroll} more ");
        let w = tag.width() as u16;
        let r = Rect { x: area.x + area.width.saturating_sub(w + 1), y: area.y + area.height.saturating_sub(1), width: w, height: 1 };
        f.render_widget(Paragraph::new(Span::styled(tag, theme::selected())), r);
    }
}

/// The prompt's display lines (hard-wrapped) and where the cursor is in them.
pub fn prompt_layout(app: &App, width: usize) -> (Vec<String>, (usize, usize)) {
    let width = width.max(4);
    let mut lines = Vec::new();
    let mut cursor = (0, 0);
    let mut offset = 0;
    for logical in app.input.split('\n') {
        let pieces = if logical.is_empty() { vec![String::new()] } else { hard_split(logical, width) };
        let mut at = offset;
        for (i, p) in pieces.iter().enumerate() {
            let end = at + p.len();
            let last = i + 1 == pieces.len();
            if app.cursor >= at && (app.cursor < end || (last && app.cursor <= end)) {
                cursor = (lines.len(), app.input[at..app.cursor].width());
            }
            lines.push(p.clone());
            at = end;
        }
        offset += logical.len() + 1;
    }
    (lines, cursor)
}

fn draw_prompt(f: &mut Frame, app: &App, area: Rect) {
    let busy = app.streaming.is_some();
    let block = Block::new()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(if busy { theme::border() } else { theme::border_strong() });
    let inner = block.inner(area);
    f.render_widget(block, area);
    let w = inner.width.saturating_sub(2) as usize;
    let (lines, (row, col)) = prompt_layout(app, w);
    let h = inner.height as usize;
    let first = row.saturating_sub(h.saturating_sub(1));
    let mut shown: Vec<Line> = Vec::new();
    if let Some(c) = app.waiting_call() {
        let tool = c["tool"].as_str().or(c["name"].as_str()).unwrap_or("a tool");
        let server = c["server"].as_str().unwrap_or("");
        shown.push(Line::from(vec![
            Span::styled("? ", theme::strong()),
            Span::styled(format!("Run {tool}{}? ", if server.is_empty() { String::new() } else { format!(" from {server}") }), theme::text()),
            Span::styled("y", theme::strong()),
            Span::styled(" allow · ", theme::dim()),
            Span::styled("n", theme::strong()),
            Span::styled(" decline", theme::dim()),
        ]));
        f.render_widget(Paragraph::new(shown), inner);
        return;
    }
    if app.input.is_empty() {
        let hint = if busy { "answering… esc stops it" } else { "Send a message, or / for commands" };
        shown.push(Line::from(vec![Span::styled("> ", theme::dim()), Span::styled(hint, theme::faint())]));
    } else {
        for (i, l) in lines.iter().enumerate().skip(first).take(h) {
            let lead = if i == 0 { "> " } else { "  " };
            shown.push(Line::from(vec![Span::styled(lead, theme::dim()), Span::styled(l.clone(), theme::text())]));
        }
    }
    f.render_widget(Paragraph::new(shown), inner);
    if app.picker.is_none() {
        let x = inner.x + 2 + col as u16;
        let y = inner.y + (row - first) as u16;
        f.set_cursor_position((x.min(inner.x + inner.width.saturating_sub(1)), y));
    }
}

fn draw_hints(f: &mut Frame, app: &App, area: Rect) {
    let text = if app.leader.is_some() {
        "ctrl+x  n new · l sessions · m models · g engines · s loaded · b sidebar · t tools · u undo · r retry · x export · e editor · ? help · q quit".to_string()
    } else if app.waiting_call().is_some() {
        "y · enter allow the tool call · n · esc decline it · ctrl+c decline and stop · pageup/pagedown scroll".to_string()
    } else if app.streaming.is_some() {
        "esc stop · pageup/pagedown scroll".to_string()
    } else {
        "enter send · shift+enter new line · ctrl+x m models · ctrl+x l sessions · ctrl+p commands · ctrl+x ? help".to_string()
    };
    let style = if app.leader.is_some() { theme::text() } else { theme::faint() };
    f.render_widget(Paragraph::new(Span::styled(format!(" {text}"), style)), area);
}

fn draw_status(f: &mut Frame, app: &App, area: Rect) {
    let left = format!(" hypernix lab{}", if app.title.is_empty() { String::new() } else { format!("  ·  {}", app.title) });
    let right = format!("{} ", model_label(app));
    let middle = if let Some((n, _)) = &app.notice {
        n.clone()
    } else if !app.status.is_empty() {
        format!("{}…", app.status)
    } else {
        String::new()
    };
    let w = area.width as usize;
    let lw = left.width();
    let rw = right.width();
    let room = w.saturating_sub(lw + rw + 2);
    let mid: String = hard_split(&middle, room.max(1)).into_iter().next().unwrap_or_default();
    let pad_left = room.saturating_sub(mid.width()) / 2;
    let pad_right = room.saturating_sub(mid.width() + pad_left);
    let bar = Style::new().bg(theme::PANEL);
    let mid_style = if middle.starts_with("error") { theme::strong().bg(theme::PANEL) } else { theme::text().bg(theme::PANEL) };
    let line = Line::from(vec![
        Span::styled(left, theme::strong().bg(theme::PANEL)),
        Span::styled(" ".repeat(pad_left + 1), bar),
        Span::styled(mid, mid_style),
        Span::styled(" ".repeat(pad_right + 1), bar),
        Span::styled(right, theme::dim().bg(theme::PANEL)),
    ]);
    f.render_widget(Paragraph::new(line).style(bar), area);
}

fn draw_slash(f: &mut Frame, app: &App, body: Rect, prompt: Rect) {
    let matches = slash_matches(&app.input[1..]);
    if matches.is_empty() {
        return;
    }
    let h = (matches.len().min(10) + 2) as u16;
    let w = 72.min(body.width);
    let r = Rect { x: prompt.x, y: prompt.y.saturating_sub(h), width: w, height: h.min(body.height) };
    f.render_widget(Clear, r);
    let block = Block::new().borders(Borders::ALL).border_type(BorderType::Rounded).border_style(theme::border_strong());
    let inner = block.inner(r);
    f.render_widget(block, r);
    let first = app.slash_selected.saturating_sub(inner.height as usize - 1);
    let lines: Vec<Line> = matches
        .iter()
        .enumerate()
        .skip(first)
        .take(inner.height as usize)
        .map(|(i, c)| {
            let name = format!(" /{} {}", c.name, c.args);
            let pad = 26usize.saturating_sub(name.width());
            let row = format!("{name}{}{}", " ".repeat(pad), c.about);
            let row = format!("{row}{}", " ".repeat((inner.width as usize).saturating_sub(row.width())));
            if i == app.slash_selected {
                Line::from(Span::styled(row, theme::selected()))
            } else {
                Line::from(vec![Span::styled(row, theme::text())])
            }
        })
        .collect();
    f.render_widget(Paragraph::new(lines), inner);
}

fn draw_picker(f: &mut Frame, app: &App, area: Rect) {
    let Some(p) = &app.picker else { return };
    let vis = p.visible();
    let w = 84.min(area.width.saturating_sub(4));
    let list_h = vis.len().clamp(1, 16) as u16;
    let has_filter = p.kind != PickerKind::Help;
    let h = (list_h + 4 + has_filter as u16).min(area.height.saturating_sub(2));
    let r = Rect { x: area.x + (area.width - w) / 2, y: area.y + area.height.saturating_sub(h) / 3, width: w, height: h };
    f.render_widget(Clear, r);
    let block = Block::new()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(theme::border_strong())
        .title(Span::styled(format!(" {} ", p.title), theme::strong()))
        .style(Style::new().bg(theme::PANEL));
    let inner = block.inner(r);
    f.render_widget(block, r);
    let mut y = inner.y;
    if has_filter {
        let filter = Line::from(vec![
            Span::styled("> ", theme::dim()),
            if p.filter.is_empty() { Span::styled("type to filter", theme::faint()) } else { Span::styled(p.filter.clone(), theme::text()) },
        ]);
        f.render_widget(Paragraph::new(filter), Rect { y, height: 1, ..inner });
        f.set_cursor_position((inner.x + 2 + p.filter.width() as u16, y));
        y += 2;
    }
    let list_area = Rect { y, height: inner.height.saturating_sub(y - inner.y + 1), ..inner };
    let rows = list_area.height as usize;
    let first = p.selected.saturating_sub(rows.saturating_sub(1));
    let width = list_area.width as usize;
    let mut lines: Vec<Line> = Vec::new();
    if vis.is_empty() {
        let empty = match p.kind {
            PickerKind::Models => "no models: add a folder or download one in the desktop app",
            PickerKind::Sessions => "no sessions yet",
            PickerKind::Loaded => "nothing is loaded",
            PickerKind::Engines => "no engine is ready",
            _ => "nothing matches",
        };
        lines.push(Line::from(Span::styled(format!(" {empty}"), theme::faint())));
    }
    for (row, &i) in vis.iter().enumerate().skip(first).take(rows) {
        let item = &p.items[i];
        let label = format!(" {}", item.label);
        let room = width.saturating_sub(label.width() + 2);
        let detail: String = hard_split(&item.detail, room.max(1)).into_iter().next().unwrap_or_default();
        let gap = width.saturating_sub(label.width() + detail.width() + 1);
        let selected = row == p.selected && p.kind != PickerKind::Help;
        let (ls, ds) = if selected { (theme::selected(), theme::selected()) } else { (theme::text(), theme::faint()) };
        lines.push(Line::from(vec![
            Span::styled(label, ls),
            Span::styled(" ".repeat(gap), ls),
            Span::styled(format!("{detail} "), ds),
        ]));
    }
    f.render_widget(Paragraph::new(lines), list_area);
    let hint = Line::from(Span::styled(format!(" {} · esc close", p.hint), theme::faint()));
    f.render_widget(Paragraph::new(hint), Rect { y: inner.y + inner.height.saturating_sub(1), height: 1, ..inner });
}

fn draw_sidebar(f: &mut Frame, app: &App, area: Rect) {
    let block = Block::new().borders(Borders::LEFT).border_style(theme::border());
    let inner = block.inner(area);
    f.render_widget(block, area);
    let w = inner.width.saturating_sub(2) as usize;
    let mut lines = vec![Line::from(Span::styled(" Session", theme::strong()))];
    let title = if app.title.is_empty() { "(new)".to_string() } else { app.title.clone() };
    lines.extend(markdown::wrap(vec![(title, theme::text())], w, " ", "", ""));
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(" Model", theme::strong())));
    lines.extend(markdown::wrap(vec![(model_label(app), theme::text())], w, " ", "", ""));
    let ctx = app.session_runtime().and_then(|r| r["params"]["context"].as_u64()).unwrap_or(0);
    let used = app
        .messages
        .iter()
        .rev()
        .find_map(|m| m.meta["usage"]["total_tokens"].as_u64())
        .unwrap_or(0);
    if ctx > 0 {
        lines.push(Line::from(Span::styled(format!(" context {used} / {ctx} tokens"), theme::dim())));
    }
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(" Parameters", theme::strong())));
    if let Some(o) = app.params.as_object().filter(|o| !o.is_empty()) {
        for (k, v) in o {
            if k != "response_format" {
                lines.push(Line::from(Span::styled(format!(" {k} {v}"), theme::dim())));
            }
        }
    } else {
        lines.push(Line::from(Span::styled(" defaults (/set to change)", theme::faint())));
    }
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(" System prompt", theme::strong())));
    let sys = if app.system_prompt.is_empty() { "none (/system to set)".to_string() } else { app.system_prompt.clone() };
    lines.extend(markdown::wrap(vec![(sys, theme::dim())], w, " ", "", ""));
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(format!(" {} loaded", app.runtimes.len()), theme::faint())));
    f.render_widget(Paragraph::new(lines), inner);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{App, PickerKind};
    use crate::core::Core;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn app(tag: &str) -> App {
        let dir = std::env::temp_dir().join(format!("hnxlab-tui-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        App::new(Core::open(Some(dir.to_str().unwrap())).unwrap())
    }

    fn screen(app: &App, w: u16, h: u16) -> String {
        let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
        t.draw(|f| draw(f, app)).unwrap();
        let buf = t.backend().buffer().clone();
        (0..h).map(|y| (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>() + "\n").collect()
    }

    fn key(app: &mut App, code: KeyCode, mods: KeyModifiers) {
        let _ = app.on_key(KeyEvent::new(code, mods));
    }

    fn typed(app: &mut App, s: &str) {
        for c in s.chars() {
            key(app, KeyCode::Char(c), KeyModifiers::NONE);
        }
    }

    #[test]
    fn home_screen_prompt_and_status() {
        let a = app("home");
        let s = screen(&a, 100, 24);
        assert!(s.contains("hypernix lab") && s.contains("ctrl+x m") && s.contains("Send a message"));
        assert!(s.contains("no model"));
        // Tiny terminals draw without panicking.
        for (w, h) in [(20, 6), (12, 4), (40, 10)] {
            let _ = screen(&a, w, h);
        }
    }

    #[test]
    fn slash_menu_filters_and_completes() {
        let mut a = app("slash");
        typed(&mut a, "/se");
        assert!(a.slash_open());
        let s = screen(&a, 100, 24);
        assert!(s.contains("/sessions") && s.contains("/set") && !s.contains("/export"));
        key(&mut a, KeyCode::Down, KeyModifiers::NONE);
        key(&mut a, KeyCode::Tab, KeyModifiers::NONE);
        assert_eq!(a.input, "/set ");
        key(&mut a, KeyCode::Char('u'), KeyModifiers::CONTROL);
        typed(&mut a, "/help");
        key(&mut a, KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(a.picker.as_ref().map(|p| p.kind), Some(PickerKind::Help));
        assert!(screen(&a, 100, 30).contains("command palette"));
    }

    #[test]
    fn leader_palette_and_pickers() {
        let mut a = app("leader");
        key(&mut a, KeyCode::Char('x'), KeyModifiers::CONTROL);
        assert!(screen(&a, 140, 24).contains("n new · l sessions"));
        key(&mut a, KeyCode::Char('b'), KeyModifiers::NONE);
        assert!(a.sidebar);
        key(&mut a, KeyCode::Char('p'), KeyModifiers::CONTROL);
        typed(&mut a, "undo");
        let p = a.picker.as_ref().unwrap();
        assert_eq!(p.visible().len(), 1);
        key(&mut a, KeyCode::Enter, KeyModifiers::NONE);
        assert!(a.picker.is_none() && a.notice.as_ref().unwrap().0.contains("nothing to undo"));
        key(&mut a, KeyCode::Char('x'), KeyModifiers::CONTROL);
        key(&mut a, KeyCode::Char('m'), KeyModifiers::NONE);
        assert!(screen(&a, 100, 24).contains("no models"));
        key(&mut a, KeyCode::Esc, KeyModifiers::NONE);
        assert!(a.picker.is_none());
    }

    #[test]
    fn prompt_editing_history_and_wrapping() {
        let mut a = app("prompt");
        typed(&mut a, "hello world");
        key(&mut a, KeyCode::Char('w'), KeyModifiers::CONTROL);
        assert_eq!(a.input, "hello ");
        key(&mut a, KeyCode::Char('j'), KeyModifiers::CONTROL);
        typed(&mut a, "ünï");
        assert_eq!(a.input, "hello \nünï");
        key(&mut a, KeyCode::Up, KeyModifiers::NONE);
        assert_eq!(a.cursor, 3);                       // the same column, a line up
        key(&mut a, KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert!(a.input.is_empty());
        a.history = vec!["first".into(), "second".into()];
        key(&mut a, KeyCode::Up, KeyModifiers::NONE);
        assert_eq!(a.input, "second");
        key(&mut a, KeyCode::Up, KeyModifiers::NONE);
        assert_eq!(a.input, "first");
        key(&mut a, KeyCode::Down, KeyModifiers::NONE);
        key(&mut a, KeyCode::Down, KeyModifiers::NONE);
        assert!(a.input.is_empty());
        a.set_input("x".repeat(30));
        let (lines, cur) = prompt_layout(&a, 12);
        assert_eq!(lines.len(), 3);
        assert_eq!(cur, (2, 6));
    }

    #[test]
    fn sessions_and_set_without_a_model() {
        let mut a = app("sessions");
        a.run("system", "Be brief.");
        a.run("set", "temperature 0.2");
        assert_eq!(a.params["temperature"], 0.2);
        // Sending without any model or engine: the session is created and the error is shown in it.
        a.set_input("hi".into());
        let _ = a.submit();
        assert!(a.current.is_some() && a.title == "hi");
        a.run("rename", "Renamed");
        a.refresh();
        assert_eq!(a.sessions[0]["title"], "Renamed");
        a.open_picker(PickerKind::Sessions);
        assert!(screen(&a, 100, 24).contains("Renamed"));
        a.picker = None;
        a.run("delete", "");
        assert!(a.current.is_none() && a.sessions.is_empty());
    }

    #[test]
    fn tool_calls_are_shown_and_answered() {
        let mut a = app("tools");
        a.set_input("add".into());
        let _ = a.submit();
        let conv = a.current.unwrap();
        a.messages.push(crate::app::Msg { id: 999, role: "assistant".into(), streaming: true, ..Default::default() });
        let call = serde_json::json!({ "id": "call_1", "name": "calc__add", "server": "calc", "tool": "add",
                                       "arguments": "{\"a\": 2, \"b\": 3}" });
        let ev = |state: &str, extra: serde_json::Value| {
            let mut c = call.clone();
            for (k, v) in extra.as_object().unwrap() {
                c[k] = v.clone();
            }
            serde_json::json!({ "conversation": conv, "message": 999, "call": c, "state": state }).to_string()
        };
        a.on_core_event("chat.tool", &ev("asking", serde_json::json!({})));
        let s = screen(&a, 100, 24);
        assert!(s.contains("calc · add") && s.contains("{\"a\":2,\"b\":3}") && s.contains("waiting for you"), "{s}");
        assert!(s.contains("Run add from calc?") && s.contains("y allow"), "{s}");
        // Typing does nothing while the call waits; y answers it.
        key(&mut a, KeyCode::Char('x'), KeyModifiers::NONE);
        assert!(a.input.is_empty() && a.waiting_call().is_some());
        key(&mut a, KeyCode::Char('y'), KeyModifiers::NONE);
        assert!(a.waiting_call().is_none());
        a.on_core_event("chat.tool", &ev("running", serde_json::json!({})));
        assert!(screen(&a, 100, 24).contains("running"));
        a.on_core_event("chat.tool", &ev("done", serde_json::json!({ "result": "5" })));
        let s = screen(&a, 100, 24);
        assert!(s.contains("done") && s.contains("└ 5"), "{s}");
        // Once the answer is saved, the calls come from its meta.
        let meta = serde_json::json!({ "tool_calls": [ { "id": "call_1", "server": "calc", "tool": "add", "arguments": "{}",
                                                        "result": "boom", "is_error": true } ] });
        a.on_core_event("chat.done", &serde_json::json!({ "conversation": conv, "message": 999, "content": "The sum is 5.",
                                                           "meta": meta }).to_string());
        let s = screen(&a, 100, 24);
        assert!(s.contains("error") && s.contains("The sum is 5.") && a.live_tools.is_empty(), "{s}");
        // A call waiting in another session is a notice, not a prompt here.
        a.on_core_event("chat.tool", &serde_json::json!({ "conversation": conv + 100, "message": 5, "call": call,
                                                           "state": "asking" }).to_string());
        assert!(a.waiting_call().is_none() && a.notice.as_ref().unwrap().0.contains("waits for you"));
        // /tools lists the servers and turns tools off and on for the session.
        a.run("tools", "");
        assert!(screen(&a, 100, 24).contains("no MCP servers"));
        a.picker = None;
        a.run("tools", "off");
        assert_eq!(a.params["tools"], false);
        a.run("tools", "on");
        assert!(a.params.get("tools").is_none());
    }
}
