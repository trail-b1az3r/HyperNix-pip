//! Markdown for a terminal: headings, lists, quotes, rules, fenced code, **bold**, *emphasis*
//! and `code`, word-wrapped to a width. Enough for chat replies; not a full CommonMark.

use crate::theme;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// Lines of *text* wrapped to *width* columns, every line starting with *margin*.
pub fn render(text: &str, width: usize, base: Style, margin: &str) -> Vec<Line<'static>> {
    let width = width.max(8);
    let inner = width.saturating_sub(margin.width()).max(4);
    let mut out = Vec::new();
    let mut in_code = false;
    for raw in text.split('\n') {
        let trimmed = raw.trim_start();
        if trimmed.starts_with("```") {
            in_code = !in_code;
            if in_code {
                let lang = trimmed.trim_start_matches('`').trim();
                let label = if lang.is_empty() { String::new() } else { format!(" {lang} ") };
                out.push(Line::from(vec![Span::raw(margin.to_string()), Span::styled(label, theme::faint())]));
            }
            continue;
        }
        if in_code {
            // Code keeps its spacing; long lines are cut into pieces rather than reflowed.
            let expanded = raw.replace('\t', "    ");
            let mut pieces = hard_split(&expanded, inner.saturating_sub(2).max(1));
            if pieces.is_empty() {
                pieces.push(String::new());
            }
            for p in pieces {
                let pad = inner.saturating_sub(p.width() + 1);
                out.push(Line::from(vec![
                    Span::raw(margin.to_string()),
                    Span::styled(format!(" {p}{}", " ".repeat(pad)), theme::code()),
                ]));
            }
            continue;
        }
        if trimmed.is_empty() {
            out.push(Line::from(Span::raw(margin.to_string())));
            continue;
        }
        if is_rule(trimmed) {
            out.push(Line::from(vec![Span::raw(margin.to_string()), Span::styled("─".repeat(inner), theme::faint())]));
            continue;
        }
        let hashes = trimmed.chars().take_while(|c| *c == '#').count();
        if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
            let spans = inline(trimmed[hashes + 1..].trim(), base.add_modifier(Modifier::BOLD));
            out.extend(wrap(spans, inner, margin, "", ""));
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("> ").or_else(|| (trimmed == ">").then_some("")) {
            out.extend(wrap(inline(rest, theme::dim()), inner, margin, "│ ", "│ "));
            continue;
        }
        let indent = " ".repeat((raw.len() - trimmed.len()).min(8));
        if let Some(rest) = ["- ", "* ", "+ "].iter().find_map(|b| trimmed.strip_prefix(b)) {
            let first = format!("{indent}• ");
            let hang = " ".repeat(first.width());
            out.extend(wrap(inline(rest, base), inner, margin, &first, &hang));
            continue;
        }
        if let Some((num, rest)) = numbered(trimmed) {
            let first = format!("{indent}{num}. ");
            let hang = " ".repeat(first.width());
            out.extend(wrap(inline(rest, base), inner, margin, &first, &hang));
            continue;
        }
        out.extend(wrap(inline(trimmed, base), inner, margin, "", ""));
    }
    out
}

fn is_rule(s: &str) -> bool {
    let t: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    t.len() >= 3 && (t.chars().all(|c| c == '-') || t.chars().all(|c| c == '*') || t.chars().all(|c| c == '_'))
}

fn numbered(s: &str) -> Option<(&str, &str)> {
    let digits = s.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits == 0 || digits > 3 {
        return None;
    }
    let rest = &s[digits..];
    rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")).map(|r| (&s[..digits], r))
}

/// **bold**, *emphasis* and `code` inside a line.
pub fn inline(s: &str, base: Style) -> Vec<(String, Style)> {
    let mut out: Vec<(String, Style)> = Vec::new();
    let mut buf = String::new();
    let (mut bold, mut em) = (false, false);
    let style = |bold: bool, em: bool| {
        let mut st = base;
        if bold {
            st = st.add_modifier(Modifier::BOLD).fg(ratatui::style::Color::Rgb(255, 255, 255));
        }
        if em {
            st = st.add_modifier(Modifier::ITALIC);
        }
        st
    };
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '`' {
            if let Some(end) = chars[i + 1..].iter().position(|x| *x == '`') {
                if !buf.is_empty() {
                    out.push((std::mem::take(&mut buf), style(bold, em)));
                }
                let code: String = chars[i + 1..i + 1 + end].iter().collect();
                out.push((code, theme::code()));
                i += end + 2;
                continue;
            }
        }
        if c == '*' && i + 1 < chars.len() && chars[i + 1] == '*' {
            if !buf.is_empty() {
                out.push((std::mem::take(&mut buf), style(bold, em)));
            }
            bold = !bold;
            i += 2;
            continue;
        }
        // A lone * opens emphasis only before a non-space, and closes after one.
        if c == '*' {
            let opens = !em && i + 1 < chars.len() && !chars[i + 1].is_whitespace();
            let closes = em && i > 0 && !chars[i - 1].is_whitespace();
            if opens || closes {
                if !buf.is_empty() {
                    out.push((std::mem::take(&mut buf), style(bold, em)));
                }
                em = !em;
                i += 1;
                continue;
            }
        }
        buf.push(c);
        i += 1;
    }
    if !buf.is_empty() {
        out.push((buf, style(bold, em)));
    }
    out
}

/// Greedy word wrap of styled pieces; *first* starts the first line, *hang* the others.
pub fn wrap(spans: Vec<(String, Style)>, width: usize, margin: &str, first: &str, hang: &str) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut cur: Vec<Span<'static>> = vec![Span::raw(margin.to_string()), Span::styled(first.to_string(), theme::dim())];
    let mut used = first.width();
    let mut started = false;
    let push_line = |lines: &mut Vec<Line<'static>>, cur: &mut Vec<Span<'static>>| {
        lines.push(Line::from(std::mem::take(cur)));
    };
    for (text, style) in spans {
        for word in split_keep_spaces(&text) {
            let w = word.width();
            let space = word.chars().all(|c| c == ' ');
            if used + w > width && started {
                if space {
                    continue;
                }
                push_line(&mut lines, &mut cur);
                cur = vec![Span::raw(margin.to_string()), Span::styled(hang.to_string(), theme::dim())];
                used = hang.width();
            }
            if space && used == hang.width() && started {
                continue;
            }
            if w > width.saturating_sub(used) && !space {
                // A word longer than the line: cut it.
                for piece in hard_split(&word, width.saturating_sub(hang.width()).max(1)) {
                    if used + piece.width() > width {
                        push_line(&mut lines, &mut cur);
                        cur = vec![Span::raw(margin.to_string()), Span::styled(hang.to_string(), theme::dim())];
                        used = hang.width();
                    }
                    used += piece.width();
                    cur.push(Span::styled(piece, style));
                }
                started = true;
                continue;
            }
            used += w;
            cur.push(Span::styled(word, style));
            started = true;
        }
    }
    push_line(&mut lines, &mut cur);
    lines
}

fn split_keep_spaces(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_space = false;
    for c in s.chars() {
        let sp = c == ' ';
        if !cur.is_empty() && sp != in_space {
            out.push(std::mem::take(&mut cur));
        }
        in_space = sp;
        cur.push(c);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Cut *s* into pieces at most *width* columns wide.
pub fn hard_split(s: &str, width: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut w = 0;
    for c in s.chars() {
        let cw = c.width().unwrap_or(0);
        if w + cw > width && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
            w = 0;
        }
        cur.push(c);
        w += cw;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[Line]) -> Vec<String> {
        lines.iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect()).collect()
    }

    #[test]
    fn wraps_to_the_width_and_keeps_words() {
        let lines = render("the quick brown fox jumps over the lazy dog", 16, theme::text(), "");
        let text = plain(&lines);
        assert!(text.iter().all(|l| l.width() <= 16), "{text:?}");
        assert_eq!(text.join(" ").split_whitespace().count(), 9);
    }

    #[test]
    fn code_blocks_lists_and_inline() {
        let md = "# Title\n\n- one **two**\n1. first\n```rust\nfn main() {}\n```\nuse `x` here";
        let text = plain(&render(md, 40, theme::text(), "  "));
        assert!(text[0].contains("Title") && !text[0].contains('#'));
        assert!(text.iter().any(|l| l.contains("• one two")));
        assert!(text.iter().any(|l| l.contains("1. first")));
        assert!(text.iter().any(|l| l.contains("rust")));
        assert!(text.iter().any(|l| l.contains("fn main() {}")));
        assert!(text.iter().any(|l| l.contains("use x here")));
        let spans = inline("a **b** `c` *d*", theme::text());
        assert_eq!(spans.iter().map(|s| s.0.as_str()).collect::<String>(), "a b c d");
    }

    #[test]
    fn long_words_are_cut() {
        let lines = render(&"x".repeat(50), 20, theme::text(), "");
        assert!(plain(&lines).iter().all(|l| l.width() <= 20));
        assert_eq!(plain(&lines).concat().len(), 50);
    }
}
