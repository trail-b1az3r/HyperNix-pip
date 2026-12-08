//! Chat Markdown to the HTML subset Qt's rich text renders, in the app's monochrome style:
//! no underlined links, no colour accents, code on a slightly lighter panel.

use pulldown_cmark::{html, Options, Parser};

const STYLE: &str = "\
a { color: #f2f2f2; text-decoration: none; font-weight: 600; }\
code { font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; background-color: #1d1d1d; color: #e8e8e8; }\
pre { font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; background-color: #161616; color: #e0e0e0; \
      padding: 10px; margin-top: 6px; margin-bottom: 6px; }\
blockquote { color: #a8a8a8; margin-left: 12px; }\
h1, h2, h3, h4 { color: #ffffff; margin-top: 10px; margin-bottom: 4px; }\
th { background-color: #1a1a1a; color: #ffffff; padding: 4px 8px; }\
td { padding: 4px 8px; border-color: #2c2c2c; }\
table { border-color: #2c2c2c; }\
hr { color: #2c2c2c; }";

/// HTML for `text`; raw HTML in the input is escaped, never rendered.
pub fn to_html(text: &str) -> String {
    let mut options = Options::empty();
    options.insert(Options::ENABLE_TABLES);
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_TASKLISTS);
    let parser = Parser::new_ext(text, options).map(|event| match event {
        pulldown_cmark::Event::Html(raw) | pulldown_cmark::Event::InlineHtml(raw) => {
            pulldown_cmark::Event::Text(raw)
        }
        other => other,
    });
    let mut body = String::new();
    html::push_html(&mut body, parser);
    // Qt draws <table> without borders unless asked.
    let body = body.replace("<table>", "<table border=\"1\" cellspacing=\"0\">");
    format!("<html><head><style>{STYLE}</style></head><body>{body}</body></html>")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_and_escapes() {
        let out = to_html("**bold** and `code`\n\n<script>alert(1)</script>\n\n[link](https://x)");
        assert!(out.contains("<strong>bold</strong>"));
        assert!(out.contains("<code>code</code>"));
        assert!(!out.contains("<script>"));
        assert!(out.contains("text-decoration: none"));
        assert!(out.contains("href=\"https://x\""));
    }

    #[test]
    fn tables_get_borders() {
        let out = to_html("| a | b |\n|---|---|\n| 1 | 2 |\n");
        assert!(out.contains("<table border=\"1\""));
    }
}
