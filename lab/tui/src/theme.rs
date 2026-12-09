//! The Lab's look in a terminal: black, white and greys. No accent colour.

use ratatui::style::{Color, Modifier, Style};

pub const TEXT: Color = Color::Rgb(232, 232, 232);
pub const DIM: Color = Color::Rgb(150, 150, 150);
pub const FAINT: Color = Color::Rgb(96, 96, 96);
pub const BORDER: Color = Color::Rgb(64, 64, 64);
pub const BORDER_STRONG: Color = Color::Rgb(120, 120, 120);
pub const PANEL: Color = Color::Rgb(18, 18, 18);
pub const CODE_BG: Color = Color::Rgb(30, 30, 30);
pub const SELECTED: Color = Color::Rgb(52, 52, 52);

pub fn text() -> Style {
    Style::new().fg(TEXT)
}
pub fn dim() -> Style {
    Style::new().fg(DIM)
}
pub fn faint() -> Style {
    Style::new().fg(FAINT)
}
pub fn strong() -> Style {
    Style::new().fg(Color::Rgb(255, 255, 255)).add_modifier(Modifier::BOLD)
}
pub fn code() -> Style {
    Style::new().fg(TEXT).bg(CODE_BG)
}
pub fn selected() -> Style {
    Style::new().fg(Color::Rgb(255, 255, 255)).bg(SELECTED).add_modifier(Modifier::BOLD)
}
pub fn border() -> Style {
    Style::new().fg(BORDER)
}
pub fn border_strong() -> Style {
    Style::new().fg(BORDER_STRONG)
}
