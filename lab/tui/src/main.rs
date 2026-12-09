//! hnxlab-tui: HyperNix Lab in the terminal.
//!
//!     hnxlab-tui [--data DIR] [--session ID]
//!
//! The same core and data folder as the desktop app (HNXLAB_DATA_DIR or --data), so sessions,
//! models, engines and loaded models are shared. The layout and keys follow opencode's terminal
//! UI: a transcript, a prompt at the bottom, ctrl+x as a leader, / for commands, ctrl+p for all
//! of them.

#[path = "../../app/src/core.rs"]
mod core;

mod app;
mod markdown;
mod theme;
mod ui;

use crate::app::{App, Effect};
use crate::core::{c_text, Core};
use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event, KeyEventKind,
    KeyboardEnhancementFlags, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::execute;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use std::ffi::{c_char, c_void};
use std::io::{self, Stdout};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;
use std::time::Duration;

type Events = Mutex<Sender<(String, String)>>;

extern "C" fn forward(ctx: *mut c_void, kind: *const c_char, json: *const c_char) {
    // SAFETY: ctx is the Box<Events> main() leaked for as long as the sink is set.
    let tx = unsafe { &*(ctx as *const Events) };
    let msg = unsafe { (c_text(kind), c_text(json)) };
    if let Ok(t) = tx.lock() {
        let _ = t.send(msg);
    }
}

struct Screen {
    terminal: Terminal<CrosstermBackend<Stdout>>,
    enhanced: bool,
}

impl Screen {
    fn enter() -> io::Result<Screen> {
        terminal::enable_raw_mode()?;
        let mut out = io::stdout();
        execute!(out, EnterAlternateScreen, EnableMouseCapture, EnableBracketedPaste)?;
        // Lets shift+enter arrive as itself where the terminal supports it.
        let enhanced = matches!(terminal::supports_keyboard_enhancement(), Ok(true));
        if enhanced {
            execute!(out, PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES))?;
        }
        Ok(Screen { terminal: Terminal::new(CrosstermBackend::new(out))?, enhanced })
    }

    fn leave(&mut self) -> io::Result<()> {
        let out = self.terminal.backend_mut();
        if self.enhanced {
            execute!(out, PopKeyboardEnhancementFlags)?;
        }
        execute!(out, LeaveAlternateScreen, DisableMouseCapture, DisableBracketedPaste)?;
        terminal::disable_raw_mode()?;
        self.terminal.show_cursor()
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        let _ = self.leave();
    }
}

/// The prompt in $VISUAL / $EDITOR (vi if neither is set); returns the edited text.
fn edit_in_editor(text: &str) -> io::Result<String> {
    let path = std::env::temp_dir().join(format!("hnxlab-prompt-{}.md", std::process::id()));
    std::fs::write(&path, text)?;
    let editor = std::env::var("VISUAL").or_else(|_| std::env::var("EDITOR")).unwrap_or_else(|_| "vi".into());
    let mut parts = editor.split_whitespace();
    let program = parts.next().unwrap_or("vi");
    let status = std::process::Command::new(program).args(parts).arg(&path).status()?;
    let out = std::fs::read_to_string(&path).unwrap_or_default();
    let _ = std::fs::remove_file(&path);
    if !status.success() {
        return Ok(text.to_string());
    }
    Ok(out.trim_end_matches('\n').to_string())
}

fn run(app: &mut App, rx: &Receiver<(String, String)>) -> io::Result<()> {
    let mut screen = Screen::enter()?;
    let mut dirty = true;
    loop {
        while let Ok((kind, payload)) = rx.try_recv() {
            app.on_core_event(&kind, &payload);
            dirty = true;
        }
        if app.tick() {
            dirty = true;
        }
        if dirty {
            screen.terminal.draw(|f| ui::draw(f, app))?;
            dirty = false;
        }
        if !event::poll(Duration::from_millis(30))? {
            continue;
        }
        let effect = match event::read()? {
            Event::Key(k) if k.kind != KeyEventKind::Release => app.on_key(k),
            Event::Mouse(m) => {
                app.on_mouse(m);
                Effect::None
            }
            Event::Paste(s) => {
                app.on_paste(&s);
                Effect::None
            }
            Event::Resize(_, _) => Effect::None,
            _ => continue,
        };
        dirty = true;
        match effect {
            Effect::Quit => return Ok(()),
            Effect::Editor => {
                screen.leave()?;
                let edited = edit_in_editor(&app.input);
                screen = Screen::enter()?;
                screen.terminal.clear()?;
                match edited {
                    Ok(t) => app.set_input(t),
                    Err(e) => app.notify(format!("error: the editor: {e}")),
                }
            }
            Effect::None => {}
        }
    }
}

fn main() {
    let mut data = std::env::var("HNXLAB_DATA_DIR").ok();
    let mut session: Option<i64> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--data" => data = args.next(),
            "--session" => session = args.next().and_then(|s| s.parse().ok()),
            "-h" | "--help" => {
                println!("usage: hnxlab-tui [--data DIR] [--session ID]\n\nHyperNix Lab in the terminal. \
                          Keys: enter sends, ctrl+x is the leader (ctrl+x ? for help), / for commands, ctrl+p for all.");
                return;
            }
            other => {
                eprintln!("hnxlab-tui: unknown argument {other} (--help)");
                std::process::exit(2);
            }
        }
    }
    let core = match Core::open(data.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("hnxlab-tui: {e}");
            std::process::exit(1);
        }
    };
    let (tx, rx) = channel();
    let sink: *mut Events = Box::into_raw(Box::new(Mutex::new(tx)));
    unsafe { core.set_event_sink(Some(forward), sink as *mut c_void) };
    let mut app = App::new(core);
    if let Some(id) = session {
        app.open_session(id);
    }
    let result = run(&mut app, &rx);
    unsafe { app.core.set_event_sink(None, std::ptr::null_mut()) };
    drop(app);
    // SAFETY: the sink is cleared and the core closed; nothing can call forward() now.
    drop(unsafe { Box::from_raw(sink) });
    if let Err(e) = result {
        eprintln!("hnxlab-tui: {e}");
        std::process::exit(1);
    }
}
