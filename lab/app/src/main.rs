//! HyperNix Lab: run local models on any llama.cpp engine.
//!
//! The C++ core (lab/core) does the work: engines, models, chats, datasets, the API.
//! This binary is its face: Rust glue (bridge.rs) and QML (qml/).

pub mod bridge;
pub mod core;
pub mod markdown;

use cxx_qt_lib::{QGuiApplication, QQmlApplicationEngine, QUrl};

fn main() {
    // The app styles every control itself; the Basic style draws none of its own underlines.
    std::env::set_var("QT_QUICK_CONTROLS_STYLE", "Basic");
    let mut app = QGuiApplication::new();
    let mut engine = QQmlApplicationEngine::new();
    if let Some(engine) = engine.as_mut() {
        engine.load(&QUrl::from("qrc:/qt/qml/HyperNixLab/qml/Main.qml"));
    }
    if let Some(app) = app.as_mut() {
        app.exec();
    }
}
