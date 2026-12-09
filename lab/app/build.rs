// Builds the C++ core with CMake, links it, and generates the Qt glue for the Rust QObject and QML.
use cxx_qt_build::{CxxQtBuilder, QmlModule};

const QML: &[&str] = &[
    "qml/Main.qml",
    "qml/Theme.js",
    "qml/controls/LButton.qml",
    "qml/controls/LField.qml",
    "qml/controls/LArea.qml",
    "qml/controls/LSlider.qml",
    "qml/controls/LSwitch.qml",
    "qml/controls/LCombo.qml",
    "qml/controls/LCard.qml",
    "qml/controls/LBadge.qml",
    "qml/controls/LProgress.qml",
    "qml/controls/LLabel.qml",
    "qml/controls/LList.qml",
    "qml/controls/NavItem.qml",
    "qml/controls/ParamRow.qml",
    "qml/pages/ChatPage.qml",
    "qml/pages/DiscoverPage.qml",
    "qml/pages/ModelsPage.qml",
    "qml/pages/EnginesPage.qml",
    "qml/pages/DeveloperPage.qml",
    "qml/pages/AssistantsPage.qml",
    "qml/pages/DatasetsPage.qml",
    "qml/pages/HardwarePage.qml",
    "qml/pages/SettingsPage.qml",
    "qml/pages/LoadDialog.qml",
    "qml/pages/MessageItem.qml",
    "qml/pages/SplitPane.qml",
];

fn main() {
    let core = cmake::Config::new("../core")
        .define("HNXLAB_TESTS", "OFF")
        .define("CMAKE_BUILD_TYPE", "Release")
        .build_target("hnxlab_core")
        .build();
    println!("cargo:rustc-link-search=native={}/build", core.display());
    println!("cargo:rustc-link-lib=static=hnxlab_core");
    for lib in ["curl", "sqlite3", "crypto", "stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rerun-if-changed=../core/src");
    println!("cargo:rerun-if-changed=../core/include");
    println!("cargo:rerun-if-changed=../core/CMakeLists.txt");

    CxxQtBuilder::new()
        .qml_module(QmlModule {
            uri: "HyperNixLab",
            rust_files: &["src/bridge.rs"],
            qml_files: QML,
            ..Default::default()
        })
        .build();
}
