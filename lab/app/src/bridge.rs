//! `Lab`, the one QObject QML talks to: calls into the core (on a worker thread for
//! anything slow), core events re-emitted on the Qt thread, Markdown rendering, clipboard.

#[cxx_qt::bridge]
pub mod qobject {
    unsafe extern "C++" {
        include!("cxx-qt-lib/qstring.h");
        type QString = cxx_qt_lib::QString;
    }

    unsafe extern "RustQt" {
        #[qobject]
        #[qml_element]
        #[qproperty(QString, version)]
        #[qproperty(QString, error)]
        type Lab = super::LabRust;

        /// A quick call, answered at once: `{"ok": ..., "result"|"error": ...}`.
        #[qinvokable]
        fn call(self: &Lab, method: &QString, args: &QString) -> QString;

        /// A call on a worker thread; the answer comes back as `replied(id, json)`.
        #[qinvokable]
        fn request(self: Pin<&mut Lab>, id: i32, method: &QString, args: &QString);

        /// Starts forwarding the core's events as `labEvent(kind, json)`.
        #[qinvokable]
        fn start(self: Pin<&mut Lab>);

        #[qinvokable]
        fn markdown(self: &Lab, text: &QString) -> QString;

        #[qinvokable]
        fn env(self: &Lab, name: &QString) -> QString;

        #[qsignal]
        fn replied(self: Pin<&mut Lab>, id: i32, json: QString);

        #[qsignal]
        // Not "event": that name would hide QObject::event(QEvent *), which Qt dispatches through.
        #[cxx_name = "labEvent"]
        fn lab_event(self: Pin<&mut Lab>, kind: QString, json: QString);
    }

    impl cxx_qt::Threading for Lab {}
}

use crate::core::{c_text, Core};
use core::pin::Pin;
use cxx_qt::{CxxQtType, Threading};
use cxx_qt_lib::QString;
use std::ffi::{c_char, c_void};
use std::sync::Arc;

pub struct LabRust {
    version: QString,
    error: QString,
    core: Option<Arc<Core>>,
    sink: Option<Box<cxx_qt::CxxQtThread<qobject::Lab>>>,
}

impl Default for LabRust {
    fn default() -> Self {
        let dir = std::env::var("HNXLAB_DATA_DIR").ok();
        match Core::open(dir.as_deref()) {
            Ok(core) => LabRust {
                version: QString::from(env!("CARGO_PKG_VERSION")),
                error: QString::default(),
                core: Some(Arc::new(core)),
                sink: None,
            },
            Err(e) => LabRust {
                version: QString::from(env!("CARGO_PKG_VERSION")),
                error: QString::from(&e),
                core: None,
                sink: None,
            },
        }
    }
}

impl Drop for LabRust {
    fn drop(&mut self) {
        // Stop events before the thread handle they are sent through goes away.
        if let Some(core) = &self.core {
            unsafe { core.set_event_sink(None, std::ptr::null_mut()) };
        }
    }
}

extern "C" fn forward(ctx: *mut c_void, kind: *const c_char, json: *const c_char) {
    let thread = unsafe { &*(ctx as *const cxx_qt::CxxQtThread<qobject::Lab>) };
    let kind = unsafe { c_text(kind) };
    let json = unsafe { c_text(json) };
    let _ = thread.queue(move |lab| {
        lab.lab_event(QString::from(&kind), QString::from(&json));
    });
}

fn failure(message: &str) -> String {
    serde_json::json!({"ok": false, "error": message}).to_string()
}

impl qobject::Lab {
    fn call(&self, method: &QString, args: &QString) -> QString {
        match &self.rust().core {
            Some(core) => QString::from(&core.call(&method.to_string(), &args.to_string())),
            None => QString::from(&failure(&self.rust().error.to_string())),
        }
    }

    fn request(self: Pin<&mut Self>, id: i32, method: &QString, args: &QString) {
        let core = self.rust().core.clone();
        let error = self.rust().error.to_string();
        let thread = self.qt_thread();
        let method = method.to_string();
        let args = args.to_string();
        std::thread::spawn(move || {
            let out = match core {
                Some(core) => core.call(&method, &args),
                None => failure(&error),
            };
            let _ = thread.queue(move |lab| lab.replied(id, QString::from(&out)));
        });
    }

    fn start(mut self: Pin<&mut Self>) {
        if self.rust().sink.is_some() {
            return;
        }
        let thread = Box::new(self.qt_thread());
        let ctx = &*thread as *const cxx_qt::CxxQtThread<qobject::Lab> as *mut c_void;
        if let Some(core) = &self.rust().core {
            unsafe { core.set_event_sink(Some(forward), ctx) };
        }
        self.as_mut().rust_mut().sink = Some(thread);
    }

    fn markdown(&self, text: &QString) -> QString {
        QString::from(&crate::markdown::to_html(&text.to_string()))
    }

    fn env(&self, name: &QString) -> QString {
        QString::from(&std::env::var(name.to_string()).unwrap_or_default())
    }
}
