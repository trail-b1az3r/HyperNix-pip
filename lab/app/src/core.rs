//! The C++ core, through its C interface (lab/core/include/hnxlab/lab_api.h).

use std::ffi::{c_char, c_void, CStr, CString};

#[repr(C)]
pub struct Handle {
    _private: [u8; 0],
}

pub type EventFn = extern "C" fn(ctx: *mut c_void, kind: *const c_char, json: *const c_char);

extern "C" {
    fn hnxlab_open(data_dir: *const c_char) -> *mut Handle;
    fn hnxlab_close(lab: *mut Handle);
    fn hnxlab_set_event_sink(lab: *mut Handle, f: Option<EventFn>, ctx: *mut c_void);
    fn hnxlab_call(lab: *mut Handle, method: *const c_char, json: *const c_char) -> *mut c_char;
    fn hnxlab_free(s: *mut c_char);
}

/// The open core. Calls are safe from any thread: the core locks what it shares.
pub struct Core {
    handle: *mut Handle,
}

unsafe impl Send for Core {}
unsafe impl Sync for Core {}

impl Core {
    pub fn open(data_dir: Option<&str>) -> Result<Core, String> {
        let dir = data_dir.map(|d| CString::new(d).map_err(|e| e.to_string())).transpose()?;
        let handle = unsafe { hnxlab_open(dir.as_ref().map_or(std::ptr::null(), |d| d.as_ptr())) };
        if handle.is_null() {
            return Err("the HyperNix Lab core could not open its data folder".into());
        }
        Ok(Core { handle })
    }

    /// `{"ok": true, "result": ...}` or `{"ok": false, "error": "..."}`, as text.
    pub fn call(&self, method: &str, args: &str) -> String {
        let m = CString::new(method).unwrap_or_default();
        let a = CString::new(args).unwrap_or_default();
        unsafe {
            let out = hnxlab_call(self.handle, m.as_ptr(), a.as_ptr());
            if out.is_null() {
                return r#"{"ok":false,"error":"no reply from the core"}"#.into();
            }
            let s = CStr::from_ptr(out).to_string_lossy().into_owned();
            hnxlab_free(out);
            s
        }
    }

    /// Events arrive on the core's threads; `ctx` must outlive the core (or the sink be cleared).
    pub unsafe fn set_event_sink(&self, f: Option<EventFn>, ctx: *mut c_void) {
        hnxlab_set_event_sink(self.handle, f, ctx);
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        unsafe {
            hnxlab_set_event_sink(self.handle, None, std::ptr::null_mut());
            hnxlab_close(self.handle);
        }
    }
}

/// Reads a C string an event carried.
pub unsafe fn c_text(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_round_trip_through_the_core() {
        let dir = std::env::temp_dir().join(format!("hnxlab-rs-{}", std::process::id()));
        let core = Core::open(Some(dir.to_str().unwrap())).unwrap();
        let info: serde_json::Value = serde_json::from_str(&core.call("app.info", "{}")).unwrap();
        assert_eq!(info["ok"], true);
        assert_eq!(info["result"]["name"], "HyperNix Lab");
        let bad: serde_json::Value = serde_json::from_str(&core.call("no.such", "{}")).unwrap();
        assert_eq!(bad["ok"], false);
        let broken: serde_json::Value = serde_json::from_str(&core.call("app.info", "{not json")).unwrap();
        assert_eq!(broken["ok"], false);
        let _ = std::fs::remove_dir_all(dir);
    }
}
