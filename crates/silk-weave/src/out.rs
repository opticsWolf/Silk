// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The protocol pipe: one writer, shared by the frame loop, the RPC workers,
//! the control channel and every detached run, so frames never interleave.

use std::io::{self, BufWriter, Write};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value as J};
use weave_node::wire::{self, Outgoing};
use weave_node::Value;

/// The shared frame writer.
#[derive(Clone)]
pub struct Out(Arc<Mutex<Box<dyn Write + Send>>>);

impl Out {
    /// Frames to *writer*.
    pub fn new(writer: Box<dyn Write + Send>) -> Self {
        Out(Arc::new(Mutex::new(writer)))
    }

    /// Write one frame; `false` once the host is gone.
    pub fn send(&self, header: &J, payload: &[u8]) -> bool {
        let mut w = self.0.lock().unwrap_or_else(|e| e.into_inner());
        wire::write_frame(&mut *w, header, payload).is_ok()
    }

    /// Write *header* with *value* encoded under `"value"`.
    pub fn send_value(&self, mut header: J, value: &J) -> bool {
        let mut outgoing = Outgoing::new();
        match outgoing.value(&Value::from_json(value.clone())) {
            Ok(encoded) => {
                header["value"] = encoded;
                self.send(&header, &outgoing.payload)
            }
            Err(_) => {
                outgoing.discard();
                false
            }
        }
    }

    /// `{"op": "error", "message": m}`.
    pub fn error(&self, message: &str) -> bool {
        self.send(&json!({"op": "error", "message": message}), &[])
    }
}

/// Standard output for frames, with fd 1 (and Windows' `STD_OUTPUT_HANDLE`)
/// turned to standard error, so a stray `println!` from Silk or a library it
/// links cannot corrupt a frame. Call it once, before other threads print.
pub fn protocol_out() -> Box<dyn Write + Send> {
    #[cfg(unix)]
    // SAFETY: plain descriptor duplication on the process's own stdio; the
    // new descriptor is close-on-exec and owned by the returned file and
    // nothing else.
    unsafe {
        use std::os::fd::FromRawFd;
        // F_DUPFD_CLOEXEC prevents spawned sidecars from inheriting the pipe.
        let fd = libc::fcntl(1, libc::F_DUPFD_CLOEXEC, 3);
        if fd >= 0 {
            if libc::dup2(2, 1) >= 0 {
                return Box::new(BufWriter::new(std::fs::File::from_raw_fd(fd)));
            }
            libc::close(fd);
        }
    }
    #[cfg(windows)]
    // SAFETY: the duplicated handle is owned by the returned file; the CRT and
    // Win32 standard output are pointed at standard error, which stays open.
    unsafe {
        use std::os::windows::io::FromRawHandle;
        use windows_sys::Win32::Foundation::{
            DuplicateHandle, DUPLICATE_SAME_ACCESS, HANDLE, INVALID_HANDLE_VALUE,
        };
        use windows_sys::Win32::System::Console::{
            GetStdHandle, SetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        extern "C" {
            fn _dup2(fd1: i32, fd2: i32) -> i32;
        }

        let raw_out = GetStdHandle(STD_OUTPUT_HANDLE);
        let raw_err = GetStdHandle(STD_ERROR_HANDLE);
        let usable = |h: HANDLE| !h.is_null() && h != INVALID_HANDLE_VALUE;
        if usable(raw_out) && usable(raw_err) {
            let mut proto: HANDLE = std::ptr::null_mut();
            let process = GetCurrentProcess();
            // Not inheritable: a sidecar Silk spawns never holds the pipe.
            let ok = DuplicateHandle(process, raw_out, process, &mut proto, 0, 0, DUPLICATE_SAME_ACCESS);
            if ok != 0 && usable(proto) {
                let _ = _dup2(2, 1);
                SetStdHandle(STD_OUTPUT_HANDLE, raw_err);
                return Box::new(BufWriter::new(std::fs::File::from_raw_handle(proto)));
            }
        }
    }
    Box::new(BufWriter::new(io::stdout()))
}
