//! C ABI used by the C++ shim (`liblnh64.so` replacement).

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::ptr;
use std::slice;
use std::sync::Arc;
use std::time::Duration;

use crate::emu::Emulator;

type Handle = *mut c_void;

fn make_handle(emu: Emulator) -> Handle {
    Arc::into_raw(Arc::new(emu)) as Handle
}

unsafe fn emu_ref<'a>(handle: Handle) -> Option<&'a Emulator> {
    if handle.is_null() {
        None
    } else {
        Some(unsafe { &*(handle as *const Emulator) })
    }
}

unsafe fn emu_arc(handle: Handle) -> Option<Arc<Emulator>> {
    if handle.is_null() {
        None
    } else {
        // Increment the strong count before rebuilding the Arc so the raw
        // pointer stays owned by the caller.
        unsafe {
            Arc::increment_strong_count(handle as *const Emulator);
            Some(Arc::from_raw(handle as *const Emulator))
        }
    }
}

unsafe fn path_from_cstr(ptr: *const c_char) -> Option<PathBuf> {
    if ptr.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().ok()?;
    Some(PathBuf::from(s))
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_new() -> Handle {
    make_handle(Emulator::new())
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_free(handle: Handle) {
    if !handle.is_null() {
        unsafe {
            drop(Arc::from_raw(handle as *const Emulator));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_load_swk_file(handle: Handle, path: *const c_char) -> c_int {
    let Some(emu) = (unsafe { emu_ref(handle) }) else {
        return -1;
    };
    let Some(path) = (unsafe { path_from_cstr(path) }) else {
        return -1;
    };
    match emu.load_swk_file(&path) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("gpc-emu: load_swk({}): {e}", path.display());
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_load_swk_bytes(
    handle: Handle,
    data: *const u8,
    len: usize,
) -> c_int {
    let Some(emu) = (unsafe { emu_ref(handle) }) else {
        return -1;
    };
    if data.is_null() && len != 0 {
        return -1;
    }
    let bytes = if len == 0 {
        &[][..]
    } else {
        unsafe { slice::from_raw_parts(data, len) }
    };
    match emu.load_swk(bytes) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("gpc-emu: load_swk_bytes: {e}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_start(handle: Handle, handler: u64) -> c_int {
    let Some(emu) = (unsafe { emu_ref(handle) }) else {
        return -1;
    };
    match emu.start(handler) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("gpc-emu: start({handler}): {e}");
            -1
        }
    }
}

/// Returns 1 when ready, 0 on timeout, -1 on error.
#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_wait_ready(handle: Handle, timeout_ms: c_int) -> c_int {
    let Some(emu) = (unsafe { emu_ref(handle) }) else {
        return -1;
    };
    let ms = if timeout_ms < 0 {
        0u64
    } else {
        timeout_ms as u64
    };
    if emu.wait_ready(Duration::from_millis(ms)) {
        1
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_finish(handle: Handle) {
    if let Some(emu) = unsafe { emu_ref(handle) } {
        let _ = emu.finish();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_send_bytes(handle: Handle, data: *const u8, len: usize) -> c_int {
    let Some(emu) = (unsafe { emu_ref(handle) }) else {
        return -1;
    };
    if len == 0 {
        return 0;
    }
    if data.is_null() {
        return -1;
    }
    let bytes = unsafe { slice::from_raw_parts(data, len) };
    emu.send_bytes(bytes);
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_recv_bytes(handle: Handle, data: *mut u8, len: usize) -> c_int {
    let Some(emu) = (unsafe { emu_ref(handle) }) else {
        return -1;
    };
    if len == 0 {
        return 0;
    }
    if data.is_null() {
        return -1;
    }
    let bytes = emu.recv_bytes(len);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), data, len);
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_send_word(handle: Handle, word: u64) {
    if let Some(emu) = unsafe { emu_ref(handle) } {
        emu.send_word(word);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_recv_word(handle: Handle) -> u64 {
    match unsafe { emu_ref(handle) } {
        Some(emu) => emu.recv_word(),
        None => 0,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_sync(_handle: Handle) {}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_dev_path() -> *const c_char {
    b"/dev/gpc0\0".as_ptr() as *const c_char
}

/// Spawn a blocking send on a detached worker; the returned handle is a
/// `Box<std::thread::JoinHandle<()>>`-like pointer freed by `gpc_emu_join`.
#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_send_bytes_async(
    handle: Handle,
    data: *const u8,
    len: usize,
) -> *mut c_void {
    let Some(emu) = (unsafe { emu_arc(handle) }) else {
        return ptr::null_mut();
    };
    if len != 0 && data.is_null() {
        return ptr::null_mut();
    }
    let bytes = if len == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(data, len) }.to_vec()
    };
    let join = std::thread::spawn(move || {
        if !bytes.is_empty() {
            emu.send_bytes(&bytes);
        }
    });
    Box::into_raw(Box::new(join)) as *mut c_void
}

/// Async receive counterpart: writes `len` bytes into `data`.
#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_recv_bytes_async(
    handle: Handle,
    data: *mut u8,
    len: usize,
) -> *mut c_void {
    let Some(emu) = (unsafe { emu_arc(handle) }) else {
        return ptr::null_mut();
    };
    if len != 0 && data.is_null() {
        return ptr::null_mut();
    }
    let dst = data as usize;
    let join = std::thread::spawn(move || {
        if len == 0 {
            return;
        }
        let bytes = emu.recv_bytes(len);
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, len);
        }
    });
    Box::into_raw(Box::new(join)) as *mut c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_join(_handle: Handle, thread: *mut c_void) {
    if thread.is_null() {
        return;
    }
    let join = unsafe { Box::from_raw(thread as *mut std::thread::JoinHandle<()>) };
    let _ = join.join();
}

#[unsafe(no_mangle)]
pub extern "C" fn gpc_emu_send_word_async(handle: Handle, word: u64) -> *mut c_void {
    let Some(emu) = (unsafe { emu_arc(handle) }) else {
        return ptr::null_mut();
    };
    let join = std::thread::spawn(move || emu.send_word(word));
    Box::into_raw(Box::new(join)) as *mut c_void
}
