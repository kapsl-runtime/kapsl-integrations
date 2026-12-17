//! Plumbing shared by the ABI entry points: owned-buffer hand-off, error and
//! panic containment, and decoding of borrowed handle, request and path
//! arguments.

use kapsl_backend_abi::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

fn owned_buffer(bytes: Vec<u8>) -> KapslOwnedBuffer {
    let mut bytes = std::mem::ManuallyDrop::new(bytes);
    KapslOwnedBuffer {
        ptr: bytes.as_mut_ptr(),
        len: bytes.len(),
        capacity: bytes.capacity(),
    }
}

pub(crate) unsafe fn clear_output(output: *mut KapslOwnedBuffer) {
    if !output.is_null() {
        // SAFETY: caller supplied writable ABI output storage.
        unsafe { *output = KapslOwnedBuffer::empty() };
    }
}

pub(crate) unsafe fn write_output(
    output: *mut KapslOwnedBuffer,
    bytes: Vec<u8>,
) -> Result<(), i32> {
    if output.is_null() {
        return Err(KAPSL_STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: checked non-null and required writable by the ABI.
    unsafe { *output = owned_buffer(bytes) };
    Ok(())
}

unsafe fn write_error(output: *mut KapslOwnedBuffer, message: impl AsRef<str>) {
    if !output.is_null() {
        // SAFETY: caller supplied writable ABI output storage.
        unsafe { *output = owned_buffer(message.as_ref().as_bytes().to_vec()) };
    }
}

pub(crate) unsafe extern "C" fn free_buffer(buffer: KapslOwnedBuffer) {
    if buffer.ptr.is_null() {
        return;
    }
    // SAFETY: buffers originate from `owned_buffer` in this library and are
    // returned at most once through this function.
    unsafe {
        drop(Vec::from_raw_parts(buffer.ptr, buffer.len, buffer.capacity));
    }
}

pub(crate) unsafe fn with_ffi_error(
    error_out: *mut KapslOwnedBuffer,
    operation: impl FnOnce() -> Result<(), (i32, String)>,
) -> i32 {
    // SAFETY: forwarded from the ABI caller.
    unsafe { clear_output(error_out) };
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(())) => KAPSL_STATUS_OK,
        Ok(Err((status, message))) => {
            // SAFETY: forwarded from the ABI caller.
            unsafe { write_error(error_out, message) };
            status
        }
        Err(_) => {
            // SAFETY: forwarded from the ABI caller.
            unsafe { write_error(error_out, "native llama.cpp pack panicked") };
            KAPSL_STATUS_PANIC
        }
    }
}

pub(crate) unsafe fn path_from_slice(path: KapslSlice) -> Result<PathBuf, (i32, String)> {
    // SAFETY: path is borrowed for the current ABI call.
    let bytes = unsafe { path.as_bytes() }.ok_or_else(|| {
        (
            KAPSL_STATUS_INVALID_ARGUMENT,
            "model path has a null pointer".to_string(),
        )
    })?;
    let text = std::str::from_utf8(bytes).map_err(|error| {
        (
            KAPSL_STATUS_INVALID_ARGUMENT,
            format!("model path is not UTF-8: {error}"),
        )
    })?;
    Ok(Path::new(text).to_path_buf())
}

pub(crate) fn json_error(error: serde_json::Error) -> (i32, String) {
    (
        KAPSL_STATUS_BACKEND_ERROR,
        format!("encode native-pack JSON: {error}"),
    )
}
