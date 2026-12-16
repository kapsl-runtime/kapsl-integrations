//! Native transport: load the pack library and call `kapsl_backend_v1`, with
//! the checks Kapsl's native host applies.

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::Duration;

use kapsl_backend_abi::*;
use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, KvBackendCapabilities, KvTopology, MemoryReport,
    TensorDtype,
};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::case::Case;
use crate::manifest::{normalized, PackManifest};
use crate::report::Report;
use crate::suite::{CallError, CallResult, Instance, Kind, Pack, StreamRun};
use crate::watchdog;

/// Largest buffer the engine accepts from a pack.
const MAX_BUFFER_BYTES: usize = 8 * 1024 * 1024;
const MAX_TENSOR_RANK: usize = 32;
const MAX_BATCH: u32 = 1024;
const STREAM_TIMEOUT: Duration = Duration::from_secs(30);

/// A raw pointer that may cross threads. Pack handles are thread-safe by
/// contract when the pack declares concurrent inference, and cancellation is
/// callable concurrently in any case.
#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[repr(C)]
#[derive(Clone, Copy)]
struct TablePrefix {
    magic: u32,
    abi_version: u32,
    struct_size: u32,
    wire_format: u32,
}

pub struct NativePack {
    api: KapslBackendApiV1,
    profile: Vec<u8>,
    governed: bool,
    model_manifest: Vec<u8>,
    device_id: u32,
}

fn status_kind(status: i32) -> Kind {
    match status {
        KAPSL_STATUS_INVALID_ARGUMENT => Kind::InvalidArgument,
        KAPSL_STATUS_INCOMPATIBLE_ABI => Kind::Incompatible,
        KAPSL_STATUS_UNSUPPORTED => Kind::Unsupported,
        KAPSL_STATUS_BACKEND_ERROR => Kind::Backend,
        KAPSL_STATUS_CANCELLED => Kind::Cancelled,
        KAPSL_STATUS_PANIC => Kind::Panic,
        _ => Kind::Protocol,
    }
}

/// Take ownership of a buffer the pack wrote and free it through the pack.
unsafe fn take_buffer(
    api: &KapslBackendApiV1,
    buffer: &mut KapslOwnedBuffer,
) -> CallResult<Vec<u8>> {
    let buffer = std::mem::take(buffer);
    if buffer.ptr.is_null() {
        if buffer.len != 0 || buffer.capacity != 0 {
            return Err(CallError::protocol("a null buffer has a nonzero length"));
        }
        return Ok(Vec::new());
    }
    let bad = buffer.len > buffer.capacity || buffer.len > MAX_BUFFER_BYTES;
    // SAFETY: non-null buffer of `len` bytes written by the pack.
    let bytes = if bad {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(buffer.ptr, buffer.len) }.to_vec()
    };
    let free = api.free_buffer.expect("checked by has_required_functions");
    // SAFETY: the pack allocated it; it is freed exactly once.
    unsafe { free(buffer) };
    if bad {
        return Err(CallError::protocol(
            "a buffer is longer than its capacity or 8 MiB",
        ));
    }
    Ok(bytes)
}

/// Turn a status and error buffer into a result.
unsafe fn finish(
    api: &KapslBackendApiV1,
    status: i32,
    error: &mut KapslOwnedBuffer,
) -> CallResult<()> {
    let message = unsafe { take_buffer(api, error) }?;
    if status == KAPSL_STATUS_OK {
        return Ok(());
    }
    Err(CallError::new(
        status_kind(status),
        String::from_utf8_lossy(&message).into_owned(),
    ))
}

fn parse_json<T: DeserializeOwned>(bytes: &[u8], what: &str) -> CallResult<T> {
    serde_json::from_slice(bytes).map_err(|error| {
        CallError::protocol(format!("{what} is not valid JSON of its type: {error}"))
    })
}

fn manifest_capability_bits(manifest: &PackManifest) -> u64 {
    let c = &manifest.capabilities;
    [
        (c.batching, KAPSL_BACKEND_CAP_BATCHING),
        (c.streaming, KAPSL_BACKEND_CAP_STREAMING),
        (c.cancellation, KAPSL_BACKEND_CAP_CANCELLATION),
        (c.memory_reporting, KAPSL_BACKEND_CAP_MEMORY_REPORTING),
        (
            c.governed_device_allocator,
            KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR,
        ),
        (
            c.scoped_device_allocator,
            KAPSL_BACKEND_CAP_SCOPED_DEVICE_ALLOCATOR,
        ),
        (c.kv_participation, KAPSL_BACKEND_CAP_KV_PARTICIPANT),
        (
            c.concurrent_inference,
            KAPSL_BACKEND_CAP_CONCURRENT_INFERENCE,
        ),
    ]
    .iter()
    .filter(|(declared, _)| *declared)
    .fold(0, |bits, (_, bit)| bits | bit)
}

fn check_table(api: &KapslBackendApiV1, manifest: &PackManifest) -> Result<String, String> {
    if !api.is_compatible() {
        return Err("magic, ABI version, wire format or table size is wrong".into());
    }
    if !api.has_required_functions() {
        return Err("a required function is missing".into());
    }
    if !api.capabilities_are_consistent() {
        return Err("a declared capability has no function, or capabilities contradict".into());
    }
    let non_execution = !KAPSL_BACKEND_CAP_EXECUTION_MASK;
    let table = api.capabilities & non_execution;
    let declared = manifest_capability_bits(manifest);
    if table != declared {
        return Err(format!(
            "table capabilities {table:#x} differ from the manifest's {declared:#x}"
        ));
    }
    let expected_execution = match manifest
        .accelerator_profile
        .as_deref()
        .unwrap_or(&manifest.profile)
    {
        "cpu" => KAPSL_BACKEND_CAP_CPU,
        "cuda" => KAPSL_BACKEND_CAP_CUDA,
        "tensorrt" => KAPSL_BACKEND_CAP_CUDA | KAPSL_BACKEND_CAP_TENSORRT,
        other => return Err(format!("unknown accelerator profile `{other}`")),
    };
    if api.capabilities & KAPSL_BACKEND_CAP_EXECUTION_MASK != expected_execution {
        return Err("execution capabilities do not match the accelerator profile".into());
    }
    if expected_execution != KAPSL_BACKEND_CAP_CPU
        && api.capabilities & KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR == 0
    {
        return Err("an accelerator pack must declare the governed device allocator".into());
    }
    Ok(format!("capabilities {:#x}", api.capabilities))
}

fn string_list(descriptor: &Value, key: &str) -> Result<Vec<String>, String> {
    let values = descriptor
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("`{key}` is not a list"))?;
    values
        .iter()
        .map(|value| match value.as_str() {
            Some(text) if !text.trim().is_empty() => Ok(text.to_string()),
            _ => Err(format!("`{key}` holds an empty or non-string value")),
        })
        .collect()
}

fn check_descriptor(descriptor: &Value, manifest: &PackManifest) -> Result<String, String> {
    let expect = |key: &str, expected: Value| -> Result<(), String> {
        match descriptor.get(key) {
            Some(actual) if *actual == expected => Ok(()),
            actual => Err(format!(
                "`{key}` is {}, expected {expected}",
                actual.map_or("missing".into(), Value::to_string)
            )),
        }
    };
    expect(
        "schema_version",
        Value::from(KAPSL_BACKEND_DESCRIPTOR_SCHEMA_V1),
    )?;
    expect("backend", Value::from(manifest.backend.as_str()))?;
    expect("profiles", Value::from(vec![manifest.profile.clone()]))?;
    expect("backend_abi", Value::from(KAPSL_BACKEND_ABI_VERSION))?;
    expect(
        "wire_format",
        Value::from(KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1),
    )?;
    expect("execution_mode", Value::from("native"))?;
    if descriptor.get("governed_device_memory").is_some() {
        expect(
            "governed_device_memory",
            Value::from(manifest.capabilities.governed_device_allocator),
        )?;
    }
    for (key, signed) in [("formats", &manifest.formats), ("tasks", &manifest.tasks)] {
        let described = string_list(descriptor, key)?;
        let sorted = normalized(&described);
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(format!("`{key}` repeats a value"));
        }
        if sorted != normalized(signed) {
            return Err(format!(
                "`{key}` is {described:?}, the manifest says {signed:?}"
            ));
        }
    }
    if descriptor.get("model_types").is_some() {
        let described = string_list(descriptor, "model_types")?;
        if normalized(&described) != normalized(&manifest.model_types) {
            return Err(format!(
                "`model_types` is {described:?}, the manifest says {:?}",
                manifest.model_types
            ));
        }
    }
    Ok(format!("{} {}", manifest.backend, manifest.profile))
}

/// Open the library, check its table and descriptor. `None` when the pack
/// cannot be exercised further.
pub fn open(
    manifest: &PackManifest,
    root: &Path,
    case: &Case,
    report: &mut Report,
) -> Option<NativePack> {
    let path = match manifest.entrypoint_path(root) {
        Ok(path) => path,
        Err(error) => {
            report.fail("native.entrypoint", error);
            return None;
        }
    };
    // SAFETY: loading a library runs its initializers; that is what a pack
    // install does too. The library is never unloaded, like the engine.
    let library: &'static libloading::Library = match unsafe { libloading::Library::new(&path) } {
        Ok(library) => Box::leak(Box::new(library)),
        Err(error) => {
            report.fail(
                "native.entrypoint",
                format!("cannot load {}: {error}", path.display()),
            );
            return None;
        }
    };
    // SAFETY: the symbol's type is fixed by ABI v1.
    let entry =
        match unsafe { library.get::<KapslBackendEntrypointV1>(KAPSL_BACKEND_ENTRYPOINT_SYMBOL) } {
            Ok(entry) => *entry,
            Err(error) => {
                report.fail(
                    "native.entrypoint",
                    format!("no kapsl_backend_v1 symbol: {error}"),
                );
                return None;
            }
        };
    // SAFETY: calling the exported entrypoint, as the engine does.
    let table = unsafe { entry() };
    if table.is_null() {
        report.fail("native.entrypoint", "kapsl_backend_v1 returned null");
        return None;
    }
    // SAFETY: every table version starts with this prefix.
    let prefix = unsafe { std::ptr::read(table.cast::<TablePrefix>()) };
    if prefix.magic != KAPSL_BACKEND_ENTRYPOINT_MAGIC
        || prefix.abi_version != KAPSL_BACKEND_ABI_VERSION
        || prefix.wire_format != KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1
        || prefix.struct_size < std::mem::size_of::<KapslBackendApiV1>() as u32
    {
        report.fail(
            "native.entrypoint",
            "the table's magic, ABI version, wire format or size is wrong",
        );
        return None;
    }
    // SAFETY: the prefix says the table is at least a full v1 table.
    let api = unsafe { *table };
    report.pass("native.entrypoint", path.display().to_string());

    if !report.record("native.table", check_table(&api, manifest)) {
        return None;
    }

    let describe = api.describe.expect("checked");
    let mut out = KapslOwnedBuffer::empty();
    let mut error = KapslOwnedBuffer::empty();
    watchdog::arm("describe");
    // SAFETY: valid output pointers.
    let status = unsafe { describe(&mut out, &mut error) };
    watchdog::disarm();
    let outcome = unsafe { finish(&api, status, &mut error) }
        .and_then(|()| unsafe { take_buffer(&api, &mut out) })
        .and_then(|bytes| parse_json::<Value>(&bytes, "the descriptor"))
        .map_err(|error| error.to_string())
        .and_then(|descriptor| check_descriptor(&descriptor, manifest));
    if !report.record("describe", outcome) {
        return None;
    }

    Some(NativePack {
        api,
        profile: manifest.profile.as_bytes().to_vec(),
        governed: manifest.capabilities.governed_device_allocator,
        model_manifest: serde_json::to_vec(&case.model_manifest).expect("a JSON value serializes"),
        device_id: case.device_id(),
    })
}

unsafe extern "C" fn host_log(_user_data: *mut c_void, level: u32, message: KapslSlice) {
    if std::env::var_os("KAPSL_CONFORMANCE_VERBOSE").is_some() {
        // SAFETY: borrowed for this call.
        let text = unsafe { message.as_bytes() }
            .map(String::from_utf8_lossy)
            .unwrap_or_default();
        eprintln!("[pack log {level}] {text}");
    }
}

impl Pack for NativePack {
    fn start(&self, settings: &Map<String, Value>) -> CallResult<Box<dyn Instance>> {
        let options = serde_json::to_vec(settings).expect("a JSON map serializes");
        let host = Box::new(KapslBackendHostV1 {
            struct_size: std::mem::size_of::<KapslBackendHostV1>() as u32,
            abi_version: KAPSL_BACKEND_ABI_VERSION,
            user_data: std::ptr::null_mut(),
            log: Some(host_log),
            allocate_device: None,
            free_device: None,
            synchronize_device: None,
        });
        let config = KapslBackendConfigV1 {
            struct_size: std::mem::size_of::<KapslBackendConfigV1>() as u32,
            device_id: self.device_id,
            model_id: 1,
            replica_id: 0,
            require_governed_device_memory: u32::from(self.governed),
            reserved: 0,
            profile: KapslSlice::from_bytes(&self.profile),
            manifest_json: KapslSlice::from_bytes(&self.model_manifest),
            options_json: KapslSlice::from_bytes(&options),
            host: &*host,
        };
        let initialize = self.api.initialize.expect("checked");
        let mut handle = std::ptr::null_mut();
        let mut error = KapslOwnedBuffer::empty();
        watchdog::arm("initialize");
        // SAFETY: config and outputs are valid for the call.
        let status = unsafe { initialize(&config, &mut handle, &mut error) };
        watchdog::disarm();
        let outcome = unsafe { finish(&self.api, status, &mut error) };
        if let Err(error) = outcome {
            if !handle.is_null() {
                // The engine shuts down a handle a failed initialize returned.
                unsafe { (self.api.shutdown.expect("checked"))(handle) };
            }
            return Err(error);
        }
        if handle.is_null() {
            return Err(CallError::protocol("initialize succeeded without a handle"));
        }
        Ok(Box::new(NativeInstance {
            api: self.api,
            handle: SendPtr(handle),
            _host: host,
            _options: options,
            shut_down: false,
        }))
    }
}

struct NativeInstance {
    api: KapslBackendApiV1,
    handle: SendPtr,
    /// Host services must outlive the handle.
    _host: Box<KapslBackendHostV1>,
    _options: Vec<u8>,
    shut_down: bool,
}

impl Drop for NativeInstance {
    fn drop(&mut self) {
        if !self.shut_down {
            // SAFETY: the handle is live until shutdown.
            unsafe { (self.api.shutdown.expect("checked"))(self.handle.0) };
        }
    }
}

fn dtype_to_abi(dtype: TensorDtype) -> u32 {
    match dtype {
        TensorDtype::Float32 => KAPSL_DTYPE_F32,
        TensorDtype::Float64 => KAPSL_DTYPE_F64,
        TensorDtype::Float16 => KAPSL_DTYPE_F16,
        TensorDtype::Int32 => KAPSL_DTYPE_I32,
        TensorDtype::Int64 => KAPSL_DTYPE_I64,
        TensorDtype::Uint8 => KAPSL_DTYPE_U8,
        TensorDtype::Utf8 => KAPSL_DTYPE_UTF8,
    }
}

fn dtype_from_abi(dtype: u32) -> Option<TensorDtype> {
    Some(match dtype {
        KAPSL_DTYPE_F32 => TensorDtype::Float32,
        KAPSL_DTYPE_F64 => TensorDtype::Float64,
        KAPSL_DTYPE_F16 => TensorDtype::Float16,
        KAPSL_DTYPE_I32 => TensorDtype::Int32,
        KAPSL_DTYPE_I64 => TensorDtype::Int64,
        KAPSL_DTYPE_U8 => TensorDtype::Uint8,
        KAPSL_DTYPE_UTF8 => TensorDtype::Utf8,
        _ => return None,
    })
}

unsafe extern "C" fn never_cancelled(_context: *mut c_void, _request_id: u64) -> u32 {
    0
}

/// A request in wire form. Views point into `source` and into the owned
/// vectors, whose heap storage does not move.
struct WireRequest<'a> {
    _source: &'a InferenceRequest,
    _names: Vec<Vec<u8>>,
    _views: Vec<KapslNamedTensorViewV1>,
    _metadata: Vec<u8>,
    request: KapslInferenceRequestV1,
}

fn wire_request(request_id: u64, source: &InferenceRequest) -> Box<WireRequest<'_>> {
    let mut tensors = vec![("input".to_string(), &source.input)];
    tensors.extend(
        source
            .additional_inputs
            .iter()
            .map(|input| (input.name.clone(), &input.tensor)),
    );
    let names: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(name, _)| name.as_bytes().to_vec())
        .collect();
    let views: Vec<KapslNamedTensorViewV1> = tensors
        .iter()
        .zip(&names)
        .map(|((_, tensor), name)| KapslNamedTensorViewV1 {
            struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
            reserved: 0,
            name: KapslSlice::from_bytes(name),
            tensor: KapslTensorViewV1 {
                struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
                dtype: dtype_to_abi(tensor.dtype),
                memory_kind: KAPSL_MEMORY_HOST,
                flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
                device_id: -1,
                rank: tensor.shape.len() as u32,
                shape: tensor.shape.as_ptr(),
                strides: std::ptr::null(),
                data: tensor.data.as_ptr().cast(),
                byte_len: tensor.data.len() as u64,
            },
        })
        .collect();
    let metadata = serde_json::to_vec(&serde_json::json!({
        "session_id": source.session_id,
        "metadata": source.metadata,
    }))
    .expect("request metadata serializes");
    let request = KapslInferenceRequestV1 {
        struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        request_id,
        inputs: views.as_ptr(),
        input_count: views.len() as u32,
        reserved: 0,
        metadata_json: KapslSlice::from_bytes(&metadata),
        cancellation_context: std::ptr::null_mut(),
        is_cancelled: Some(never_cancelled),
    };
    Box::new(WireRequest {
        _source: source,
        _names: names,
        _views: views,
        _metadata: metadata,
        request,
    })
}

/// What a result's `metadata_json` says about the generation (CONTRACT.md
/// section 5).
#[derive(serde::Deserialize)]
struct ResultMetadata {
    generation: Option<Generation>,
}

#[derive(serde::Deserialize)]
#[allow(dead_code)] // Parsing the fields is the check.
struct Generation {
    finish_reason: FinishReason,
    prompt_tokens: u64,
    completion_tokens: u64,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum FinishReason {
    Stop,
    Length,
}

/// Whether the result reports how its generation ended. A report that is there
/// must be a valid one.
fn generation_report(result: &KapslInferenceResultV1) -> CallResult<bool> {
    // SAFETY: the pack keeps the metadata until the result is released.
    let bytes = unsafe { result.metadata_json.as_bytes() }
        .ok_or_else(|| CallError::protocol("result metadata_json has null storage"))?;
    if bytes.is_empty() {
        return Ok(false);
    }
    let metadata: ResultMetadata = serde_json::from_slice(bytes)
        .map_err(|error| CallError::protocol(format!("result metadata_json: {error}")))?;
    Ok(metadata.generation.is_some())
}

/// Check one result the way the engine does, and copy its tensor.
unsafe fn copy_result(result: &KapslInferenceResultV1) -> CallResult<BinaryTensorPacket> {
    fn protocol(message: impl Into<String>) -> CallError {
        CallError::protocol(message)
    }
    if result.struct_size < std::mem::size_of::<KapslInferenceResultV1>() as u32 {
        return Err(protocol("result struct is smaller than ABI v1"));
    }
    generation_report(result)?;
    if result.output_count != 1 || result.outputs.is_null() {
        return Err(protocol(format!(
            "a result must hold exactly one output, it holds {}",
            result.output_count
        )));
    }
    // SAFETY: one output, valid until release.
    let view = unsafe { &*result.outputs };
    let tensor = &view.tensor;
    if view.struct_size < std::mem::size_of::<KapslNamedTensorViewV1>() as u32
        || tensor.struct_size < std::mem::size_of::<KapslTensorViewV1>() as u32
        || view.reserved != 0
    {
        return Err(protocol(
            "output view is smaller than ABI v1 or sets reserved fields",
        ));
    }
    let allowed = KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY;
    if tensor.flags & !allowed != 0 || tensor.flags & KAPSL_TENSOR_FLAG_CONTIGUOUS == 0 {
        return Err(protocol(
            "output tensor must be contiguous and use only known flags",
        ));
    }
    if !matches!(
        tensor.memory_kind,
        KAPSL_MEMORY_HOST | KAPSL_MEMORY_HOST_PINNED
    ) {
        return Err(protocol("output tensor is not in host memory"));
    }
    let rank = tensor.rank as usize;
    if rank > MAX_TENSOR_RANK || (rank > 0 && tensor.shape.is_null()) {
        return Err(protocol(format!("output tensor has invalid rank {rank}")));
    }
    let shape = if rank == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(tensor.shape, rank) }.to_vec()
    };
    let len = usize::try_from(tensor.byte_len).map_err(|_| protocol("output tensor too large"))?;
    if len > 0 && tensor.data.is_null() {
        return Err(protocol("output tensor has null storage"));
    }
    let data = if len == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(tensor.data.cast::<u8>(), len) }.to_vec()
    };
    let dtype = dtype_from_abi(tensor.dtype)
        .ok_or_else(|| protocol(format!("unknown output dtype {}", tensor.dtype)))?;
    BinaryTensorPacket::new(shape, dtype, data)
        .map_err(|error| protocol(format!("output tensor: {error}")))
}

impl NativeInstance {
    fn report<T: DeserializeOwned>(
        &self,
        label: &str,
        function: Option<KapslBackendJsonReportFn>,
    ) -> CallResult<T> {
        let function = function.expect("checked");
        let mut out = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        watchdog::arm(label);
        // SAFETY: live handle, valid outputs.
        let status = unsafe { function(self.handle.0, &mut out, &mut error) };
        watchdog::disarm();
        let bytes = unsafe { take_buffer(&self.api, &mut out) };
        unsafe { finish(&self.api, status, &mut error) }?;
        parse_json(&bytes?, label)
    }

    /// A KV report. The table may leave these functions out; a pack that
    /// declares `kv_participation` has both.
    fn kv_report<T: DeserializeOwned>(
        &self,
        label: &str,
        function: Option<KapslBackendJsonReportFn>,
    ) -> CallResult<T> {
        if function.is_none() {
            return Err(CallError::protocol(format!(
                "the pack declares kv_participation and its table has no {label}"
            )));
        }
        self.report(label, function)
    }

    fn simple(
        &self,
        label: &str,
        call: impl FnOnce(*mut KapslOwnedBuffer) -> i32,
    ) -> CallResult<()> {
        let mut error = KapslOwnedBuffer::empty();
        watchdog::arm(label);
        let status = call(&mut error);
        watchdog::disarm();
        unsafe { finish(&self.api, status, &mut error) }
    }
}

fn infer_once(
    api: &KapslBackendApiV1,
    handle: SendPtr,
    request_id: u64,
    request: &InferenceRequest,
) -> CallResult<BinaryTensorPacket> {
    let wire = wire_request(request_id, request);
    let infer = api.infer.expect("checked");
    let mut result = KapslInferenceResultV1::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: live handle; the request and outputs are valid for the call.
    let status = unsafe { infer(handle.0, &wire.request, &mut result, &mut error) };
    let outcome = unsafe { finish(api, status, &mut error) };
    let copied = if outcome.is_ok() {
        unsafe { copy_result(&result) }
    } else {
        Err(CallError::protocol("unused"))
    };
    if status == KAPSL_STATUS_OK || !result.owner_context.is_null() || !result.outputs.is_null() {
        // SAFETY: release exactly once what the pack produced.
        unsafe { (api.release_result.expect("checked"))(handle.0, &mut result) };
    }
    outcome?;
    copied
}

/// Stream state shared with the chunk callback.
struct Sink {
    request_id: u64,
    /// Chunks with an output. The generation report is not one of them.
    chunks: AtomicU64,
    reported: AtomicBool,
    after_cancel: AtomicU64,
    cancel_returned: AtomicBool,
    violations: Mutex<Vec<String>>,
    first: Mutex<Option<mpsc::Sender<()>>>,
}

unsafe extern "C" fn on_chunk(
    user_data: *mut c_void,
    request_id: u64,
    result: *const KapslInferenceResultV1,
) -> i32 {
    // SAFETY: `user_data` is the `Sink` the kit passed for this call.
    let sink = unsafe { &*(user_data as *const Sink) };
    let mut problems = Vec::new();
    if request_id != sink.request_id {
        problems.push(format!(
            "a chunk names request {request_id}, the stream is {}",
            sink.request_id
        ));
    }
    if sink.reported.load(Ordering::SeqCst) {
        problems.push("a chunk follows the generation report".to_string());
    }
    let mut is_report = false;
    // SAFETY: a non-null result is borrowed for this callback.
    match unsafe { result.as_ref() } {
        None => problems.push("a chunk has no result".to_string()),
        Some(result) if result.output_count == 0 => match generation_report(result) {
            Ok(true) => {
                is_report = true;
                sink.reported.store(true, Ordering::SeqCst);
            }
            Ok(false) => {
                problems.push("a chunk has neither an output nor a generation report".into());
            }
            Err(error) => problems.push(error.message),
        },
        Some(result) => {
            // SAFETY: borrowed for this callback.
            if let Err(error) = unsafe { copy_result(result) } {
                problems.push(error.message);
            }
        }
    }
    if !problems.is_empty() {
        sink.violations
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend(problems);
    }
    if is_report {
        return KAPSL_STATUS_OK;
    }
    sink.chunks.fetch_add(1, Ordering::SeqCst);
    if sink.cancel_returned.load(Ordering::SeqCst) {
        sink.after_cancel.fetch_add(1, Ordering::SeqCst);
    }
    if let Some(first) = sink.first.lock().unwrap_or_else(|p| p.into_inner()).take() {
        let _ = first.send(());
    }
    KAPSL_STATUS_OK
}

impl Instance for NativeInstance {
    fn planned_memory(&mut self, model: &Path) -> CallResult<MemoryReport> {
        let path = model.to_string_lossy().into_owned();
        let function = self.api.planned_memory.expect("checked");
        let mut out = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        watchdog::arm("planned_memory");
        let status = unsafe {
            function(
                self.handle.0,
                KapslSlice::from_bytes(path.as_bytes()),
                &mut out,
                &mut error,
            )
        };
        watchdog::disarm();
        let bytes = unsafe { take_buffer(&self.api, &mut out) };
        unsafe { finish(&self.api, status, &mut error) }?;
        parse_json(&bytes?, "the planned memory report")
    }

    fn load(&mut self, model: &Path, _grant: &MemoryReport) -> CallResult<()> {
        let path = model.to_string_lossy().into_owned();
        let function = self.api.load_model.expect("checked");
        let handle = self.handle.0;
        self.simple("load_model", |error| unsafe {
            function(handle, KapslSlice::from_bytes(path.as_bytes()), error)
        })
    }

    fn request_memory(
        &mut self,
        request_id: u64,
        request: &InferenceRequest,
    ) -> CallResult<MemoryReport> {
        let wire = wire_request(request_id, request);
        let function = self.api.planned_request_memory.expect("checked");
        let mut out = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        watchdog::arm("planned_request_memory");
        let status = unsafe { function(self.handle.0, &wire.request, &mut out, &mut error) };
        watchdog::disarm();
        let bytes = unsafe { take_buffer(&self.api, &mut out) };
        unsafe { finish(&self.api, status, &mut error) }?;
        parse_json(&bytes?, "the request memory report")
    }

    fn infer(
        &mut self,
        request_id: u64,
        request: &InferenceRequest,
    ) -> CallResult<BinaryTensorPacket> {
        watchdog::arm("infer");
        let outcome = infer_once(&self.api, self.handle, request_id, request);
        watchdog::disarm();
        outcome
    }

    fn infer_concurrent(
        &mut self,
        requests: &[(u64, InferenceRequest)],
    ) -> Vec<CallResult<BinaryTensorPacket>> {
        watchdog::arm("concurrent infer");
        let api = self.api;
        let handle = self.handle;
        let outcomes = std::thread::scope(|scope| {
            let threads: Vec<_> = requests
                .iter()
                .map(|(id, request)| scope.spawn(move || infer_once(&api, handle, *id, request)))
                .collect();
            threads
                .into_iter()
                .map(|thread| {
                    thread
                        .join()
                        .unwrap_or_else(|_| Err(CallError::protocol("an infer thread panicked")))
                })
                .collect()
        });
        watchdog::disarm();
        outcomes
    }

    fn infer_batch(
        &mut self,
        requests: &[(u64, InferenceRequest)],
    ) -> CallResult<Vec<BinaryTensorPacket>> {
        let wires: Vec<_> = requests
            .iter()
            .map(|(id, request)| wire_request(*id, request))
            .collect();
        let array: Vec<KapslInferenceRequestV1> = wires.iter().map(|wire| wire.request).collect();
        let batch = KapslInferenceBatchV1 {
            struct_size: std::mem::size_of::<KapslInferenceBatchV1>() as u32,
            request_count: array.len() as u32,
            requests: array.as_ptr(),
        };
        let function = self.api.infer_batch.expect("checked by capabilities");
        let mut result = KapslInferenceBatchResultV1::empty();
        let mut error = KapslOwnedBuffer::empty();
        watchdog::arm("infer_batch");
        let status = unsafe { function(self.handle.0, &batch, &mut result, &mut error) };
        watchdog::disarm();
        let outcome = unsafe { finish(&self.api, status, &mut error) };
        let copied = if outcome.is_ok() {
            if result.struct_size < std::mem::size_of::<KapslInferenceBatchResultV1>() as u32
                || result.result_count != array.len() as u32
                || result.result_count > MAX_BATCH
                || result.results.is_null()
            {
                Err(CallError::protocol(format!(
                    "{} batch results for {} requests",
                    result.result_count,
                    array.len()
                )))
            } else {
                // SAFETY: `result_count` results, valid until release.
                unsafe { std::slice::from_raw_parts(result.results, result.result_count as usize) }
                    .iter()
                    .map(|item| unsafe { copy_result(item) })
                    .collect()
            }
        } else {
            Ok(Vec::new())
        };
        if status == KAPSL_STATUS_OK || !result.owner_context.is_null() {
            unsafe {
                (self.api.release_batch_result.expect("checked"))(self.handle.0, &mut result)
            };
        }
        outcome?;
        copied
    }

    fn stream(
        &mut self,
        request_id: u64,
        request: &InferenceRequest,
        cancel_after_first_chunk: bool,
    ) -> StreamRun {
        let (first_tx, first_rx) = mpsc::channel();
        let sink = Sink {
            request_id,
            chunks: AtomicU64::new(0),
            reported: AtomicBool::new(false),
            after_cancel: AtomicU64::new(0),
            cancel_returned: AtomicBool::new(false),
            violations: Mutex::new(Vec::new()),
            first: Mutex::new(Some(first_tx)),
        };
        let api = self.api;
        let handle = self.handle;
        watchdog::arm("infer_stream");
        let (end, cancel) = std::thread::scope(|scope| {
            let sink_ptr = SendPtr(&sink as *const Sink as *mut c_void);
            let streamer = scope.spawn(move || {
                // Move the whole wrappers in, not their raw-pointer fields.
                let (handle, sink_ptr) = (handle, sink_ptr);
                let wire = wire_request(request_id, request);
                let function = api.infer_stream.expect("checked by capabilities");
                let mut error = KapslOwnedBuffer::empty();
                // SAFETY: live handle; the sink outlives this scoped thread.
                let status = unsafe {
                    function(
                        handle.0,
                        &wire.request,
                        sink_ptr.0,
                        Some(on_chunk),
                        &mut error,
                    )
                };
                unsafe { finish(&api, status, &mut error) }
            });
            let mut cancel = None;
            if cancel_after_first_chunk && first_rx.recv_timeout(STREAM_TIMEOUT).is_ok() {
                let function = api.cancel.expect("checked by capabilities");
                // SAFETY: cancellation is callable concurrently with inference.
                let status = unsafe { function(handle.0, request_id) };
                sink.cancel_returned.store(true, Ordering::SeqCst);
                cancel = Some(if status == KAPSL_STATUS_OK {
                    Ok(())
                } else {
                    Err(CallError::new(
                        status_kind(status),
                        format!("cancel returned status {status}"),
                    ))
                });
            }
            let end = streamer
                .join()
                .unwrap_or_else(|_| Err(CallError::protocol("the stream thread panicked")));
            (end, cancel)
        });
        watchdog::disarm();
        StreamRun {
            chunks: sink.chunks.load(Ordering::SeqCst),
            violations: sink
                .violations
                .into_inner()
                .unwrap_or_else(|p| p.into_inner()),
            end,
            cancel,
            chunks_after_cancel: sink.after_cancel.load(Ordering::SeqCst),
        }
    }

    fn cancel(&mut self, request_ids: &[u64]) -> CallResult<()> {
        let function = self.api.cancel.expect("checked by capabilities");
        for id in request_ids {
            watchdog::arm("cancel");
            // SAFETY: live handle.
            let status = unsafe { function(self.handle.0, *id) };
            watchdog::disarm();
            if status != KAPSL_STATUS_OK {
                return Err(CallError::new(
                    status_kind(status),
                    format!("cancel returned status {status}"),
                ));
            }
        }
        Ok(())
    }

    fn actual_memory(&mut self) -> CallResult<MemoryReport> {
        self.report("actual_memory", self.api.actual_memory)
    }

    fn metrics(&mut self) -> CallResult<()> {
        self.report::<kapsl_engine_api::EngineMetrics>("metrics", self.api.metrics)
            .map(drop)
    }

    fn model_info(&mut self) -> CallResult<()> {
        self.report::<kapsl_engine_api::EngineModelInfo>("model_info", self.api.model_info)
            .map(drop)
    }

    fn batching_policy(&mut self) -> CallResult<()> {
        self.report::<Value>("batching_policy", self.api.batching_policy)
            .and_then(|policy| {
                if policy.get("mode").and_then(Value::as_str).is_some() {
                    Ok(())
                } else {
                    Err(CallError::protocol("the batching policy has no mode"))
                }
            })
    }

    fn kv_capabilities(&mut self) -> CallResult<KvBackendCapabilities> {
        self.kv_report("kv_capabilities", self.api.kv_capabilities)
    }

    fn kv_topology(&mut self) -> CallResult<Option<KvTopology>> {
        // `null` is how an in-process pack says it has no layout.
        self.kv_report("kv_topology", self.api.kv_topology)
    }

    fn health(&mut self) -> CallResult<()> {
        let function = self.api.health_check.expect("checked");
        let handle = self.handle.0;
        self.simple("health_check", |error| unsafe { function(handle, error) })
    }

    fn unload(&mut self) -> CallResult<()> {
        let function = self.api.unload.expect("checked");
        let handle = self.handle.0;
        self.simple("unload", |error| unsafe { function(handle, error) })
    }

    fn shutdown(mut self: Box<Self>) -> Result<String, String> {
        watchdog::arm("shutdown");
        // SAFETY: consumes the live handle once.
        unsafe { (self.api.shutdown.expect("checked"))(self.handle.0) };
        watchdog::disarm();
        self.shut_down = true;
        Ok(String::new())
    }
}
