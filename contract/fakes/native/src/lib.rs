//! Fake native backend pack: `kapsl_backend_v1` over the shared fake backend.
//!
//! CPU only. It declares batching, streaming, cancellation, memory reporting
//! and concurrent inference, and implements exactly those methods. The
//! conformance kit runs it in CI; Kapsl's neutrality test installs it as a
//! signed pack.

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

use kapsl_backend_abi::*;
use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, NamedTensor, RequestMetadata, TensorDtype,
};
use kapsl_fake_backend::{
    Active, FakeBackend, FakeError, Fault, Settings, Workspace, MODEL_TYPES, NATIVE_BACKEND,
    PROFILE, TASKS,
};

const CAPABILITIES: u64 = KAPSL_BACKEND_CAP_CPU
    | KAPSL_BACKEND_CAP_BATCHING
    | KAPSL_BACKEND_CAP_STREAMING
    | KAPSL_BACKEND_CAP_CANCELLATION
    | KAPSL_BACKEND_CAP_MEMORY_REPORTING
    | KAPSL_BACKEND_CAP_CONCURRENT_INFERENCE;

const MAX_TENSOR_RANK: usize = 32;

type Failure = (i32, String);

fn failure(error: FakeError) -> Failure {
    let status = match error {
        FakeError::InvalidArgument(_) => KAPSL_STATUS_INVALID_ARGUMENT,
        FakeError::Cancelled(_) => KAPSL_STATUS_CANCELLED,
        FakeError::NotReady(_) | FakeError::ResourceExhausted(_) | FakeError::Backend(_) => {
            KAPSL_STATUS_BACKEND_ERROR
        }
    };
    (status, error.to_string())
}

fn invalid(message: impl Into<String>) -> Failure {
    (KAPSL_STATUS_INVALID_ARGUMENT, message.into())
}

// ─── Buffers and errors ───────────────────────────────────────────────────────

fn owned_buffer(bytes: Vec<u8>) -> KapslOwnedBuffer {
    let mut bytes = std::mem::ManuallyDrop::new(bytes);
    KapslOwnedBuffer {
        ptr: bytes.as_mut_ptr(),
        len: bytes.len(),
        capacity: bytes.capacity(),
    }
}

unsafe fn clear(output: *mut KapslOwnedBuffer) {
    if !output.is_null() {
        // SAFETY: the caller supplies writable output storage.
        unsafe { *output = KapslOwnedBuffer::empty() };
    }
}

unsafe fn write_json(
    output: *mut KapslOwnedBuffer,
    value: &impl serde::Serialize,
) -> Result<(), Failure> {
    if output.is_null() {
        return Err(invalid("null report output"));
    }
    let bytes = serde_json::to_vec(value)
        .map_err(|error| (KAPSL_STATUS_BACKEND_ERROR, format!("encode JSON: {error}")))?;
    // SAFETY: checked non-null; the caller frees it with `free_buffer`.
    unsafe { *output = owned_buffer(bytes) };
    Ok(())
}

/// Run `operation`, turning errors and panics into a status and message.
unsafe fn guarded(
    error_out: *mut KapslOwnedBuffer,
    operation: impl FnOnce() -> Result<(), Failure>,
) -> i32 {
    unsafe { clear(error_out) };
    let (status, message) = match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(())) => return KAPSL_STATUS_OK,
        Ok(Err(failure)) => failure,
        Err(_) => (KAPSL_STATUS_PANIC, "fake native pack panicked".to_string()),
    };
    if !error_out.is_null() {
        // SAFETY: checked non-null.
        unsafe { *error_out = owned_buffer(message.into_bytes()) };
    }
    status
}

unsafe extern "C" fn free_buffer(buffer: KapslOwnedBuffer) {
    if !buffer.ptr.is_null() {
        // SAFETY: every buffer this pack hands out comes from `owned_buffer`.
        drop(unsafe { Vec::from_raw_parts(buffer.ptr, buffer.len, buffer.capacity) });
    }
}

// ─── Instance ─────────────────────────────────────────────────────────────────

struct Instance {
    backend: FakeBackend,
    log: Option<(usize, KapslLogFn)>,
}

impl Instance {
    fn log(&self, message: &str) {
        if let Some((user_data, log)) = self.log {
            // SAFETY: the host keeps its callback table valid until shutdown.
            unsafe {
                log(
                    user_data as *mut c_void,
                    KAPSL_LOG_INFO,
                    KapslSlice::from_bytes(message.as_bytes()),
                )
            };
        }
    }
}

unsafe fn instance<'a>(handle: *mut c_void) -> Result<&'a Instance, Failure> {
    if handle.is_null() {
        return Err(invalid("null backend handle"));
    }
    // SAFETY: handles come from `initialize` and live until `shutdown`.
    Ok(unsafe { &*(handle as *const Instance) })
}

unsafe fn utf8_path(path: KapslSlice) -> Result<PathBuf, Failure> {
    // SAFETY: the slice is borrowed for this call.
    let bytes = unsafe { path.as_bytes() }.ok_or_else(|| invalid("null model path"))?;
    let text = std::str::from_utf8(bytes).map_err(|_| invalid("model path is not UTF-8"))?;
    if text.is_empty() {
        return Err(invalid("empty model path"));
    }
    Ok(PathBuf::from(text))
}

// ─── Tensors ──────────────────────────────────────────────────────────────────

fn dtype_from_abi(dtype: u32) -> Result<TensorDtype, Failure> {
    Ok(match dtype {
        KAPSL_DTYPE_F32 => TensorDtype::Float32,
        KAPSL_DTYPE_F64 => TensorDtype::Float64,
        KAPSL_DTYPE_F16 => TensorDtype::Float16,
        KAPSL_DTYPE_I32 => TensorDtype::Int32,
        KAPSL_DTYPE_I64 => TensorDtype::Int64,
        KAPSL_DTYPE_U8 => TensorDtype::Uint8,
        KAPSL_DTYPE_UTF8 => TensorDtype::Utf8,
        other => {
            return Err((
                KAPSL_STATUS_UNSUPPORTED,
                format!("unsupported tensor dtype {other}"),
            ))
        }
    })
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

unsafe fn packet_from_view(
    view: &KapslNamedTensorViewV1,
) -> Result<(String, BinaryTensorPacket), Failure> {
    if view.struct_size < std::mem::size_of::<KapslNamedTensorViewV1>() as u32
        || view.tensor.struct_size < std::mem::size_of::<KapslTensorViewV1>() as u32
    {
        return Err((
            KAPSL_STATUS_INCOMPATIBLE_ABI,
            "tensor view is smaller than ABI v1".into(),
        ));
    }
    // SAFETY: borrowed for this call.
    let name =
        String::from_utf8_lossy(unsafe { view.name.as_bytes() }.unwrap_or_default()).into_owned();
    let tensor = &view.tensor;
    if !matches!(
        tensor.memory_kind,
        KAPSL_MEMORY_HOST | KAPSL_MEMORY_HOST_PINNED
    ) {
        return Err(invalid(format!("input `{name}` is not in host memory")));
    }
    let rank = tensor.rank as usize;
    if rank > MAX_TENSOR_RANK || (rank > 0 && tensor.shape.is_null()) {
        return Err(invalid(format!("input `{name}` has invalid rank {rank}")));
    }
    let shape = if rank == 0 {
        Vec::new()
    } else {
        // SAFETY: bounded rank, borrowed for this call.
        unsafe { std::slice::from_raw_parts(tensor.shape, rank) }.to_vec()
    };
    let len = usize::try_from(tensor.byte_len).map_err(|_| invalid("tensor too large"))?;
    if len > 0 && tensor.data.is_null() {
        return Err(invalid(format!("input `{name}` has null storage")));
    }
    let data = if len == 0 {
        Vec::new()
    } else {
        // SAFETY: `len` bytes borrowed for this call.
        unsafe { std::slice::from_raw_parts(tensor.data.cast::<u8>(), len) }.to_vec()
    };
    let packet = BinaryTensorPacket::new(shape, dtype_from_abi(tensor.dtype)?, data)
        .map_err(|error| invalid(format!("input `{name}`: {error}")))?;
    Ok((name, packet))
}

#[derive(serde::Deserialize, Default)]
struct WireMetadata {
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    metadata: Option<RequestMetadata>,
}

unsafe fn decode_request(
    request: *const KapslInferenceRequestV1,
) -> Result<(KapslInferenceRequestV1, InferenceRequest), Failure> {
    if request.is_null() {
        return Err(invalid("null request"));
    }
    // SAFETY: checked non-null.
    let wire = unsafe { *request };
    if wire.struct_size < std::mem::size_of::<KapslInferenceRequestV1>() as u32
        || wire.wire_format != KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1
    {
        return Err((
            KAPSL_STATUS_INCOMPATIBLE_ABI,
            "unsupported request struct or wire format".into(),
        ));
    }
    if wire.input_count == 0 || wire.inputs.is_null() {
        return Err(invalid("request has no input tensors"));
    }
    // SAFETY: `input_count` views borrowed for this call.
    let views = unsafe { std::slice::from_raw_parts(wire.inputs, wire.input_count as usize) };
    let mut tensors = Vec::with_capacity(views.len());
    for view in views {
        // SAFETY: borrowed for this call.
        tensors.push(unsafe { packet_from_view(view) }?);
    }
    let mut tensors = tensors.into_iter();
    let (_, input) = tensors.next().expect("input_count checked");
    let mut decoded = InferenceRequest::new(input);
    decoded.additional_inputs = tensors
        .map(|(name, tensor)| NamedTensor { name, tensor })
        .collect();
    // SAFETY: borrowed for this call.
    if let Some(bytes) = unsafe { wire.metadata_json.as_bytes() }.filter(|bytes| !bytes.is_empty())
    {
        let metadata: WireMetadata = serde_json::from_slice(bytes)
            .map_err(|error| invalid(format!("request metadata: {error}")))?;
        decoded.session_id = metadata.session_id;
        decoded.metadata = metadata.metadata;
    }
    Ok((wire, decoded))
}

/// One output owned by the pack until `release_result`.
struct OwnedOutput {
    view: KapslNamedTensorViewV1,
    name: Vec<u8>,
    shape: Vec<i64>,
    data: Vec<u8>,
    metadata: Vec<u8>,
}

/// How an echo ends, as the JSON a result carries. The fake's tokens are bytes
/// of the prompt and, for the reply, whole outputs.
fn generation_json(request: &InferenceRequest, finish_reason: &str, outputs: u64) -> Vec<u8> {
    serde_json::json!({"generation": {
        "finish_reason": finish_reason,
        "prompt_tokens": request.input.data.len(),
        "completion_tokens": outputs,
    }})
    .to_string()
    .into_bytes()
}

fn owned_result(
    name: &str,
    packet: BinaryTensorPacket,
    metadata: Vec<u8>,
) -> KapslInferenceResultV1 {
    let owned = Box::into_raw(Box::new(OwnedOutput {
        view: KapslNamedTensorViewV1 {
            struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
            reserved: 0,
            name: KapslSlice::empty(),
            tensor: KapslTensorViewV1::empty(),
        },
        name: name.as_bytes().to_vec(),
        shape: packet.shape,
        data: packet.data,
        metadata,
    }));
    // SAFETY: fresh, uniquely owned allocation; freed in `release_owned`.
    let output = unsafe { &mut *owned };
    output.view.name = KapslSlice::from_bytes(&output.name);
    output.view.tensor = KapslTensorViewV1 {
        struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
        dtype: dtype_to_abi(packet.dtype),
        memory_kind: KAPSL_MEMORY_HOST,
        flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
        device_id: -1,
        rank: output.shape.len() as u32,
        shape: output.shape.as_ptr(),
        strides: std::ptr::null(),
        data: output.data.as_ptr().cast(),
        byte_len: output.data.len() as u64,
    };
    KapslInferenceResultV1 {
        struct_size: std::mem::size_of::<KapslInferenceResultV1>() as u32,
        output_count: 1,
        outputs: &output.view,
        metadata_json: KapslSlice::from_bytes(&output.metadata),
        owner_context: owned.cast(),
    }
}

fn release_owned(result: &mut KapslInferenceResultV1) {
    if !result.owner_context.is_null() {
        // SAFETY: `owner_context` came from `Box::into_raw` in `owned_result`.
        drop(unsafe { Box::from_raw(result.owner_context.cast::<OwnedOutput>()) });
    }
    *result = KapslInferenceResultV1::empty();
}

fn host_cancelled(wire: &KapslInferenceRequestV1) -> impl Fn() -> bool + '_ {
    move || match wire.is_cancelled {
        // SAFETY: the host keeps the context valid for the duration of the call.
        Some(probe) => unsafe { probe(wire.cancellation_context, wire.request_id) != 0 },
        None => false,
    }
}

unsafe fn run(
    instance: &Instance,
    request: *const KapslInferenceRequestV1,
) -> Result<KapslInferenceResultV1, Failure> {
    // SAFETY: forwarded from the ABI caller.
    let (wire, decoded) = unsafe { decode_request(request) }?;
    let active = instance.backend.begin(wire.request_id).map_err(failure)?;
    let output = instance
        .backend
        .infer(&active, &decoded, &host_cancelled(&wire))
        .map_err(failure)?;
    let generation = generation_json(&decoded, "stop", 1);
    Ok(owned_result(active.output_name(), output, generation))
}

// ─── ABI entry points ─────────────────────────────────────────────────────────

unsafe extern "C" fn describe(
    descriptor_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear(descriptor_out) };
    unsafe {
        guarded(error_out, || {
            let fault = Fault::from_env();
            write_json(
                descriptor_out,
                &serde_json::json!({
                    "schema_version": KAPSL_BACKEND_DESCRIPTOR_SCHEMA_V1,
                    "backend": NATIVE_BACKEND,
                    "profiles": [PROFILE],
                    "formats": FakeBackend::described_formats(fault),
                    "model_types": MODEL_TYPES,
                    "tasks": TASKS,
                    "backend_abi": KAPSL_BACKEND_ABI_VERSION,
                    "wire_format": KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
                    "execution_mode": "native",
                    "governed_device_memory": false,
                }),
            )
        })
    }
}

unsafe extern "C" fn initialize(
    config: *const KapslBackendConfigV1,
    handle_out: *mut *mut c_void,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    if !handle_out.is_null() {
        // SAFETY: checked non-null.
        unsafe { *handle_out = std::ptr::null_mut() };
    }
    unsafe {
        guarded(error_out, || {
            if config.is_null() || handle_out.is_null() {
                return Err(invalid("initialize needs a config and a handle output"));
            }
            let config = &*config;
            if config.struct_size < std::mem::size_of::<KapslBackendConfigV1>() as u32 {
                return Err((
                    KAPSL_STATUS_INCOMPATIBLE_ABI,
                    "config is smaller than ABI v1".into(),
                ));
            }
            let profile = config.profile.as_bytes().unwrap_or_default();
            if profile != PROFILE.as_bytes() {
                return Err((
                    KAPSL_STATUS_UNSUPPORTED,
                    format!(
                        "this pack serves profile `{PROFILE}`, not `{}`",
                        String::from_utf8_lossy(profile)
                    ),
                ));
            }
            if config.require_governed_device_memory != 0 {
                return Err((
                    KAPSL_STATUS_UNSUPPORTED,
                    "a CPU pack has no device memory to govern".into(),
                ));
            }
            let options = match config.options_json.as_bytes() {
                None => return Err(invalid("null options_json")),
                Some([]) => serde_json::Map::new(),
                Some(bytes) => serde_json::from_slice(bytes).map_err(|error| {
                    invalid(format!("options_json is not a JSON object: {error}"))
                })?,
            };
            let fault = Fault::from_env();
            let settings = Settings::parse(&options, fault).map_err(failure)?;
            let log = if config.host.is_null() {
                None
            } else {
                let host = &*config.host;
                if host.struct_size < std::mem::size_of::<KapslBackendHostV1>() as u32 {
                    return Err((
                        KAPSL_STATUS_INCOMPATIBLE_ABI,
                        "host table is smaller than ABI v1".into(),
                    ));
                }
                host.log.map(|log| (host.user_data as usize, log))
            };
            let instance = Instance {
                backend: FakeBackend::new(settings, Workspace::None, fault),
                log,
            };
            instance.log("fake native pack initialized");
            *handle_out = Box::into_raw(Box::new(instance)).cast();
            Ok(())
        })
    }
}

unsafe extern "C" fn planned_memory(
    handle: *mut c_void,
    model_path: KapslSlice,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear(report_out) };
    unsafe {
        guarded(error_out, || {
            let report = instance(handle)?
                .backend
                .planned_memory(&utf8_path(model_path)?)
                .map_err(failure)?;
            write_json(report_out, &report)
        })
    }
}

unsafe extern "C" fn load_model(
    handle: *mut c_void,
    model_path: KapslSlice,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe {
        guarded(error_out, || {
            instance(handle)?
                .backend
                .load(&utf8_path(model_path)?)
                .map_err(failure)
        })
    }
}

unsafe extern "C" fn planned_request_memory(
    handle: *mut c_void,
    request: *const KapslInferenceRequestV1,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear(report_out) };
    unsafe {
        guarded(error_out, || {
            let instance = instance(handle)?;
            let (_, decoded) = decode_request(request)?;
            write_json(report_out, &instance.backend.request_memory(&decoded))
        })
    }
}

unsafe extern "C" fn infer(
    handle: *mut c_void,
    request: *const KapslInferenceRequestV1,
    result_out: *mut KapslInferenceResultV1,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe {
        guarded(error_out, || {
            if result_out.is_null() {
                return Err(invalid("null result output"));
            }
            *result_out = KapslInferenceResultV1::empty();
            *result_out = run(instance(handle)?, request)?;
            Ok(())
        })
    }
}

/// A batch's results, owned until `release_batch_result`.
struct OwnedBatch {
    results: Vec<KapslInferenceResultV1>,
}

unsafe extern "C" fn infer_batch(
    handle: *mut c_void,
    batch: *const KapslInferenceBatchV1,
    result_out: *mut KapslInferenceBatchResultV1,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe {
        guarded(error_out, || {
            if result_out.is_null() || batch.is_null() {
                return Err(invalid("null batch or result output"));
            }
            *result_out = KapslInferenceBatchResultV1::empty();
            let instance = instance(handle)?;
            let batch = &*batch;
            if batch.request_count == 0 || batch.requests.is_null() {
                return Err(invalid("empty batch"));
            }
            let requests = std::slice::from_raw_parts(batch.requests, batch.request_count as usize);
            let mut results = Vec::with_capacity(requests.len());
            for request in requests {
                match run(instance, request) {
                    Ok(result) => results.push(result),
                    Err(error) => {
                        results.iter_mut().for_each(release_owned);
                        return Err(error);
                    }
                }
            }
            let owned = Box::into_raw(Box::new(OwnedBatch { results }));
            *result_out = KapslInferenceBatchResultV1 {
                struct_size: std::mem::size_of::<KapslInferenceBatchResultV1>() as u32,
                result_count: (*owned).results.len() as u32,
                results: (*owned).results.as_ptr(),
                owner_context: owned.cast(),
            };
            Ok(())
        })
    }
}

unsafe extern "C" fn infer_stream(
    handle: *mut c_void,
    request: *const KapslInferenceRequestV1,
    user_data: *mut c_void,
    on_chunk: Option<KapslBackendStreamChunkFn>,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe {
        guarded(error_out, || {
            let on_chunk = on_chunk.ok_or_else(|| invalid("a stream needs a chunk callback"))?;
            let instance = instance(handle)?;
            let (wire, decoded) = decode_request(request)?;
            let active: Active = instance.backend.begin(wire.request_id).map_err(failure)?;
            let out_of_order = instance.backend.fault() == Some(Fault::StreamOrder);
            // The chunk that says how the stream ended has no output.
            let report = |outputs: u64| {
                let limited = decoded
                    .metadata
                    .as_ref()
                    .is_some_and(|metadata| metadata.max_new_tokens.is_some());
                let finish_reason = if limited { "length" } else { "stop" };
                let generation = generation_json(&decoded, finish_reason, outputs);
                let mut chunk = KapslInferenceResultV1::empty();
                chunk.metadata_json = KapslSlice::from_bytes(&generation);
                on_chunk(user_data, wire.request_id, &chunk) == KAPSL_STATUS_OK
            };
            // Fault: report before the last chunk.
            if instance.backend.fault() == Some(Fault::EarlyReport) {
                report(0);
            }
            let mut emit = |sequence: u64, packet: &BinaryTensorPacket| {
                let mut chunk = owned_result(active.output_name(), packet.clone(), Vec::new());
                // Fault: name another request after the first chunk.
                let request_id = if out_of_order && sequence > 0 {
                    wire.request_id + 1
                } else {
                    wire.request_id
                };
                let status = on_chunk(user_data, request_id, &chunk);
                release_owned(&mut chunk);
                status == KAPSL_STATUS_OK
            };
            let cancelled = host_cancelled(&wire);
            let outcome = instance
                .backend
                .stream(&active, &decoded, &cancelled, &mut emit)
                .map_err(failure)?;
            // A consumer that is gone does not need the report.
            report(outcome);
            Ok(())
        })
    }
}

unsafe extern "C" fn cancel(handle: *mut c_void, request_id: u64) -> i32 {
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        instance(handle)?
            .backend
            .cancel(&[request_id])
            .map_err(failure)
    }));
    match outcome {
        Ok(Ok(())) => KAPSL_STATUS_OK,
        Ok(Err((status, _))) => status,
        Err(_) => KAPSL_STATUS_PANIC,
    }
}

unsafe extern "C" fn actual_memory(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear(report_out) };
    unsafe {
        guarded(error_out, || {
            write_json(report_out, &instance(handle)?.backend.actual_memory())
        })
    }
}

unsafe extern "C" fn metrics(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear(report_out) };
    unsafe {
        guarded(error_out, || {
            write_json(report_out, &instance(handle)?.backend.metrics())
        })
    }
}

unsafe extern "C" fn model_info(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear(report_out) };
    unsafe {
        guarded(error_out, || {
            let info = instance(handle)?.backend.model_info().map_err(failure)?;
            write_json(report_out, &info)
        })
    }
}

unsafe extern "C" fn batching_policy(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear(report_out) };
    unsafe {
        guarded(error_out, || {
            instance(handle)?;
            write_json(report_out, &FakeBackend::batching_policy())
        })
    }
}

unsafe extern "C" fn health_check(handle: *mut c_void, error_out: *mut KapslOwnedBuffer) -> i32 {
    unsafe {
        guarded(error_out, || {
            instance(handle)?.backend.health().map_err(failure)
        })
    }
}

unsafe extern "C" fn unload(handle: *mut c_void, error_out: *mut KapslOwnedBuffer) -> i32 {
    unsafe {
        guarded(error_out, || {
            instance(handle)?.backend.unload().map_err(failure)
        })
    }
}

unsafe extern "C" fn shutdown(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: shutdown consumes the handle exactly once.
        let instance = unsafe { Box::from_raw(handle as *mut Instance) };
        let _ = instance.backend.unload();
        instance.log("fake native pack shut down");
    }));
}

unsafe extern "C" fn release_result(_handle: *mut c_void, result: *mut KapslInferenceResultV1) {
    if !result.is_null() {
        // SAFETY: the host passes a result this table produced, once.
        release_owned(unsafe { &mut *result });
    }
}

unsafe extern "C" fn release_batch_result(
    _handle: *mut c_void,
    result: *mut KapslInferenceBatchResultV1,
) {
    if result.is_null() {
        return;
    }
    // SAFETY: the host passes a batch this table produced, once.
    let result = unsafe { &mut *result };
    if !result.owner_context.is_null() {
        // SAFETY: `owner_context` came from `Box::into_raw` in `infer_batch`.
        let mut owned = unsafe { Box::from_raw(result.owner_context.cast::<OwnedBatch>()) };
        owned.results.iter_mut().for_each(release_owned);
    }
    *result = KapslInferenceBatchResultV1::empty();
}

static API_V1: KapslBackendApiV1 = KapslBackendApiV1 {
    magic: KAPSL_BACKEND_ENTRYPOINT_MAGIC,
    abi_version: KAPSL_BACKEND_ABI_VERSION,
    struct_size: std::mem::size_of::<KapslBackendApiV1>() as u32,
    wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
    capabilities: CAPABILITIES,
    describe: Some(describe),
    initialize: Some(initialize),
    planned_memory: Some(planned_memory),
    load_model: Some(load_model),
    planned_request_memory: Some(planned_request_memory),
    infer: Some(infer),
    infer_batch: Some(infer_batch),
    infer_stream: Some(infer_stream),
    cancel: Some(cancel),
    actual_memory: Some(actual_memory),
    metrics: Some(metrics),
    model_info: Some(model_info),
    kv_capabilities: None,
    kv_topology: None,
    batching_policy: Some(batching_policy),
    health_check: Some(health_check),
    unload: Some(unload),
    shutdown: Some(shutdown),
    release_result: Some(release_result),
    release_batch_result: Some(release_batch_result),
    free_buffer: Some(free_buffer),
};

/// The pack's `kapsl_backend_v1` table.
#[no_mangle]
pub extern "C" fn kapsl_backend_v1() -> *const KapslBackendApiV1 {
    &API_V1
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_fake_backend::FORMATS;

    #[test]
    fn table_is_complete_and_consistent() {
        let api = unsafe { &*kapsl_backend_v1() };
        assert!(api.is_compatible());
        assert!(api.has_required_functions());
        assert!(api.capabilities_are_consistent());
    }

    #[test]
    fn descriptor_names_the_fake_and_its_formats() {
        let mut out = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        assert_eq!(unsafe { describe(&mut out, &mut error) }, KAPSL_STATUS_OK);
        let bytes = unsafe { std::slice::from_raw_parts(out.ptr, out.len) }.to_vec();
        unsafe { free_buffer(out) };
        let descriptor: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(descriptor["backend"], NATIVE_BACKEND);
        assert_eq!(descriptor["formats"], serde_json::json!(FORMATS));
        assert_eq!(descriptor["execution_mode"], "native");
    }
}
