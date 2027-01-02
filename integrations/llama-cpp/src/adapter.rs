//! Native tensor ABI for GGUF generation and pooled inference.

use crate::cancellation::{spawn_monitor, ActiveCancellations, CancellationRegistration};
use crate::ffi::{clear_output, json_error, path_from_slice, with_ffi_error, write_output};
use crate::logger::HostLogger;
use futures::StreamExt;
use kapsl_backend_abi::*;
use kapsl_engine_api::{
    BatchingMode, BinaryTensorPacket, CancellationToken, Engine, EngineError, EngineStream,
    InferenceRequest, MemoryDomain, MemoryReport, NamedTensor, RequestMetadata, TensorDtype,
};
use kapsl_llm::GgufBackend;
#[cfg(not(kapsl_llama_external_pool_sdk))]
use kapsl_llm::{GgufPooledBackend, GgufPooledConfig};
use std::ffi::c_void;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Signed backend identity (`backend` in the pack manifest).
const BACKEND: &str = "llama-cpp";
const ACCELERATOR: bool = cfg!(any(feature = "cuda12", kapsl_llama_external_pool_sdk));
const PROFILE: &str = if ACCELERATOR { "cuda12" } else { "cpu" };
const MAX_TENSOR_RANK: usize = 32;
const MAX_BATCH_REQUESTS: usize = 32;
const CAPABILITIES: u64 = (if ACCELERATOR {
    KAPSL_BACKEND_CAP_CUDA
} else {
    KAPSL_BACKEND_CAP_CPU
}) | KAPSL_BACKEND_CAP_STREAMING
    | KAPSL_BACKEND_CAP_BATCHING
    | KAPSL_BACKEND_CAP_CANCELLATION
    | KAPSL_BACKEND_CAP_MEMORY_REPORTING
    | KAPSL_BACKEND_CAP_CONCURRENT_INFERENCE
    | (if cfg!(kapsl_llama_external_pool_sdk) {
        KAPSL_BACKEND_CAP_KV_PARTICIPANT
    } else {
        0
    });
const FORMATS: [&str; 1] = ["gguf"];
const TASKS: &[&str] = if ACCELERATOR {
    &["generate"]
} else {
    &["classify", "embed", "generate", "rerank"]
};
const MODEL_TYPES: &[&str] = if ACCELERATOR {
    &["causal-lm"]
} else {
    &["causal-lm", "embedding", "seq-classifier"]
};

/// The shared-pool profile serves generation only, and needs the concrete type
/// to tie each request to its KV slot.
#[cfg(kapsl_llama_external_pool_sdk)]
type PackBackend = GgufBackend;
#[cfg(not(kapsl_llama_external_pool_sdk))]
type PackBackend = Box<dyn Engine>;

struct Pack {
    runtime: tokio::runtime::Runtime,
    backend: RwLock<PackBackend>,
    #[cfg(kapsl_llama_external_pool_sdk)]
    pool_host: crate::shared_pool::SharedPoolHost,
    cancellations: Arc<ActiveCancellations>,
    monitor_stop: Arc<AtomicBool>,
    monitor: Option<std::thread::JoinHandle<()>>,
    logger: HostLogger,
}

impl Pack {
    #[cfg(kapsl_llama_external_pool_sdk)]
    fn infer(
        &self,
        backend: &PackBackend,
        request_id: u64,
        request: &InferenceRequest,
    ) -> Result<BinaryTensorPacket, (i32, String)> {
        let admission = self.pool_host.admission(request_id)?;
        backend
            .infer_with_sequence_admission(request, admission)
            .map_err(engine_status)
    }

    #[cfg(not(kapsl_llama_external_pool_sdk))]
    fn infer(
        &self,
        backend: &PackBackend,
        _request_id: u64,
        request: &InferenceRequest,
    ) -> Result<BinaryTensorPacket, (i32, String)> {
        backend.infer(request).map_err(engine_status)
    }

    #[cfg(kapsl_llama_external_pool_sdk)]
    fn infer_stream(
        &self,
        backend: &PackBackend,
        request_id: u64,
        request: &InferenceRequest,
    ) -> Result<EngineStream, (i32, String)> {
        let admission = self.pool_host.admission(request_id)?;
        Ok(backend.infer_stream_with_sequence_admission(request, admission))
    }

    #[cfg(not(kapsl_llama_external_pool_sdk))]
    fn infer_stream(
        &self,
        backend: &PackBackend,
        _request_id: u64,
        request: &InferenceRequest,
    ) -> Result<EngineStream, (i32, String)> {
        Ok(backend.infer_stream(request))
    }

    fn stop(&mut self) {
        self.backend
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .unload();
        #[cfg(kapsl_llama_external_pool_sdk)]
        if let Err((_, message)) = self.pool_host.retry_destroy() {
            self.logger.emit(KAPSL_LOG_ERROR, &message);
        }
        self.monitor_stop.store(true, Ordering::Release);
        if let Some(monitor) = self.monitor.take() {
            let _ = monitor.join();
        }
        self.logger
            .emit(KAPSL_LOG_INFO, "shut down llama.cpp backend");
    }
}

unsafe fn pack_state<'a>(handle: *mut c_void) -> Result<&'a Pack, (i32, String)> {
    if handle.is_null() {
        return Err((
            KAPSL_STATUS_INVALID_ARGUMENT,
            "null pack handle".to_string(),
        ));
    }
    // SAFETY: handles originate from `initialize` and live until `shutdown`.
    Ok(unsafe { &*(handle as *mut Pack) })
}

/// Invalid requests map to `INVALID_ARGUMENT` so the host answers them as
/// client errors rather than backend failures.
fn engine_status(error: EngineError) -> (i32, String) {
    let status = match &error {
        EngineError::InvalidInput { .. } => KAPSL_STATUS_INVALID_ARGUMENT,
        EngineError::Cancelled { .. } => KAPSL_STATUS_CANCELLED,
        _ => KAPSL_STATUS_BACKEND_ERROR,
    };
    (status, error.to_string())
}

fn write_json<T: serde::Serialize>(
    output: *mut KapslOwnedBuffer,
    value: &T,
    label: &str,
) -> Result<(), (i32, String)> {
    let bytes = serde_json::to_vec(value).map_err(json_error)?;
    // SAFETY: output storage is supplied by the ABI caller.
    unsafe { write_output(output, bytes) }
        .map_err(|status| (status, format!("null {label} output")))
}

/// The SDK reports GGUF allocations on the device even for CPU builds.
fn profile_memory(mut report: MemoryReport) -> MemoryReport {
    if !ACCELERATOR {
        for allocation in &mut report.allocations {
            allocation.domain = MemoryDomain::Host;
        }
    }
    report
}

// ─── Tensor conversion ────────────────────────────────────────────────────────

fn dtype_from_abi(dtype: u32) -> Result<TensorDtype, (i32, String)> {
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
                format!("llama.cpp pack does not accept tensor dtype {other}"),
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

/// Copy one borrowed host tensor into an owned packet.
unsafe fn packet_from_view(
    view: &KapslNamedTensorViewV1,
) -> Result<(String, BinaryTensorPacket), (i32, String)> {
    let invalid = |message: String| (KAPSL_STATUS_INVALID_ARGUMENT, message);
    if view.struct_size < std::mem::size_of::<KapslNamedTensorViewV1>() as u32
        || view.tensor.struct_size < std::mem::size_of::<KapslTensorViewV1>() as u32
    {
        return Err((
            KAPSL_STATUS_INCOMPATIBLE_ABI,
            "input tensor struct is smaller than ABI v1".to_string(),
        ));
    }
    // SAFETY: the name is borrowed for the duration of the ABI call.
    let name = unsafe { view.name.as_bytes() }
        .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
        .unwrap_or_default();
    let tensor = &view.tensor;
    if !matches!(
        tensor.memory_kind,
        KAPSL_MEMORY_HOST | KAPSL_MEMORY_HOST_PINNED
    ) {
        return Err(invalid(format!(
            "input `{name}` is not in host memory (kind {})",
            tensor.memory_kind
        )));
    }
    let rank = tensor.rank as usize;
    if rank > MAX_TENSOR_RANK || (rank > 0 && tensor.shape.is_null()) {
        return Err(invalid(format!("input `{name}` has invalid rank {rank}")));
    }
    let shape = if rank == 0 {
        Vec::new()
    } else {
        // SAFETY: rank is bounded and the shape array is borrowed for this call.
        unsafe { std::slice::from_raw_parts(tensor.shape, rank) }.to_vec()
    };
    if !tensor.strides.is_null() && tensor.flags & KAPSL_TENSOR_FLAG_CONTIGUOUS == 0 {
        return Err(invalid(format!("input `{name}` is not contiguous")));
    }
    let len = usize::try_from(tensor.byte_len)
        .map_err(|_| invalid(format!("input `{name}` is too large for this platform")))?;
    if len > 0 && tensor.data.is_null() {
        return Err(invalid(format!("input `{name}` has null storage")));
    }
    let data = if len == 0 {
        Vec::new()
    } else {
        // SAFETY: non-null storage of `len` bytes is borrowed for this call.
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

/// Decode a wire request. The first input is the primary tensor; the rest
/// keep their names (`text.<n>`, `document.<n>`).
unsafe fn request_from_wire(
    request: *const KapslInferenceRequestV1,
) -> Result<(KapslInferenceRequestV1, InferenceRequest), (i32, String)> {
    if request.is_null() {
        return Err((KAPSL_STATUS_INVALID_ARGUMENT, "null request".to_string()));
    }
    // SAFETY: checked non-null; the ABI requires a full v1 request.
    let wire = unsafe { *request };
    if wire.struct_size < std::mem::size_of::<KapslInferenceRequestV1>() as u32
        || wire.wire_format != KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1
    {
        return Err((
            KAPSL_STATUS_INCOMPATIBLE_ABI,
            "unsupported request struct or wire format".to_string(),
        ));
    }
    let count = wire.input_count as usize;
    if count == 0 || wire.inputs.is_null() {
        return Err((
            KAPSL_STATUS_INVALID_ARGUMENT,
            "request has no input tensors".to_string(),
        ));
    }
    // SAFETY: the host passes `input_count` views borrowed for this call.
    let views = unsafe { std::slice::from_raw_parts(wire.inputs, count) };
    let mut packets = Vec::with_capacity(count);
    for view in views {
        // SAFETY: each view is borrowed for this call.
        packets.push(unsafe { packet_from_view(view) }?);
    }
    let mut packets = packets.into_iter();
    let (_, input) = packets.next().expect("count checked above");
    let mut decoded = InferenceRequest::new(input);
    decoded.additional_inputs = packets
        .map(|(name, tensor)| NamedTensor { name, tensor })
        .collect();
    // SAFETY: metadata bytes are borrowed for this call.
    if let Some(bytes) = unsafe { wire.metadata_json.as_bytes() }.filter(|b| !b.is_empty()) {
        let metadata: WireMetadata = serde_json::from_slice(bytes).map_err(|error| {
            (
                KAPSL_STATUS_INVALID_ARGUMENT,
                format!("decode request metadata JSON: {error}"),
            )
        })?;
        decoded.session_id = metadata.session_id;
        decoded.metadata = metadata.metadata;
    }
    Ok((wire, decoded))
}

/// One output tensor owned by the pack until `release_result`.
struct OwnedResult {
    view: KapslNamedTensorViewV1,
    name: Vec<u8>,
    shape: Vec<i64>,
    data: Vec<u8>,
    metadata: Vec<u8>,
}

/// How the request's generation ended, as a result's `metadata_json`
/// (CONTRACT.md section 5). Empty for the tasks that generate no text.
fn generation_json(request: &InferenceRequest) -> Vec<u8> {
    request
        .cancellation
        .as_ref()
        .and_then(CancellationToken::generation)
        .map(|outcome| {
            serde_json::json!({ "generation": outcome })
                .to_string()
                .into_bytes()
        })
        .unwrap_or_default()
}

fn owned_result(
    name: &str,
    packet: BinaryTensorPacket,
    metadata: Vec<u8>,
) -> KapslInferenceResultV1 {
    let owned = Box::into_raw(Box::new(OwnedResult {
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
    // SAFETY: `owned` is a fresh, uniquely owned heap allocation. The view
    // points into it, and both are freed together in `release_result`.
    let owned_ref = unsafe { &mut *owned };
    owned_ref.view.name = KapslSlice::from_bytes(&owned_ref.name);
    owned_ref.view.tensor = KapslTensorViewV1 {
        struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
        dtype: dtype_to_abi(packet.dtype),
        memory_kind: KAPSL_MEMORY_HOST,
        flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
        device_id: -1,
        rank: owned_ref.shape.len() as u32,
        shape: owned_ref.shape.as_ptr(),
        strides: std::ptr::null(),
        data: owned_ref.data.as_ptr().cast(),
        byte_len: owned_ref.data.len() as u64,
    };
    KapslInferenceResultV1 {
        struct_size: std::mem::size_of::<KapslInferenceResultV1>() as u32,
        output_count: 1,
        outputs: &owned_ref.view,
        metadata_json: KapslSlice::from_bytes(&owned_ref.metadata),
        owner_context: owned.cast(),
    }
}

fn output_name(engine: &PackBackend) -> String {
    engine
        .model_info()
        .and_then(|info| info.output_names.into_iter().next())
        .unwrap_or_else(|| "output".into())
}

fn run_request(
    pack: &Pack,
    backend: &PackBackend,
    decoded: &InferenceRequest,
    registration: &CancellationRegistration,
    request_id: u64,
) -> Result<(String, BinaryTensorPacket), (i32, String)> {
    registration.check()?;
    let packet = pack.infer(backend, request_id, decoded)?;
    registration.check()?;
    Ok((output_name(backend), packet))
}

/// Runs every member at once, so the backend can batch them, and returns the
/// results in input order. The first error ends the batch.
fn run_batch(
    pack: &Pack,
    backend: &PackBackend,
    requests: &[(KapslInferenceRequestV1, InferenceRequest)],
    registration: &CancellationRegistration,
) -> Result<Vec<(String, BinaryTensorPacket)>, (i32, String)> {
    let failure = Mutex::new(None);
    let results = std::thread::scope(|scope| {
        let members: Vec<_> = requests
            .iter()
            .map(|(wire, request)| {
                let (failure, request_id) = (&failure, wire.request_id);
                scope.spawn(move || {
                    run_request(pack, backend, request, registration, request_id)
                        .map_err(|error| {
                            failure
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .get_or_insert(error);
                            registration.cancel();
                        })
                        .ok()
                })
            })
            .collect();
        members
            .into_iter()
            .map(|member| member.join().unwrap_or_else(|e| resume_unwind(e)))
            .collect::<Option<Vec<_>>>()
    });
    match failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(error) => Err(error),
        None => Ok(results.expect("every member without an error has a result")),
    }
}

unsafe extern "C" fn describe(
    descriptor_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_output(descriptor_out) };
    unsafe {
        with_ffi_error(error_out, || {
            write_json(
                descriptor_out,
                &serde_json::json!({
                    "schema_version": KAPSL_BACKEND_DESCRIPTOR_SCHEMA_V1,
                    "backend": BACKEND,
                    "profiles": [PROFILE],
                    "formats": FORMATS,
                    "model_types": MODEL_TYPES,
                    "tasks": TASKS,
                    "backend_abi": KAPSL_BACKEND_ABI_VERSION,
                    "wire_format": KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
                    "execution_mode": "native",
                    "governed_device_memory": false,
                }),
                "descriptor",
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
        with_ffi_error(error_out, || {
            if config.is_null() || handle_out.is_null() {
                return Err((
                    KAPSL_STATUS_INVALID_ARGUMENT,
                    "initialize requires config and handle output".to_string(),
                ));
            }
            let config = &*config;
            if config.struct_size < std::mem::size_of::<KapslBackendConfigV1>() as u32 {
                return Err((
                    KAPSL_STATUS_INCOMPATIBLE_ABI,
                    "backend config is smaller than ABI v1".to_string(),
                ));
            }
            let profile = config.profile.as_bytes().unwrap_or_default();
            if profile != PROFILE.as_bytes() {
                return Err((
                    KAPSL_STATUS_UNSUPPORTED,
                    format!(
                        "llama.cpp table serves profile `{PROFILE}`, not `{}`",
                        String::from_utf8_lossy(profile)
                    ),
                ));
            }
            if config.require_governed_device_memory != 0 {
                return Err((
                    KAPSL_STATUS_UNSUPPORTED,
                    "this llama.cpp runtime cannot route all device allocations through the host"
                        .to_string(),
                ));
            }
            let manifest: serde_json::Value = serde_json::from_slice(
                config.manifest_json.as_bytes().unwrap_or(b"{}"),
            )
            .map_err(|error| {
                (
                    KAPSL_STATUS_INVALID_ARGUMENT,
                    format!("decode model manifest JSON: {error}"),
                )
            })?;
            let options = config.options_json.as_bytes().unwrap_or_default();
            if !options.is_empty() {
                let settings: serde_json::Map<String, serde_json::Value> =
                    serde_json::from_slice(options).map_err(|e| {
                        (
                            KAPSL_STATUS_INVALID_ARGUMENT,
                            format!("invalid pack settings: {e}"),
                        )
                    })?;
                if let Some(key) = settings.keys().next() {
                    return Err((
                        KAPSL_STATUS_INVALID_ARGUMENT,
                        format!("unknown llama.cpp setting: {key}"),
                    ));
                }
            }
            #[cfg(kapsl_llama_external_pool_sdk)]
            let pool_host = crate::shared_pool::SharedPoolHost::query(config)?;
            let device_id = config.device_id as usize;
            let task = manifest.get("task").and_then(serde_json::Value::as_str);
            let generate = match task.map(str::trim).filter(|s| !s.is_empty()) {
                Some(task) => task.eq_ignore_ascii_case("generate"),
                None => {
                    manifest
                        .get("model_type")
                        .and_then(serde_json::Value::as_str)
                        == Some("causal-lm")
                }
            };

            if ACCELERATOR && !generate {
                return Err((
                    KAPSL_STATUS_UNSUPPORTED,
                    "CUDA GGUF packs serve generation".into(),
                ));
            }

            #[cfg(kapsl_llama_external_pool_sdk)]
            let (backend, task_name) = (
                GgufBackend::new_cuda_external_kv_pool(device_id, pool_host.factory()),
                "generate",
            );
            #[cfg(not(kapsl_llama_external_pool_sdk))]
            let (backend, task_name): (PackBackend, &str) = if generate {
                (Box::new(GgufBackend::new_on_device(device_id)), "generate")
            } else {
                let pooled_config = GgufPooledConfig::from_manifest_json(&manifest)
                    .map_err(|message| (KAPSL_STATUS_INVALID_ARGUMENT, message))?;
                let task_name = pooled_config.task.as_str();
                let backend = GgufPooledBackend::new(device_id, pooled_config);
                (Box::new(backend), task_name)
            };

            let logger = if config.host.is_null() {
                HostLogger {
                    user_data: 0,
                    callback: None,
                }
            } else {
                let host = &*config.host;
                if host.struct_size < std::mem::size_of::<KapslBackendHostV1>() as u32
                    || host.abi_version != KAPSL_BACKEND_ABI_VERSION
                {
                    return Err((
                        KAPSL_STATUS_INCOMPATIBLE_ABI,
                        "host callback table is smaller than ABI v1".to_string(),
                    ));
                }
                HostLogger {
                    user_data: host.user_data as usize,
                    callback: host.log,
                }
            };
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .thread_name("kapsl-llama-pooled")
                .build()
                .map_err(|error| {
                    (
                        KAPSL_STATUS_BACKEND_ERROR,
                        format!("create llama.cpp runtime: {error}"),
                    )
                })?;
            let cancellations = Arc::new(ActiveCancellations::default());
            let monitor_stop = Arc::new(AtomicBool::new(false));
            let monitor = spawn_monitor(Arc::clone(&cancellations), Arc::clone(&monitor_stop))
                .map_err(|error| {
                    (
                        KAPSL_STATUS_BACKEND_ERROR,
                        format!("start cancellation monitor: {error}"),
                    )
                })?;
            logger.emit(
                KAPSL_LOG_INFO,
                &format!("initialized llama.cpp backend for GGUF {task_name}"),
            );
            let pack = Pack {
                runtime,
                backend: RwLock::new(backend),
                #[cfg(kapsl_llama_external_pool_sdk)]
                pool_host,
                cancellations,
                monitor_stop,
                monitor: Some(monitor),
                logger,
            };
            *handle_out = Box::into_raw(Box::new(pack)).cast();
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
    unsafe { clear_output(report_out) };
    unsafe {
        with_ffi_error(error_out, || {
            let pack = pack_state(handle)?;
            let path = path_from_slice(model_path)?;
            #[cfg(feature = "device-identity")]
            crate::devices::identify();
            let report = pack
                .backend
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .planned_memory(&path)
                .map_err(engine_status)?;
            write_json(report_out, &profile_memory(report), "memory report")
        })
    }
}

unsafe extern "C" fn load_model(
    handle: *mut c_void,
    model_path: KapslSlice,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe {
        with_ffi_error(error_out, || {
            let pack = pack_state(handle)?;
            let path = path_from_slice(model_path)?;
            #[cfg(feature = "device-identity")]
            crate::devices::identify();
            pack.logger.emit(
                KAPSL_LOG_INFO,
                &format!("loading GGUF model {}", path.display()),
            );
            let mut backend = pack
                .backend
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match backend.health_check() {
                Ok(()) => {
                    return Err((
                        KAPSL_STATUS_BACKEND_ERROR,
                        "unload the current GGUF model before loading again".into(),
                    ))
                }
                Err(EngineError::ModelNotLoaded) => {}
                Err(e) => return Err(engine_status(e)),
            }
            pack.runtime
                .block_on(backend.load(&path))
                .map_err(engine_status)
        })
    }
}

unsafe extern "C" fn planned_request_memory(
    handle: *mut c_void,
    request: *const KapslInferenceRequestV1,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_output(report_out) };
    unsafe {
        with_ffi_error(error_out, || {
            let pack = pack_state(handle)?;
            let (_, decoded) = request_from_wire(request)?;
            let report = pack
                .backend
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .planned_request_memory(&decoded);
            write_json(report_out, &profile_memory(report), "request memory report")
        })
    }
}

unsafe extern "C" fn infer(
    handle: *mut c_void,
    request: *const KapslInferenceRequestV1,
    result_out: *mut KapslInferenceResultV1,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    if !result_out.is_null() {
        // SAFETY: caller-owned output storage.
        unsafe { *result_out = KapslInferenceResultV1::empty() };
    }
    unsafe {
        with_ffi_error(error_out, || {
            if result_out.is_null() {
                return Err((
                    KAPSL_STATUS_INVALID_ARGUMENT,
                    "null inference result output".to_string(),
                ));
            }
            let pack = pack_state(handle)?;
            let backend = pack.backend.read().unwrap_or_else(|e| e.into_inner());
            let (wire, mut decoded) = request_from_wire(request)?;
            let registration = pack
                .cancellations
                .register(std::iter::once((&wire, &mut decoded)))?;
            let (name, packet) =
                run_request(pack, &backend, &decoded, &registration, wire.request_id)?;
            *result_out = owned_result(&name, packet, generation_json(&decoded));
            Ok(())
        })
    }
}

struct BatchResults(Vec<KapslInferenceResultV1>);

impl Drop for BatchResults {
    fn drop(&mut self) {
        for item in &mut self.0 {
            unsafe { release_result(std::ptr::null_mut(), item) };
        }
    }
}

unsafe extern "C" fn infer_batch(
    handle: *mut c_void,
    batch: *const KapslInferenceBatchV1,
    out: *mut KapslInferenceBatchResultV1,
    error: *mut KapslOwnedBuffer,
) -> i32 {
    with_ffi_error(error, || {
        let out = out
            .as_mut()
            .ok_or_else(|| (KAPSL_STATUS_INVALID_ARGUMENT, "null batch result".into()))?;
        *out = KapslInferenceBatchResultV1::empty();
        let pack = pack_state(handle)?;
        let batch = batch
            .as_ref()
            .ok_or_else(|| (KAPSL_STATUS_INVALID_ARGUMENT, "null batch".into()))?;
        if batch.struct_size < std::mem::size_of::<KapslInferenceBatchV1>() as u32
            || batch.requests.is_null()
            || !(1..=MAX_BATCH_REQUESTS).contains(&(batch.request_count as usize))
        {
            return Err((
                KAPSL_STATUS_INVALID_ARGUMENT,
                "invalid GGUF batch header or request count".into(),
            ));
        }
        let backend = pack.backend.read().unwrap_or_else(|e| e.into_inner());
        let mut requests = std::slice::from_raw_parts(batch.requests, batch.request_count as usize)
            .iter()
            .map(|req| request_from_wire(req))
            .collect::<Result<Vec<_>, _>>()?;
        let registration = pack
            .cancellations
            .register(requests.iter_mut().map(|(wire, request)| (&*wire, request)))?;
        let results = run_batch(pack, &backend, &requests, &registration)?;
        let results = Box::new(BatchResults(
            results
                .into_iter()
                .zip(&requests)
                .map(|((name, packet), (_, request))| {
                    owned_result(&name, packet, generation_json(request))
                })
                .collect(),
        ));
        registration.check()?;
        *out = KapslInferenceBatchResultV1 {
            struct_size: std::mem::size_of::<KapslInferenceBatchResultV1>() as u32,
            result_count: batch.request_count,
            results: results.0.as_ptr(),
            owner_context: Box::into_raw(results).cast(),
        };
        Ok(())
    })
}

unsafe extern "C" fn release_batch_result(
    _handle: *mut c_void,
    out: *mut KapslInferenceBatchResultV1,
) {
    if let Some(out) = out.as_mut() {
        if !out.owner_context.is_null() {
            drop(Box::from_raw(out.owner_context.cast::<BatchResults>()));
        }
        *out = KapslInferenceBatchResultV1::empty();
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
        with_ffi_error(error_out, || {
            let callback = on_chunk.ok_or_else(|| {
                (
                    KAPSL_STATUS_INVALID_ARGUMENT,
                    "stream callback is required".to_string(),
                )
            })?;
            let pack = pack_state(handle)?;
            let backend = pack.backend.read().unwrap_or_else(|e| e.into_inner());
            let (wire, mut decoded) = request_from_wire(request)?;
            let registration = pack
                .cancellations
                .register(std::iter::once((&wire, &mut decoded)))?;
            registration.check()?;
            let name = output_name(&backend);
            let token = decoded.cancellation.as_ref().expect("registered");
            let mut stream = pack.infer_stream(&backend, wire.request_id, &decoded)?;
            pack.runtime.block_on(async {
                while let Some(item) = stream.next().await {
                    if token.is_cancelled() {
                        continue;
                    }
                    let mut result = owned_result(&name, item.map_err(engine_status)?, Vec::new());
                    let status = callback(user_data, wire.request_id, &result);
                    release_result(handle, &mut result);
                    if status != KAPSL_STATUS_OK {
                        token.cancel();
                        while stream.next().await.is_some() {}
                        return Err((
                            status,
                            format!("GGUF stream consumer returned status {status}"),
                        ));
                    }
                }
                registration.check()
            })?;
            // The last chunk has no output. It says how the generation ended,
            // and a host that is gone by now does not need it.
            let generation = generation_json(&decoded);
            if !generation.is_empty() {
                let mut report = KapslInferenceResultV1::empty();
                report.metadata_json = KapslSlice::from_bytes(&generation);
                callback(user_data, wire.request_id, &report);
            }
            Ok(())
        })
    }
}

unsafe extern "C" fn cancel(handle: *mut c_void, request_id: u64) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        let pack = pack_state(handle)?;
        pack.cancellations.cancel(request_id)
    }));
    match result {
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
    unsafe { clear_output(report_out) };
    unsafe {
        with_ffi_error(error_out, || {
            let pack = pack_state(handle)?;
            let backend = pack.backend.read().unwrap_or_else(|e| e.into_inner());
            #[cfg(kapsl_llama_external_pool_sdk)]
            pack.pool_host.ensure_released()?;
            let report = backend.actual_memory();
            write_json(report_out, &profile_memory(report), "memory report")
        })
    }
}

unsafe extern "C" fn metrics(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_output(report_out) };
    unsafe {
        with_ffi_error(error_out, || {
            let pack = pack_state(handle)?;
            let metrics = pack
                .backend
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .metrics();
            write_json(report_out, &metrics, "metrics")
        })
    }
}

unsafe extern "C" fn model_info(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_output(report_out) };
    unsafe {
        with_ffi_error(error_out, || {
            let pack = pack_state(handle)?;
            let info = pack
                .backend
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .model_info()
                .unwrap_or_else(|| kapsl_engine_api::EngineModelInfo {
                    input_names: vec![],
                    input_shapes: vec![],
                    input_dtypes: vec![],
                    output_names: vec![],
                    output_shapes: vec![],
                    output_dtypes: vec![],
                    framework: Some("gguf".into()),
                    model_version: None,
                    peak_concurrency: None,
                });
            write_json(report_out, &info, "model info")
        })
    }
}

unsafe extern "C" fn kv_capabilities(
    handle: *mut c_void,
    out: *mut KapslOwnedBuffer,
    error: *mut KapslOwnedBuffer,
) -> i32 {
    clear_output(out);
    with_ffi_error(error, || {
        let backend = pack_state(handle)?
            .backend
            .read()
            .unwrap_or_else(|e| e.into_inner());
        write_json(out, &backend.kv_capabilities(), "KV capabilities")
    })
}

unsafe extern "C" fn kv_topology(
    handle: *mut c_void,
    out: *mut KapslOwnedBuffer,
    error: *mut KapslOwnedBuffer,
) -> i32 {
    clear_output(out);
    with_ffi_error(error, || {
        let backend = pack_state(handle)?
            .backend
            .read()
            .unwrap_or_else(|e| e.into_inner());
        write_json(out, &backend.kv_topology(), "KV topology")
    })
}

unsafe extern "C" fn batching_policy(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_output(report_out) };
    unsafe {
        with_ffi_error(error_out, || {
            let backend = pack_state(handle)?
                .backend
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let policy = backend.batching_policy();
            let mode = match policy.mode {
                BatchingMode::None => "none",
                BatchingMode::Continuous => "continuous",
                BatchingMode::Delegated => "delegated",
                BatchingMode::RequestCoalescing => "request_coalescing",
            };
            write_json(
                report_out,
                &serde_json::json!({
                    "mode": mode,
                    "max_requests": policy.max_requests,
                    "self_batches": backend.self_batches(),
                }),
                "batching policy",
            )
        })
    }
}

unsafe extern "C" fn health_check(handle: *mut c_void, error_out: *mut KapslOwnedBuffer) -> i32 {
    unsafe {
        with_ffi_error(error_out, || {
            match pack_state(handle)?
                .backend
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .health_check()
            {
                Ok(()) | Err(EngineError::ModelNotLoaded) => Ok(()),
                Err(e) => Err(engine_status(e)),
            }
        })
    }
}

unsafe extern "C" fn unload(handle: *mut c_void, error_out: *mut KapslOwnedBuffer) -> i32 {
    unsafe {
        with_ffi_error(error_out, || {
            let pack = pack_state(handle)?;
            let mut backend = pack.backend.write().unwrap_or_else(|e| e.into_inner());
            backend.unload();
            #[cfg(kapsl_llama_external_pool_sdk)]
            pack.pool_host.retry_destroy()?;
            Ok(())
        })
    }
}

unsafe extern "C" fn shutdown(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        // SAFETY: shutdown consumes the handle exactly once.
        let mut pack = Box::from_raw(handle as *mut Pack);
        pack.stop();
    }));
}

unsafe extern "C" fn release_result(_handle: *mut c_void, result: *mut KapslInferenceResultV1) {
    if result.is_null() {
        return;
    }
    // SAFETY: the host passes a result this table produced, at most once.
    let result = unsafe { &mut *result };
    if !result.owner_context.is_null() {
        // SAFETY: `owner_context` came from `Box::into_raw` in `owned_result`.
        unsafe { drop(Box::from_raw(result.owner_context.cast::<OwnedResult>())) };
    }
    *result = KapslInferenceResultV1::empty();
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
    kv_capabilities: if cfg!(kapsl_llama_external_pool_sdk) {
        Some(kv_capabilities)
    } else {
        None
    },
    kv_topology: if cfg!(kapsl_llama_external_pool_sdk) {
        Some(kv_topology)
    } else {
        None
    },
    batching_policy: Some(batching_policy),
    health_check: Some(health_check),
    unload: Some(unload),
    shutdown: Some(shutdown),
    release_result: Some(release_result),
    release_batch_result: Some(release_batch_result),
    free_buffer: Some(crate::ffi::free_buffer),
};

/// Return the immutable backend-neutral ABI v1 table for this GGUF profile.
#[no_mangle]
pub extern "C" fn kapsl_backend_v1() -> *const KapslBackendApiV1 {
    &API_V1
}

#[cfg(all(test, not(any(feature = "cuda12", kapsl_llama_external_pool_sdk))))]
mod tests {
    use super::*;

    #[test]
    fn table_is_complete_and_consistent() {
        let api = unsafe { &*kapsl_backend_v1() };
        assert!(api.is_compatible());
        assert!(api.has_required_functions());
        assert!(api.capabilities_are_consistent());
        assert_eq!(
            api.capabilities & KAPSL_BACKEND_CAP_EXECUTION_MASK,
            KAPSL_BACKEND_CAP_CPU
        );
        assert_eq!(
            api.capabilities & KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR,
            0
        );
        assert_ne!(api.capabilities & KAPSL_BACKEND_CAP_BATCHING, 0);
    }

    #[test]
    fn descriptor_matches_the_signed_contract() {
        let mut output = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        assert_eq!(
            unsafe { describe(&mut output, &mut error) },
            KAPSL_STATUS_OK
        );
        let bytes = unsafe { std::slice::from_raw_parts(output.ptr, output.len) }.to_vec();
        unsafe { crate::ffi::free_buffer(output) };
        let descriptor: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(descriptor["backend"], BACKEND);
        assert_eq!(descriptor["profiles"], serde_json::json!(["cpu"]));
        assert_eq!(descriptor["formats"], serde_json::json!(["gguf"]));
        assert_eq!(
            descriptor["tasks"],
            serde_json::json!(["classify", "embed", "generate", "rerank"])
        );
        assert_eq!(descriptor["execution_mode"], "native");
        assert_eq!(descriptor["governed_device_memory"], false);
    }

    fn config(profile: &[u8], manifest: &[u8], governed: u32) -> KapslBackendConfigV1 {
        KapslBackendConfigV1 {
            struct_size: std::mem::size_of::<KapslBackendConfigV1>() as u32,
            device_id: 0,
            model_id: 1,
            replica_id: 0,
            require_governed_device_memory: governed,
            reserved: 0,
            profile: KapslSlice::from_bytes(profile),
            manifest_json: KapslSlice::from_bytes(manifest),
            options_json: KapslSlice::from_bytes(b"{}"),
            host: std::ptr::null(),
        }
    }

    fn initialize_status(config: &KapslBackendConfigV1) -> (i32, *mut c_void) {
        let mut handle = std::ptr::null_mut();
        let mut error = KapslOwnedBuffer::empty();
        let status = unsafe { initialize(config, &mut handle, &mut error) };
        if !error.ptr.is_null() {
            unsafe { crate::ffi::free_buffer(error) };
        }
        (status, handle)
    }

    #[test]
    fn initialize_fails_closed_on_wrong_contracts() {
        let embed = br#"{"task":"embed"}"#;
        let (status, handle) = initialize_status(&config(b"cuda12", embed, 0));
        assert_eq!(status, KAPSL_STATUS_UNSUPPORTED);
        assert!(handle.is_null());
        let (status, handle) = initialize_status(&config(b"cpu", embed, 1));
        assert_eq!(status, KAPSL_STATUS_UNSUPPORTED);
        assert!(handle.is_null());
    }

    #[test]
    fn cpu_standard_abi_initializes_generation() {
        let (status, handle) = initialize_status(&config(b"cpu", br#"{"task":"generate"}"#, 0));
        assert_eq!(status, KAPSL_STATUS_OK);
        assert!(!handle.is_null());
        unsafe { shutdown(handle) };
    }

    #[test]
    fn initialize_and_shutdown_an_unloaded_backend() {
        let (status, handle) = initialize_status(&config(b"cpu", br#"{"task":"rerank"}"#, 0));
        assert_eq!(status, KAPSL_STATUS_OK);
        assert!(!handle.is_null());
        let mut error = KapslOwnedBuffer::empty();
        assert_eq!(
            unsafe { health_check(handle, &mut error) },
            KAPSL_STATUS_OK,
            "an initialized backend is healthy"
        );
        if !error.ptr.is_null() {
            unsafe { crate::ffi::free_buffer(error) };
        }
        unsafe { shutdown(handle) };
    }

    #[test]
    fn wire_requests_round_trip_named_text_inputs() {
        let query = b"what is a panda?";
        let document = b"a bear";
        let query_shape = [query.len() as i64];
        let document_shape = [document.len() as i64];
        let view = |name: &'static [u8], shape: &[i64; 1], data: &[u8]| KapslNamedTensorViewV1 {
            struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
            reserved: 0,
            name: KapslSlice::from_bytes(name),
            tensor: KapslTensorViewV1 {
                struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
                dtype: KAPSL_DTYPE_UTF8,
                memory_kind: KAPSL_MEMORY_HOST,
                flags: KAPSL_TENSOR_FLAG_CONTIGUOUS,
                device_id: -1,
                rank: 1,
                shape: shape.as_ptr(),
                strides: std::ptr::null(),
                data: data.as_ptr().cast(),
                byte_len: data.len() as u64,
            },
        };
        let views = [
            view(b"input", &query_shape, query),
            view(b"document.0", &document_shape, document),
        ];
        let metadata = br#"{"session_id":"s1","metadata":null}"#;
        let wire = KapslInferenceRequestV1 {
            struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
            wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
            request_id: 7,
            inputs: views.as_ptr(),
            input_count: 2,
            reserved: 0,
            metadata_json: KapslSlice::from_bytes(metadata),
            cancellation_context: std::ptr::null_mut(),
            is_cancelled: None,
        };
        let (_, decoded) = unsafe { request_from_wire(&wire) }.unwrap();
        assert_eq!(decoded.input.data, query);
        assert_eq!(decoded.input.dtype, TensorDtype::Utf8);
        assert_eq!(decoded.additional_inputs.len(), 1);
        assert_eq!(decoded.additional_inputs[0].name, "document.0");
        assert_eq!(decoded.additional_inputs[0].tensor.data, document);
        assert_eq!(decoded.session_id.as_deref(), Some("s1"));
    }

    #[test]
    fn owned_results_expose_the_packet_until_released() {
        let packet = BinaryTensorPacket::new(
            vec![2],
            TensorDtype::Float32,
            [1.5f32, -2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        )
        .unwrap();
        let mut result = owned_result("scores", packet, Vec::new());
        assert_eq!(result.output_count, 1);
        let view = unsafe { &*result.outputs };
        assert_eq!(unsafe { view.name.as_bytes() }, Some(&b"scores"[..]));
        assert_eq!(view.tensor.dtype, KAPSL_DTYPE_F32);
        assert_eq!(view.tensor.byte_len, 8);
        assert_eq!(unsafe { *view.tensor.shape }, 2);
        unsafe { release_result(std::ptr::null_mut(), &mut result) };
        assert!(result.owner_context.is_null());
        assert_eq!(result.output_count, 0);
    }
}
