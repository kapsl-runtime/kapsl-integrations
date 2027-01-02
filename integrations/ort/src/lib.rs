//! Backend-neutral, in-process ONNX Runtime adapter for Kapsl.
//!
//! The exported surface contains only `kapsl-backend-abi` v1 C values. ORT,
//! Rust collections, locks, and tensor ownership stay behind the opaque handle.

#[cfg(not(any(
    feature = "profile-cpu",
    feature = "profile-cuda12",
    feature = "profile-tensorrt10"
)))]
compile_error!("select exactly one ORT profile feature");
#[cfg(any(
    all(feature = "profile-cpu", feature = "profile-cuda12"),
    all(feature = "profile-cpu", feature = "profile-tensorrt10"),
    all(feature = "profile-cuda12", feature = "profile-tensorrt10")
))]
compile_error!("ORT profile features are mutually exclusive");

#[cfg(all(feature = "profile-cpu", feature = "scoped-provider-runtime"))]
compile_error!("scoped-provider-runtime is available only for accelerator profiles");

use kapsl_backend_abi::*;
use kapsl_core::Manifest;
use kapsl_engine_api::{EngineMetrics, MemoryAllocationClass, MemoryDomain, MemoryReport};
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

mod model;
mod pack_settings;
#[cfg(any(test, feature = "profile-cuda12", feature = "profile-tensorrt10"))]
mod peaks;
mod preprocess;
mod profile;
mod request_profile;
mod task;
mod tensor;
#[cfg(any(test, feature = "profile-tensorrt10"))]
mod tensorrt_profiles;

mod generation;
#[cfg(any(test, feature = "profile-tensorrt10"))]
mod generation_session;

#[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
mod allocator;
#[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
mod device;
#[cfg(feature = "scoped-provider-runtime")]
mod provider_runtime;

use model::{OrtBackend, OrtTuning, SessionPoolStats};
use pack_settings::decode_init_options;
use preprocess::InputPreprocessor;
use profile::COMPILED_PROFILE;
use task::TaskProcessor;
use tensor::{request_tensors, OwnedTensor};

use generation::GenerationBackend;

pub(crate) type FfiError = (i32, String);
pub(crate) type FfiResult<T> = Result<T, FfiError>;

const MAX_BATCH_REQUESTS: usize = 32;
const MAX_SESSION_POOL_SIZE: u32 = 64;
const MAX_SESSION_BUCKETS: usize = 64;
const CAPABILITIES: u64 = COMPILED_PROFILE.capabilities();

pub(crate) fn invalid_argument(message: impl Into<String>) -> FfiError {
    (KAPSL_STATUS_INVALID_ARGUMENT, message.into())
}

pub(crate) fn backend_error(message: impl Into<String>) -> FfiError {
    (KAPSL_STATUS_BACKEND_ERROR, message.into())
}

pub(crate) fn cancelled_error(message: impl Into<String>) -> FfiError {
    (KAPSL_STATUS_CANCELLED, message.into())
}

#[derive(Clone, Copy)]
struct HostLogger {
    user_data: usize,
    callback: Option<KapslLogFn>,
}

#[derive(Clone, Copy)]
struct HostServices {
    logger: HostLogger,
    allocate_device: Option<KapslDeviceAllocateFn>,
    allocate_device_scoped: Option<KapslScopedDeviceAllocateFn>,
    free_device: Option<KapslDeviceFreeFn>,
    synchronize_device: Option<KapslDeviceSynchronizeFn>,
}

impl HostServices {
    fn has_governed_device_callbacks(self) -> bool {
        self.allocate_device.is_some()
            && self.free_device.is_some()
            && self.synchronize_device.is_some()
    }

    fn has_scoped_governed_device_callbacks(self) -> bool {
        self.has_governed_device_callbacks() && self.allocate_device_scoped.is_some()
    }

    #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
    fn governed_device_callbacks(self) -> FfiResult<allocator::HostDeviceCallbacks> {
        let (Some(allocate_scoped), Some(free), Some(synchronize)) = (
            self.allocate_device_scoped,
            self.free_device,
            self.synchronize_device,
        ) else {
            return Err(invalid_argument(
                "accelerator ORT adapter requires the scoped governed-device allocator extension",
            ));
        };
        Ok(allocator::HostDeviceCallbacks::new(
            self.logger.user_data as *mut c_void,
            self.logger.callback,
            allocate_scoped,
            free,
            synchronize,
        ))
    }
}

impl HostLogger {
    fn emit(self, level: u32, message: &str) {
        if let Some(callback) = self.callback {
            // SAFETY: the host callback table and context remain live until
            // adapter shutdown returns; message storage lives for this call.
            unsafe {
                callback(
                    self.user_data as *mut c_void,
                    level,
                    KapslSlice::from_bytes(message.as_bytes()),
                );
            }
        }
    }
}

enum PackBackend {
    Stateless(Box<OrtBackend>),
    Generation(Box<GenerationBackend>),
}

struct PackState {
    backend: PackBackend,
    preprocessor: InputPreprocessor,
    task: TaskProcessor,
    logger: HostLogger,
    allocation_id: String,
    metrics: Mutex<MetricsState>,
}

impl PackState {
    fn memory_with_preprocessor(&self, mut report: MemoryReport) -> MemoryReport {
        let bytes = self.preprocessor.resident_bytes();
        if bytes > 0 {
            report.allocations.extend(
                MemoryReport::single(
                    format!("{}:preprocessor", self.allocation_id),
                    MemoryDomain::Host,
                    MemoryAllocationClass::ModelSession,
                    bytes,
                )
                .allocations,
            );
        }
        report
    }

    fn stateless_backend(&self) -> FfiResult<&OrtBackend> {
        match &self.backend {
            PackBackend::Stateless(backend) => Ok(backend),
            PackBackend::Generation(_) => Err(backend_error(
                "ONNX generation cannot use the stateless execution path",
            )),
        }
    }

    fn stateless_resident_memory_usage(&self) -> FfiResult<usize> {
        Ok(self
            .stateless_backend()?
            .loaded_bytes()
            .saturating_add(self.preprocessor.resident_bytes()))
    }
}

#[derive(Default)]
struct MetricsState {
    snapshot: EngineMetrics,
    requests: u64,
    failures: u64,
    total_seconds: f64,
}

impl MetricsState {
    fn record(
        &mut self,
        elapsed_seconds: f64,
        request_count: usize,
        success: bool,
        memory_usage: usize,
        pool: SessionPoolStats,
    ) {
        self.requests = self.requests.saturating_add(request_count as u64);
        if !success {
            self.failures = self.failures.saturating_add(request_count as u64);
        }
        self.total_seconds += elapsed_seconds;
        self.snapshot.inference_time = elapsed_seconds;
        self.snapshot.memory_usage = memory_usage;
        self.snapshot.batch_size = request_count;
        self.snapshot.throughput = if self.total_seconds > 0.0 {
            self.requests as f64 / self.total_seconds
        } else {
            0.0
        };
        self.snapshot.error_rate = if self.requests == 0 {
            0.0
        } else {
            self.failures as f64 / self.requests as f64
        };
        self.apply_pool_stats(pool);
        self.snapshot.refresh_timestamp();
    }

    fn snapshot(&mut self, memory_usage: usize, pool: SessionPoolStats) -> EngineMetrics {
        self.snapshot.memory_usage = memory_usage;
        self.apply_pool_stats(pool);
        self.snapshot.refresh_timestamp();
        self.snapshot.clone()
    }

    fn apply_pool_stats(&mut self, pool: SessionPoolStats) {
        self.snapshot.queue_depth = pool.waiting_sessions;
        self.snapshot.onnx_session_pool_total = pool.total_sessions;
        self.snapshot.onnx_session_pool_idle = pool.idle_sessions;
        self.snapshot.onnx_session_pool_waits_total = pool.waits_total;
        self.snapshot.onnx_session_pool_wait_seconds_total = pool.wait_seconds_total;
    }
}

#[derive(Deserialize)]
struct InitOptions {
    provider: String,
    accelerator_profile: String,
    pack_version: String,
    pack_root: PathBuf,
    entrypoint: PathBuf,
}

#[derive(Serialize)]
struct BatchingPolicy {
    mode: &'static str,
    max_requests: usize,
    self_batches: bool,
    supports_priority: bool,
}

/// An output and its result's `metadata_json`, which is empty for the tasks
/// that generate no text.
pub(crate) type TensorWithMetadata = (OwnedTensor, Vec<u8>);

struct ResultOwner {
    name: Vec<u8>,
    tensor: OwnedTensor,
    output: KapslNamedTensorViewV1,
    metadata: Vec<u8>,
}

struct BatchResultOwner {
    _owners: Vec<ResultOwner>,
    results: Vec<KapslInferenceResultV1>,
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

/// Return the immutable backend-neutral function table.
#[no_mangle]
pub extern "C" fn kapsl_backend_v1() -> *const KapslBackendApiV1 {
    &API_V1
}

unsafe extern "C" fn describe(
    descriptor_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_buffer(descriptor_out) };
    with_ffi_error(error_out, || {
        let accelerator_generation = COMPILED_PROFILE.requires_governed_device_memory();
        let tasks = [
            "forward",
            "embed",
            "classify",
            "detect",
            "transcribe",
            "generate",
        ];
        let descriptor = serde_json::json!({
            "schema_version": KAPSL_BACKEND_DESCRIPTOR_SCHEMA_V1,
            "backend": "onnx",
            "adapter_version": env!("CARGO_PKG_VERSION"),
            "backend_abi": KAPSL_BACKEND_ABI_VERSION,
            "wire_format": KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
            "execution_mode": "native",
            "profiles": [COMPILED_PROFILE.pack_profile()],
            "build_profiles": profile::ProviderProfile::ALL.map(|profile| profile.pack_profile()),
            "formats": ["onnx"],
            "tasks": tasks,
            "preprocessing": ["tensor", "vision", "audio"],
            "runtime": "onnxruntime",
            "runtime_version": "1.23.2",
            "binding": "ort",
            "binding_version": "2.0.0-rc.11",
            "governed_device_memory": COMPILED_PROFILE.requires_governed_device_memory(),
            "cancellation": "ort-run-termination",
            "streaming": "abi-v1-borrowed-chunks",
            "generation": {
                "cpu": !accelerator_generation,
                "accelerator": accelerator_generation,
                "allocation_scope": accelerator_generation
                    .then_some("kapsl-scoped-device-allocator-v1"),
            },
            "phase": "stable-pack-qualification",
        });
        write_json(descriptor_out, &descriptor)
    })
}

unsafe extern "C" fn initialize(
    config: *const KapslBackendConfigV1,
    handle_out: *mut *mut c_void,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    if !handle_out.is_null() {
        // SAFETY: the caller supplied the handle output slot.
        unsafe { *handle_out = std::ptr::null_mut() };
    }
    with_ffi_error(error_out, || {
        if config.is_null() || handle_out.is_null() {
            return Err(invalid_argument(
                "native ORT initialization requires config and handle outputs",
            ));
        }
        // Read only struct_size until the caller proves the full config is present.
        let struct_size = unsafe { config.cast::<u32>().read() };
        if struct_size < std::mem::size_of::<KapslBackendConfigV1>() as u32 {
            return Err(invalid_argument("native ORT config struct is truncated"));
        }
        // SAFETY: struct_size covers every v1 field read below.
        let config = unsafe { &*config };
        if config.reserved != 0 {
            return Err(invalid_argument(
                "native ORT config has a non-zero reserved field",
            ));
        }
        let pack_profile = unsafe { required_utf8(config.profile, "profile") }?;
        let manifest: Manifest = unsafe { decode_json(config.manifest_json, "model manifest") }?;
        let task = TaskProcessor::from_manifest(&manifest)?;
        let fields = unsafe { decode_json(config.options_json, "native ORT options") }?;
        let (options, settings) = decode_init_options(fields)?;
        let host = unsafe { host_services(config.host) }?;
        let (provider, accelerator_profile) = match &options {
            Some(options) => {
                validate_options(options)?;
                (
                    options.provider.as_str(),
                    options.accelerator_profile.as_str(),
                )
            }
            None => (
                COMPILED_PROFILE.provider(),
                COMPILED_PROFILE.accelerator_profile(),
            ),
        };
        COMPILED_PROFILE.validate_contract(
            &pack_profile,
            provider,
            accelerator_profile,
            config.require_governed_device_memory,
            host.has_governed_device_callbacks(),
            host.has_scoped_governed_device_callbacks(),
        )?;
        settings.validate_provider_preference(COMPILED_PROFILE.provider())?;
        validate_tuning(settings.onnx_tuning.as_ref())?;
        let logger = host.logger;
        let preprocessor = InputPreprocessor::from_manifest(&manifest)?;
        if task.is_generation() && !preprocessor.is_identity() {
            return Err(invalid_argument(
                "ONNX generation accepts UTF-8 prompts and cannot use vision or audio preprocessing",
            ));
        }
        logger.emit(
            KAPSL_LOG_INFO,
            &format!(
                "initializing ORT {} {} adapter with {} input",
                COMPILED_PROFILE.label(),
                task.label(),
                preprocessor.label(),
            ),
        );
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        let device = device::Device::find(config.device_id)?;
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        if device.engine != device.cuda {
            logger.emit(
                KAPSL_LOG_INFO,
                &format!("GPU {} is CUDA device {}", device.engine, device.cuda),
            );
        }
        let backend = if task.is_generation() {
            #[cfg(feature = "profile-cpu")]
            {
                PackBackend::Generation(Box::new(GenerationBackend::new_cpu()?))
            }
            #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
            {
                PackBackend::Generation(Box::new(GenerationBackend::new_accelerator(
                    device,
                    config.model_id,
                    config.replica_id,
                    host.governed_device_callbacks()?,
                    &manifest,
                )?))
            }
        } else {
            #[cfg(feature = "profile-cpu")]
            let mut backend = OrtBackend::new_cpu(settings.onnx_tuning.unwrap_or_default())?;
            #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
            let mut backend = OrtBackend::new_accelerator(
                settings.onnx_tuning.unwrap_or_default(),
                device,
                config.model_id,
                config.replica_id,
                host.governed_device_callbacks()?,
            )?;
            backend.request_profile =
                request_profile::RequestProfile::new("ort", config.model_id, config.replica_id);
            #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
            {
                backend.peaks = peaks::WorkspacePeaks::of_model(COMPILED_PROFILE, &manifest);
            }
            PackBackend::Stateless(Box::new(backend))
        };
        let state = Box::new(PackState {
            backend,
            preprocessor,
            task,
            logger,
            allocation_id: format!(
                "onnx:{}:{}:host-session",
                config.model_id, config.replica_id
            ),
            metrics: Mutex::new(MetricsState::default()),
        });
        // SAFETY: shutdown consumes this Box exactly once.
        unsafe { *handle_out = Box::into_raw(state).cast() };
        Ok(())
    })
}

unsafe extern "C" fn planned_memory(
    handle: *mut c_void,
    model_path: KapslSlice,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_buffer(report_out) };
    with_ffi_error(error_out, || {
        let state = unsafe { state(handle) }?;
        let path = unsafe { path_from_slice(model_path) }?;
        let report = match &state.backend {
            PackBackend::Stateless(backend) => {
                state.memory_with_preprocessor(backend.planned_memory(&path, &state.allocation_id)?)
            }
            PackBackend::Generation(backend) => backend.planned_memory(&path)?,
        };
        write_json(report_out, &report)
    })
}

unsafe extern "C" fn load_model(
    handle: *mut c_void,
    model_path: KapslSlice,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    with_ffi_error(error_out, || {
        let state = unsafe { state(handle) }?;
        let path = unsafe { path_from_slice(model_path) }?;
        state.logger.emit(
            KAPSL_LOG_INFO,
            &format!("loading ONNX model {}", path.display()),
        );
        match &state.backend {
            PackBackend::Stateless(backend) => {
                backend.load(&path)?;
                let validation = backend
                    .model_info()
                    .and_then(|info| state.preprocessor.validate_model_info(&info))
                    .and_then(|()| state.task.load_assets(&path));
                if let Err(error) = validation {
                    let _ = backend.unload();
                    return Err(error);
                }
            }
            PackBackend::Generation(backend) => backend.load(&path)?,
        }
        Ok(())
    })
}

unsafe extern "C" fn planned_request_memory(
    handle: *mut c_void,
    request: *const KapslInferenceRequestV1,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_buffer(report_out) };
    with_ffi_error(error_out, || {
        let state = unsafe { state(handle) }?;
        let report = match &state.backend {
            PackBackend::Stateless(backend) => {
                let (_, tensors) = unsafe { request_tensors(request) }?;
                let input_bytes = tensors.iter().try_fold(0_usize, |bytes, tensor| {
                    bytes
                        .checked_add(tensor.data.len())
                        .ok_or_else(|| invalid_argument("native ORT request input bytes overflow"))
                })?;
                let preprocessing_bytes = state.preprocessor.planned_additional_bytes(&tensors)?;
                let primary_shape = state.preprocessor.planned_primary_shape(&tensors)?;
                let synthesized_bytes =
                    backend.planned_synthesized_input_bytes(&tensors, &primary_shape)?;
                let bytes = input_bytes
                    .checked_add(preprocessing_bytes)
                    .and_then(|bytes| bytes.checked_add(synthesized_bytes))
                    .ok_or_else(|| {
                        invalid_argument("native ORT request memory estimate overflows")
                    })?;
                #[cfg_attr(
                    not(any(feature = "profile-cuda12", feature = "profile-tensorrt10")),
                    allow(unused_mut)
                )]
                let mut report = MemoryReport::single(
                    "request:inputs-and-preprocessing",
                    MemoryDomain::Host,
                    MemoryAllocationClass::RequestTransient,
                    bytes,
                );
                #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
                report
                    .allocations
                    .extend(backend.planned_device_workspace(&tensors, &primary_shape));
                report
            }
            PackBackend::Generation(backend) => unsafe { backend.planned_request_memory(request) }?,
        };
        write_json(report_out, &report)
    })
}

unsafe extern "C" fn infer(
    handle: *mut c_void,
    request: *const KapslInferenceRequestV1,
    result_out: *mut KapslInferenceResultV1,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    if !result_out.is_null() {
        // SAFETY: the caller supplied a writable result slot.
        unsafe { *result_out = KapslInferenceResultV1::empty() };
    }
    with_ffi_error(error_out, || {
        if result_out.is_null() {
            return Err(invalid_argument("native ORT result output is null"));
        }
        let state = unsafe { state(handle) }?;
        if let PackBackend::Generation(backend) = &state.backend {
            let generated = unsafe { backend.infer(request) }?;
            return unsafe { write_result(result_out, generated) };
        }
        unsafe {
            infer_stateless(state, request, |_, tensor, _| {
                write_result(result_out, (tensor, Vec::new()))
            })
        }
    })
}

unsafe fn infer_stateless(
    state: &PackState,
    request: *const KapslInferenceRequestV1,
    deliver: impl FnOnce(u64, OwnedTensor, &model::RequestRegistration<'_>) -> FfiResult<()>,
) -> FfiResult<()> {
    let backend = state.stateless_backend()?;
    let mut timing = backend.request_profile.start("adapter.infer", 0);
    let (request_id, tensors) = unsafe { request_tensors(request) }?;
    timing.request_id(request_id);
    timing.mark("request_conversion");
    let registration = backend.register_requests(&[request_id])?;
    if unsafe { request_is_cancelled(request, request_id) } || registration.is_cancelled()? {
        return Err(cancelled_error(
            "native ORT request was cancelled before execution",
        ));
    }
    timing.mark("cancellation_registration");
    let started = Instant::now();
    let result = (|| {
        let prepared = state.preprocessor.prepare(&tensors)?;
        if unsafe { request_is_cancelled(request, request_id) } || registration.is_cancelled()? {
            return Err(cancelled_error(
                "native ORT request was cancelled during preprocessing",
            ));
        }
        let image = prepared
            .as_ref()
            .and_then(|prepared| prepared.image_placement());
        let effective_tensors = prepared
            .as_ref()
            .map_or_else(|| tensors.clone(), |prepared| prepared.views(&tensors));
        timing.mark("preprocessing");
        let output = backend.infer(&effective_tensors, &registration);
        timing.mark("backend_infer");
        let output = output.and_then(|output| {
            state
                .task
                .postprocess(output, &effective_tensors, image.as_ref())
        });
        timing.mark("postprocessing");
        output
    })();
    let elapsed = started.elapsed().as_secs_f64();
    let loaded_bytes = state.stateless_resident_memory_usage()?;
    let pool = backend.session_pool_stats();
    state
        .metrics
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .record(elapsed, 1, result.is_ok(), loaded_bytes, pool);
    timing.mark("metrics");
    let tensor = result?;
    if unsafe { request_is_cancelled(request, request_id) } || registration.is_cancelled()? {
        return Err(cancelled_error(
            "native ORT request was cancelled during execution",
        ));
    }
    let result = deliver(request_id, tensor, &registration);
    timing.mark("result_conversion");
    result
}

unsafe extern "C" fn infer_stream(
    handle: *mut c_void,
    request: *const KapslInferenceRequestV1,
    user_data: *mut c_void,
    on_chunk: Option<KapslBackendStreamChunkFn>,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    with_ffi_error(error_out, || {
        let on_chunk = on_chunk
            .ok_or_else(|| invalid_argument("native ORT streaming requires a chunk callback"))?;
        let state = unsafe { state(handle) }?;
        if let PackBackend::Generation(backend) = &state.backend {
            return unsafe { backend.infer_stream(request, user_data, on_chunk) };
        }
        // The registered request and the chunk's storage outlive the synchronous callback.
        unsafe {
            infer_stateless(state, request, |request_id, tensor, registration| {
                let owner = result_owner((tensor, Vec::new()))?;
                let result = KapslInferenceResultV1 {
                    struct_size: std::mem::size_of::<KapslInferenceResultV1>() as u32,
                    output_count: 1,
                    outputs: &owner.output,
                    metadata_json: KapslSlice::empty(),
                    owner_context: std::ptr::null_mut(),
                };
                let status = on_chunk(user_data, request_id, &result);
                if status != KAPSL_STATUS_OK {
                    return Err(callback_error(status));
                }
                if registration.is_cancelled()? || request_is_cancelled(request, request_id) {
                    return Err(cancelled_error(
                        "native ORT request was cancelled during streaming",
                    ));
                }
                Ok(())
            })
        }
    })
}

fn callback_error(status: i32) -> FfiError {
    let mapped = match status {
        KAPSL_STATUS_CANCELLED | KAPSL_STATUS_INVALID_ARGUMENT | KAPSL_STATUS_PANIC => status,
        _ => KAPSL_STATUS_BACKEND_ERROR,
    };
    (
        mapped,
        format!("native ORT stream consumer returned status {status}"),
    )
}

unsafe extern "C" fn infer_batch(
    handle: *mut c_void,
    batch: *const KapslInferenceBatchV1,
    result_out: *mut KapslInferenceBatchResultV1,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    if !result_out.is_null() {
        // SAFETY: the caller supplied a writable batch-result slot.
        unsafe { *result_out = KapslInferenceBatchResultV1::empty() };
    }
    with_ffi_error(error_out, || {
        if batch.is_null() || result_out.is_null() {
            return Err(invalid_argument(
                "native ORT batch inference requires batch and result outputs",
            ));
        }
        // Read only struct_size before using the complete batch header.
        let struct_size = unsafe { batch.cast::<u32>().read() };
        if struct_size < std::mem::size_of::<KapslInferenceBatchV1>() as u32 {
            return Err(invalid_argument("native ORT batch struct is truncated"));
        }
        // SAFETY: struct_size covers every v1 batch field.
        let batch = unsafe { &*batch };
        let count = usize::try_from(batch.request_count)
            .map_err(|_| invalid_argument("native ORT batch size exceeds this platform"))?;
        if count == 0 || count > MAX_BATCH_REQUESTS || batch.requests.is_null() {
            return Err(invalid_argument(format!(
                "native ORT batch must contain 1..={MAX_BATCH_REQUESTS} requests"
            )));
        }
        let mut request_pointers = Vec::with_capacity(count);
        let mut request_ids = Vec::with_capacity(count);
        let mut tensors = Vec::with_capacity(count);
        for index in 0..count {
            // SAFETY: request_count is bounded and the host promises an array
            // with that many entries for this synchronous call.
            let request = unsafe { batch.requests.add(index) };
            let (request_id, request_tensors) = unsafe { request_tensors(request) }?;
            if unsafe { request_is_cancelled(request, request_id) } {
                return Err((
                    KAPSL_STATUS_CANCELLED,
                    format!("native ORT batch request {request_id} was cancelled before execution"),
                ));
            }
            request_pointers.push(request);
            request_ids.push(request_id);
            tensors.push(request_tensors);
        }

        let state = unsafe { state(handle) }?;
        if let PackBackend::Generation(backend) = &state.backend {
            let outputs = unsafe { backend.infer_batch(&request_pointers, &request_ids) }?;
            return unsafe { write_batch_result(result_out, outputs) };
        }
        let backend = state.stateless_backend()?;
        let registration = backend.register_requests(&request_ids)?;
        let started = Instant::now();
        let results = (|| {
            let prepared = tensors
                .iter()
                .map(|inputs| state.preprocessor.prepare(inputs))
                .collect::<FfiResult<Vec<_>>>()?;
            for (request, request_id) in request_pointers
                .iter()
                .copied()
                .zip(request_ids.iter().copied())
            {
                if unsafe { request_is_cancelled(request, request_id) }
                    || registration.is_cancelled()?
                {
                    return Err(cancelled_error(format!(
                        "native ORT batch request {request_id} was cancelled during preprocessing"
                    )));
                }
            }
            let effective_tensors = tensors
                .iter()
                .zip(&prepared)
                .map(|(inputs, prepared)| {
                    prepared
                        .as_ref()
                        .map_or_else(|| inputs.clone(), |prepared| prepared.views(inputs))
                })
                .collect::<Vec<_>>();
            let images = prepared
                .iter()
                .map(|prepared| {
                    prepared
                        .as_ref()
                        .and_then(|prepared| prepared.image_placement())
                })
                .collect::<Vec<_>>();
            backend
                .infer_batch(&effective_tensors, &registration)
                .and_then(|outputs| {
                    state
                        .task
                        .postprocess_batch(outputs, &effective_tensors, &images)
                })
        })();
        let elapsed = started.elapsed().as_secs_f64();
        let loaded_bytes = state.stateless_resident_memory_usage()?;
        let pool = backend.session_pool_stats();
        state
            .metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .record(elapsed, count, results.is_ok(), loaded_bytes, pool);
        let results = results?;
        for (request, request_id) in request_pointers.into_iter().zip(request_ids) {
            if unsafe { request_is_cancelled(request, request_id) }
                || registration.is_cancelled()?
            {
                return Err(cancelled_error(format!(
                    "native ORT batch request {request_id} was cancelled during execution"
                )));
            }
        }
        let outputs = results
            .into_iter()
            .map(|tensor| (tensor, Vec::new()))
            .collect();
        unsafe { write_batch_result(result_out, outputs) }
    })
}

unsafe extern "C" fn cancel(handle: *mut c_void, request_id: u64) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        let state = unsafe { state(handle) }?;
        match &state.backend {
            PackBackend::Stateless(backend) => backend.cancel(request_id),
            PackBackend::Generation(backend) => backend.cancel(request_id),
        }
    })) {
        Ok(Ok(())) => KAPSL_STATUS_OK,
        Ok(Err((status, message))) => {
            if let Ok(state) = unsafe { state(handle) } {
                state.logger.emit(KAPSL_LOG_ERROR, &message);
            }
            status
        }
        Err(_) => KAPSL_STATUS_PANIC,
    }
}

unsafe extern "C" fn actual_memory(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_buffer(report_out) };
    with_ffi_error(error_out, || {
        let state = unsafe { state(handle) }?;
        let report = match &state.backend {
            PackBackend::Stateless(backend) => {
                state.memory_with_preprocessor(backend.actual_memory(&state.allocation_id))
            }
            PackBackend::Generation(backend) => backend.actual_memory()?,
        };
        write_json(report_out, &report)
    })
}

unsafe extern "C" fn metrics(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_buffer(report_out) };
    with_ffi_error(error_out, || {
        let state = unsafe { state(handle) }?;
        let snapshot = match &state.backend {
            PackBackend::Stateless(backend) => {
                let memory_usage = state.stateless_resident_memory_usage()?;
                let pool = backend.session_pool_stats();
                state
                    .metrics
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .snapshot(memory_usage, pool)
            }
            PackBackend::Generation(backend) => backend.metrics()?,
        };
        write_json(report_out, &snapshot)
    })
}

unsafe extern "C" fn model_info(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_buffer(report_out) };
    with_ffi_error(error_out, || {
        let state = unsafe { state(handle) }?;
        let info = match &state.backend {
            PackBackend::Stateless(backend) => {
                let mut info = backend.model_info()?;
                if !info.output_names.is_empty() {
                    state.task.adjust_model_info(&mut info);
                }
                info
            }
            PackBackend::Generation(backend) => backend.model_info(),
        };
        write_json(report_out, &info)
    })
}

unsafe extern "C" fn batching_policy(
    handle: *mut c_void,
    report_out: *mut KapslOwnedBuffer,
    error_out: *mut KapslOwnedBuffer,
) -> i32 {
    unsafe { clear_buffer(report_out) };
    with_ffi_error(error_out, || {
        let state = unsafe { state(handle) }?;
        let policy = match &state.backend {
            PackBackend::Stateless(backend) => {
                // An infer_batch entrypoint can still serve independent
                // requests for a fixed-batch graph. Only advertise scheduler
                // coalescing when the loaded graph accepts a dynamic batch.
                let coalesces = backend.supports_request_coalescing();
                BatchingPolicy {
                    mode: if coalesces {
                        "request_coalescing"
                    } else {
                        "none"
                    },
                    max_requests: if coalesces { MAX_BATCH_REQUESTS } else { 1 },
                    self_batches: false,
                    supports_priority: false,
                }
            }
            PackBackend::Generation(_) => BatchingPolicy {
                mode: "continuous",
                max_requests: 1,
                self_batches: true,
                supports_priority: true,
            },
        };
        write_json(report_out, &policy)
    })
}

unsafe extern "C" fn health_check(handle: *mut c_void, error_out: *mut KapslOwnedBuffer) -> i32 {
    with_ffi_error(error_out, || {
        let state = unsafe { state(handle) }?;
        // An initialized instance is healthy while it is waiting for a model.
        match &state.backend {
            PackBackend::Stateless(backend) => backend.is_loaded().map(|_| ()),
            PackBackend::Generation(backend) => backend.is_loaded().map(|_| ()),
        }
    })
}

unsafe extern "C" fn unload(handle: *mut c_void, error_out: *mut KapslOwnedBuffer) -> i32 {
    with_ffi_error(error_out, || {
        let state = unsafe { state(handle) }?;
        match &state.backend {
            PackBackend::Stateless(backend) => {
                let result = backend.unload();
                backend
                    .request_profile
                    .flush(|line| state.logger.emit(KAPSL_LOG_INFO, line));
                result?;
            }
            PackBackend::Generation(backend) => backend.unload()?,
        }
        state.logger.emit(KAPSL_LOG_INFO, "unloaded ONNX model");
        Ok(())
    })
}

unsafe extern "C" fn shutdown(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: shutdown is the terminal operation and consumes the handle.
        let state = unsafe { Box::from_raw(handle.cast::<PackState>()) };
        if let PackBackend::Stateless(backend) = &state.backend {
            backend
                .request_profile
                .flush(|line| state.logger.emit(KAPSL_LOG_INFO, line));
        }
        state
            .logger
            .emit(KAPSL_LOG_INFO, "shutting down native ORT adapter");
        drop(state);
    }));
}

unsafe extern "C" fn release_result(_handle: *mut c_void, result: *mut KapslInferenceResultV1) {
    if result.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the host returns each successful result exactly once.
        let result = unsafe { &mut *result };
        if !result.owner_context.is_null() {
            // SAFETY: owner_context was created by write_result below.
            unsafe { drop(Box::from_raw(result.owner_context.cast::<ResultOwner>())) };
        }
        *result = KapslInferenceResultV1::empty();
    }));
}

unsafe extern "C" fn release_batch_result(
    _handle: *mut c_void,
    result: *mut KapslInferenceBatchResultV1,
) {
    if result.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the host returns each successful batch result exactly once.
        let result = unsafe { &mut *result };
        if !result.owner_context.is_null() {
            // SAFETY: owner_context was created by write_batch_result below.
            unsafe {
                drop(Box::from_raw(
                    result.owner_context.cast::<BatchResultOwner>(),
                ))
            };
        }
        *result = KapslInferenceBatchResultV1::empty();
    }));
}

unsafe extern "C" fn free_buffer(buffer: KapslOwnedBuffer) {
    if buffer.ptr.is_null() {
        return;
    }
    // SAFETY: buffers originate from into_owned_buffer and are returned once.
    unsafe { drop(Vec::from_raw_parts(buffer.ptr, buffer.len, buffer.capacity)) };
}

fn validate_options(options: &InitOptions) -> FfiResult<()> {
    if options.pack_version.trim().is_empty() {
        return Err(invalid_argument("native ORT pack version may not be empty"));
    }
    let root = options.pack_root.canonicalize().map_err(|error| {
        invalid_argument(format!(
            "resolve native ORT pack root {}: {error}",
            options.pack_root.display()
        ))
    })?;
    let entrypoint = options.entrypoint.canonicalize().map_err(|error| {
        invalid_argument(format!(
            "resolve native ORT entrypoint {}: {error}",
            options.entrypoint.display()
        ))
    })?;
    if !root.is_dir() {
        return Err(invalid_argument("native ORT pack root must be a directory"));
    }
    if !entrypoint.is_file() {
        return Err(invalid_argument(
            "native ORT entrypoint must be a regular file",
        ));
    }
    if !entrypoint.starts_with(root) {
        return Err(invalid_argument(
            "native ORT entrypoint escapes its signed pack root",
        ));
    }
    Ok(())
}

fn validate_tuning(tuning: Option<&OrtTuning>) -> FfiResult<()> {
    let Some(tuning) = tuning else {
        return Ok(());
    };
    if tuning.session_buckets == Some(0)
        || tuning.bucket_dim_granularity == Some(0)
        || tuning.bucket_max_dims == Some(0)
        || tuning.peak_concurrency_hint == Some(0)
        || tuning.intra_op_threads == Some(0)
    {
        return Err(invalid_argument(
            "native ORT tuning values must be positive when supplied",
        ));
    }
    if tuning
        .intra_op_threads
        .is_some_and(|count| count > i32::MAX as usize)
    {
        return Err(invalid_argument(
            "native ORT intra_op_threads exceeds the ORT thread count limit",
        ));
    }
    if tuning
        .session_buckets
        .is_some_and(|value| value > MAX_SESSION_BUCKETS)
    {
        return Err(invalid_argument(format!(
            "native ORT session_buckets may not exceed {MAX_SESSION_BUCKETS}"
        )));
    }
    if tuning
        .peak_concurrency_hint
        .is_some_and(|value| value > MAX_SESSION_POOL_SIZE)
    {
        return Err(invalid_argument(format!(
            "native ORT peak_concurrency_hint may not exceed {MAX_SESSION_POOL_SIZE}"
        )));
    }
    Ok(())
}

unsafe fn host_services(host: *const KapslBackendHostV1) -> FfiResult<HostServices> {
    if host.is_null() {
        return Err(invalid_argument("native ORT host table is null"));
    }
    // SAFETY: read only struct_size until the full host table is proven present.
    let struct_size = unsafe { host.cast::<u32>().read() };
    if struct_size < std::mem::size_of::<KapslBackendHostV1>() as u32 {
        return Err(invalid_argument("native ORT host table is truncated"));
    }
    // SAFETY: the base pointer advertises the complete extension when present.
    let allocate_device_scoped = unsafe { KapslBackendHostScopedAllocatorV1::from_base(host) }
        .and_then(|extension| extension.allocate_device_scoped);
    // SAFETY: struct_size covers every v1 host field.
    let host = unsafe { &*host };
    if host.abi_version != KAPSL_BACKEND_ABI_VERSION {
        return Err((
            KAPSL_STATUS_INCOMPATIBLE_ABI,
            format!(
                "native ORT host ABI {} does not match {}",
                host.abi_version, KAPSL_BACKEND_ABI_VERSION
            ),
        ));
    }
    Ok(HostServices {
        logger: HostLogger {
            user_data: host.user_data as usize,
            callback: host.log,
        },
        allocate_device: host.allocate_device,
        allocate_device_scoped,
        free_device: host.free_device,
        synchronize_device: host.synchronize_device,
    })
}

unsafe fn state<'a>(handle: *mut c_void) -> FfiResult<&'a PackState> {
    if handle.is_null() {
        return Err(invalid_argument("native ORT handle is null"));
    }
    // SAFETY: initialize created this PackState and shutdown has not run.
    Ok(unsafe { &*handle.cast::<PackState>() })
}

unsafe fn required_utf8(slice: KapslSlice, label: &str) -> FfiResult<String> {
    // SAFETY: the caller retains slice storage for this synchronous call.
    let bytes = unsafe { slice.as_bytes() }
        .ok_or_else(|| invalid_argument(format!("native ORT {label} has a null pointer")))?;
    if bytes.is_empty() {
        return Err(invalid_argument(format!(
            "native ORT {label} may not be empty"
        )));
    }
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|error| invalid_argument(format!("native ORT {label} is not UTF-8: {error}")))
}

unsafe fn decode_json<T: serde::de::DeserializeOwned>(
    slice: KapslSlice,
    label: &str,
) -> FfiResult<T> {
    // SAFETY: the caller retains slice storage for this synchronous call.
    let bytes = unsafe { slice.as_bytes() }
        .ok_or_else(|| invalid_argument(format!("native ORT {label} has a null pointer")))?;
    serde_json::from_slice(bytes)
        .map_err(|error| invalid_argument(format!("decode {label} JSON: {error}")))
}

unsafe fn path_from_slice(path: KapslSlice) -> FfiResult<PathBuf> {
    let text = unsafe { required_utf8(path, "model path") }?;
    Ok(Path::new(&text).to_path_buf())
}

unsafe fn request_is_cancelled(request: *const KapslInferenceRequestV1, request_id: u64) -> bool {
    if request.is_null() {
        return true;
    }
    // SAFETY: request validation has succeeded in the current call.
    let request = unsafe { &*request };
    request.is_cancelled.is_some_and(|callback| {
        // SAFETY: the host retains cancellation_context for this call.
        unsafe { callback(request.cancellation_context, request_id) != 0 }
    })
}

unsafe fn write_result(
    result_out: *mut KapslInferenceResultV1,
    output: TensorWithMetadata,
) -> FfiResult<()> {
    if result_out.is_null() {
        return Err(invalid_argument("native ORT result output is null"));
    }
    let owner = Box::new(result_owner(output)?);
    let output = &owner.output as *const KapslNamedTensorViewV1;
    let metadata_json = KapslSlice::from_bytes(&owner.metadata);
    let owner_context = Box::into_raw(owner).cast();
    // SAFETY: result_out is a validated writable host slot.
    unsafe {
        *result_out = KapslInferenceResultV1 {
            struct_size: std::mem::size_of::<KapslInferenceResultV1>() as u32,
            output_count: 1,
            outputs: output,
            metadata_json,
            owner_context,
        };
    }
    Ok(())
}

unsafe fn write_batch_result(
    result_out: *mut KapslInferenceBatchResultV1,
    outputs: Vec<TensorWithMetadata>,
) -> FfiResult<()> {
    if result_out.is_null() {
        return Err(invalid_argument("native ORT batch result output is null"));
    }
    let owners = outputs
        .into_iter()
        .map(result_owner)
        .collect::<FfiResult<Vec<_>>>()?;
    let results = owners
        .iter()
        .map(|owner| KapslInferenceResultV1 {
            struct_size: std::mem::size_of::<KapslInferenceResultV1>() as u32,
            output_count: 1,
            outputs: &owner.output,
            metadata_json: KapslSlice::from_bytes(&owner.metadata),
            owner_context: std::ptr::null_mut(),
        })
        .collect::<Vec<_>>();
    let mut owner = Box::new(BatchResultOwner {
        _owners: owners,
        results,
    });
    let result_count = u32::try_from(owner.results.len())
        .map_err(|_| backend_error("ORT batch result count exceeds backend ABI v1"))?;
    let results = owner.results.as_ptr();
    let owner_context = (&mut *owner as *mut BatchResultOwner).cast();
    std::mem::forget(owner);
    // SAFETY: result_out is a validated writable host slot.
    unsafe {
        *result_out = KapslInferenceBatchResultV1 {
            struct_size: std::mem::size_of::<KapslInferenceBatchResultV1>() as u32,
            result_count,
            results,
            owner_context,
        };
    }
    Ok(())
}

fn result_owner((tensor, metadata): TensorWithMetadata) -> FfiResult<ResultOwner> {
    let mut owner = ResultOwner {
        name: tensor.name.as_bytes().to_vec(),
        metadata,
        tensor,
        output: KapslNamedTensorViewV1 {
            struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
            reserved: 0,
            name: KapslSlice::empty(),
            tensor: KapslTensorViewV1::empty(),
        },
    };
    owner.output.name = KapslSlice::from_bytes(&owner.name);
    owner.output.tensor = KapslTensorViewV1 {
        struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
        dtype: owner.tensor.dtype,
        memory_kind: KAPSL_MEMORY_HOST,
        flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
        device_id: -1,
        rank: u32::try_from(owner.tensor.shape.len())
            .map_err(|_| backend_error("ORT output rank exceeds backend ABI v1"))?,
        shape: owner.tensor.shape.as_ptr(),
        strides: std::ptr::null(),
        data: owner.tensor.data.as_ptr().cast(),
        byte_len: u64::try_from(owner.tensor.data.len())
            .map_err(|_| backend_error("ORT output byte length exceeds backend ABI v1"))?,
    };
    Ok(owner)
}

unsafe fn clear_buffer(output: *mut KapslOwnedBuffer) {
    if !output.is_null() {
        // SAFETY: the caller supplied a writable output slot.
        unsafe { *output = KapslOwnedBuffer::empty() };
    }
}

fn into_owned_buffer(mut bytes: Vec<u8>) -> KapslOwnedBuffer {
    if bytes.is_empty() {
        return KapslOwnedBuffer::empty();
    }
    let output = KapslOwnedBuffer {
        ptr: bytes.as_mut_ptr(),
        len: bytes.len(),
        capacity: bytes.capacity(),
    };
    std::mem::forget(bytes);
    output
}

fn write_json<T: Serialize>(output: *mut KapslOwnedBuffer, value: &T) -> FfiResult<()> {
    let bytes = serde_json::to_vec(value)
        .map_err(|error| backend_error(format!("encode native ORT JSON: {error}")))?;
    write_buffer(output, bytes)
}

fn write_buffer(output: *mut KapslOwnedBuffer, bytes: Vec<u8>) -> FfiResult<()> {
    if output.is_null() {
        return Err(invalid_argument("native ORT output buffer is null"));
    }
    // SAFETY: output was checked and the caller owns this output slot.
    unsafe { *output = into_owned_buffer(bytes) };
    Ok(())
}

fn with_ffi_error(
    error_out: *mut KapslOwnedBuffer,
    operation: impl FnOnce() -> FfiResult<()>,
) -> i32 {
    unsafe { clear_buffer(error_out) };
    let result = catch_unwind(AssertUnwindSafe(operation));
    let error = match result {
        Ok(Ok(())) => return KAPSL_STATUS_OK,
        Ok(Err(error)) => error,
        Err(_) => (
            KAPSL_STATUS_PANIC,
            "native ORT adapter caught a panic".to_string(),
        ),
    };
    if !error_out.is_null() {
        // SAFETY: the caller supplied a writable error slot.
        unsafe { *error_out = into_owned_buffer(error.1.into_bytes()) };
    }
    error.0
}

#[cfg(all(test, feature = "profile-cpu"))]
mod tests;

#[cfg(all(test, feature = "profile-cuda12"))]
mod gpu_tests;
