#[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
use crate::allocator::{
    AllocationScope, AllocationScopeBridge, AllocatorLease, ClientKey, HostDeviceCallbacks,
};
#[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
use crate::peaks::{workspace_estimate, workspace_row, InputSize, WorkspacePeaks};
use crate::profile::{ProviderProfile, COMPILED_PROFILE};
use crate::request_profile::{RequestProfile, RequestTiming};
use crate::tensor::{dtype_bytes, from_ort_value, to_session_input, BorrowedTensor, OwnedTensor};
use crate::{backend_error, cancelled_error, invalid_argument, FfiResult};
#[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
use kapsl_backend_abi::{KAPSL_ALLOCATION_CLASS_WEIGHTS, KAPSL_ALLOCATION_CLASS_WORKSPACE};
use kapsl_core::OnnxModelBytes;
#[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
use kapsl_engine_api::MemoryAllocation;
use kapsl_engine_api::{EngineModelInfo, MemoryAllocationClass, MemoryDomain, MemoryReport};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::run_options::{HasSelectedOutputs, OutputSelector, RunOptions};
use ort::session::{Session, SessionInputValue};
use ort::tensor::TensorElementType;
use ort::value::ValueType;
use serde::Deserialize;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::{self, ThreadId};
use std::time::Instant;

const MAX_SESSION_BUCKETS: usize = 64;
/// The most sessions a model keeps when its settings name no count.
const DEFAULT_SESSION_POOL_LIMIT: usize = 4;
static ORT_ENVIRONMENT: OnceLock<Result<Arc<ort::environment::Environment>, String>> =
    OnceLock::new();

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OrtTuning {
    pub(crate) memory_pattern: Option<bool>,
    pub(crate) disable_cpu_mem_arena: Option<bool>,
    pub(crate) session_buckets: Option<usize>,
    pub(crate) bucket_dim_granularity: Option<usize>,
    pub(crate) bucket_max_dims: Option<usize>,
    pub(crate) peak_concurrency_hint: Option<u32>,
    pub(crate) intra_op_threads: Option<usize>,
}

#[derive(Debug, Clone, Default)]
struct ModelMetadata {
    input_names: Vec<String>,
    output_names: Vec<String>,
    input_shapes: Vec<Vec<i64>>,
    output_shapes: Vec<Vec<i64>>,
    input_dtypes: Vec<String>,
    output_dtypes: Vec<String>,
}

struct LoadedModel {
    model_path: PathBuf,
    bytes: OnnxModelBytes,
    metadata: ModelMetadata,
    primary_pool: Arc<SessionPool>,
    bucket_sessions: Mutex<BucketSessionState>,
}

#[derive(Default)]
struct BucketSessionState {
    primary_bucket_key: Option<String>,
    sessions: HashMap<String, Arc<SessionPool>>,
    lru: VecDeque<String>,
}

struct SessionPool {
    inner: Mutex<SessionPoolInner>,
    condvar: Condvar,
    max_sessions: usize,
    waits_total: AtomicU64,
    wait_micros_total: AtomicU64,
    waiting_sessions: AtomicUsize,
}

struct SessionPoolInner {
    idle: Vec<Session>,
    total: usize,
}

struct PooledSession<'a> {
    session: Option<Session>,
    pool: &'a SessionPool,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct SessionPoolStats {
    pub(crate) total_sessions: usize,
    pub(crate) idle_sessions: usize,
    pub(crate) waits_total: u64,
    pub(crate) wait_seconds_total: f64,
    pub(crate) waiting_sessions: usize,
}

impl SessionPool {
    fn new(initial: Session, max_sessions: usize) -> Self {
        Self {
            inner: Mutex::new(SessionPoolInner {
                idle: vec![initial],
                total: 1,
            }),
            condvar: Condvar::new(),
            max_sessions: max_sessions.max(1),
            waits_total: AtomicU64::new(0),
            wait_micros_total: AtomicU64::new(0),
            waiting_sessions: AtomicUsize::new(0),
        }
    }

    fn acquire<F, C>(
        &self,
        mut create_session: F,
        mut is_cancelled: C,
    ) -> FfiResult<PooledSession<'_>>
    where
        F: FnMut() -> FfiResult<Session>,
        C: FnMut() -> FfiResult<bool>,
    {
        loop {
            if is_cancelled()? {
                return Err(cancelled_error(
                    "native ORT request was cancelled while waiting for a session",
                ));
            }
            let mut inner = self.lock_inner()?;
            if let Some(session) = inner.idle.pop() {
                return Ok(PooledSession {
                    session: Some(session),
                    pool: self,
                });
            }
            if inner.total < self.max_sessions {
                inner.total += 1;
                drop(inner);
                return match create_session() {
                    Ok(session) => Ok(PooledSession {
                        session: Some(session),
                        pool: self,
                    }),
                    Err(error) => {
                        self.release_reserved_slot();
                        Err(error)
                    }
                };
            }

            self.waits_total.fetch_add(1, Ordering::Relaxed);
            self.waiting_sessions.fetch_add(1, Ordering::Relaxed);
            let started = Instant::now();
            let waited = self.condvar.wait(inner);
            self.waiting_sessions.fetch_sub(1, Ordering::Relaxed);
            let guard = waited.map_err(|_| {
                backend_error("native ORT session pool lock is poisoned while waiting")
            })?;
            self.record_wait(started);
            drop(guard);
        }
    }

    fn reserve_slot(&self) -> FfiResult<bool> {
        let mut inner = self.lock_inner()?;
        if inner.total >= self.max_sessions {
            return Ok(false);
        }
        inner.total += 1;
        Ok(true)
    }

    fn add_reserved_session(&self, session: Session) -> FfiResult<()> {
        let mut inner = self.lock_inner()?;
        inner.idle.push(session);
        self.condvar.notify_one();
        Ok(())
    }

    fn release_reserved_slot(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.total = inner.total.saturating_sub(1);
            self.condvar.notify_one();
        }
    }

    fn stats(&self) -> SessionPoolStats {
        let (total_sessions, idle_sessions) = self
            .inner
            .lock()
            .map(|inner| (inner.total, inner.idle.len()))
            .unwrap_or((0, 0));
        SessionPoolStats {
            total_sessions,
            idle_sessions,
            waits_total: self.waits_total.load(Ordering::Relaxed),
            wait_seconds_total: self.wait_micros_total.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            waiting_sessions: self.waiting_sessions.load(Ordering::Relaxed),
        }
    }

    fn lock_inner(&self) -> FfiResult<std::sync::MutexGuard<'_, SessionPoolInner>> {
        self.inner
            .lock()
            .map_err(|_| backend_error("native ORT session pool lock is poisoned"))
    }

    fn record_wait(&self, started: Instant) {
        let micros = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        self.wait_micros_total.fetch_add(micros, Ordering::Relaxed);
    }

    fn wake_cancelled_waiters(&self) -> FfiResult<()> {
        // Locking the condition-variable mutex closes the lost-wakeup window
        // between a waiter's cancellation check and Condvar::wait.
        let _inner = self.lock_inner()?;
        self.condvar.notify_all();
        Ok(())
    }
}

impl Deref for PooledSession<'_> {
    type Target = Session;

    fn deref(&self) -> &Self::Target {
        self.session
            .as_ref()
            .expect("pooled ORT session missing before drop")
    }
}

impl DerefMut for PooledSession<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.session
            .as_mut()
            .expect("pooled ORT session missing before drop")
    }
}

impl Drop for PooledSession<'_> {
    fn drop(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };
        match self.pool.inner.lock() {
            Ok(mut inner) => {
                inner.idle.push(session);
                self.pool.condvar.notify_one();
            }
            Err(_) => self.pool.release_reserved_slot(),
        }
    }
}

pub(crate) struct OrtBackend {
    pub(crate) request_profile: RequestProfile,
    tuning: OrtTuning,
    loaded: RwLock<Option<Arc<LoadedModel>>>,
    active_requests: Requests,
    #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
    device_id: i32,
    #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
    allocation_scopes: AllocationScopeBridge,
    #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
    allocator_lease: AllocatorLease,
    /// What runs held, by input size. `None` unless the model's working
    /// memory is elastic: its requests then plan no device memory.
    #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
    pub(crate) peaks: Option<WorkspacePeaks>,
}

#[derive(Default)]
struct RequestsPool {
    active: HashMap<u64, ActiveRequest>,
    finished: HashSet<u64>,
}

#[derive(Default)]
struct Requests {
    requests: Mutex<RequestsPool>,
    quiet: Condvar,
}

struct ActiveRequest {
    owner: Arc<ThreadId>,
    cancelled: bool,
    terminator: Option<Arc<dyn RunTerminator>>,
}

trait RunTerminator: Send + Sync {
    fn terminate(&self) -> FfiResult<()>;
}

struct SessionWaitTerminator {
    pool: Arc<SessionPool>,
}

impl RunTerminator for SessionWaitTerminator {
    fn terminate(&self) -> FfiResult<()> {
        self.pool.wake_cancelled_waiters()
    }
}

/// A selected-output run option shared only between its one inference thread
/// and cancellation callers. The wrapper deliberately exposes no operation
/// other than `terminate` across threads.
struct CancellableRunOptions {
    options: RunOptions<HasSelectedOutputs>,
}

// SAFETY: `ort` withholds `Sync` from selected-output run options because an
// output selector can own reusable preallocated tensors. This private wrapper
// is constructed exclusively with an allowlist and never with preallocated
// values. Exactly one inference call reads the selector; concurrent users can
// only set ORT's thread-safe termination flag through `RunTerminator`.
unsafe impl Sync for CancellableRunOptions {}

impl CancellableRunOptions {
    fn primary(output_name: &str) -> FfiResult<Self> {
        let options = RunOptions::new()
            .map_err(|error| backend_error(format!("create ORT run options: {error}")))?
            .with_outputs(OutputSelector::no_default().with(output_name));
        Ok(Self { options })
    }

    fn options(&self) -> &RunOptions<HasSelectedOutputs> {
        &self.options
    }
}

impl RunTerminator for CancellableRunOptions {
    fn terminate(&self) -> FfiResult<()> {
        self.options
            .terminate()
            .map_err(|error| backend_error(format!("terminate ORT inference: {error}")))
    }
}

pub(crate) struct RequestRegistration<'a> {
    active: &'a Requests,
    request_ids: Vec<u64>,
}

impl RequestRegistration<'_> {
    pub(crate) fn request_ids(&self) -> &[u64] {
        &self.request_ids
    }

    pub(crate) fn is_cancelled(&self) -> FfiResult<bool> {
        let requests_pool = self
            .active
            .requests
            .lock()
            .map_err(|_| backend_error("native ORT cancellation registry is poisoned"))?;
        Ok(self.request_ids.iter().any(|request_id| {
            requests_pool
                .active
                .get(request_id)
                .is_some_and(|request| request.cancelled)
        }))
    }

    fn attach(&self, terminator: Arc<dyn RunTerminator>) -> FfiResult<()> {
        let should_terminate = {
            let mut requests_pool = self
                .active
                .requests
                .lock()
                .map_err(|_| backend_error("native ORT cancellation registry is poisoned"))?;
            let mut should_terminate = false;
            for request_id in &self.request_ids {
                let request = requests_pool.active.get_mut(request_id).ok_or_else(|| {
                    backend_error(format!(
                        "native ORT request {request_id} left the cancellation registry during inference"
                    ))
                })?;
                should_terminate |= request.cancelled;
                request.terminator = Some(Arc::clone(&terminator));
            }
            should_terminate
        };
        if should_terminate {
            terminator.terminate()?;
        }
        Ok(())
    }
}

impl Drop for RequestRegistration<'_> {
    fn drop(&mut self) {
        if let Ok(mut requests_pool) = self.active.requests.lock() {
            for request_id in &self.request_ids {
                requests_pool.active.remove(request_id);
                requests_pool.finished.insert(*request_id);
            }
        }
        self.active.quiet.notify_all();
    }
}

impl Requests {
    fn register(&self, request_ids: &[u64]) -> FfiResult<RequestRegistration<'_>> {
        if request_ids.is_empty() {
            return Err(invalid_argument(
                "native ORT cancellation registration requires a request ID",
            ));
        }
        let mut requests_pool = self
            .requests
            .lock()
            .map_err(|_| backend_error("native ORT cancellation registry is poisoned"))?;
        let mut seen = HashMap::with_capacity(request_ids.len());
        for request_id in request_ids {
            if seen.insert(*request_id, ()).is_some() {
                return Err(invalid_argument(format!(
                    "native ORT batch repeats request ID {request_id}"
                )));
            }
            if requests_pool.active.contains_key(request_id) {
                return Err(invalid_argument(format!(
                    "native ORT request ID {request_id} is already active"
                )));
            }
        }
        let owner = Arc::new(thread::current().id());
        for request_id in request_ids {
            requests_pool.active.insert(
                *request_id,
                ActiveRequest {
                    owner: Arc::clone(&owner),
                    cancelled: false,
                    terminator: None,
                },
            );
        }
        drop(requests_pool);
        Ok(RequestRegistration {
            active: self,
            request_ids: request_ids.to_vec(),
        })
    }

    fn cancel(&self, request_id: u64) -> FfiResult<()> {
        let (terminator, owner) = {
            let mut requests_pool = self
                .requests
                .lock()
                .map_err(|_| backend_error("native ORT cancellation registry is poisoned"))?;
            let Some(request) = requests_pool.active.get_mut(&request_id) else {
                if requests_pool.finished.contains(&request_id) {
                    return Ok(());
                }
                return Err(invalid_argument(format!("unknown request ID {request_id}")));
            };
            request.cancelled = true;
            (request.terminator.clone(), Arc::clone(&request.owner))
        };
        if let Some(terminator) = terminator {
            terminator.terminate()?;
        }
        // A stream callback can cancel its own request. Only another thread can
        // wait for the callback and inference to finish. The allocation identifies
        // this registration even if the host immediately reuses its request ID.
        if *owner != thread::current().id() {
            let requests = self
                .requests
                .lock()
                .map_err(|_| backend_error("native ORT cancellation registry is poisoned"))?;
            drop(
                self.quiet
                    .wait_while(requests, |requests| {
                        requests
                            .active
                            .get(&request_id)
                            .is_some_and(|request| Arc::ptr_eq(&request.owner, &owner))
                    })
                    .map_err(|_| backend_error("native ORT cancellation registry is poisoned"))?,
            );
        }
        Ok(())
    }
}

impl OrtBackend {
    #[cfg(feature = "profile-cpu")]
    pub(crate) fn new_cpu(tuning: OrtTuning) -> FfiResult<Self> {
        retain_ort_environment()?;
        Ok(Self {
            tuning,
            request_profile: RequestProfile::new("ort", 0, 0),
            loaded: RwLock::new(None),
            active_requests: Requests::default(),
        })
    }

    #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
    pub(crate) fn new_accelerator(
        tuning: OrtTuning,
        device_id: u32,
        model_id: u32,
        replica_id: u32,
        callbacks: HostDeviceCallbacks,
    ) -> FfiResult<Self> {
        retain_ort_environment()?;
        let device_id = i32::try_from(device_id)
            .map_err(|_| invalid_argument("ORT CUDA device ID exceeds i32"))?;
        let allocation_client = ClientKey::new(model_id, replica_id);
        let allocator_lease =
            crate::allocator::register_client(device_id, allocation_client, callbacks)
                .map_err(backend_error)?;
        Ok(Self {
            tuning,
            request_profile: RequestProfile::new("ort", model_id, replica_id),
            loaded: RwLock::new(None),
            active_requests: Requests::default(),
            device_id,
            allocation_scopes: AllocationScopeBridge::new(device_id, allocation_client),
            allocator_lease,
            peaks: None,
        })
    }

    pub(crate) fn register_requests(
        &self,
        request_ids: &[u64],
    ) -> FfiResult<RequestRegistration<'_>> {
        self.active_requests.register(request_ids)
    }

    pub(crate) fn cancel(&self, request_id: u64) -> FfiResult<()> {
        self.active_requests.cancel(request_id)
    }

    pub(crate) fn planned_memory(
        &self,
        model_path: &Path,
        allocation_id: &str,
    ) -> FfiResult<MemoryReport> {
        let model = model_bytes(model_path)?;
        let report = MemoryReport::single(
            allocation_id,
            MemoryDomain::Host,
            MemoryAllocationClass::ModelSession,
            session_host_bytes(model).saturating_mul(self.session_pool_size()),
        );
        // The engine adds its own estimate of the weights on the device.
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        let report = {
            let mut report = report;
            report.push(workspace_row(
                format!("{allocation_id}:device-workspace"),
                self.device_id as usize,
                workspace_estimate(model.stored()),
            ));
            report
        };
        Ok(report)
    }

    /// The device memory a request is expected to hold while it runs, when the
    /// model's working memory is elastic. `primary_shape` is the shape of the
    /// primary tensor after preprocessing.
    #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
    pub(crate) fn planned_device_workspace(
        &self,
        inputs: &[BorrowedTensor<'_>],
        primary_shape: &[i64],
    ) -> Option<MemoryAllocation> {
        let peaks = self.peaks.as_ref()?;
        let model = self.loaded_model().ok()?;
        let size = InputSize::of(&model.metadata.input_names, primary_shape, inputs);
        Some(peaks.request_row(&size, self.device_id as usize, model.bytes.stored()))
    }

    pub(crate) fn load(&self, model_path: &Path) -> FfiResult<()> {
        if self.is_loaded()? {
            return Err(backend_error(
                "ORT model is already loaded; unload it before loading another model",
            ));
        }
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        self.allocator_lease.reclaim().map_err(backend_error)?;
        let canonical = model_path.canonicalize().map_err(|error| {
            backend_error(format!(
                "resolve ONNX model {}: {error}",
                model_path.display()
            ))
        })?;
        let bytes = model_bytes(&canonical)?;
        let session = self.create_session(&canonical, &[])?;
        let metadata = metadata(&session)?;
        let primary_pool = Arc::new(SessionPool::new(session, self.session_pool_size()));
        self.prewarm_session_pool(&primary_pool, &canonical)?;
        let loaded = Arc::new(LoadedModel {
            model_path: canonical,
            bytes,
            metadata,
            primary_pool,
            bucket_sessions: Mutex::new(BucketSessionState::default()),
        });
        let mut slot = self
            .loaded
            .write()
            .map_err(|_| backend_error("native ORT model state lock is poisoned"))?;
        if slot.is_some() {
            return Err(backend_error(
                "ORT model was loaded concurrently; refusing to replace it",
            ));
        }
        *slot = Some(loaded);
        Ok(())
    }

    pub(crate) fn infer(
        &self,
        inputs: &[BorrowedTensor<'_>],
        registration: &RequestRegistration<'_>,
    ) -> FfiResult<OwnedTensor> {
        let mut timing = self
            .request_profile
            .start("ort.infer", registration.request_ids()[0]);
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        let allocation_scope = self
            .enter_allocation_scope(KAPSL_ALLOCATION_CLASS_WORKSPACE, registration.request_ids())?;
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        let measured = self
            .peaks
            .as_ref()
            .map(|peaks| (peaks, allocation_scope.measure()));
        if registration.is_cancelled()? {
            return Err(cancelled_error(
                "native ORT request was cancelled before graph execution",
            ));
        }
        let loaded = self.loaded_model()?;
        if inputs.is_empty() {
            return Err(invalid_argument("native ORT request has no primary input"));
        }
        let pool = self.pool_for_request(&loaded, &inputs[0], registration.request_ids())?;
        registration.attach(Arc::new(SessionWaitTerminator {
            pool: Arc::clone(&pool),
        }))?;
        timing.mark("scope_and_session_selection");
        let mut session = pool.acquire(
            || self.create_session(&loaded.model_path, registration.request_ids()),
            || registration.is_cancelled(),
        )?;
        timing.mark("session_acquire");
        let output = infer_with_session(
            &mut session,
            inputs,
            &loaded.metadata,
            registration,
            &mut timing,
        )?;
        // A run that failed or was cancelled did not reach its peak.
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        if let Some((peaks, meter)) = measured {
            peaks.record(
                InputSize::of(&loaded.metadata.input_names, inputs[0].shape, inputs),
                ort::AsPointer::ptr(&*session) as usize,
                meter.peak(),
            );
        }
        Ok(output)
    }

    pub(crate) fn infer_batch(
        &self,
        requests: &[Vec<BorrowedTensor<'_>>],
        registration: &RequestRegistration<'_>,
    ) -> FfiResult<Vec<OwnedTensor>> {
        let can_stack = self.supports_request_coalescing();
        let mut results = (0..requests.len()).map(|_| None).collect::<Vec<_>>();
        let mut groups: HashMap<BatchKey, Vec<usize>> = HashMap::new();

        for (index, inputs) in requests.iter().enumerate() {
            let Some(primary) = inputs.first() else {
                return Err(invalid_argument(format!(
                    "native ORT batch request {index} has no primary input"
                )));
            };
            if !can_stack || inputs.len() != 1 || primary.shape.len() < 2 {
                results[index] = Some(self.infer(inputs, registration)?);
                continue;
            }
            groups
                .entry(BatchKey {
                    dtype: primary.dtype,
                    trailing_shape: primary.shape[1..].to_vec(),
                })
                .or_default()
                .push(index);
        }

        for indices in groups.into_values() {
            if indices.len() == 1 {
                let index = indices[0];
                results[index] = Some(self.infer(&requests[index], registration)?);
                continue;
            }
            let stacked = stack_group(requests, &indices)
                .and_then(|stacked| self.infer_stacked(stacked, requests, &indices, registration));
            match stacked {
                Ok(outputs) => {
                    for (index, output) in indices.iter().copied().zip(outputs) {
                        results[index] = Some(output);
                    }
                }
                Err(error) => {
                    if registration.is_cancelled()? {
                        return Err(error);
                    }
                    // Unusual output layouts may reject an otherwise
                    // compatible stack. Preserve correctness by
                    // using the same per-request path as embedded ORT.
                    for index in indices {
                        results[index] = Some(self.infer(&requests[index], registration)?);
                    }
                }
            }
        }

        results
            .into_iter()
            .enumerate()
            .map(|(index, result)| {
                result.ok_or_else(|| backend_error(format!("missing ORT batch result {index}")))
            })
            .collect()
    }

    fn infer_stacked(
        &self,
        stacked: StackedTensor,
        requests: &[Vec<BorrowedTensor<'_>>],
        indices: &[usize],
        registration: &RequestRegistration<'_>,
    ) -> FfiResult<Vec<OwnedTensor>> {
        let borrowed = BorrowedTensor {
            name: "input",
            dtype: stacked.dtype,
            shape: &stacked.shape,
            data: &stacked.data,
        };
        let output = self.infer(&[borrowed], registration)?;
        let rows = indices
            .iter()
            .map(|index| requests[*index][0].shape[0])
            .collect::<Vec<_>>();
        split_stacked_output(output, &rows)
    }

    pub(crate) fn unload(&self) -> FfiResult<()> {
        let mut loaded = self
            .loaded
            .write()
            .map_err(|_| backend_error("native ORT model state lock is poisoned"))?;
        *loaded = None;
        drop(loaded);
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        if let Some(peaks) = &self.peaks {
            peaks.clear();
        }
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        self.allocator_lease.reclaim().map_err(backend_error)?;
        Ok(())
    }

    pub(crate) fn is_loaded(&self) -> FfiResult<bool> {
        self.loaded
            .read()
            .map(|loaded| loaded.is_some())
            .map_err(|_| backend_error("native ORT model state lock is poisoned"))
    }

    pub(crate) fn loaded_bytes(&self) -> usize {
        self.loaded_model().map_or(0, |loaded| {
            session_host_bytes(loaded.bytes)
                .saturating_mul(collect_pool_stats(&loaded).total_sessions)
        })
    }

    pub(crate) fn session_pool_stats(&self) -> SessionPoolStats {
        self.loaded_model()
            .map(|loaded| collect_pool_stats(&loaded))
            .unwrap_or_default()
    }

    pub(crate) fn supports_request_coalescing(&self) -> bool {
        self.loaded_model().is_ok_and(|model| {
            model.metadata.input_names.len() == 1
                && model
                    .metadata
                    .input_shapes
                    .first()
                    .is_some_and(|shape| shape.len() >= 2 && shape[0] < 0)
        })
    }

    /// Request-transient bytes for the conventional inputs this request
    /// leaves for the adapter to fill in. Zero until a model is loaded.
    pub(crate) fn planned_synthesized_input_bytes(
        &self,
        inputs: &[BorrowedTensor<'_>],
        primary_shape: &[i64],
    ) -> FfiResult<usize> {
        let Ok(model) = self.loaded_model() else {
            return Ok(0);
        };
        model
            .metadata
            .input_names
            .iter()
            .skip(1)
            .filter(|model_name| {
                !inputs
                    .iter()
                    .skip(1)
                    .any(|input| input.name == model_name.as_str())
            })
            .try_fold(0_usize, |bytes, model_name| {
                bytes
                    .checked_add(crate::tensor::synthesized_input_bytes(
                        model_name,
                        primary_shape,
                    )?)
                    .ok_or_else(|| invalid_argument("native ORT synthesized input bytes overflow"))
            })
    }

    pub(crate) fn actual_memory(&self, allocation_id: &str) -> MemoryReport {
        self.loaded_model().map_or_else(
            |_| MemoryReport::default(),
            |loaded| {
                MemoryReport::single(
                    allocation_id,
                    MemoryDomain::Host,
                    MemoryAllocationClass::ModelSession,
                    session_host_bytes(loaded.bytes)
                        .saturating_mul(collect_pool_stats(&loaded).total_sessions),
                )
            },
        )
    }

    pub(crate) fn model_info(&self) -> FfiResult<EngineModelInfo> {
        let metadata = self
            .loaded
            .read()
            .map_err(|_| backend_error("native ORT model state lock is poisoned"))?
            .as_ref()
            .map(|model| model.metadata.clone())
            .unwrap_or_default();
        Ok(EngineModelInfo {
            input_names: metadata.input_names,
            output_names: metadata.output_names,
            input_shapes: metadata.input_shapes,
            output_shapes: metadata.output_shapes,
            input_dtypes: metadata.input_dtypes,
            output_dtypes: metadata.output_dtypes,
            framework: Some("onnx".to_string()),
            model_version: None,
            peak_concurrency: Some(self.session_pool_size() as u32),
        })
    }

    fn loaded_model(&self) -> FfiResult<Arc<LoadedModel>> {
        self.loaded
            .read()
            .map_err(|_| backend_error("native ORT model state lock is poisoned"))?
            .clone()
            .ok_or_else(|| backend_error("ORT model is not loaded"))
    }

    fn session_pool_size(&self) -> usize {
        self.tuning
            .peak_concurrency_hint
            .map_or_else(default_session_pool_size, |hint| hint.max(1) as usize)
    }

    fn max_bucket_sessions(&self) -> usize {
        bucket_session_limit(COMPILED_PROFILE, self.tuning.session_buckets)
    }

    fn pool_for_request(
        &self,
        loaded: &Arc<LoadedModel>,
        primary: &BorrowedTensor<'_>,
        request_ids: &[u64],
    ) -> FfiResult<Arc<SessionPool>> {
        if self.max_bucket_sessions() <= 1 {
            return Ok(Arc::clone(&loaded.primary_pool));
        }
        let bucket_key = self.bucket_key(primary);
        let mut state = loaded
            .bucket_sessions
            .lock()
            .map_err(|_| backend_error("native ORT bucket-session lock is poisoned"))?;
        let primary_key = state
            .primary_bucket_key
            .get_or_insert_with(|| bucket_key.clone());
        if *primary_key == bucket_key {
            return Ok(Arc::clone(&loaded.primary_pool));
        }
        if let Some(pool) = state.sessions.get(&bucket_key).cloned() {
            touch_bucket_lru(&mut state, &bucket_key);
            return Ok(pool);
        }

        let secondary_capacity = self.max_bucket_sessions().saturating_sub(1).max(1);
        while state.sessions.len() >= secondary_capacity {
            let Some(evicted) = state.lru.pop_front() else {
                break;
            };
            state.sessions.remove(&evicted);
        }
        let session = self.create_session(&loaded.model_path, request_ids)?;
        let pool = Arc::new(SessionPool::new(session, self.session_pool_size()));
        state.sessions.insert(bucket_key.clone(), Arc::clone(&pool));
        touch_bucket_lru(&mut state, &bucket_key);
        Ok(pool)
    }

    fn bucket_key(&self, primary: &BorrowedTensor<'_>) -> String {
        let mut key = format!("{}:r{}", primary.dtype, primary.shape.len());
        let max_dims = self.tuning.bucket_max_dims.unwrap_or(4).max(1);
        let granularity = self.tuning.bucket_dim_granularity.unwrap_or(64).max(1) as i64;
        for (index, dimension) in primary.shape.iter().take(max_dims).enumerate() {
            let rounded = if index == 0 {
                *dimension
            } else {
                ((*dimension + granularity - 1) / granularity) * granularity
            };
            key.push(':');
            key.push_str(&rounded.to_string());
        }
        if primary.shape.len() > max_dims {
            key.push_str(":*");
        }
        key
    }

    fn prewarm_session_pool(&self, pool: &SessionPool, model_path: &Path) -> FfiResult<()> {
        while pool.reserve_slot()? {
            match self.create_session(model_path, &[]) {
                Ok(session) => pool.add_reserved_session(session)?,
                Err(error) => {
                    pool.release_reserved_slot();
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn create_session(&self, model_path: &Path, request_ids: &[u64]) -> FfiResult<Session> {
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        let _allocation_scope =
            self.enter_allocation_scope(KAPSL_ALLOCATION_CLASS_WEIGHTS, request_ids)?;
        #[cfg(feature = "profile-cpu")]
        let _ = request_ids;
        let builder = session_builder(&self.tuning)?;
        #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
        let builder = configure_accelerator_provider(builder, self.device_id)?;
        #[cfg(feature = "scoped-provider-runtime")]
        let builder = builder
            .with_config_entry(
                crate::allocator::provider::SESSION_ALLOCATOR_KEY,
                self.allocator_lease.provider_allocator_address(),
            )
            .map_err(|error| backend_error(format!("bind ORT provider allocator: {error}")))?;
        builder
            .commit_from_file(model_path)
            .map_err(|error| backend_error(format!("load ONNX model: {error}")))
    }

    #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
    fn enter_allocation_scope(
        &self,
        allocation_class: u32,
        request_ids: &[u64],
    ) -> FfiResult<AllocationScope> {
        self.allocation_scopes
            .enter_adapter_scope(allocation_class, request_ids)
            .map_err(backend_error)
    }
}

/// How many session pools a model may keep: the primary pool plus one per
/// extra input-shape bucket.
///
/// On CPU, a bucket pool keeps a session whose memory pattern fits that shape
/// range. On CUDA/TensorRT every extra session uploads another full copy of the
/// weights through the governed device allocator, so a few distinct input
/// lengths fill a fixed device pool (kapsl-engine#250). ORT already serves
/// dynamic shapes from one session, so accelerators keep a single pool and
/// ignore `session_buckets`.
fn bucket_session_limit(profile: ProviderProfile, configured: Option<usize>) -> usize {
    if profile != ProviderProfile::Cpu {
        return 1;
    }
    configured.unwrap_or(4).clamp(1, MAX_SESSION_BUCKETS)
}

fn configure_session_threads(
    builder: ort::session::builder::SessionBuilder,
    profile: ProviderProfile,
    configured: Option<usize>,
) -> FfiResult<ort::session::builder::SessionBuilder> {
    let threads = match (profile, configured) {
        (ProviderProfile::Cpu, None) => return Ok(builder),
        (ProviderProfile::Cpu, Some(count)) => count,
        // Accelerator sessions keep one thread to avoid idle CPU workers in every pool.
        _ => 1,
    };
    builder
        .with_intra_threads(threads)
        .map_err(|error| backend_error(format!("configure ORT session threads: {error}")))
}

/// Options shared by every session this adapter creates, before an
/// accelerator execution provider is registered.
///
/// Accelerator sessions must take device memory from the governed environment
/// allocator. They deliberately do not set ORT's
/// `session.disable_cpu_ep_fallback`: ONNX Runtime 1.23.2's CUDA provider
/// always hands small shape-computation subgraphs (for example
/// `Shape -> Gather -> Cast`) to the CPU provider through
/// `GetCpuPreferredNodes`, and that option rejects any graph with a node on the
/// CPU provider, so it fails ordinary transformer exports on every GPU. ORT
/// 1.23.2 offers no way to tell those nodes apart from operators without a
/// CUDA kernel. CPU-provider nodes only touch host memory: the copies to and
/// from the device are CUDA-provider nodes whose device buffers still come from
/// the governed allocator. Accelerator registration itself stays mandatory
/// (`error_on_failure`), so a missing or broken CUDA/TensorRT provider fails
/// the load instead of running the model on the CPU.
fn session_builder(tuning: &OrtTuning) -> FfiResult<ort::session::builder::SessionBuilder> {
    let mut builder = Session::builder()
        .map_err(|error| backend_error(format!("create ORT session builder: {error}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|error| backend_error(format!("configure ORT optimization: {error}")))?
        .with_memory_pattern(tuning.memory_pattern.unwrap_or(true))
        .map_err(|error| backend_error(format!("configure ORT memory pattern: {error}")))?;
    builder = configure_session_threads(builder, COMPILED_PROFILE, tuning.intra_op_threads)?;
    if tuning.disable_cpu_mem_arena.unwrap_or(false) {
        builder = builder
            .with_config_entry("session.disable_cpu_mem_arena", "1")
            .map_err(|error| backend_error(format!("disable ORT CPU arena: {error}")))?;
    }
    #[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
    {
        builder = builder
            .with_config_entry(crate::allocator::USE_ENV_ALLOCATORS_KEY, "1")
            .map_err(|error| {
                backend_error(format!(
                    "enable governed ORT environment allocator: {error}"
                ))
            })?;
    }
    Ok(builder)
}

#[cfg(feature = "profile-cuda12")]
fn configure_accelerator_provider(
    builder: ort::session::builder::SessionBuilder,
    device_id: i32,
) -> FfiResult<ort::session::builder::SessionBuilder> {
    builder
        .with_execution_providers([ort::ep::CUDA::default()
            .with_device_id(device_id)
            .build()
            .error_on_failure()])
        .map_err(|error| {
            backend_error(format!(
                "register required {} execution provider: {error}",
                COMPILED_PROFILE.label()
            ))
        })
}

#[cfg(feature = "profile-tensorrt10")]
fn configure_accelerator_provider(
    builder: ort::session::builder::SessionBuilder,
    device_id: i32,
) -> FfiResult<ort::session::builder::SessionBuilder> {
    builder
        .with_execution_providers([
            ort::ep::TensorRT::default()
                .with_device_id(device_id)
                .build()
                .error_on_failure(),
            ort::ep::CUDA::default()
                .with_device_id(device_id)
                .build()
                .error_on_failure(),
        ])
        .map_err(|error| {
            backend_error(format!(
                "register required {} and CUDA execution providers: {error}",
                COMPILED_PROFILE.label()
            ))
        })
}

fn retain_ort_environment() -> FfiResult<()> {
    #[cfg(feature = "scoped-provider-runtime")]
    crate::provider_runtime::initialize().map_err(backend_error)?;
    match ORT_ENVIRONMENT.get_or_init(|| {
        ort::environment::get_environment()
            .map_err(|error| format!("initialize shared ORT environment: {error}"))
    }) {
        Ok(_) => Ok(()),
        Err(message) => Err(backend_error(message.clone())),
    }
}

#[derive(Hash, Eq, PartialEq)]
struct BatchKey {
    dtype: u32,
    trailing_shape: Vec<i64>,
}

struct StackedTensor {
    dtype: u32,
    shape: Vec<i64>,
    data: Vec<u8>,
}

fn stack_group(
    requests: &[Vec<BorrowedTensor<'_>>],
    indices: &[usize],
) -> FfiResult<StackedTensor> {
    let first = &requests[indices[0]][0];
    let mut total_rows = 0_i64;
    let mut data = Vec::new();
    for index in indices {
        let input = &requests[*index][0];
        if input.dtype != first.dtype || input.shape[1..] != first.shape[1..] {
            return Err(invalid_argument(
                "native ORT batch group contains incompatible tensors",
            ));
        }
        total_rows = total_rows
            .checked_add(input.shape[0])
            .ok_or_else(|| invalid_argument("native ORT batch row count overflows"))?;
        data.extend_from_slice(input.data);
    }
    let mut shape = first.shape.to_vec();
    shape[0] = total_rows;
    Ok(StackedTensor {
        dtype: first.dtype,
        shape,
        data,
    })
}

fn split_stacked_output(output: OwnedTensor, rows: &[i64]) -> FfiResult<Vec<OwnedTensor>> {
    if output.shape.is_empty() {
        return Err(backend_error("stacked ORT output has no batch dimension"));
    }
    let total_rows = rows.iter().try_fold(0_usize, |total, rows| {
        let rows = usize::try_from(*rows)
            .map_err(|_| backend_error("stacked ORT output has an invalid row count"))?;
        total
            .checked_add(rows)
            .ok_or_else(|| backend_error("stacked ORT output row count overflows"))
    })?;
    if usize::try_from(output.shape[0]).ok() != Some(total_rows)
        || total_rows == 0
        || !output.data.len().is_multiple_of(total_rows)
    {
        return Err(backend_error(
            "stacked ORT output does not preserve its batch dimension",
        ));
    }
    let row_bytes = output.data.len() / total_rows;
    if !row_bytes.is_multiple_of(dtype_bytes(output.dtype)?) {
        return Err(backend_error(
            "stacked ORT output row is not element aligned",
        ));
    }
    let mut offset = 0_usize;
    let mut results = Vec::with_capacity(rows.len());
    for rows in rows {
        let row_count = usize::try_from(*rows)
            .map_err(|_| backend_error("stacked ORT output has an invalid row count"))?;
        let byte_len = row_count
            .checked_mul(row_bytes)
            .ok_or_else(|| backend_error("stacked ORT split byte count overflows"))?;
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| backend_error("stacked ORT split offset overflows"))?;
        let mut shape = output.shape.clone();
        shape[0] = *rows;
        results.push(OwnedTensor {
            name: output.name.clone(),
            dtype: output.dtype,
            shape,
            data: output.data[offset..end].to_vec(),
        });
        offset = end;
    }
    Ok(results)
}

fn infer_with_session(
    session: &mut Session,
    inputs: &[BorrowedTensor<'_>],
    metadata: &ModelMetadata,
    registration: &RequestRegistration<'_>,
    timing: &mut RequestTiming<'_>,
) -> FfiResult<OwnedTensor> {
    let primary = inputs
        .first()
        .ok_or_else(|| invalid_argument("native ORT request has no primary input"))?;
    let primary_output_name = metadata
        .output_names
        .first()
        .ok_or_else(|| backend_error("ONNX model declares no outputs"))?;
    let run_options = Arc::new(CancellableRunOptions::primary(primary_output_name)?);
    registration.attach(Arc::clone(&run_options) as Arc<dyn RunTerminator>)?;
    timing.mark("run_options");

    // The engine ABI bridge names the primary tensor `input`; as with embedded
    // ORT it maps positionally to model input zero and every other model input
    // is matched by its declared name. Request tensors the model does not
    // declare are not sent to ORT, again as embedded ORT: task postprocessing
    // may still read them, so an `attention_mask` can drive embedding pooling
    // for a graph that has no such input.
    let output_result = if metadata.input_names.len() == 1 {
        let value = to_session_input(primary)?;
        timing.mark("tensor_conversion");
        session.run_with_options([value], run_options.options())
    } else {
        let mut values: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(metadata.input_names.len());
        for (index, model_name) in metadata.input_names.iter().enumerate() {
            let value = if index == 0 {
                to_session_input(primary)?
            } else if let Some(input) = inputs.iter().skip(1).find(|input| input.name == model_name)
            {
                to_session_input(input)?
            } else {
                // Embedded ORT fills in a missing `attention_mask` or
                // `position_ids`. It also fabricates empty float16
                // `past_key_values` for decoder graphs; that workaround is
                // deliberately not ported, because KV-cache decoders run on
                // this adapter's generation backend.
                crate::tensor::synthesized_input(model_name, primary.shape)?.ok_or_else(|| {
                    invalid_argument(format!("ONNX request is missing input `{model_name}`"))
                })?
            };
            values.push((Cow::Borrowed(model_name.as_str()), value));
        }
        timing.mark("tensor_conversion");
        session.run_with_options(values, run_options.options())
    };
    timing.mark("ort_run");
    let outputs = match output_result {
        Ok(outputs) => outputs,
        Err(error) if registration.is_cancelled()? => {
            return Err(cancelled_error(format!(
                "native ORT graph execution was cancelled: {error}"
            )))
        }
        Err(error) => return Err(backend_error(format!("ORT inference failed: {error}"))),
    };
    if registration.is_cancelled()? {
        return Err(cancelled_error(
            "native ORT request was cancelled during graph execution",
        ));
    }
    if outputs.len() == 0 {
        return Err(backend_error("ORT returned no primary output"));
    }
    let result = from_ort_value(&outputs[0], primary_output_name);
    timing.mark("output_conversion");
    result
}

fn collect_pool_stats(loaded: &LoadedModel) -> SessionPoolStats {
    let mut stats = loaded.primary_pool.stats();
    if let Ok(state) = loaded.bucket_sessions.lock() {
        for pool in state.sessions.values() {
            let pool = pool.stats();
            stats.total_sessions = stats.total_sessions.saturating_add(pool.total_sessions);
            stats.idle_sessions = stats.idle_sessions.saturating_add(pool.idle_sessions);
            stats.waits_total = stats.waits_total.saturating_add(pool.waits_total);
            stats.wait_seconds_total += pool.wait_seconds_total;
            stats.waiting_sessions = stats.waiting_sessions.saturating_add(pool.waiting_sessions);
        }
    }
    stats
}

fn touch_bucket_lru(state: &mut BucketSessionState, bucket_key: &str) {
    if let Some(position) = state.lru.iter().position(|key| key == bucket_key) {
        state.lru.remove(position);
    }
    state.lru.push_back(bucket_key.to_string());
}

/// The bytes of the model's graph and of its tensors, also of those that are in
/// files beside the graph.
fn model_bytes(path: &Path) -> FfiResult<OnnxModelBytes> {
    let metadata = std::fs::metadata(path)
        .map_err(|error| backend_error(format!("stat ONNX model {}: {error}", path.display())))?;
    if !metadata.is_file() {
        return Err(invalid_argument(format!(
            "ONNX model {} is not a regular file",
            path.display()
        )));
    }
    OnnxModelBytes::read(path).map_err(|error| backend_error(error.to_string()))
}

/// What one session of `model` holds in the host.
fn session_host_bytes(model: OnnxModelBytes) -> usize {
    match COMPILED_PROFILE {
        ProviderProfile::Cpu => model.on_cpu(),
        // ONNX Runtime maps the files beside the graph and copies their tensors
        // to the device.
        ProviderProfile::Cuda12 | ProviderProfile::TensorRt10 => model.graph,
    }
}

fn metadata(session: &Session) -> FfiResult<ModelMetadata> {
    let input_names = session
        .inputs()
        .iter()
        .map(|input| input.name().to_string())
        .collect::<Vec<_>>();
    let output_names = session
        .outputs()
        .iter()
        .map(|output| output.name().to_string())
        .collect::<Vec<_>>();
    if input_names.is_empty() || output_names.is_empty() {
        return Err(backend_error(
            "ONNX model must declare at least one input and output",
        ));
    }

    let (input_shapes, input_dtypes) = session
        .inputs()
        .iter()
        .map(|input| value_metadata(input.dtype()))
        .unzip();
    let (output_shapes, output_dtypes) = session
        .outputs()
        .iter()
        .map(|output| value_metadata(output.dtype()))
        .unzip();
    Ok(ModelMetadata {
        input_names,
        output_names,
        input_shapes,
        output_shapes,
        input_dtypes,
        output_dtypes,
    })
}

fn value_metadata(value_type: &ValueType) -> (Vec<i64>, String) {
    match value_type {
        ValueType::Tensor { ty, shape, .. } => (
            shape.iter().copied().collect(),
            tensor_element_name(*ty).to_string(),
        ),
        _ => (Vec::new(), "unsupported".to_string()),
    }
}

fn tensor_element_name(element_type: TensorElementType) -> &'static str {
    match element_type {
        TensorElementType::Float32 => "float32",
        TensorElementType::Float64 => "float64",
        TensorElementType::Float16 => "float16",
        TensorElementType::Int32 => "int32",
        TensorElementType::Int64 => "int64",
        TensorElementType::Uint8 => "uint8",
        _ => "unsupported",
    }
}

/// Sessions a model keeps when `onnx_tuning.peak_concurrency_hint` is not
/// set: one per logical core, at most four.
///
/// Kapsl 0.3.3 and earlier sent this count with every load (from
/// `--batch-size`, 4 unless set). From 0.3.4 the engine sends no ONNX
/// settings of its own, so the pack chooses the same count itself.
fn default_session_pool_size() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |cores| cores.get())
        .clamp(1, DEFAULT_SESSION_POOL_LIMIT)
}

#[cfg(test)]
mod bucket_policy_tests {
    use super::*;

    #[test]
    fn a_model_keeps_one_session_per_core_up_to_four_unless_told() {
        let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get());
        assert_eq!(default_session_pool_size(), cores.min(4));
    }

    #[test]
    fn accelerators_keep_one_session_pool_whatever_the_bucket_tuning() {
        for profile in ProviderProfile::ALL {
            for configured in [None, Some(1), Some(4), Some(MAX_SESSION_BUCKETS)] {
                let limit = bucket_session_limit(profile, configured);
                if profile == ProviderProfile::Cpu {
                    assert_eq!(limit, configured.unwrap_or(4), "{profile:?} {configured:?}");
                } else {
                    assert_eq!(limit, 1, "{profile:?} {configured:?}");
                }
            }
        }
    }
}

#[cfg(test)]
mod threading_tests {
    use super::*;
    use ort::environment::ThreadManager;
    use ort::value::Tensor;
    use std::thread::{self, JoinHandle};

    struct CountingThreads(Arc<AtomicUsize>);

    impl ThreadManager for CountingThreads {
        type Thread = JoinHandle<()>;

        fn create(&self, work: impl FnOnce() + Send + 'static) -> ort::Result<Self::Thread> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(thread::spawn(work))
        }

        fn join(thread: Self::Thread) -> ort::Result<()> {
            thread.join().expect("ORT worker panicked");
            Ok(())
        }
    }

    #[test]
    fn session_pools_apply_cpu_thread_tuning_and_keep_accelerator_workers_disabled() {
        // Use the real CPU runtime and count actual ORT worker creations.
        // No GPU provider is registered and no timing threshold is involved.
        // Two threads also make the CPU control meaningful on a one-core host.
        retain_ort_environment().unwrap();
        for (profile, configured, expected_workers) in [
            (ProviderProfile::Cpu, None, 4),
            (ProviderProfile::Cpu, Some(1), 0),
            (ProviderProfile::Cuda12, Some(2), 0),
            (ProviderProfile::TensorRt10, Some(2), 0),
        ] {
            let created = Arc::new(AtomicUsize::new(0));
            let mut sessions = Vec::new();
            for _ in 0..4 {
                let builder = Session::builder()
                    .unwrap()
                    .with_independent_thread_pool()
                    .unwrap()
                    .with_intra_threads(2)
                    .unwrap()
                    .with_thread_manager(CountingThreads(Arc::clone(&created)))
                    .unwrap();
                let mut session = configure_session_threads(builder, profile, configured)
                    .unwrap()
                    .commit_from_memory(include_bytes!("../tests/fixtures/profile-matmul.onnx"))
                    .unwrap();
                let input = Tensor::from_array(([1, 4], vec![1.0_f32, 2.0, 3.0, 4.0])).unwrap();
                {
                    let output = session.run(ort::inputs![input]).unwrap();
                    let (shape, values) = output[0].try_extract_tensor::<f32>().unwrap();
                    assert_eq!(shape.as_ref(), &[1, 4]);
                    assert_eq!(values, &[2.0, 4.0, 6.0, 8.0]);
                }
                sessions.push(session);
            }
            assert_eq!(
                created.load(Ordering::SeqCst),
                expected_workers,
                "{profile:?} with {configured:?} intra-op threads"
            );
            drop(sessions);
        }
    }
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;

    #[derive(Default)]
    struct CountingTerminator {
        calls: AtomicUsize,
    }

    impl RunTerminator for CountingTerminator {
        fn terminate(&self) -> FfiResult<()> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[test]
    fn cancelling_any_batch_member_terminates_the_shared_run() {
        let active = Requests::default();
        let registration = active.register(&[41, 42]).unwrap();
        let counter = Arc::new(CountingTerminator::default());
        let terminator: Arc<dyn RunTerminator> = counter.clone();
        registration.attach(terminator).unwrap();

        active.cancel(42).unwrap();

        assert!(registration.is_cancelled().unwrap());
        assert_eq!(counter.calls.load(Ordering::SeqCst), 1);
        drop(registration);
        active.cancel(42).unwrap();
        assert_eq!(counter.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cancellation_waits_for_the_registered_batch_to_finish() {
        use std::sync::mpsc;
        use std::time::Duration;

        struct SignalTerminator(mpsc::Sender<()>);
        impl RunTerminator for SignalTerminator {
            fn terminate(&self) -> FfiResult<()> {
                self.0.send(()).unwrap();
                Ok(())
            }
        }

        let active = Requests::default();
        thread::scope(|scope| {
            let registration = active.register(&[41, 42]).unwrap();
            let (terminated, termination) = mpsc::channel();
            let (completed, completion) = mpsc::channel();
            registration
                .attach(Arc::new(SignalTerminator(terminated)))
                .unwrap();
            let active = &active;
            scope.spawn(move || completed.send(active.cancel(42)).unwrap());
            termination.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(registration.is_cancelled().unwrap());
            assert_eq!(
                completion.recv_timeout(Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout)
            );
            drop(registration);
            completion
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap();
        });
        active.cancel(41).unwrap();
    }

    #[test]
    fn cancellation_before_graph_dispatch_terminates_on_attach() {
        let active = Requests::default();
        let registration = active.register(&[73]).unwrap();
        active.cancel(73).unwrap();
        let counter = Arc::new(CountingTerminator::default());
        let terminator: Arc<dyn RunTerminator> = counter.clone();

        registration.attach(terminator).unwrap();

        assert_eq!(counter.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cancellation_registration_rejects_ambiguous_request_ids() {
        let active = Requests::default();
        let duplicate = active.register(&[9, 9]).err().unwrap();
        assert_eq!(
            duplicate.0,
            kapsl_backend_abi::KAPSL_STATUS_INVALID_ARGUMENT
        );
        let _registration = active.register(&[9]).unwrap();
        let active_duplicate = active.register(&[9]).err().unwrap();
        assert_eq!(
            active_duplicate.0,
            kapsl_backend_abi::KAPSL_STATUS_INVALID_ARGUMENT
        );
    }
}

#[cfg(test)]
mod memory_tests;
#[cfg(test)]
mod session_policy_tests;
