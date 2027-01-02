//! ORT CUDA allocator forwarding to the backend ABI host.
//!
//! ORT registers one environment allocator per CUDA device, while Kapsl opens
//! one native adapter instance per model replica. The registry below therefore
//! owns one allocator per device and registers each model/replica host as a
//! distinct client. A scoped ORT call selects the exact client; allocations
//! made on an unscoped provider thread fail rather than being charged to an
//! unrelated model.

use crate::device::Device;
use kapsl_backend_abi::{
    KapslDeviceAllocationScopeV1, KapslDeviceAllocationV1, KapslDeviceFreeFn,
    KapslDeviceSynchronizeFn, KapslLogFn, KapslScopedDeviceAllocateFn,
    KapslScopedDeviceAllocationRequestV1, KapslSlice, KAPSL_ALLOCATION_SCOPE_MODEL,
    KAPSL_ALLOCATION_SCOPE_REPLICA, KAPSL_ALLOCATION_SCOPE_REQUEST,
    KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH, KAPSL_LOG_ERROR, KAPSL_MEMORY_CUDA, KAPSL_STATUS_OK,
};
use kapsl_llm::allocation_scope::{
    DeviceAllocationClass, DeviceAllocationScope, DeviceAllocationScopeGuard,
    DeviceAllocationScopeKind, DeviceAllocationScopeProvider,
};
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::sys as ort_sys;
use ort::AsPointer;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(feature = "scoped-provider-runtime")]
pub(crate) mod provider;
// These tests run ONNX Runtime inside the test binary. A build for the scoped
// provider runtime has none: it loads the runtime of a pack when a model loads.
#[cfg(all(
    test,
    kapsl_ort_refusal_throws,
    not(feature = "scoped-provider-runtime")
))]
mod refusal_tests;

pub(crate) const USE_ENV_ALLOCATORS_KEY: &str = "session.use_env_allocators";

const CUDA_ALLOCATION_ALIGNMENT: u64 = 256;

// ORT API 23 added callback fields after Reserve, but ort-sys rc.11 models
// only the API-22 prefix. Advertising 22 prevents ORT from reading beyond it.
const ORT_ALLOCATOR_ABI_VERSION: u32 = 22;

#[derive(Clone, Copy)]
pub(crate) struct HostDeviceCallbacks {
    user_data: usize,
    log: Option<KapslLogFn>,
    allocate_scoped: KapslScopedDeviceAllocateFn,
    free: KapslDeviceFreeFn,
    synchronize: KapslDeviceSynchronizeFn,
}

// SAFETY: ABI v1 host callbacks remain valid until adapter shutdown returns
// and are explicitly designed to be invoked by concurrent backend work.
unsafe impl Send for HostDeviceCallbacks {}
unsafe impl Sync for HostDeviceCallbacks {}

impl HostDeviceCallbacks {
    pub(crate) fn new(
        user_data: *mut c_void,
        log: Option<KapslLogFn>,
        allocate_scoped: KapslScopedDeviceAllocateFn,
        free: KapslDeviceFreeFn,
        synchronize: KapslDeviceSynchronizeFn,
    ) -> Self {
        Self {
            user_data: user_data as usize,
            log,
            allocate_scoped,
            free,
            synchronize,
        }
    }

    fn emit_error(self, message: &str) {
        if let Some(log) = self.log {
            // SAFETY: callback storage is retained by the matching adapter
            // instance and the message is borrowed only for this call.
            unsafe {
                log(
                    self.user_data as *mut c_void,
                    KAPSL_LOG_ERROR,
                    KapslSlice::from_bytes(message.as_bytes()),
                );
            }
        }
    }

    fn allocate(
        self,
        request: &KapslScopedDeviceAllocationRequestV1,
    ) -> Result<KapslDeviceAllocationV1, i32> {
        let mut allocation = KapslDeviceAllocationV1::empty();
        // SAFETY: the host table remains live and both values are valid for
        // this synchronous callback.
        let status = unsafe {
            (self.allocate_scoped)(self.user_data as *mut c_void, request, &mut allocation)
        };
        if status == KAPSL_STATUS_OK {
            Ok(allocation)
        } else {
            Err(status)
        }
    }

    fn free(self, allocation: &KapslDeviceAllocationV1) -> i32 {
        // SAFETY: allocation is the exact identity returned by this host.
        unsafe { (self.free)(self.user_data as *mut c_void, allocation) }
    }

    fn synchronize(self, device_id: u32) -> i32 {
        // SAFETY: the host table remains live through adapter shutdown.
        unsafe { (self.synchronize)(self.user_data as *mut c_void, device_id) }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct ClientKey {
    model_id: u32,
    replica_id: u32,
}

impl ClientKey {
    pub(crate) const fn new(model_id: u32, replica_id: u32) -> Self {
        Self {
            model_id,
            replica_id,
        }
    }
}

#[derive(Clone)]
struct AllocationContext {
    device_id: i32,
    client: ClientKey,
    allocation_class: u32,
    scope_kind: u32,
    scope_id: u64,
    request_ids: Vec<u64>,
    /// Counts the memory of the scope when its caller asked for it.
    meter: Option<Arc<RunMeter>>,
}

/// What the allocations of one scope hold, and the most they held at once.
/// ONNX Runtime may allocate and free on any thread, also after the scope.
#[derive(Default)]
pub(crate) struct RunMeter {
    held: AtomicUsize,
    peak: AtomicUsize,
}

impl RunMeter {
    pub(crate) fn peak(&self) -> usize {
        self.peak.load(Ordering::Relaxed)
    }

    fn count(self: Arc<Self>, bytes: usize) -> CountedBytes {
        let held = self.held.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak.fetch_max(held, Ordering::Relaxed);
        CountedBytes { meter: self, bytes }
    }
}

/// The bytes of one live allocation in the meter of its scope.
struct CountedBytes {
    meter: Arc<RunMeter>,
    bytes: usize,
}

impl Drop for CountedBytes {
    fn drop(&mut self) {
        self.meter.held.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

thread_local! {
    static ALLOCATION_CONTEXT: RefCell<Option<AllocationContext>> = const { RefCell::new(None) };
}

pub(crate) struct AllocationScope {
    previous: Option<AllocationContext>,
}

impl AllocationScope {
    fn enter(
        device_id: i32,
        client: ClientKey,
        allocation_class: u32,
        scope_kind: u32,
        scope_id: u64,
        request_ids: &[u64],
    ) -> Result<Self, String> {
        let scope = KapslDeviceAllocationScopeV1::new(
            scope_kind,
            scope_id,
            client.model_id,
            client.replica_id,
            request_ids,
        );
        if device_id < 0 || request_ids.contains(&0) || !scope.is_well_formed() {
            return Err("ORT governed allocator received an invalid allocation scope".to_string());
        }
        let previous = ALLOCATION_CONTEXT.with(|active| {
            active.borrow_mut().replace(AllocationContext {
                device_id,
                client,
                allocation_class,
                scope_kind,
                scope_id,
                request_ids: request_ids.to_vec(),
                meter: None,
            })
        });
        Ok(Self { previous })
    }

    /// Count what this scope allocates from now on. The scope must be the
    /// innermost one of the calling thread.
    pub(crate) fn measure(&self) -> Arc<RunMeter> {
        let meter = Arc::new(RunMeter::default());
        ALLOCATION_CONTEXT.with(|active| {
            if let Some(context) = active.borrow_mut().as_mut() {
                context.meter = Some(Arc::clone(&meter));
            }
        });
        meter
    }
}

impl Drop for AllocationScope {
    fn drop(&mut self) {
        ALLOCATION_CONTEXT.with(|active| *active.borrow_mut() = self.previous.take());
    }
}

#[derive(Clone)]
pub(crate) struct AllocationScopeBridge {
    device: Device,
    client: ClientKey,
    next_scope_id: Arc<AtomicU64>,
}

impl AllocationScopeBridge {
    pub(crate) fn new(device: Device, client: ClientKey) -> Self {
        Self {
            device,
            client,
            next_scope_id: Arc::new(AtomicU64::new(1)),
        }
    }

    pub(crate) fn enter_adapter_scope(
        &self,
        allocation_class: u32,
        request_ids: &[u64],
    ) -> Result<AllocationScope, String> {
        let scope_id = self
            .next_scope_id
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| "ORT governed allocation scope IDs exhausted".to_string())?;
        let scope_kind = match request_ids.len() {
            0 if allocation_class == kapsl_backend_abi::KAPSL_ALLOCATION_CLASS_WEIGHTS => {
                KAPSL_ALLOCATION_SCOPE_MODEL
            }
            0 => KAPSL_ALLOCATION_SCOPE_REPLICA,
            1 => KAPSL_ALLOCATION_SCOPE_REQUEST,
            _ => KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH,
        };
        AllocationScope::enter(
            self.device.engine,
            self.client,
            allocation_class,
            scope_kind,
            scope_id,
            request_ids,
        )
    }
}

impl DeviceAllocationScopeProvider for AllocationScopeBridge {
    fn enter(
        &self,
        scope: &DeviceAllocationScope,
    ) -> Result<Box<dyn DeviceAllocationScopeGuard>, String> {
        // `kapsl-llm` has CUDA's number for the device.
        if !scope.is_well_formed()
            || i32::try_from(scope.device_id).ok() != Some(self.device.cuda)
            || scope.model_id != self.client.model_id
            || scope.replica_id != self.client.replica_id
            || scope.request_ids.contains(&0)
        {
            return Err(
                "ORT generation allocation scope does not match its adapter instance".to_string(),
            );
        }
        let scope_kind = match scope.kind {
            DeviceAllocationScopeKind::Model => KAPSL_ALLOCATION_SCOPE_MODEL,
            DeviceAllocationScopeKind::Replica => KAPSL_ALLOCATION_SCOPE_REPLICA,
            DeviceAllocationScopeKind::Request => KAPSL_ALLOCATION_SCOPE_REQUEST,
            DeviceAllocationScopeKind::RequestBatch => KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH,
        };
        let allocation_class = match scope.allocation_class {
            DeviceAllocationClass::PersistentWeights => {
                kapsl_backend_abi::KAPSL_ALLOCATION_CLASS_WEIGHTS
            }
            DeviceAllocationClass::KvCache => kapsl_backend_abi::KAPSL_ALLOCATION_CLASS_KV,
            DeviceAllocationClass::TransientWorkspace => {
                kapsl_backend_abi::KAPSL_ALLOCATION_CLASS_WORKSPACE
            }
            DeviceAllocationClass::BlockTable | DeviceAllocationClass::RequestTransient => {
                kapsl_backend_abi::KAPSL_ALLOCATION_CLASS_REQUEST
            }
            DeviceAllocationClass::Other => kapsl_backend_abi::KAPSL_ALLOCATION_CLASS_OTHER,
        };
        AllocationScope::enter(
            self.device.engine,
            self.client,
            allocation_class,
            scope_kind,
            scope.scope_id,
            &scope.request_ids,
        )
        .map(|guard| Box::new(guard) as Box<dyn DeviceAllocationScopeGuard>)
    }
}

struct LiveAllocation {
    allocation: KapslDeviceAllocationV1,
    callbacks: HostDeviceCallbacks,
    client: ClientKey,
    // Set only for allocations of the scoped provider runtime.
    #[cfg_attr(not(feature = "scoped-provider-runtime"), allow(dead_code))]
    provider_id: Option<u64>,
    // Held only to be dropped: that takes the bytes off the scope's meter.
    _counted: Option<CountedBytes>,
}

// SAFETY: the opaque device pointer is never dereferenced here. The matching
// host callbacks are the sole authority that consumes it.
unsafe impl Send for LiveAllocation {}

#[derive(Default)]
struct AllocatorInner {
    clients: HashMap<ClientKey, HostDeviceCallbacks>,
    live: HashMap<usize, LiveAllocation>,
}

struct AllocatorState {
    /// Names the device by CUDA's number, the one of ONNX Runtime's sessions.
    memory_info: MemoryInfo,
    /// The engine's number, as in every `device_id` of this file.
    device_id: i32,
    inner: Arc<Mutex<AllocatorInner>>,
}

/// Decides one allocation: a pointer, or null to refuse it.
type AllocateFn =
    unsafe extern "system" fn(this_: *mut ort_sys::OrtAllocator, size: usize) -> *mut c_void;
type FreeFn = unsafe extern "system" fn(this_: *mut ort_sys::OrtAllocator, pointer: *mut c_void);
type InfoFn =
    unsafe extern "system" fn(this_: *const ort_sys::OrtAllocator) -> *const ort_sys::OrtMemoryInfo;

// allocator/refusal.cpp. ONNX Runtime calls these two. Rust only puts them in
// the table and never calls them, because they throw.
#[cfg(kapsl_ort_refusal_throws)]
extern "system" {
    fn kapsl_ort_alloc_or_throw(this_: *mut ort_sys::OrtAllocator, size: usize) -> *mut c_void;
    fn kapsl_ort_reserve_or_throw(this_: *const ort_sys::OrtAllocator, size: usize) -> *mut c_void;
}

// allocator/refusal.cpp finds `RefusableOrtAllocator::allocate` by this size.
const _: () = assert!(
    std::mem::size_of::<ort_sys::OrtAllocator>() == 5 * std::mem::size_of::<usize>(),
    "OrtAllocator is a version number and four functions"
);

/// The allocator table ONNX Runtime is handed, with the function that
/// decides an allocation behind it.
///
/// ONNX Runtime expects a refused allocation as a C++ exception: its own
/// allocators throw, and the run that asked ends with an error. Many of its
/// kernels use a null pointer without a check. Where the build sets
/// `kapsl_ort_refusal_throws` (build.rs), `Alloc` and `Reserve` are the C++
/// functions of allocator/refusal.cpp, which call `allocate` and throw
/// `std::bad_alloc` when it returns null. Elsewhere a refusal stays a null
/// pointer.
#[repr(C)]
struct RefusableOrtAllocator {
    // MUST remain first: ORT retains a pointer to this vtable and callbacks
    // cast it back to the containing allocation.
    ort: ort_sys::OrtAllocator,
    // MUST remain second: allocator/refusal.cpp reads it at this offset.
    allocate: AllocateFn,
}

impl RefusableOrtAllocator {
    fn new(allocate: AllocateFn, free: FreeFn, info: InfoFn) -> Self {
        Self {
            ort: ort_sys::OrtAllocator {
                version: ORT_ALLOCATOR_ABI_VERSION,
                #[cfg(kapsl_ort_refusal_throws)]
                Alloc: Some(kapsl_ort_alloc_or_throw),
                #[cfg(not(kapsl_ort_refusal_throws))]
                Alloc: Some(allocate),
                Free: Some(free),
                Info: Some(info),
                #[cfg(kapsl_ort_refusal_throws)]
                Reserve: Some(kapsl_ort_reserve_or_throw),
                #[cfg(not(kapsl_ort_refusal_throws))]
                Reserve: Some(reserve_or_null),
            },
            allocate,
        }
    }
}

/// `Reserve` where a refusal stays a null pointer: the same path as `Alloc`.
#[cfg(not(kapsl_ort_refusal_throws))]
unsafe extern "system" fn reserve_or_null(
    this_: *const ort_sys::OrtAllocator,
    size: usize,
) -> *mut c_void {
    if this_.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: ORT passes the registered table, which is the first field of a
    // pinned RefusableOrtAllocator, and `allocate` takes that same pointer.
    unsafe {
        let allocate = (*this_.cast::<RefusableOrtAllocator>()).allocate;
        allocate(this_.cast_mut(), size)
    }
}

#[repr(C)]
struct HostOrtAllocator {
    // MUST remain first: ORT retains a pointer to this table and callbacks
    // cast it back to the containing allocation.
    table: RefusableOrtAllocator,
    state: AllocatorState,
}

// SAFETY: callbacks serialize mutable state through `inner`; memory info is
// immutable and the registry pins this allocation at a stable address.
unsafe impl Send for HostOrtAllocator {}

fn emit_error(state: &Mutex<AllocatorInner>, message: &str) {
    let callback = state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clients
        .values()
        .next()
        .copied();
    if let Some(callback) = callback {
        callback.emit_error(message);
    }
}

fn allocate_scoped(device_id: i32, state: &Mutex<AllocatorInner>, size: usize) -> *mut c_void {
    let context = ALLOCATION_CONTEXT.with(|active| active.borrow().clone());
    let Some(context) = context.filter(|context| context.device_id == device_id) else {
        emit_error(
            state,
            &format!(
                "ORT governed allocator on device {device_id} rejected an unscoped allocation of {size} bytes"
            ),
        );
        return std::ptr::null_mut();
    };
    allocate_with_context(state, &context, size, CUDA_ALLOCATION_ALIGNMENT, None)
}

fn allocate_with_context(
    state: &Mutex<AllocatorInner>,
    context: &AllocationContext,
    size: usize,
    alignment: u64,
    provider_id: Option<u64>,
) -> *mut c_void {
    if size == 0 || alignment == 0 || !alignment.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let mut inner = state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(callbacks) = inner.clients.get(&context.client).copied() else {
        drop(inner);
        emit_error(
            state,
            "ORT governed allocator rejected an allocation for an inactive client",
        );
        return std::ptr::null_mut();
    };
    let Ok(bytes) = u64::try_from(size) else {
        callbacks.emit_error("ORT governed allocation exceeds the backend ABI byte range");
        return std::ptr::null_mut();
    };
    let scope = KapslDeviceAllocationScopeV1::new(
        context.scope_kind,
        context.scope_id,
        context.client.model_id,
        context.client.replica_id,
        &context.request_ids,
    );
    let request = KapslScopedDeviceAllocationRequestV1::new(
        context.device_id as u32,
        KAPSL_MEMORY_CUDA,
        context.allocation_class,
        scope,
        bytes,
        alignment,
    );
    let allocation = match callbacks.allocate(&request) {
        Ok(allocation) => allocation,
        Err(status) => {
            callbacks.emit_error(&format!(
                "ORT governed allocation of {size} bytes was rejected with status {status}"
            ));
            return std::ptr::null_mut();
        }
    };
    let pointer = allocation.device_ptr as usize;
    let valid = allocation.struct_size >= std::mem::size_of::<KapslDeviceAllocationV1>() as u32
        && allocation.reserved == 0
        && allocation.allocation_id != 0
        && pointer != 0
        && allocation.granted_bytes >= bytes
        && (pointer as u64).is_multiple_of(alignment);
    if !valid || inner.live.contains_key(&pointer) {
        let _ = callbacks.free(&allocation);
        callbacks.emit_error(
            "ORT governed allocator received an invalid or duplicate host allocation identity",
        );
        return std::ptr::null_mut();
    }
    inner.live.insert(
        pointer,
        LiveAllocation {
            allocation,
            callbacks,
            client: context.client,
            provider_id,
            _counted: context
                .meter
                .clone()
                .map(|meter| meter.count(allocation.granted_bytes as usize)),
        },
    );
    pointer as *mut c_void
}

fn free_scoped(state: &Mutex<AllocatorInner>, pointer: *mut c_void) {
    let mut inner = state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(live) = inner.live.remove(&(pointer as usize)) else {
        drop(inner);
        emit_error(
            state,
            "ORT governed allocator rejected a free for an unknown pointer",
        );
        return;
    };
    let status = live.callbacks.free(&live.allocation);
    if status != KAPSL_STATUS_OK {
        live.callbacks.emit_error(&format!(
            "ORT governed free was rejected with status {status}"
        ));
        inner.live.insert(pointer as usize, live);
    }
}

/// The governed allocator's [`AllocateFn`]. Null when the host refuses.
unsafe extern "system" fn host_alloc(
    this_: *mut ort_sys::OrtAllocator,
    size: usize,
) -> *mut c_void {
    catch_unwind(AssertUnwindSafe(|| {
        if this_.is_null() || size == 0 {
            return std::ptr::null_mut();
        }
        // SAFETY: ORT passes the registered vtable pointer, which is the first
        // field of a registry-pinned HostOrtAllocator.
        let state = unsafe { &(*(this_.cast::<HostOrtAllocator>())).state };
        allocate_scoped(state.device_id, &state.inner, size)
    }))
    .unwrap_or(std::ptr::null_mut())
}

unsafe extern "system" fn host_free(this_: *mut ort_sys::OrtAllocator, pointer: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if this_.is_null() || pointer.is_null() {
            return;
        }
        // SAFETY: same registered-vtable invariant as host_alloc.
        let state = unsafe { &(*(this_.cast::<HostOrtAllocator>())).state };
        free_scoped(&state.inner, pointer);
    }));
}

unsafe extern "system" fn host_info(
    this_: *const ort_sys::OrtAllocator,
) -> *const ort_sys::OrtMemoryInfo {
    if this_.is_null() {
        return std::ptr::null();
    }
    // SAFETY: ORT passes the registered, registry-pinned vtable pointer.
    let state = unsafe { &(*(this_.cast::<HostOrtAllocator>())).state };
    state.memory_info.ptr()
}

struct Registration {
    environment: Arc<ort::environment::Environment>,
    allocator: Box<HostOrtAllocator>,
}

static REGISTRY: OnceLock<Mutex<HashMap<i32, Registration>>> = OnceLock::new();

fn registry() -> &'static Mutex<HashMap<i32, Registration>> {
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn status_to_result(status: ort_sys::OrtStatusPtr) -> Result<(), String> {
    if status.0.is_null() {
        return Ok(());
    }
    // SAFETY: ORT owns a valid error status and message until ReleaseStatus.
    unsafe {
        let message = CStr::from_ptr((ort::api().GetErrorMessage)(status.0))
            .to_string_lossy()
            .into_owned();
        (ort::api().ReleaseStatus)(status.0);
        Err(message)
    }
}

pub(crate) struct AllocatorLease {
    device_id: i32,
    client: ClientKey,
    callbacks: HostDeviceCallbacks,
    #[cfg(feature = "scoped-provider-runtime")]
    provider_allocator: Box<provider::ProviderAllocator>,
}

impl AllocatorLease {
    #[cfg(feature = "scoped-provider-runtime")]
    pub(crate) fn provider_allocator_address(&self) -> String {
        self.provider_allocator.address()
    }
    // The caller must first drain its requests and drop its ORT sessions and
    // values. Keep the client registered so a later load can use fresh scopes.
    pub(crate) fn reclaim(&self) -> Result<(), String> {
        reclaim_client_allocations(self.device_id, self.client, self.callbacks)
    }
}

impl Drop for AllocatorLease {
    fn drop(&mut self) {
        if let Err(error) = unregister_client(self.device_id, self.client, self.callbacks) {
            self.callbacks.emit_error(&error);
        }
    }
}

pub(crate) fn register_client(
    device: Device,
    client: ClientKey,
    callbacks: HostDeviceCallbacks,
) -> Result<AllocatorLease, String> {
    #[cfg(feature = "scoped-provider-runtime")]
    crate::provider_runtime::initialize()?;
    let device_id = device.engine;
    let mut registry = registry()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(registration) = registry.get_mut(&device_id) {
        let mut inner = registration
            .allocator
            .state
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if inner.clients.contains_key(&client) {
            return Err(format!(
                "ORT governed allocator client {}/{} is already registered on device {device_id}",
                client.model_id, client.replica_id
            ));
        }
        inner.clients.insert(client, callbacks);
        #[cfg(feature = "scoped-provider-runtime")]
        let provider_allocator = provider::ProviderAllocator::new(
            device_id,
            client,
            Arc::clone(&registration.allocator.state.inner),
        );
        return Ok(AllocatorLease {
            device_id,
            client,
            callbacks,
            #[cfg(feature = "scoped-provider-runtime")]
            provider_allocator,
        });
    }

    let environment = ort::environment::get_environment()
        .map_err(|error| format!("obtain shared ORT environment: {error}"))?;
    let memory_info = MemoryInfo::new(
        AllocationDevice::CUDA,
        device.cuda,
        AllocatorType::Device,
        MemoryType::Default,
    )
    .map_err(|error| format!("create ORT CUDA memory info: {error}"))?;
    let mut clients = HashMap::new();
    clients.insert(client, callbacks);
    let mut allocator = Box::new(HostOrtAllocator {
        table: RefusableOrtAllocator::new(host_alloc, host_free, host_info),
        state: AllocatorState {
            memory_info,
            device_id,
            inner: Arc::new(Mutex::new(AllocatorInner {
                clients,
                live: HashMap::new(),
            })),
        },
    });
    // SAFETY: the Box pins the allocator until successful unregistration.
    let status = unsafe {
        (ort::api().RegisterAllocator)(environment.ptr().cast_mut(), &mut allocator.table.ort)
    };
    status_to_result(status).map_err(|error| format!("ORT RegisterAllocator failed: {error}"))?;
    #[cfg(feature = "scoped-provider-runtime")]
    let provider_allocator =
        provider::ProviderAllocator::new(device_id, client, Arc::clone(&allocator.state.inner));
    registry.insert(
        device_id,
        Registration {
            environment,
            allocator,
        },
    );
    Ok(AllocatorLease {
        device_id,
        client,
        callbacks,
        #[cfg(feature = "scoped-provider-runtime")]
        provider_allocator,
    })
}

fn reclaim_client_allocations(
    device_id: i32,
    client: ClientKey,
    callbacks: HostDeviceCallbacks,
) -> Result<(), String> {
    let state = {
        let registry = registry()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let registration = registry.get(&device_id).ok_or_else(|| {
            format!("ORT governed allocator for device {device_id} was already unregistered")
        })?;
        Arc::clone(&registration.allocator.state.inner)
    };
    // Do not hold the registry/allocator lock across synchronization: another
    // model may need its allocator callbacks to finish outstanding work.
    let status = callbacks.synchronize(device_id as u32);
    if status != KAPSL_STATUS_OK {
        return Err(format!(
            "device synchronization failed with status {status}"
        ));
    }
    let allocations = {
        let mut inner = state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let pointers = inner
            .live
            .iter()
            .filter_map(|(pointer, live)| (live.client == client).then_some(*pointer))
            .collect::<Vec<_>>();
        pointers
            .into_iter()
            .filter_map(|pointer| inner.live.remove(&pointer).map(|live| (pointer, live)))
            .collect::<Vec<_>>()
    };
    let mut errors = Vec::new();
    for (pointer, live) in allocations {
        let status = live.callbacks.free(&live.allocation);
        if status != KAPSL_STATUS_OK {
            errors.push(format!(
                "free allocation {} failed with status {status}",
                live.allocation.allocation_id
            ));
            // A failed host free retains its storage and charge; the address
            // cannot be assigned to another client. Retain its exact identity
            // for the next unload attempt.
            state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .live
                .insert(pointer, live);
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

fn unregister_client(
    device_id: i32,
    client: ClientKey,
    callbacks: HostDeviceCallbacks,
) -> Result<(), String> {
    let mut errors = reclaim_client_allocations(device_id, client, callbacks)
        .err()
        .into_iter()
        .collect::<Vec<_>>();
    let mut registry = registry()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(registration) = registry.get_mut(&device_id) else {
        return Err(format!(
            "ORT governed allocator for device {device_id} was already unregistered"
        ));
    };
    let clients_remaining = {
        let mut inner = registration
            .allocator
            .state
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Shutdown is terminal. If cleanup still fails, the host keeps the
        // authoritative allocation handles and performs final reclamation or
        // quarantine. Detach this client's callback pointers before the host
        // destroys its user_data; other clients must never invoke them later.
        let before = inner.live.len();
        inner.live.retain(|_, live| live.client != client);
        let retained_by_host = before - inner.live.len();
        if retained_by_host != 0 {
            errors.push(format!(
                "host retains {retained_by_host} allocations after failed terminal cleanup"
            ));
        }
        if inner.clients.remove(&client).is_none() {
            return Err(format!(
                "ORT governed allocator client {}/{} was already unregistered on device {device_id}",
                client.model_id, client.replica_id
            ));
        }
        !inner.clients.is_empty()
    };

    if !clients_remaining {
        // SAFETY: every client and live allocation has been removed, so ORT
        // can no longer legally call this allocator after unregistration.
        let status = unsafe {
            (ort::api().UnregisterAllocator)(
                registration.environment.ptr().cast_mut(),
                registration.allocator.state.memory_info.ptr(),
            )
        };
        match status_to_result(status) {
            Ok(()) => {
                registry.remove(&device_id);
            }
            Err(error) => errors.push(format!("ORT UnregisterAllocator failed: {error}")),
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "ORT governed allocator shutdown on device {device_id}: {}",
            errors.join("; ")
        ))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::device::FIRST;
    use kapsl_backend_abi::{
        KAPSL_ALLOCATION_CLASS_WEIGHTS, KAPSL_ALLOCATION_CLASS_WORKSPACE,
        KAPSL_STATUS_BACKEND_ERROR, KAPSL_STATUS_INVALID_ARGUMENT,
    };
    use std::alloc::{alloc, dealloc, Layout};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

    struct HostAllocation {
        pointer: usize,
        layout: Layout,
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    pub(super) struct ObservedRequest {
        pub(super) device_id: u32,
        pub(super) allocation_class: u32,
        pub(super) scope_kind: u32,
        pub(super) scope_id: u64,
        pub(super) model_id: u32,
        pub(super) replica_id: u32,
        pub(super) request_ids: Vec<u64>,
        pub(super) bytes: u64,
        pub(super) alignment: u64,
    }

    #[derive(Default)]
    pub(crate) struct HostProbe {
        next_id: AtomicU64,
        pub(super) requests: Mutex<Vec<ObservedRequest>>,
        live: Mutex<HashMap<u64, HostAllocation>>,
        pub(super) logs: Mutex<Vec<String>>,
        pub(super) synchronizations: AtomicUsize,
        synchronized_device: AtomicU32,
        pub(super) free_attempts: AtomicUsize,
        pub(super) fail_synchronize: AtomicBool,
        pub(super) fail_free: AtomicBool,
        pub(super) reject_allocations: AtomicBool,
    }

    impl Drop for HostProbe {
        fn drop(&mut self) {
            let live = self
                .live
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .drain()
                .map(|(_, allocation)| allocation)
                .collect::<Vec<_>>();
            for allocation in live {
                // SAFETY: every pointer was created with this exact layout.
                unsafe { dealloc(allocation.pointer as *mut u8, allocation.layout) };
            }
        }
    }

    unsafe extern "C" fn test_allocate(
        user_data: *mut c_void,
        request: *const KapslScopedDeviceAllocationRequestV1,
        allocation_out: *mut KapslDeviceAllocationV1,
    ) -> i32 {
        if user_data.is_null() || request.is_null() || allocation_out.is_null() {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: test callbacks receive pointers retained by this test.
        let probe = unsafe { &*user_data.cast::<HostProbe>() };
        if probe.reject_allocations.load(Ordering::Relaxed) {
            return KAPSL_STATUS_BACKEND_ERROR;
        }
        let request = unsafe { *request };
        if !request.is_well_formed() {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: the adapter retains the request-ID slice for this callback.
        let Some(request_ids) = (unsafe { request.scope.request_ids() }) else {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        };
        let Ok(size) = usize::try_from(request.bytes) else {
            return KAPSL_STATUS_BACKEND_ERROR;
        };
        let Ok(alignment) = usize::try_from(request.alignment) else {
            return KAPSL_STATUS_BACKEND_ERROR;
        };
        let Ok(layout) = Layout::from_size_align(size, alignment) else {
            return KAPSL_STATUS_BACKEND_ERROR;
        };
        // SAFETY: layout is non-zero and valid; test_free owns deallocation.
        let pointer = unsafe { alloc(layout) };
        if pointer.is_null() {
            return KAPSL_STATUS_BACKEND_ERROR;
        }
        let allocation_id = probe.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        probe
            .requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(ObservedRequest {
                device_id: request.device_id,
                allocation_class: request.allocation_class,
                scope_kind: request.scope.scope_kind,
                scope_id: request.scope.scope_id,
                model_id: request.scope.model_id,
                replica_id: request.scope.replica_id,
                request_ids: request_ids.to_vec(),
                bytes: request.bytes,
                alignment: request.alignment,
            });
        probe
            .live
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                allocation_id,
                HostAllocation {
                    pointer: pointer as usize,
                    layout,
                },
            );
        // SAFETY: allocation_out was checked and is writable for this call.
        unsafe {
            *allocation_out = KapslDeviceAllocationV1 {
                struct_size: std::mem::size_of::<KapslDeviceAllocationV1>() as u32,
                reserved: 0,
                allocation_id,
                device_ptr: pointer.cast(),
                granted_bytes: request.bytes,
            }
        };
        KAPSL_STATUS_OK
    }

    unsafe extern "C" fn test_free(
        user_data: *mut c_void,
        allocation: *const KapslDeviceAllocationV1,
    ) -> i32 {
        if user_data.is_null() || allocation.is_null() {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: test callbacks receive pointers retained by this test.
        let probe = unsafe { &*user_data.cast::<HostProbe>() };
        let allocation = unsafe { *allocation };
        probe.free_attempts.fetch_add(1, Ordering::Relaxed);
        if probe.fail_free.load(Ordering::Relaxed) {
            return KAPSL_STATUS_BACKEND_ERROR;
        }
        let Some(host) = probe
            .live
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&allocation.allocation_id)
        else {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        };
        if host.pointer != allocation.device_ptr as usize
            || host.layout.size() as u64 != allocation.granted_bytes
        {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: pointer and layout are the exact pair created by test_allocate.
        unsafe { dealloc(host.pointer as *mut u8, host.layout) };
        KAPSL_STATUS_OK
    }

    unsafe extern "C" fn test_synchronize(user_data: *mut c_void, device_id: u32) -> i32 {
        if user_data.is_null() {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: the test retains its probe through this callback.
        let probe = unsafe { &*user_data.cast::<HostProbe>() };
        probe.synchronizations.fetch_add(1, Ordering::Relaxed);
        probe
            .synchronized_device
            .store(device_id, Ordering::Relaxed);
        if probe.fail_synchronize.load(Ordering::Relaxed) {
            KAPSL_STATUS_BACKEND_ERROR
        } else {
            KAPSL_STATUS_OK
        }
    }

    unsafe extern "C" fn test_log(user_data: *mut c_void, _level: u32, message: KapslSlice) {
        if user_data.is_null() {
            return;
        }
        // SAFETY: the test retains its probe and the message for this call.
        let probe = unsafe { &*user_data.cast::<HostProbe>() };
        let message = unsafe { message.as_bytes() }
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .unwrap_or("invalid log message")
            .to_string();
        probe
            .logs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(message);
    }

    pub(crate) fn callbacks(probe: &HostProbe) -> HostDeviceCallbacks {
        HostDeviceCallbacks::new(
            (probe as *const HostProbe).cast_mut().cast(),
            Some(test_log),
            test_allocate,
            test_free,
            test_synchronize,
        )
    }

    pub(crate) fn generation_manifest() -> kapsl_core::Manifest {
        let metadata: serde_json::Value =
            serde_json::from_str(include_str!("../examples/tiny-gpt2-tensorrt-metadata.json"))
                .unwrap();
        serde_json::from_value(serde_json::json!({
            "project_name": "allocator-test", "framework": "onnx", "version": "1",
            "created_at": "2026-09-11", "model_file": "model.onnx",
            "format": "onnx", "model_type": "causal-lm", "task": "generate",
            "metadata": metadata
        }))
        .unwrap()
    }

    fn retain_test_allocation(client: ClientKey, scope_id: u64) {
        let _scope = AllocationScope::enter(
            0,
            client,
            KAPSL_ALLOCATION_CLASS_WEIGHTS,
            KAPSL_ALLOCATION_SCOPE_MODEL,
            scope_id,
            &[],
        )
        .unwrap();
        let registry = registry().lock().unwrap();
        let state = &registry.get(&0).unwrap().allocator.state.inner;
        assert!(!allocate_scoped(0, state, 512).is_null());
    }

    #[cfg(feature = "profile-tensorrt10")]
    #[test]
    fn generation_adapter_rejects_unconfigured_files_and_still_unloads_cleanly() {
        let probe = Box::new(HostProbe::default());
        let backend = crate::generation::GenerationBackend::new_accelerator(
            FIRST,
            205,
            0,
            callbacks(&probe),
            &generation_manifest(),
        )
        .unwrap();
        let root = tempfile::tempdir().unwrap();
        let model = root.path().join("unconfigured.onnx");
        std::fs::write(&model, b"not an ONNX graph").unwrap();
        for _ in 0..2 {
            let (status, error) = backend.load(&model).unwrap_err();
            assert_eq!(status, KAPSL_STATUS_INVALID_ARGUMENT);
            assert!(
                error.contains("no explicit TensorRT generation profiles"),
                "{error}"
            );
            backend.unload().unwrap();
        }
        assert!(probe.requests.lock().unwrap().is_empty());
        assert!(probe.live.lock().unwrap().is_empty());
        assert!(probe.synchronizations.load(Ordering::Relaxed) >= 4);
    }

    #[test]
    fn unload_releases_retained_allocations_before_host_reclamation_and_isolates_replicas() {
        use crate::{generation::GenerationBackend, model::OrtBackend};

        let first = Box::new(HostProbe::default());
        let second = Box::new(HostProbe::default());
        let first_key = ClientKey::new(201, 0);
        let second_key = ClientKey::new(201, 1);
        let generation = GenerationBackend::new_accelerator(
            FIRST,
            201,
            0,
            callbacks(&first),
            &generation_manifest(),
        )
        .unwrap();
        let stateless =
            OrtBackend::new_accelerator(Default::default(), FIRST, 201, 1, callbacks(&second))
                .unwrap();
        retain_test_allocation(first_key, 1);
        retain_test_allocation(second_key, 1);

        generation.unload().unwrap();
        assert!(first.live.lock().unwrap().is_empty());
        assert_eq!(second.live.lock().unwrap().len(), 1);
        assert_eq!(first.free_attempts.load(Ordering::Relaxed), 1);
        generation.unload().unwrap();
        assert_eq!(first.free_attempts.load(Ordering::Relaxed), 1);

        // The same instance can acquire a new model scope after unloading.
        retain_test_allocation(first_key, 2);
        generation.unload().unwrap();
        stateless.unload().unwrap();
        assert!(first.live.lock().unwrap().is_empty());
        assert!(second.live.lock().unwrap().is_empty());
        drop(generation);
        drop(stateless);
        assert_eq!(first.free_attempts.load(Ordering::Relaxed), 2);
        assert_eq!(second.free_attempts.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn unload_retries_failed_synchronization_and_frees_without_losing_handles() {
        let probe = Box::new(HostProbe::default());
        let backend = crate::generation::GenerationBackend::new_accelerator(
            FIRST,
            202,
            0,
            callbacks(&probe),
            &generation_manifest(),
        )
        .unwrap();
        retain_test_allocation(ClientKey::new(202, 0), 1);
        probe.fail_synchronize.store(true, Ordering::Relaxed);
        assert!(backend.unload().is_err());
        assert_eq!(probe.free_attempts.load(Ordering::Relaxed), 0);
        assert_eq!(probe.live.lock().unwrap().len(), 1);

        probe.fail_synchronize.store(false, Ordering::Relaxed);
        probe.fail_free.store(true, Ordering::Relaxed);
        assert!(backend.unload().is_err());
        assert_eq!(probe.free_attempts.load(Ordering::Relaxed), 1);
        assert_eq!(probe.live.lock().unwrap().len(), 1);
        probe.fail_free.store(false, Ordering::Relaxed);
        backend.unload().unwrap();
        assert!(probe.live.lock().unwrap().is_empty());
        drop(backend);
        assert_eq!(probe.free_attempts.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn terminal_cleanup_failure_leaves_storage_to_host_and_detaches_dead_callbacks() {
        let first = Box::new(HostProbe::default());
        let second = Box::new(HostProbe::default());
        let first_key = ClientKey::new(203, 0);
        let second_key = ClientKey::new(204, 0);
        let first_backend = crate::generation::GenerationBackend::new_accelerator(
            FIRST,
            203,
            0,
            callbacks(&first),
            &generation_manifest(),
        )
        .unwrap();
        let second_backend = crate::generation::GenerationBackend::new_accelerator(
            FIRST,
            204,
            0,
            callbacks(&second),
            &generation_manifest(),
        )
        .unwrap();
        retain_test_allocation(first_key, 1);
        retain_test_allocation(second_key, 1);
        first.fail_synchronize.store(true, Ordering::Relaxed);
        drop(first_backend);
        assert_eq!(first.free_attempts.load(Ordering::Relaxed), 0);
        assert_eq!(first.live.lock().unwrap().len(), 1);
        {
            let registry = registry().lock().unwrap();
            let inner = registry
                .get(&0)
                .unwrap()
                .allocator
                .state
                .inner
                .lock()
                .unwrap();
            assert!(!inner.clients.contains_key(&first_key));
            assert!(inner.live.values().all(|live| live.client != first_key));
        }
        second_backend.unload().unwrap();
        assert!(second.live.lock().unwrap().is_empty());
        assert_eq!(first.live.lock().unwrap().len(), 1);
        assert!(first
            .logs
            .lock()
            .unwrap()
            .iter()
            .any(|line| line.contains("synchronization failed")));
    }

    #[test]
    fn scoped_allocations_route_to_the_exact_model_replica_and_free_identity() {
        let first = Box::new(HostProbe::default());
        let second = Box::new(HostProbe::default());
        let first_key = ClientKey::new(11, 2);
        let second_key = ClientKey::new(19, 4);
        let state = Mutex::new(AllocatorInner {
            clients: HashMap::from([
                (first_key, callbacks(&first)),
                (second_key, callbacks(&second)),
            ]),
            live: HashMap::new(),
        });

        assert!(allocate_scoped(0, &state, 512).is_null());
        let logged_unscoped = [&first, &second].into_iter().any(|probe| {
            probe
                .logs
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .iter()
                .any(|message| message.contains("unscoped allocation"))
        });
        assert!(logged_unscoped);

        let first_pointer = {
            let _scope = AllocationScope::enter(
                0,
                first_key,
                KAPSL_ALLOCATION_CLASS_WEIGHTS,
                KAPSL_ALLOCATION_SCOPE_MODEL,
                1,
                &[],
            )
            .unwrap();
            allocate_scoped(0, &state, 513)
        };
        assert!(!first_pointer.is_null());
        assert_eq!((first_pointer as usize) % 256, 0);

        let second_pointer = {
            let _outer = AllocationScope::enter(
                0,
                first_key,
                KAPSL_ALLOCATION_CLASS_WEIGHTS,
                KAPSL_ALLOCATION_SCOPE_MODEL,
                2,
                &[],
            )
            .unwrap();
            let _inner = AllocationScope::enter(
                0,
                second_key,
                KAPSL_ALLOCATION_CLASS_WORKSPACE,
                KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH,
                3,
                &[71, 72],
            )
            .unwrap();
            allocate_scoped(0, &state, 1024)
        };
        assert!(!second_pointer.is_null());

        let first_request = first
            .requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())[0]
            .clone();
        assert_eq!(first_request.device_id, 0);
        assert_eq!(first_request.model_id, 11);
        assert_eq!(first_request.replica_id, 2);
        assert_eq!(first_request.scope_kind, KAPSL_ALLOCATION_SCOPE_MODEL);
        assert_eq!(first_request.scope_id, 1);
        assert!(first_request.request_ids.is_empty());
        assert_eq!(
            first_request.allocation_class,
            KAPSL_ALLOCATION_CLASS_WEIGHTS
        );
        assert_eq!(first_request.bytes, 513);
        assert_eq!(first_request.alignment, 256);

        let second_request = second
            .requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())[0]
            .clone();
        assert_eq!(second_request.model_id, 19);
        assert_eq!(second_request.replica_id, 4);
        assert_eq!(
            second_request.scope_kind,
            KAPSL_ALLOCATION_SCOPE_REQUEST_BATCH
        );
        assert_eq!(second_request.scope_id, 3);
        assert_eq!(second_request.request_ids, [71, 72]);
        assert_eq!(
            second_request.allocation_class,
            KAPSL_ALLOCATION_CLASS_WORKSPACE
        );

        free_scoped(&state, first_pointer);
        free_scoped(&state, second_pointer);
        assert!(state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .live
            .is_empty());
        assert!(first
            .live
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty());
        assert!(second
            .live
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty());
    }

    #[test]
    fn a_measured_scope_reports_the_most_its_allocations_held_at_once() {
        let probe = Box::new(HostProbe::default());
        let client = ClientKey::new(31, 0);
        let bridge = AllocationScopeBridge::new(FIRST, client);
        let state = Mutex::new(AllocatorInner {
            clients: HashMap::from([(client, callbacks(&probe))]),
            live: HashMap::new(),
        });
        let run = bridge
            .enter_adapter_scope(KAPSL_ALLOCATION_CLASS_WORKSPACE, &[5])
            .unwrap();
        // Memory taken before the scope is measured is not the run's.
        let earlier = allocate_scoped(0, &state, 4096);
        let meter = run.measure();
        let first = allocate_scoped(0, &state, 1024);
        let second = allocate_scoped(0, &state, 512);
        free_scoped(&state, first);
        let third = allocate_scoped(0, &state, 256);
        assert_eq!(meter.peak(), 1536);

        {
            // A session made during the run loads weights, which stay.
            let _weights = bridge
                .enter_adapter_scope(KAPSL_ALLOCATION_CLASS_WEIGHTS, &[5])
                .unwrap();
            assert!(!allocate_scoped(0, &state, 8192).is_null());
        }
        // A refused allocation holds nothing.
        probe.reject_allocations.store(true, Ordering::Relaxed);
        assert!(allocate_scoped(0, &state, 8192).is_null());
        probe.reject_allocations.store(false, Ordering::Relaxed);
        assert_eq!(meter.peak(), 1536);

        // A free the host rejects keeps the memory, and its count.
        probe.fail_free.store(true, Ordering::Relaxed);
        free_scoped(&state, second);
        probe.fail_free.store(false, Ordering::Relaxed);
        assert_eq!(meter.held.load(Ordering::Relaxed), 768);

        // Memory may outlive the scope that took it.
        drop(run);
        for pointer in [earlier, second, third] {
            free_scoped(&state, pointer);
        }
        assert_eq!(meter.held.load(Ordering::Relaxed), 0);
        assert_eq!(meter.peak(), 1536);
    }

    #[test]
    fn generation_bridge_preserves_scope_identity_and_rejects_foreign_owners() {
        let bridge = AllocationScopeBridge::new(FIRST, ClientKey::new(11, 2));
        let scope = DeviceAllocationScope {
            kind: DeviceAllocationScopeKind::Request,
            scope_id: 44,
            device_id: 0,
            model_id: 11,
            replica_id: 2,
            allocation_class: DeviceAllocationClass::KvCache,
            request_ids: vec![91],
        };
        let guard = DeviceAllocationScopeProvider::enter(&bridge, &scope).unwrap();
        let active = ALLOCATION_CONTEXT.with(|context| context.borrow().clone().unwrap());
        assert_eq!(active.scope_kind, KAPSL_ALLOCATION_SCOPE_REQUEST);
        assert_eq!(active.scope_id, 44);
        assert_eq!(
            active.allocation_class,
            kapsl_backend_abi::KAPSL_ALLOCATION_CLASS_KV
        );
        assert_eq!(active.request_ids, [91]);
        drop(guard);
        assert!(ALLOCATION_CONTEXT.with(|context| context.borrow().is_none()));

        let mut foreign = scope;
        foreign.replica_id = 3;
        assert!(DeviceAllocationScopeProvider::enter(&bridge, &foreign).is_err());
    }

    /// ONNX Runtime and `kapsl-llm` know the device by CUDA's number, and the
    /// engine by its own.
    #[test]
    fn the_host_gets_the_engines_number_and_onnx_runtime_gets_cudas() {
        let probe = Box::new(HostProbe::default());
        let client = ClientKey::new(41, 0);
        // Numbers no other test registers in the shared ORT environment.
        let device = Device { engine: 7, cuda: 5 };
        let lease = register_client(device, client, callbacks(&probe)).unwrap();
        let bridge = AllocationScopeBridge::new(device, client);
        let allocate = || {
            let registry = registry().lock().unwrap();
            let state = &registry.get(&7).unwrap().allocator.state;
            assert_eq!(state.memory_info.device_id(), 5);
            assert!(!allocate_scoped(state.device_id, &state.inner, 512).is_null());
        };

        let weights = bridge
            .enter_adapter_scope(KAPSL_ALLOCATION_CLASS_WEIGHTS, &[])
            .unwrap();
        allocate();
        drop(weights);

        let mut generation = DeviceAllocationScope {
            kind: DeviceAllocationScopeKind::Request,
            scope_id: 1,
            device_id: 5,
            model_id: 41,
            replica_id: 0,
            allocation_class: DeviceAllocationClass::KvCache,
            request_ids: vec![91],
        };
        let guard = DeviceAllocationScopeProvider::enter(&bridge, &generation).unwrap();
        allocate();
        drop(guard);
        generation.device_id = 7;
        assert!(DeviceAllocationScopeProvider::enter(&bridge, &generation).is_err());

        lease.reclaim().unwrap();
        assert_eq!(probe.synchronized_device.load(Ordering::Relaxed), 7);
        let requests = probe.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(requests.iter().all(|request| request.device_id == 7));
    }

    #[test]
    fn adapter_scope_ids_remain_unique_across_sequential_loads() {
        let bridge = AllocationScopeBridge::new(FIRST, ClientKey::new(7, 1));
        let first = bridge
            .enter_adapter_scope(KAPSL_ALLOCATION_CLASS_WEIGHTS, &[])
            .unwrap();
        let first_id =
            ALLOCATION_CONTEXT.with(|context| context.borrow().as_ref().unwrap().scope_id);
        drop(first);
        let second = bridge
            .enter_adapter_scope(KAPSL_ALLOCATION_CLASS_WEIGHTS, &[])
            .unwrap();
        let second_id =
            ALLOCATION_CONTEXT.with(|context| context.borrow().as_ref().unwrap().scope_id);
        drop(second);
        assert_ne!(first_id, second_id);
    }
}
