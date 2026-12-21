//! What ONNX Runtime does when its allocator refuses memory in the middle of a run.
//!
//! The real ONNX Runtime runs a model on the CPU. Its memory comes from an
//! allocator built like the governed one: the same table, with the C++
//! functions of refusal.cpp in front of a Rust function that may return null.
//! Every allocation of a run is refused in turn. The run must end with an
//! error, give back what it took, and leave the session able to answer the
//! next request.
//!
//! This is the CPU provider. What a CUDA kernel does with the exception is a
//! check for a GPU.

use super::{status_to_result, RefusableOrtAllocator, USE_ENV_ALLOCATORS_KEY};
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::session::Session;
use ort::sys as ort_sys;
use ort::value::Tensor;
use ort::AsPointer;
use std::alloc::{alloc, dealloc, Layout};
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, ThreadId};

/// ONNX Runtime wants CPU tensors aligned to 64 bytes.
const ALIGNMENT: usize = 64;

#[repr(C)]
struct CpuAllocator {
    // MUST remain first, as in `HostOrtAllocator`.
    table: RefusableOrtAllocator,
    memory_info: MemoryInfo,
    // Keeps the environment, and with it the registration, alive.
    _environment: Arc<ort::environment::Environment>,
    /// Every block handed out and not yet freed, with the thread that asked.
    live: Mutex<HashMap<usize, (Layout, ThreadId)>>,
}

// SAFETY: the table and the memory info are never changed after registration,
// and `live` is behind a mutex.
unsafe impl Send for CpuAllocator {}
unsafe impl Sync for CpuAllocator {}

thread_local! {
    /// The allocations this thread has asked for since the count was reset.
    static ASKED: Cell<usize> = const { Cell::new(0) };
    /// Which of them is refused, counted from one. Zero refuses none.
    static REFUSED: Cell<usize> = const { Cell::new(0) };
}

unsafe extern "system" fn allocate(this_: *mut ort_sys::OrtAllocator, size: usize) -> *mut c_void {
    if this_.is_null() || size == 0 {
        return std::ptr::null_mut();
    }
    let asked = ASKED.get() + 1;
    ASKED.set(asked);
    if REFUSED.get() == asked {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(size, ALIGNMENT) else {
        return std::ptr::null_mut();
    };
    // SAFETY: the layout has a size above zero.
    let pointer = unsafe { alloc(layout) };
    if pointer.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: ORT passes the registered table, the first field of the leaked
    // CpuAllocator.
    let allocator = unsafe { &*this_.cast::<CpuAllocator>() };
    allocator
        .live
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(pointer as usize, (layout, thread::current().id()));
    pointer.cast()
}

unsafe extern "system" fn free(this_: *mut ort_sys::OrtAllocator, pointer: *mut c_void) {
    if this_.is_null() || pointer.is_null() {
        return;
    }
    // SAFETY: as in `allocate`.
    let allocator = unsafe { &*this_.cast::<CpuAllocator>() };
    let block = allocator
        .live
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(&(pointer as usize));
    if let Some((layout, _)) = block {
        // SAFETY: the pointer and the layout are the pair `allocate` made.
        unsafe { dealloc(pointer.cast(), layout) };
    }
}

unsafe extern "system" fn info(
    this_: *const ort_sys::OrtAllocator,
) -> *const ort_sys::OrtMemoryInfo {
    if this_.is_null() {
        return std::ptr::null();
    }
    // SAFETY: as in `allocate`.
    let allocator = unsafe { &*this_.cast::<CpuAllocator>() };
    allocator.memory_info.ptr()
}

/// The CPU allocator of this test process.
///
/// It is registered once and stays registered: every session of the process
/// that uses the environment's allocators may hold on to it, also sessions of
/// other tests. For a thread that refuses nothing it is plain aligned memory.
fn cpu_allocator() -> &'static CpuAllocator {
    static ALLOCATOR: OnceLock<&'static CpuAllocator> = OnceLock::new();
    ALLOCATOR.get_or_init(|| {
        let environment = ort::environment::get_environment().expect("the shared ORT environment");
        let memory_info = MemoryInfo::new(
            AllocationDevice::CPU,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .expect("ORT CPU memory info");
        let allocator = Box::leak(Box::new(CpuAllocator {
            table: RefusableOrtAllocator::new(allocate, free, info),
            memory_info,
            _environment: Arc::clone(&environment),
            live: Mutex::new(HashMap::new()),
        }));
        // SAFETY: the allocator is leaked, so its table outlives every use
        // ONNX Runtime makes of it.
        let status = unsafe {
            (ort::api().RegisterAllocator)(environment.ptr().cast_mut(), &mut allocator.table.ort)
        };
        status_to_result(status).expect("register the CPU allocator");
        allocator
    })
}

/// The blocks this thread asked for and still holds.
fn held(allocator: &CpuAllocator) -> usize {
    let this_thread = thread::current().id();
    allocator
        .live
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .values()
        .filter(|(_, thread)| *thread == this_thread)
        .count()
}

fn run(session: &mut Session) -> Result<Vec<f32>, String> {
    let input = Tensor::from_array(([1, 4], vec![1.0_f32, 2.0, 3.0, 4.0]))
        .map_err(|error| error.to_string())?;
    let output = session
        .run(ort::inputs![input])
        .map_err(|error| error.to_string())?;
    let (_, values) = output[0]
        .try_extract_tensor::<f32>()
        .map_err(|error| error.to_string())?;
    Ok(values.to_vec())
}

fn every_refusal_ends_only_its_run(memory_pattern: bool) {
    let allocator = cpu_allocator();
    // One thread, so that every allocation of a run is asked for on this one.
    let mut session = Session::builder()
        .unwrap()
        .with_independent_thread_pool()
        .unwrap()
        .with_intra_threads(1)
        .unwrap()
        .with_memory_pattern(memory_pattern)
        .unwrap()
        .with_config_entry(USE_ENV_ALLOCATORS_KEY, "1")
        .unwrap()
        .commit_from_memory(include_bytes!("../../tests/fixtures/profile-matmul.onnx"))
        .unwrap();

    // With a memory pattern, ONNX Runtime takes one block for most of a run
    // from the second run of an input size on. Count that kind of run.
    let expected = run(&mut session).unwrap();
    assert_eq!(expected, [2.0, 4.0, 6.0, 8.0]);
    assert_eq!(run(&mut session).unwrap(), expected);
    let held_between_runs = held(allocator);

    ASKED.set(0);
    assert_eq!(run(&mut session).unwrap(), expected);
    let allocations = ASKED.get();
    assert!(
        allocations > 0,
        "the run took no memory from the registered allocator"
    );

    for refused in 1..=allocations {
        ASKED.set(0);
        REFUSED.set(refused);
        let result = run(&mut session);
        REFUSED.set(0);
        let error = result.expect_err("a run that was refused memory must fail");
        assert!(
            error.contains("bad_alloc"),
            "allocation {refused} of {allocations}: {error}"
        );
        assert_eq!(
            held(allocator),
            held_between_runs,
            "allocation {refused} of {allocations}: the failed run kept memory"
        );
        assert_eq!(
            run(&mut session).unwrap(),
            expected,
            "allocation {refused} of {allocations}: the session did not recover"
        );
    }
}

#[test]
fn a_refused_allocation_ends_only_its_run() {
    every_refusal_ends_only_its_run(true);
}

#[test]
fn a_refused_allocation_ends_only_its_run_without_a_memory_pattern() {
    every_refusal_ends_only_its_run(false);
}
