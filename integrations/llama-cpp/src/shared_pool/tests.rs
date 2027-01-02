use super::*;
use std::sync::atomic::AtomicUsize;

#[derive(Default)]
struct TestHost {
    destroys: AtomicUsize,
    requests: Mutex<Vec<KapslKvReserveRequestV1>>,
    releases: Mutex<Vec<u64>>,
}

unsafe extern "C" fn create(
    _: *mut c_void,
    geometry: *const KapslKvGeometryV1,
    out: *mut KapslKvPoolV1,
) -> i32 {
    let g = &*geometry;
    *out = KapslKvPoolV1 {
        struct_size: std::mem::size_of::<KapslKvPoolV1>() as u32,
        pool_id: 7,
        device_base: std::ptr::dangling_mut::<u32>().cast(),
        addressable_blocks: g.requested_blocks,
        block_table_device: std::ptr::dangling_mut(),
        block_table_layer_stride: g.max_blocks_per_sequence,
        block_table_sequence_stride: g.max_blocks_per_sequence * g.num_layers,
        sequence_slots: g.max_sequences,
        reserved: 0,
        reserved_tail: 0,
    };
    KAPSL_KV_STATUS_OK
}
unsafe extern "C" fn reserve(
    ctx: *mut c_void,
    _: u64,
    req: *const KapslKvReserveRequestV1,
    out: *mut KapslKvReservationV1,
) -> i32 {
    (&*ctx.cast::<TestHost>())
        .requests
        .lock()
        .unwrap()
        .push(*req);
    *out = KapslKvReservationV1 {
        struct_size: std::mem::size_of::<KapslKvReservationV1>() as u32,
        logical_blocks: 2,
        block_table_device: std::ptr::dangling_mut(),
    };
    KAPSL_KV_STATUS_OK
}
unsafe extern "C" fn commit(_: *mut c_void, _: u64, table: *mut *mut u32) -> i32 {
    *table = std::ptr::dangling_mut();
    0
}
unsafe extern "C" fn touch(_: *mut c_void, _: u64, _: u64) -> i32 {
    0
}
unsafe extern "C" fn release(ctx: *mut c_void, _: u64, seq: u64) -> i32 {
    (&*ctx.cast::<TestHost>())
        .releases
        .lock()
        .unwrap()
        .push(seq);
    0
}
unsafe extern "C" fn bytes(_: *mut c_void, _: u64, out: *mut u64) -> i32 {
    *out = 1024;
    0
}
unsafe extern "C" fn destroy(ctx: *mut c_void, _: u64) -> i32 {
    (&*ctx.cast::<TestHost>())
        .destroys
        .fetch_add(1, Ordering::SeqCst);
    0
}
fn table(state: &mut TestHost) -> KapslNativeKvHostV1 {
    KapslNativeKvHostV1 {
        struct_size: std::mem::size_of::<KapslNativeKvHostV1>() as u32,
        abi_version: KAPSL_NATIVE_KV_VERSION,
        device_id: 0,
        model_id: 5,
        replica_id: 2,
        reserved: 0,
        user_data: std::ptr::from_mut(state).cast(),
        create_pool: Some(create),
        reserve: Some(reserve),
        commit: Some(commit),
        release: Some(release),
        touch: Some(touch),
        pool_bytes: Some(bytes),
        destroy_pool: Some(destroy),
    }
}
unsafe extern "C" fn query(ctx: *mut c_void, name: KapslSlice, version: u32) -> *const c_void {
    if name.as_bytes() == Some(KAPSL_NATIVE_KV_EXTENSION_NAME) && version == KAPSL_NATIVE_KV_VERSION
    {
        ctx
    } else {
        std::ptr::null()
    }
}
fn geometry() -> GgufExternalKvPoolGeometry {
    GgufExternalKvPoolGeometry {
        device_id: 0,
        requested_blocks: 64,
        block_size_tokens: 16,
        num_layers: 8,
        num_kv_heads: 4,
        key_head_dim: 64,
        value_head_dim: 64,
        max_sequences: 2,
        max_blocks_per_sequence: 32,
        model_fingerprint: 0xC0DE,
    }
}

/// The host a pack is given, which answers the query for the KV `table`.
fn extension(table: &mut KapslNativeKvHostV1) -> KapslBackendHostExtensionsV1 {
    KapslBackendHostExtensionsV1::new(
        KapslBackendHostScopedAllocatorV1 {
            base: KapslBackendHostV1 {
                struct_size: std::mem::size_of::<KapslBackendHostV1>() as u32,
                abi_version: KAPSL_BACKEND_ABI_VERSION,
                user_data: std::ptr::null_mut(),
                log: None,
                allocate_device: None,
                free_device: None,
                synchronize_device: None,
            },
            scoped_allocator_version: KAPSL_SCOPED_DEVICE_ALLOCATOR_VERSION,
            reserved: 0,
            allocate_device_scoped: None,
        },
        std::ptr::from_mut(table).cast(),
        query,
    )
}
fn config(host: &KapslBackendHostExtensionsV1) -> KapslBackendConfigV1 {
    KapslBackendConfigV1 {
        struct_size: std::mem::size_of::<KapslBackendConfigV1>() as u32,
        device_id: 0,
        model_id: 5,
        replica_id: 2,
        require_governed_device_memory: 0,
        reserved: 0,
        profile: KapslSlice::from_bytes(b"cuda12"),
        manifest_json: KapslSlice::empty(),
        options_json: KapslSlice::empty(),
        host: &host.base.base,
    }
}

#[test]
fn discovers_the_exact_owner_and_destroys_the_created_pool() {
    let mut state = TestHost::default();
    let mut table = table(&mut state);
    let extension = extension(&mut table);
    let mut cfg = config(&extension);
    let host = unsafe { SharedPoolHost::query(&cfg) }.unwrap();
    cfg.replica_id += 1;
    assert!(unsafe { SharedPoolHost::query(&cfg) }.is_err());
    cfg.host = std::ptr::null();
    assert!(unsafe { SharedPoolHost::query(&cfg) }.is_err());
    let pool = host.create(geometry()).unwrap();
    assert_eq!(state.destroys.load(Ordering::SeqCst), 0);
    drop(pool);
    assert_eq!(state.destroys.load(Ordering::SeqCst), 1);
    let mut invalid = geometry();
    invalid.key_head_dim += 1;
    assert!(host.create(invalid).is_err());
    assert_eq!(state.destroys.load(Ordering::SeqCst), 2);
}

#[test]
fn planning_a_model_tells_kapsl_llm_which_gpus_there_are() {
    let mut state = TestHost::default();
    let mut table = table(&mut state);
    let extension = extension(&mut table);
    let mut cfg = config(&extension);
    cfg.manifest_json = KapslSlice::from_bytes(br#"{"task":"generate"}"#);
    let api = unsafe { &*crate::kapsl_backend_v1() };
    let mut handle = std::ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    assert_eq!(
        unsafe { api.initialize.unwrap()(&cfg, &mut handle, &mut error) },
        KAPSL_STATUS_OK
    );

    let mut report = KapslOwnedBuffer::empty();
    let path = KapslSlice::from_bytes(b"no-such-model.gguf");
    let status = unsafe { api.planned_memory.unwrap()(handle, path, &mut report, &mut error) };
    assert_ne!(status, KAPSL_STATUS_OK, "there is no such model");
    unsafe { api.free_buffer.unwrap()(error) };
    unsafe { api.shutdown.unwrap()(handle) };

    assert!(crate::devices::identified());
}

fn bridge(state: &mut TestHost, slots: u32) -> Bridge {
    Bridge {
        host: SharedPoolHost(Arc::new(Host {
            table: table(state),
            requests: Mutex::default(),
            pending_destroy: Mutex::default(),
        })),
        pool: 7,
        slots,
        sequences: Mutex::default(),
        next_sequence: AtomicU64::new(1),
        release_failed: AtomicBool::new(false),
    }
}

#[test]
fn reused_slots_get_the_new_request_id_and_a_fresh_sequence() {
    let mut state = TestHost::default();
    let mut bridge = bridge(&mut state, 2);
    let host = bridge.host.clone();
    let ctx = std::ptr::from_mut(&mut bridge).cast();
    let mut ptr = std::ptr::null_mut();
    let mut blocks = 0;
    for id in [91, 102] {
        let _binding = host.bind(1, id).unwrap();
        assert!(unsafe { bridge_reserve_sequence(ctx, 1, 5, &mut ptr, &mut blocks) });
        assert!(unsafe { bridge_commit(ctx, &mut ptr) });
        assert!(unsafe { bridge_touch(ctx, 1) });
        unsafe { bridge_release(ctx, 1) };
    }
    let req = state.requests.lock().unwrap();
    assert_eq!(
        (req[0].model_id, req[0].replica_id, req[0].sequence_slot),
        (5, 2, 1)
    );
    assert_eq!((req[0].request_id, req[1].request_id), (91, 102));
    assert_ne!(req[0].sequence_id, req[1].sequence_id);
    assert_eq!(
        *state.releases.lock().unwrap(),
        [req[0].sequence_id, req[1].sequence_id]
    );
}

#[test]
fn concurrent_requests_reserve_under_their_own_ids() {
    let mut state = TestHost::default();
    let mut bridge = bridge(&mut state, 3);
    let host = bridge.host.clone();
    let ctx = std::ptr::from_mut(&mut bridge).cast();
    let mut ptr = std::ptr::null_mut();
    let mut blocks = 0;
    let first = host.bind(0, 91).unwrap();
    let second = host.bind(1, 102).unwrap();
    // Interleaved, as continuous batching does it.
    for (slot, tokens) in [(0, 5), (1, 7), (0, 6), (1, 8)] {
        assert!(unsafe { bridge_reserve_sequence(ctx, slot, tokens, &mut ptr, &mut blocks) });
    }
    // Ending one request leaves the other's slot bound.
    drop(first);
    assert!(!unsafe { bridge_reserve_sequence(ctx, 0, 7, &mut ptr, &mut blocks) });
    assert!(unsafe { bridge_reserve_sequence(ctx, 1, 9, &mut ptr, &mut blocks) });
    drop(second);
    assert!(host.requests().is_empty());

    let seen: Vec<_> = state
        .requests
        .lock()
        .unwrap()
        .iter()
        .map(|r| (r.request_id, r.sequence_slot, r.tokens_needed))
        .collect();
    assert_eq!(
        seen,
        [
            (91, 0, 5),
            (102, 1, 7),
            (91, 0, 6),
            (102, 1, 8),
            (102, 1, 9)
        ]
    );
}

#[test]
fn a_slot_without_a_request_or_with_a_second_one_is_refused() {
    let mut state = TestHost::default();
    let mut bridge = bridge(&mut state, 2);
    let host = bridge.host.clone();
    let ctx = std::ptr::from_mut(&mut bridge).cast();
    let mut ptr = std::ptr::null_mut();
    let mut blocks = 0;
    assert!(!unsafe { bridge_reserve_sequence(ctx, 1, 5, &mut ptr, &mut blocks) });
    assert!(host.admission(0).is_err());
    assert!(host.admission(91).is_ok());
    let binding = host.bind(1, 91).unwrap();
    assert!(host.bind(1, 102).is_err());
    // The refused request must not have taken the slot over.
    assert!(unsafe { bridge_reserve_sequence(ctx, 1, 5, &mut ptr, &mut blocks) });
    drop(binding);
    assert_eq!(state.requests.lock().unwrap()[0].request_id, 91);
}
