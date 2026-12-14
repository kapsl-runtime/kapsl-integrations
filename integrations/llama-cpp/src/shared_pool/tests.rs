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

#[test]
fn discovers_the_exact_owner_and_destroys_the_created_pool() {
    let mut state = TestHost::default();
    let mut table = table(&mut state);
    let extension = KapslBackendHostExtensionsV1::new(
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
        std::ptr::from_mut(&mut table).cast(),
        query,
    );
    let mut cfg = KapslBackendConfigV1 {
        struct_size: std::mem::size_of::<KapslBackendConfigV1>() as u32,
        device_id: 0,
        model_id: 5,
        replica_id: 2,
        require_governed_device_memory: 0,
        reserved: 0,
        profile: KapslSlice::from_bytes(b"cuda12"),
        manifest_json: KapslSlice::empty(),
        options_json: KapslSlice::empty(),
        host: &extension.base.base,
    };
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
fn reservations_follow_engine_request_ids_and_reused_slots_get_fresh_sequences() {
    let mut state = TestHost::default();
    let host = SharedPoolHost(Arc::new(Host {
        table: table(&mut state),
        request: AtomicU64::default(),
        pending_destroy: Mutex::default(),
    }));
    let mut bridge = Bridge {
        host: host.clone(),
        pool: 7,
        slots: 2,
        sequences: Mutex::default(),
        next_sequence: AtomicU64::new(1),
        release_failed: AtomicBool::new(false),
    };
    let ctx = std::ptr::from_mut(&mut bridge).cast();
    let mut ptr = std::ptr::null_mut();
    let mut blocks = 0;
    assert!(!unsafe { bridge_reserve_sequence(ctx, 1, 5, &mut ptr, &mut blocks) });
    for id in [91, 102] {
        let _scope = host.enter(id).unwrap();
        assert!(host.enter(id + 1).is_err());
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
