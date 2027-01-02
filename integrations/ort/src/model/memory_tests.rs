//! The memory a stateless model plans and reports when its tensors are in a
//! file beside the graph, in every profile and without a GPU.

use super::*;

const SESSIONS: u32 = 2;

/// `y = x` through a 16 x 16 matrix in fp32 and one in fp16.
fn small_model() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/external-data/matmul.onnx")
}

fn tuning() -> OrtTuning {
    OrtTuning {
        peak_concurrency_hint: Some(SESSIONS),
        ..OrtTuning::default()
    }
}

#[cfg(feature = "profile-cpu")]
fn with_backend(check: impl FnOnce(OrtBackend)) {
    check(OrtBackend::new_cpu(tuning()).unwrap());
}

#[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
fn with_backend(check: impl FnOnce(OrtBackend)) {
    use crate::allocator::tests::{callbacks, HostProbe};
    use crate::device::FIRST;
    static NEXT_MODEL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(7_100);

    let probe = HostProbe::default();
    let model_id = NEXT_MODEL.fetch_add(1, Ordering::Relaxed);
    check(OrtBackend::new_accelerator(tuning(), FIRST, model_id, 0, callbacks(&probe)).unwrap());
}

/// What `load` leaves in `backend`, with CPU sessions in every profile and
/// with `bytes` as the bytes of the model.
fn set_loaded(backend: &OrtBackend, bytes: OnnxModelBytes) {
    let session = || {
        session_builder(&backend.tuning)
            .unwrap()
            .commit_from_file(small_model())
            .unwrap()
    };
    let first = session();
    let metadata = metadata(&first).unwrap();
    let primary_pool = Arc::new(SessionPool::new(first, backend.session_pool_size()));
    while primary_pool.reserve_slot().unwrap() {
        primary_pool.add_reserved_session(session()).unwrap();
    }
    *backend.loaded.write().unwrap() = Some(Arc::new(LoadedModel {
        model_path: small_model(),
        bytes,
        metadata,
        primary_pool,
        bucket_sessions: Mutex::new(BucketSessionState::default()),
    }));
}

fn host_bytes(report: &MemoryReport) -> usize {
    let rows = report
        .allocations
        .iter()
        .filter(|row| row.domain == MemoryDomain::Host)
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].class, MemoryAllocationClass::ModelSession);
    rows[0].bytes
}

#[test]
fn the_host_counts_the_tensors_it_holds() {
    let graph = std::fs::metadata(small_model()).unwrap().len() as usize;
    let session = match COMPILED_PROFILE {
        // The CPU keeps the fp16 matrix in fp32, at twice its size.
        ProviderProfile::Cpu => graph + 1024 + 2 * 512,
        ProviderProfile::Cuda12 | ProviderProfile::TensorRt10 => graph,
    };
    let expected = SESSIONS as usize * session;
    with_backend(|backend| {
        let plan = backend.planned_memory(&small_model(), "model").unwrap();
        assert_eq!(host_bytes(&plan), expected);

        set_loaded(&backend, model_bytes(&small_model()).unwrap());
        assert_eq!(host_bytes(&backend.actual_memory("model")), expected);
        assert_eq!(backend.loaded_bytes(), expected);
    });
}

#[test]
fn a_model_that_is_not_a_file_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    with_backend(|backend| {
        let error = backend
            .planned_memory(directory.path(), "model")
            .unwrap_err();
        assert!(error.1.contains("not a regular file"), "{}", error.1);
        let missing = directory.path().join("missing.onnx");
        let error = backend.planned_memory(&missing, "model").unwrap_err();
        assert!(error.1.contains("missing.onnx"), "{}", error.1);
    });
}

/// The workspace has a minimum of 256 MiB, so only a large model shows what it
/// is a share of.
#[cfg(any(feature = "profile-cuda12", feature = "profile-tensorrt10"))]
#[test]
fn the_device_workspace_is_a_share_of_all_tensors() {
    const GIB: usize = 1 << 30;
    /// A graph with one fp32 tensor of 4 GiB in a file that is not there: the
    /// plan needs only the graph.
    fn large_graph() -> Vec<u8> {
        let mut tensor = vec![0x08]; // dims
        tensor.extend([0x80, 0x80, 0x80, 0x80, 0x04]); // 2^30
        tensor.extend([0x10, 1]); // data_type: FLOAT
        tensor.extend([0x70, 1]); // data_location: EXTERNAL
        let mut graph = vec![0x2a, tensor.len() as u8]; // initializer
        graph.extend(tensor);
        let mut model = vec![0x3a, graph.len() as u8]; // graph
        model.extend(graph);
        model
    }

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("large.onnx");
    std::fs::write(&path, large_graph()).unwrap();
    let bytes = model_bytes(&path).unwrap();
    assert_eq!(bytes.external, 4 * GIB);

    with_backend(|mut backend| {
        let plan = backend.planned_memory(&path, "model").unwrap();
        let workspace = plan
            .allocations
            .iter()
            .find(|row| row.class == MemoryAllocationClass::TransientWorkspace)
            .expect("workspace row");
        assert_eq!(workspace.domain, MemoryDomain::Cuda { device_id: 0 });
        assert_eq!(workspace.bytes, bytes.stored() / 4);
        assert!(workspace.bytes >= GIB);

        // A request whose size was never measured has the same share, and an
        // eighth more.
        backend.peaks = Some(WorkspacePeaks::default());
        set_loaded(&backend, bytes);
        let row = backend.planned_device_workspace(&[], &[1, 16]).unwrap();
        assert_eq!(row.bytes, workspace.bytes + workspace.bytes.div_ceil(8));
    });
}
