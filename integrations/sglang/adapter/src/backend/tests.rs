use std::collections::{BTreeMap, BTreeSet};

use kapsl_kv_abi::{
    KvMemoryDomain, KvProvisionalGrant, KvProvisionalGrantRequest, KvProvisioningGrant,
};
use kapsl_managed_adapter::kapsl_engine_api::{
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain,
};
use kapsl_managed_adapter::kapsl_managed_abi::DeviceAssignment;

use super::*;

const GIB: usize = 1024 * 1024 * 1024;

/// Records what the backend asked of the engine's KV reservation. Blocks are
/// aligned as on CUDA: 2 MiB of 256-byte rows.
#[derive(Default)]
struct FakeGrants {
    events: Mutex<Vec<String>>,
    refuse: bool,
    /// The device cannot map a pool in pieces.
    refuse_alignment: bool,
}

impl KvGrants for FakeGrants {
    fn alignment_blocks(
        &self,
        _: &KvConnection,
        _: &BTreeSet<KvMemoryDomain>,
        bytes_per_block: u64,
    ) -> Result<u64, Failure> {
        if self.refuse_alignment {
            return Err(failure(ErrorCode::BackendError, "no virtual memory"));
        }
        Ok((2 * 1024 * 1024) / bytes_per_block)
    }

    fn reserve(
        &self,
        connection: &KvConnection,
        request: &KvProvisionalGrantRequest,
    ) -> Result<KvProvisionalGrant, Failure> {
        request.validate().unwrap();
        lock(&self.events).push(format!(
            "reserve {} of {:?} for {}",
            request.candidates[0].block_count,
            request.maximum_block_count,
            connection.participant_base
        ));
        if self.refuse {
            return Err(failure(ErrorCode::ResourceExhausted, "no room"));
        }
        Ok(KvProvisionalGrant {
            proof: KvProvisioningGrant {
                token: "opaque-token".to_string(),
                geometry_digest: request.geometry_digest.clone(),
                authority_generation: 3,
                expires_at_unix_ms: 42,
            },
            selected_candidate_index: 0,
        })
    }

    fn cancel(&self, connection: &KvConnection) {
        lock(&self.events).push(format!("cancel {}", connection.participant_base));
    }
}

fn owner() -> InstanceIdentity {
    InstanceIdentity {
        instance_id: "instance-1".to_string(),
        model_id: 7,
        replica_id: 0,
    }
}

fn manifest() -> serde_json::Value {
    serde_json::json!({"project_name": "chat"})
}

fn initialize(options: serde_json::Value) -> Initialize {
    Initialize {
        backend: BACKEND.to_string(),
        profile: PACK_PROFILE.to_string(),
        pack_version: PACK_VERSION.to_string(),
        devices: vec![DeviceAssignment {
            kind: "cuda".to_string(),
            device_id: 0,
        }],
        manifest: manifest(),
        options: options
            .as_object()
            .unwrap()
            .clone()
            .into_iter()
            .collect::<BTreeMap<_, _>>(),
        kv_connection: Some(serde_json::json!({
            "kapsl_control_endpoint": "unix:///tmp/kapsl-kv.sock",
            "kapsl_participant_id": "kapsl-chat-7-0",
            "lease_ttl_ms": 30_000,
            "target_concurrency": 2,
        })),
        elastic_memory: false,
    }
}

fn new_backend(python: PathBuf, runtime_dir: &Path) -> SglangBackend<EngineKvGrants> {
    with_grants(Arc::new(EngineKvGrants), python, runtime_dir)
}

fn with_grants<G: KvGrants>(
    grants: Arc<G>,
    python: PathBuf,
    runtime_dir: &Path,
) -> SglangBackend<G> {
    let find: Arc<FindPython> = Arc::new(move || Ok(python.clone()));
    SglangBackend::new(grants, find, runtime_dir.to_path_buf())
}

/// An initialize with elastic KV turned on by the engine.
fn elastic(options: serde_json::Value, live_resize: serde_json::Value) -> Initialize {
    let mut config = initialize(options);
    config.kv_connection.as_mut().unwrap()["live_resize"] = live_resize;
    config
}

/// A model directory with Qwen2.5-0.5B's attention shape.
fn model_dir() -> tempfile::TempDir {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("config.json"),
        serde_json::json!({
            "num_hidden_layers": 24,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "hidden_size": 896,
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(directory.path().join("model.safetensors"), vec![0_u8; 64]).unwrap();
    directory
}

fn admission(bytes: usize) -> Admission {
    Admission {
        grant_id: "grant-1".to_string(),
        request_ids: Vec::new(),
        limits: MemoryReport {
            allocations: vec![MemoryAllocation {
                allocation_id: "limit".to_string(),
                domain: MemoryDomain::Cuda { device_id: 0 },
                class: MemoryAllocationClass::ModelSession,
                source: MemoryAllocationSource::BackendManaged,
                bytes,
            }],
        },
    }
}

#[test]
fn the_descriptor_is_a_valid_managed_descriptor() {
    let runtime = tempfile::tempdir().unwrap();
    let backend = new_backend(PathBuf::from("python"), runtime.path());
    let descriptor = backend.descriptor();
    descriptor.validate().unwrap();
    assert_eq!(descriptor.backend, "sglang");
    assert_eq!(descriptor.profile, "cu130");
    assert!(descriptor.capabilities.openai_wire);
}

/// The pack that runs this one in its container image starts this adapter,
/// and the engine knows the adapter by that pack's profile.
#[tokio::test]
async fn another_pack_may_start_the_adapter() {
    let runtime = tempfile::tempdir().unwrap();
    let backend = new_backend(PathBuf::from("python"), runtime.path())
        .started_by("cu130-container".to_string());
    let descriptor = backend.descriptor();
    descriptor.validate().unwrap();
    assert_eq!(descriptor.profile, "cu130-container");

    // It is no longer the pack it was built for.
    let failure = backend
        .initialize(owner(), initialize(serde_json::json!({})))
        .await
        .unwrap_err();
    assert_eq!(failure.code, ErrorCode::InvalidArgument, "{failure:?}");
    assert!(
        failure
            .message
            .contains("this adapter is sglang/cu130-container, not sglang/cu130"),
        "{failure:?}"
    );

    let mut named = initialize(serde_json::json!({}));
    named.profile = "cu130-container".to_string();
    backend.initialize(owner(), named).await.unwrap();
}

#[tokio::test]
async fn initialize_refuses_what_sglang_cannot_serve() {
    let runtime = tempfile::tempdir().unwrap();
    let refused = |config: Initialize, code: ErrorCode| {
        let backend = new_backend(PathBuf::from("python"), runtime.path());
        async move {
            let failure = backend.initialize(owner(), config).await.unwrap_err();
            assert_eq!(failure.code, code, "{failure:?}");
            failure.message
        }
    };
    let mut wrong_profile = initialize(serde_json::json!({}));
    wrong_profile.profile = "cuda".to_string();
    assert!(refused(wrong_profile, ErrorCode::InvalidArgument)
        .await
        .contains("sglang/cu130"));

    let mut two_devices = initialize(serde_json::json!({}));
    two_devices.devices.push(DeviceAssignment {
        kind: "cuda".to_string(),
        device_id: 1,
    });
    assert!(refused(two_devices, ErrorCode::InvalidArgument)
        .await
        .contains("one CUDA device; 2 were assigned"));

    assert!(refused(
        initialize(serde_json::json!({"max_tokens": 1})),
        ErrorCode::InvalidArgument
    )
    .await
    .contains("not an SGLang setting"));

    assert!(refused(
        elastic(
            serde_json::json!({"kv_pool_bytes": 1024}),
            serde_json::json!({})
        ),
        ErrorCode::InvalidArgument
    )
    .await
    .contains("kv_pool_bytes"));

    let mut no_kv = initialize(serde_json::json!({}));
    no_kv.kv_connection = None;
    assert!(refused(no_kv, ErrorCode::InvalidArgument)
        .await
        .contains("needs the KV connection"));

    let mut no_concurrency = initialize(serde_json::json!({}));
    no_concurrency.kv_connection = Some(serde_json::json!({
        "kapsl_control_endpoint": "unix:///tmp/kapsl-kv.sock",
        "kapsl_participant_id": "kapsl-chat-7-0",
        "lease_ttl_ms": 30_000,
    }));
    assert!(refused(no_concurrency, ErrorCode::InvalidArgument)
        .await
        .contains("max_total_tokens"));

    let mut unnamed = initialize(serde_json::json!({}));
    unnamed.manifest = serde_json::json!({});
    assert!(refused(unnamed, ErrorCode::InvalidArgument)
        .await
        .contains("project_name"));
}

#[tokio::test]
async fn an_initialized_backend_plans_its_pool_and_names_its_batch_size() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let backend = new_backend(PathBuf::from("python"), runtime.path());
    assert_eq!(
        backend
            .planned_memory(model.path().display().to_string())
            .await
            .unwrap_err()
            .code,
        ErrorCode::NotReady
    );
    backend
        .initialize(owner(), initialize(serde_json::json!({})))
        .await
        .unwrap();
    let report = backend
        .planned_memory(model.path().display().to_string())
        .await
        .unwrap();
    // Two requests of 4096 tokens at 24 layers x 2 buffers x 2 heads x 64 x 2 bytes.
    let pool = memory::kv_pool_claim_bytes(2 * 4096, 24 * 2 * 2 * 64 * 2).unwrap() as usize;
    assert_eq!(
        report.allocations[2].allocation_id,
        "managed-sglang:7:0:kv-pool:0"
    );
    assert_eq!(report.allocations[2].bytes, pool);
    assert_eq!(backend.batching_policy().max_requests, 2);
    assert_eq!(backend.batching_policy().mode, BatchingMode::Delegated);

    let missing = backend
        .planned_memory(model.path().join("no-model").display().to_string())
        .await
        .unwrap_err();
    assert!(missing.message.contains("does not exist"), "{missing:?}");
}

#[tokio::test]
async fn a_load_needing_more_than_admitted_is_refused() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let backend = new_backend(PathBuf::from("python"), runtime.path());
    backend
        .initialize(owner(), initialize(serde_json::json!({})))
        .await
        .unwrap();
    let failure = backend
        .load(model.path().display().to_string(), admission(1024))
        .await
        .unwrap_err();
    assert_eq!(failure.code, ErrorCode::ResourceExhausted, "{failure:?}");
}

#[tokio::test]
async fn an_sglang_that_cannot_start_leaves_nothing_loaded() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let backend = new_backend(runtime.path().join("no-such-python"), runtime.path());
    backend
        .initialize(owner(), initialize(serde_json::json!({})))
        .await
        .unwrap();
    let failure = backend
        .load(model.path().display().to_string(), admission(64 * GIB))
        .await
        .unwrap_err();
    assert_eq!(failure.code, ErrorCode::BackendError, "{failure:?}");
    assert!(failure.message.contains("start SGLang"), "{failure:?}");
    assert_eq!(
        backend.actual_memory().await.unwrap(),
        MemoryReport::default()
    );
}

/// A stand-in for the pack's Python that records its arguments and its KV
/// participant configuration, then exits.
#[cfg(unix)]
fn stub_python(directory: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let script = directory.join("python");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nprintf '%s' \"$KAPSL_KV_PARTICIPANT_CONFIG\" > '{}'\necho 'stub SGLang stops' >&2\nexit 3\n",
            directory.join("sglang-args").display(),
            directory.join("participant.json").display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

#[cfg(unix)]
#[tokio::test]
async fn a_load_starts_the_launcher_with_the_pool_and_an_opaque_participant() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let python = stub_python(runtime.path());
    let backend = new_backend(python, runtime.path());
    backend
        .initialize(
            owner(),
            initialize(serde_json::json!({"max_total_tokens": 6000, "context_length": 2048})),
        )
        .await
        .unwrap();
    let failure = backend
        .load(model.path().display().to_string(), admission(64 * GIB))
        .await
        .unwrap_err();
    assert!(failure.message.contains("SGLang"), "{failure:?}");

    let arguments = std::fs::read_to_string(runtime.path().join("sglang-args")).unwrap();
    let arguments: Vec<&str> = arguments.lines().collect();
    assert_eq!(arguments[..2], ["-m", "kapsl_sglang_adapter.launch"]);
    for pair in [
        ["--max-total-tokens", "6000"],
        ["--context-length", "2048"],
        ["--served-model-name", "chat"],
    ] {
        assert!(
            arguments.windows(2).any(|window| window == pair),
            "{pair:?}"
        );
    }
    let participant: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(runtime.path().join("participant.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(participant["kapsl_kv_mode"], "opaque");
    assert_eq!(participant["kapsl_participant_id"], "kapsl-chat-7-0");
    assert_eq!(
        participant["kapsl_model_fingerprint"],
        model_fingerprint(&manifest(), model.path()).unwrap()
    );
    assert!(std::fs::read_to_string(runtime.path().join("sglang.log"))
        .unwrap()
        .contains("stub SGLang stops"));
    assert_eq!(
        backend.actual_memory().await.unwrap(),
        MemoryReport::default()
    );
}

/// In a container the adapter's device 0 is another one of the engine's.
#[cfg(unix)]
#[tokio::test]
async fn the_participant_names_its_device_by_the_engines_id() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let backend = new_backend(stub_python(runtime.path()), runtime.path());
    let mut config =
        initialize(serde_json::json!({"max_total_tokens": 6000, "context_length": 2048}));
    config.kv_connection.as_mut().unwrap()["kapsl_memory_domains"] =
        serde_json::json!([{ "kind": "cuda", "device_id": 3 }]);
    backend.initialize(owner(), config).await.unwrap();

    // What the adapter reports to the engine stays in its own numbers.
    let planned = backend
        .planned_memory(model.path().display().to_string())
        .await
        .unwrap();
    assert!(planned
        .allocations
        .iter()
        .all(|allocation| allocation.domain == MemoryDomain::Cuda { device_id: 0 }));

    // The stub SGLang stops, and has kept what it was started with.
    backend
        .load(model.path().display().to_string(), admission(64 * GIB))
        .await
        .unwrap_err();
    let participant: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(runtime.path().join("participant.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        participant["kapsl_memory_domains"],
        serde_json::json!([{ "kind": "cuda", "device_id": 3 }])
    );
    assert_eq!(participant["kapsl_rank_device_map"]["0"], 3);
}

#[tokio::test]
async fn an_elastic_backend_leaves_its_pool_to_the_engine() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    // The engine's switch, with a maximum and without one (the target).
    for (config, most) in [
        (
            elastic(
                serde_json::json!({}),
                serde_json::json!({"maximum_concurrency": 8}),
            ),
            8,
        ),
        (elastic(serde_json::json!({}), serde_json::json!({})), 2),
    ] {
        let backend = new_backend(PathBuf::from("python"), runtime.path());
        backend.initialize(owner(), config).await.unwrap();
        let report = backend
            .planned_memory(model.path().display().to_string())
            .await
            .unwrap();
        assert!(report
            .allocations
            .iter()
            .all(|allocation| allocation.class != MemoryAllocationClass::KvCache));
        assert_eq!(report.allocations.len(), 2);
        assert_eq!(backend.batching_policy().max_requests, most);
        assert_eq!(
            backend.kv_capabilities().await.unwrap(),
            KvBackendCapabilities::cuda_vmm_shared_pool()
        );
    }
}

/// Whether SGLang would run with an elastic pool for a package that does not
/// say, with `options` and a config.json like [`model_dir`]'s plus `config`.
async fn elastic_by_default(
    options: serde_json::Value,
    config: serde_json::Value,
    grants: FakeGrants,
) -> bool {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let path = model.path().join("config.json");
    let mut merged: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    merged["architectures"] = serde_json::json!(["Qwen2ForCausalLM"]);
    merged["max_position_embeddings"] = serde_json::json!(32768);
    for (key, value) in config.as_object().unwrap() {
        merged[key] = value.clone();
    }
    std::fs::write(&path, merged.to_string()).unwrap();

    let backend = with_grants(Arc::new(grants), PathBuf::from("python"), runtime.path());
    let mut config = initialize(options);
    // Four requests of 4,096 tokens: the pool the engine's defaults give.
    config.kv_connection.as_mut().unwrap()["target_concurrency"] = serde_json::json!(4);
    backend.initialize(owner(), config).await.unwrap();
    let report = backend
        .planned_memory(model.path().display().to_string())
        .await
        .unwrap();
    let pool_is_planned = report
        .allocations
        .iter()
        .any(|allocation| allocation.class == MemoryAllocationClass::KvCache);
    let elastic =
        backend.kv_capabilities().await.unwrap() == KvBackendCapabilities::cuda_vmm_shared_pool();
    // An elastic pool is charged to its grant, SGLang's own to the load.
    assert_ne!(elastic, pool_is_planned);
    elastic
}

#[tokio::test]
async fn a_package_that_does_not_say_gets_an_elastic_pool_where_that_saves_memory() {
    let grants = FakeGrants::default;
    let short = || serde_json::json!({"context_length": 4096});
    assert!(elastic_by_default(short(), serde_json::json!({}), grants()).await);
    // The model's own longest request counts when the package sets none.
    assert!(
        elastic_by_default(
            serde_json::json!({}),
            serde_json::json!({"max_position_embeddings": 2048}),
            grants()
        )
        .await
    );
    // One full context of 32,768 tokens is more than the 16,384 SGLang
    // would allocate itself.
    assert!(!elastic_by_default(serde_json::json!({}), serde_json::json!({}), grants()).await);
    // More than half of them, and the pool could hardly shrink.
    let long = serde_json::json!({"context_length": 8193});
    assert!(!elastic_by_default(long, serde_json::json!({}), grants()).await);
    // A larger pool makes room for it.
    let large = serde_json::json!({"context_length": 8193, "max_total_tokens": 65536});
    assert!(elastic_by_default(large, serde_json::json!({}), grants()).await);
}

#[tokio::test]
async fn sglang_keeps_its_own_pool_where_an_elastic_one_might_not_work() {
    let options = || serde_json::json!({"context_length": 4096});
    for config in [
        serde_json::json!({"architectures": ["DeepseekV3ForCausalLM"]}),
        serde_json::json!({"num_hidden_layers": 127}),
    ] {
        assert!(
            !elastic_by_default(options(), config.clone(), FakeGrants::default()).await,
            "{config}"
        );
    }
    let no_virtual_memory = FakeGrants {
        refuse_alignment: true,
        ..FakeGrants::default()
    };
    assert!(!elastic_by_default(options(), serde_json::json!({}), no_virtual_memory).await);
    // A package that sizes the pool itself.
    let sized = serde_json::json!({"context_length": 4096, "kv_pool_bytes": 268435456});
    assert!(!elastic_by_default(sized, serde_json::json!({}), FakeGrants::default()).await);
}

#[tokio::test]
async fn a_package_that_turns_elastic_kv_off_keeps_sglang_s_own_pool() {
    let runtime = tempfile::tempdir().unwrap();
    let backend = new_backend(PathBuf::from("python"), runtime.path());
    let config = elastic(
        serde_json::json!({"context_length": 4096}),
        serde_json::json!(false),
    );
    backend.initialize(owner(), config).await.unwrap();
    assert_eq!(backend.configured().unwrap().tier, Tier::Opaque);
}

#[cfg(unix)]
#[tokio::test]
async fn an_elastic_load_starts_sglang_with_its_grant_and_gives_an_unused_one_back() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let grants = Arc::new(FakeGrants::default());
    let backend = with_grants(grants.clone(), stub_python(runtime.path()), runtime.path());
    backend
        .initialize(
            owner(),
            elastic(
                serde_json::json!({"max_total_tokens": 65536, "context_length": 4096}),
                serde_json::json!({}),
            ),
        )
        .await
        .unwrap();
    let failed = backend
        .load(model.path().display().to_string(), admission(64 * GIB))
        .await
        .unwrap_err();
    assert!(failed.message.contains("SGLang"), "{failed:?}");

    let events = lock(&grants.events).clone();
    assert_eq!(events[0], "reserve 8192 of Some(73728) for kapsl-chat-7-0");
    assert!(events.len() > 1, "the unclaimed grant was given back");
    assert!(events[1..]
        .iter()
        .all(|event| event == "cancel kapsl-chat-7-0"));
    let arguments = std::fs::read_to_string(runtime.path().join("sglang-args")).unwrap();
    let arguments: Vec<&str> = arguments.lines().collect();
    // One less than the pool: SGLang adds its padding page itself.
    assert!(arguments
        .windows(2)
        .any(|pair| pair == ["--max-total-tokens", "73727"]));
    let participant: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(runtime.path().join("participant.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(participant["kapsl_kv_mode"], "shared_pool");
    assert_eq!(participant["kapsl_live_resize"], true);
    assert_eq!(
        participant["kapsl_provisioning_grant"]["token"],
        "opaque-token"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn an_elastic_load_without_room_or_a_context_length_starts_nothing() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    for (options, refuse, code) in [
        (
            serde_json::json!({"context_length": 4096}),
            true,
            ErrorCode::ResourceExhausted,
        ),
        (serde_json::json!({}), false, ErrorCode::InvalidArgument),
    ] {
        let grants = Arc::new(FakeGrants {
            refuse,
            ..FakeGrants::default()
        });
        let backend = with_grants(grants, stub_python(runtime.path()), runtime.path());
        backend
            .initialize(owner(), elastic(options, serde_json::json!({})))
            .await
            .unwrap();
        let failed = backend
            .load(model.path().display().to_string(), admission(64 * GIB))
            .await
            .unwrap_err();
        assert_eq!(failed.code, code, "{failed:?}");
        assert!(!runtime.path().join("sglang-args").exists());
    }
}
