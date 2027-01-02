use std::collections::{BTreeMap, BTreeSet};

use kapsl_kv_abi::{KvMemoryDomain, KvProvisioningGrant};
use kapsl_managed_adapter::kapsl_engine_api::{
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain,
};
use kapsl_managed_adapter::kapsl_managed_abi::DeviceAssignment;

use super::*;
use crate::environment::ConnectorCapabilities;
use crate::planner::GrantRequest;

const GIB: usize = 1024 * 1024 * 1024;

/// Records what the backend asked of the engine's KV reservation.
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
        _: u64,
    ) -> Result<u64, Failure> {
        if self.refuse_alignment {
            return Err(failure(ErrorCode::BackendError, "no virtual memory"));
        }
        Ok(1)
    }

    fn reserve(
        &self,
        _: &KvConnection,
        request: &GrantRequest,
    ) -> Result<KvProvisionalGrant, Failure> {
        request.validate().unwrap();
        lock(&self.events).push(format!(
            "reserve {} candidates for {}{}",
            request.candidates.len(),
            request.participant_base,
            request
                .maximum_block_count
                .map(|maximum| format!(", up to {maximum} blocks"))
                .unwrap_or_default()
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
        })),
        elastic_memory: false,
    }
}

/// A backend with a connector that declares nothing.
fn new_backend<G: KvGrants>(grants: Arc<G>, python: PathBuf, runtime_dir: &Path) -> VllmBackend<G> {
    backend_with(
        grants,
        python,
        runtime_dir,
        ConnectorCapabilities::default(),
    )
}

fn backend_with<G: KvGrants>(
    grants: Arc<G>,
    python: PathBuf,
    runtime_dir: &Path,
    capabilities: ConnectorCapabilities,
) -> VllmBackend<G> {
    let find: Arc<FindPython> = Arc::new(move || {
        Ok(CertifiedPython {
            python: python.clone(),
            capabilities,
        })
    });
    VllmBackend::new(grants, find, runtime_dir.to_path_buf())
}

fn model_dir() -> tempfile::TempDir {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("config.json"), "{}").unwrap();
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
    let backend = new_backend(
        Arc::new(EngineKvGrants),
        PathBuf::from("python"),
        runtime.path(),
    );
    let descriptor = backend.descriptor();
    descriptor.validate().unwrap();
    assert_eq!(descriptor.backend, "vllm");
    assert_eq!(descriptor.profile, "cu130-flash-attn");
    assert!(descriptor.capabilities.openai_wire);
}

/// The pack that runs this one in its container image starts this adapter,
/// and the engine knows the adapter by that pack's profile.
#[tokio::test]
async fn another_pack_may_start_the_adapter() {
    let runtime = tempfile::tempdir().unwrap();
    let backend = new_backend(
        Arc::new(EngineKvGrants),
        PathBuf::from("python"),
        runtime.path(),
    )
    .started_by("cu130-flash-attn-container".to_string());
    let descriptor = backend.descriptor();
    descriptor.validate().unwrap();
    assert_eq!(descriptor.profile, "cu130-flash-attn-container");

    let config = || {
        let mut config = initialize(serde_json::json!({"kv_cache": {"mode": "auto"}}));
        config.kv_connection.as_mut().unwrap()["target_concurrency"] = serde_json::json!(6);
        config
    };
    // It is no longer the pack it was built for.
    let failure = backend.initialize(owner(), config()).await.unwrap_err();
    assert_eq!(failure.code, ErrorCode::InvalidArgument, "{failure:?}");
    assert!(
        failure
            .message
            .contains("this adapter is vllm/cu130-flash-attn-container, not vllm/cu130-flash-attn"),
        "{failure:?}"
    );

    let mut named = config();
    named.profile = "cu130-flash-attn-container".to_string();
    backend.initialize(owner(), named).await.unwrap();
}

#[tokio::test]
async fn initialize_refuses_what_vllm_cannot_serve() {
    let runtime = tempfile::tempdir().unwrap();
    let auto = serde_json::json!({"kv_cache": {"mode": "auto", "target_concurrency": 4}});
    let refused = |config: Initialize| {
        let backend = new_backend(
            Arc::new(EngineKvGrants),
            PathBuf::from("python"),
            runtime.path(),
        );
        async move {
            let failure = backend.initialize(owner(), config).await.unwrap_err();
            assert_eq!(failure.code, ErrorCode::InvalidArgument, "{failure:?}");
            failure.message
        }
    };

    let mut other = initialize(auto.clone());
    other.backend = "sglang".to_string();
    assert!(refused(other)
        .await
        .contains("this adapter is vllm/cu130-flash-attn"));

    let mut cpu = initialize(auto.clone());
    cpu.devices[0].kind = "cpu".to_string();
    assert!(refused(cpu).await.contains("CUDA devices only"));

    let mut twice = initialize(auto.clone());
    twice.devices.push(twice.devices[0].clone());
    assert!(refused(twice).await.contains("assigned twice"));

    let mut no_kv = initialize(auto.clone());
    no_kv.kv_connection = None;
    assert!(refused(no_kv).await.contains("KV connection"));

    let unknown = initialize(serde_json::json!({"tensor_parallel": 2}));
    assert!(refused(unknown).await.contains("tensor_parallel"));

    // Elastic KV from the engine is checked like the package's own.
    let mut elastic = initialize(auto.clone());
    elastic.kv_connection.as_mut().unwrap()["live_resize"] =
        serde_json::json!({"maximum_concurrency": 2});
    assert!(refused(elastic)
        .await
        .contains("cannot be below target_concurrency"));

    // Automatic sizing needs a target from the package or the engine.
    let no_target = initialize(serde_json::json!({}));
    assert!(refused(no_target).await.contains("target concurrency"));

    let mut no_name = initialize(auto);
    no_name.manifest = serde_json::json!({});
    assert!(refused(no_name).await.contains("project_name"));
}

#[tokio::test]
async fn an_initialized_backend_plans_memory_and_names_its_batch_size() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let backend = new_backend(
        Arc::new(EngineKvGrants),
        PathBuf::from("python"),
        runtime.path(),
    );
    assert_eq!(
        backend
            .planned_memory("x".to_string())
            .await
            .unwrap_err()
            .code,
        ErrorCode::NotReady
    );
    let mut config = initialize(serde_json::json!({"kv_cache": {"mode": "auto"}}));
    config.kv_connection.as_mut().unwrap()["target_concurrency"] = serde_json::json!(6);
    backend.initialize(owner(), config).await.unwrap();

    let report = backend
        .planned_memory(model.path().display().to_string())
        .await
        .unwrap();
    assert!(report
        .allocations
        .iter()
        .any(|allocation| allocation.allocation_id == "managed-vllm:7:0:weights:0"));
    assert_eq!(backend.batching_policy().max_requests, 6);
    assert_eq!(backend.batching_policy().mode, BatchingMode::Delegated);
    assert_eq!(
        backend.actual_memory().await.unwrap(),
        MemoryReport::default()
    );
    assert_eq!(
        backend.health().await,
        (true, "no model is loaded".to_string())
    );
}

#[tokio::test]
async fn a_load_needing_more_than_admitted_is_refused() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let backend = new_backend(
        Arc::new(EngineKvGrants),
        PathBuf::from("python"),
        runtime.path(),
    );
    backend
        .initialize(
            owner(),
            initialize(serde_json::json!({"kv_cache": {"mode": "legacy_fraction"}})),
        )
        .await
        .unwrap();
    let failure = backend
        .load(model.path().display().to_string(), admission(1024))
        .await
        .unwrap_err();
    assert_eq!(failure.code, ErrorCode::ResourceExhausted, "{failure:?}");
}

#[tokio::test]
async fn a_vllm_that_cannot_start_leaves_nothing_loaded() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let grants = Arc::new(FakeGrants::default());
    let backend = new_backend(
        grants.clone(),
        runtime.path().join("no-such-python"),
        runtime.path(),
    );
    backend
        .initialize(
            owner(),
            initialize(serde_json::json!({"kv_cache": {"mode": "legacy_fraction"}})),
        )
        .await
        .unwrap();
    let failure = backend
        .load(model.path().display().to_string(), admission(64 * GIB))
        .await
        .unwrap_err();
    assert_eq!(failure.code, ErrorCode::BackendError, "{failure:?}");
    assert!(failure.message.contains("start vLLM"), "{failure:?}");
    assert_eq!(
        *lock(&grants.events),
        vec!["cancel kapsl-chat-7-0".to_string()]
    );
    assert_eq!(
        backend.actual_memory().await.unwrap(),
        MemoryReport::default()
    );
}

/// A stand-in for the pack's Python: the planner module prints `plan`, the
/// vLLM server records its arguments in `vllm-args` and exits.
#[cfg(unix)]
fn stub_python(directory: &Path, plan: &str) -> PathBuf {
    stub_python_with(directory, plan, None)
}

/// Like [`stub_python`]. Asked for an elastic pool, the planner prints
/// `elastic`, or without one refuses as it does for a model whose cache
/// layout vLLM cannot change.
#[cfg(unix)]
fn stub_python_with(directory: &Path, plan: &str, elastic: Option<&str>) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    const REFUSAL: &str = r#"{"error": {"kind": "planning_failed", "message": "live-resize runtime geometry must use BLNHC layout"}, "schema_version": 1, "status": "error", "supported": false}"#;

    let plan_path = directory.join("plan-fixture.json");
    std::fs::write(&plan_path, plan).unwrap();
    let elastic_path = directory.join("elastic-plan-fixture.json");
    std::fs::write(&elastic_path, elastic.unwrap_or(REFUSAL)).unwrap();
    let print_elastic = if elastic.is_some() {
        format!("cat '{}'; exit 0", elastic_path.display())
    } else {
        format!("cat '{}' >&2; exit 2", elastic_path.display())
    };
    let script = directory.join("python");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\ncase \"$2\" in\n  kapsl_vllm_connector.plan)\n    case \" $* \" in *' --live-resize '*) {print_elastic} ;; esac\n    cat '{}' ;;\n  *) printf '%s\\n' \"$@\" > '{}'; echo 'stub vLLM stops' >&2; exit 3 ;;\nesac\n",
            plan_path.display(),
            directory.join("vllm-args").display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

/// The connector fixture planned for `model_root`'s fingerprint.
#[cfg(unix)]
fn plan_for(model_root: &Path) -> String {
    let mut plan: serde_json::Value =
        serde_json::from_str(crate::planner::tests::SYNTHETIC_PLANNER_OUTPUT).unwrap();
    plan["geometry"]["model_fingerprint"] =
        serde_json::json!(model_fingerprint(&manifest(), model_root).unwrap());
    plan["geometry_digest"] =
        serde_json::json!(crate::planner::geometry_digest(&plan["geometry"]).unwrap());
    plan.to_string()
}

/// The same plan for an elastic pool that holds the target concurrency.
#[cfg(unix)]
fn elastic_plan_for(model_root: &Path) -> String {
    let mut plan: serde_json::Value = serde_json::from_str(&plan_for(model_root)).unwrap();
    plan["geometry"]["identity"]["profile_id"] =
        serde_json::json!(crate::environment::ELASTIC_PROFILE_ID);
    plan["geometry"]["layout_id"] = serde_json::json!("BLNHC");
    plan["policy"]["maximum_concurrency"] = plan["policy"]["target_concurrency"].clone();
    plan["geometry_digest"] =
        serde_json::json!(crate::planner::geometry_digest(&plan["geometry"]).unwrap());
    plan.to_string()
}

/// One load of a package that sets a target of 4 requests, on one GPU.
#[cfg(unix)]
struct Started {
    failure: Failure,
    grants: Vec<String>,
    /// What vLLM was started with, if it was.
    vllm: Option<Vec<String>>,
    kv: KvBackendCapabilities,
    max_requests: usize,
}

#[cfg(unix)]
impl Started {
    fn argument(&self, name: &str) -> &str {
        let arguments = self.vllm.as_ref().expect("vLLM was started");
        let at = arguments.iter().position(|argument| argument == name);
        &arguments[at.expect("the argument is there") + 1]
    }

    /// Whether vLLM's connector registers a pool the engine can resize.
    fn elastic(&self) -> bool {
        let transfer: serde_json::Value =
            serde_json::from_str(self.argument("--kv-transfer-config")).unwrap();
        transfer["kv_connector_extra_config"]["kapsl_live_resize"]
            .as_bool()
            .unwrap()
    }
}

/// `live_resize` is what the engine passes on from the package;
/// `elastic_plans` says whether the planner plans an elastic pool.
#[cfg(unix)]
async fn start(
    live_resize: Option<serde_json::Value>,
    grants: FakeGrants,
    elastic_plans: bool,
) -> Started {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let elastic = elastic_plans.then(|| elastic_plan_for(model.path()));
    let python = stub_python_with(runtime.path(), &plan_for(model.path()), elastic.as_deref());
    let grants = Arc::new(grants);
    let connector = ConnectorCapabilities {
        live_resize_async_scheduling: true,
        live_resize_drains_tail: true,
    };
    let backend = backend_with(grants.clone(), python, runtime.path(), connector);
    let mut config = initialize(serde_json::json!({}));
    let connection = config.kv_connection.as_mut().unwrap();
    connection["target_concurrency"] = serde_json::json!(4);
    if let Some(live_resize) = live_resize {
        connection["live_resize"] = live_resize;
    }
    backend.initialize(owner(), config).await.unwrap();
    let failure = backend
        .load(model.path().display().to_string(), admission(64 * GIB))
        .await
        .unwrap_err();
    let events = lock(&grants.events)
        .iter()
        .filter(|event| event.starts_with("reserve"))
        .cloned()
        .collect();
    Started {
        failure,
        grants: events,
        vllm: std::fs::read_to_string(runtime.path().join("vllm-args"))
            .ok()
            .map(|arguments| arguments.lines().map(str::to_string).collect()),
        kv: backend.kv_capabilities().await.unwrap(),
        max_requests: backend.batching_policy().max_requests,
    }
}

#[cfg(unix)]
#[tokio::test]
async fn a_package_that_does_not_say_gets_an_elastic_pool_of_the_fixed_size() {
    let started = start(None, FakeGrants::default(), true).await;
    assert!(started.failure.message.contains("exited during startup"));
    assert!(started.elastic());
    // The pool may grow to the size a fixed one has, and no further.
    assert_eq!(started.argument("--kv-cache-memory-bytes"), "316416");
    assert_eq!(
        started.grants,
        ["reserve 8 candidates for kapsl-chat-7-0, up to 309 blocks"]
    );
    assert!(!started
        .vllm
        .as_ref()
        .unwrap()
        .contains(&"--no-async-scheduling".to_string()));
    assert_eq!(started.kv, KvBackendCapabilities::cuda_vmm_shared_pool());
    assert_eq!(started.max_requests, 4);
}

#[cfg(unix)]
#[tokio::test]
async fn a_package_that_turns_elastic_kv_off_gets_a_fixed_pool() {
    let started = start(Some(serde_json::json!(false)), FakeGrants::default(), true).await;
    assert!(!started.elastic());
    assert_eq!(started.argument("--kv-cache-memory-bytes"), "316416");
    assert_eq!(started.grants, ["reserve 8 candidates for kapsl-chat-7-0"]);
    assert_eq!(started.kv, KvBackendCapabilities::cuda_ipc_shared_pool());
    assert_eq!(started.max_requests, 4);
}

#[cfg(unix)]
#[tokio::test]
async fn a_model_that_cannot_have_the_default_elastic_pool_gets_a_fixed_one() {
    let no_virtual_memory = FakeGrants {
        refuse_alignment: true,
        ..FakeGrants::default()
    };
    for (grants, elastic_plans) in [(FakeGrants::default(), false), (no_virtual_memory, true)] {
        let started = start(None, grants, elastic_plans).await;
        assert!(
            started.failure.message.contains("exited during startup"),
            "{:?}",
            started.failure
        );
        assert!(!started.elastic());
        assert_eq!(started.grants, ["reserve 8 candidates for kapsl-chat-7-0"]);
        // The engine is told what the model has, not what was tried first.
        assert_eq!(started.kv, KvBackendCapabilities::cuda_ipc_shared_pool());
        assert_eq!(started.max_requests, 4);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn elastic_kv_a_package_asks_for_is_never_replaced_by_a_fixed_pool() {
    let started = start(Some(serde_json::json!({})), FakeGrants::default(), false).await;
    assert!(
        started.failure.message.contains("must use BLNHC layout"),
        "{:?}",
        started.failure
    );
    assert!(started.vllm.is_none());
    assert!(started.grants.is_empty());
}

#[cfg(unix)]
#[tokio::test]
async fn a_full_device_is_not_asked_for_another_kind_of_pool() {
    let full = FakeGrants {
        refuse: true,
        ..FakeGrants::default()
    };
    let started = start(None, full, true).await;
    assert_eq!(started.failure.code, ErrorCode::ResourceExhausted);
    assert!(started.vllm.is_none());
    assert_eq!(started.grants.len(), 1, "{:?}", started.grants);
}

#[cfg(unix)]
#[tokio::test]
async fn an_exact_launch_starts_vllm_with_the_granted_bytes_and_cancels_on_failure() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let python = stub_python(runtime.path(), &plan_for(model.path()));
    let grants = Arc::new(FakeGrants::default());
    let backend = new_backend(grants.clone(), python, runtime.path());
    backend
        .initialize(
            owner(),
            initialize(serde_json::json!({"kv_cache": {"mode": "auto", "target_concurrency": 4}})),
        )
        .await
        .unwrap();

    let failure = backend
        .load(model.path().display().to_string(), admission(64 * GIB))
        .await
        .unwrap_err();

    assert_eq!(failure.code, ErrorCode::BackendError, "{failure:?}");
    assert!(
        failure.message.contains("exited during startup"),
        "{failure:?}"
    );
    let events = lock(&grants.events).clone();
    assert_eq!(events[0], "reserve 8 candidates for kapsl-chat-7-0");
    assert!(events[1..]
        .iter()
        .all(|event| event == "cancel kapsl-chat-7-0"));
    assert!(events.len() > 1, "the unclaimed grant was cancelled");
    let arguments = std::fs::read_to_string(runtime.path().join("vllm-args")).unwrap();
    let arguments: Vec<&str> = arguments.lines().collect();
    assert!(arguments
        .windows(2)
        .any(|pair| pair == ["--kv-cache-memory-bytes", "316416"]));
    let transfer = arguments
        .windows(2)
        .find(|pair| pair[0] == "--kv-transfer-config")
        .map(|pair| pair[1])
        .unwrap();
    let transfer: serde_json::Value = serde_json::from_str(transfer).unwrap();
    assert_eq!(
        transfer["kv_connector_extra_config"]["kapsl_provisioning_grant"]["token"],
        "opaque-token"
    );
    assert!(runtime.path().join("kv-plan.json").is_file());
    assert_eq!(
        backend.actual_memory().await.unwrap(),
        MemoryReport::default()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn an_exact_launch_needs_the_memory_the_engine_grants() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let refusing = new_backend(
        Arc::new(FakeGrants {
            refuse: true,
            ..FakeGrants::default()
        }),
        stub_python(runtime.path(), &plan_for(model.path())),
        runtime.path(),
    );
    refusing
        .initialize(
            owner(),
            initialize(serde_json::json!({"kv_cache": {"mode": "auto", "target_concurrency": 4}})),
        )
        .await
        .unwrap();
    let failure = refusing
        .load(model.path().display().to_string(), admission(64 * GIB))
        .await
        .unwrap_err();
    assert_eq!(failure.code, ErrorCode::ResourceExhausted, "{failure:?}");
    assert!(
        !runtime.path().join("vllm-args").exists(),
        "vLLM never started"
    );
}
