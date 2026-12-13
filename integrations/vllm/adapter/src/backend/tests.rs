use std::collections::BTreeMap;

use kapsl_managed_adapter::kapsl_engine_api::{
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain,
};
use kapsl_managed_adapter::kapsl_managed_abi::DeviceAssignment;

use super::*;
use crate::environment::ConnectorCapabilities;

const GIB: usize = 1024 * 1024 * 1024;

/// Records what the backend asked of the engine's KV reservation.
#[derive(Default)]
struct FakeGrants {
    events: Mutex<Vec<String>>,
    refuse: bool,
}

impl KvGrants for Arc<FakeGrants> {
    fn alignment_blocks(&self, _: &BTreeSet<KvMemoryDomain>, _: u64) -> Result<u64, String> {
        Ok(1)
    }

    fn reserve(&self, request: &GrantRequest) -> Result<ReservedGrant, String> {
        lock(&self.events).push(format!(
            "reserve {} candidates for {}",
            request.candidates.len(),
            request.participant_base
        ));
        if self.refuse {
            return Err("no room".to_string());
        }
        Ok(ReservedGrant {
            proof: KvProvisioningGrant {
                token: "opaque-token".to_string(),
                geometry_digest: request.geometry_digest.clone(),
                authority_generation: 3,
                expires_at_unix_ms: 42,
            },
            selected: request.candidates[0].clone(),
            selected_index: 0,
        })
    }

    fn cancel(&self, participant_base: &str) {
        lock(&self.events).push(format!("cancel {participant_base}"));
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
    }
}

fn new_backend<G: KvGrants>(grants: G, python: PathBuf, runtime_dir: &Path) -> VllmBackend<G> {
    let find: Arc<FindPython> = Arc::new(move || {
        Ok(CertifiedPython {
            python: python.clone(),
            capabilities: ConnectorCapabilities::default(),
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
    let backend = new_backend(NoKvGrants, PathBuf::from("python"), runtime.path());
    let descriptor = backend.descriptor();
    descriptor.validate().unwrap();
    assert_eq!(descriptor.backend, "vllm");
    assert!(descriptor.capabilities.openai_wire);
}

#[tokio::test]
async fn initialize_refuses_what_vllm_cannot_serve() {
    let runtime = tempfile::tempdir().unwrap();
    let auto = serde_json::json!({"kv_cache": {"mode": "auto", "target_concurrency": 4}});
    let refused = |config: Initialize| {
        let backend = new_backend(NoKvGrants, PathBuf::from("python"), runtime.path());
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
    elastic.kv_connection.as_mut().unwrap()["live_resize"] = serde_json::json!({});
    assert!(refused(elastic).await.contains("maximum_concurrency"));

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
    let backend = new_backend(NoKvGrants, PathBuf::from("python"), runtime.path());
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
    let backend = new_backend(NoKvGrants, PathBuf::from("python"), runtime.path());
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
    use std::os::unix::fs::PermissionsExt;

    let plan_path = directory.join("plan-fixture.json");
    std::fs::write(&plan_path, plan).unwrap();
    let script = directory.join("python");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\ncase \"$2\" in\n  kapsl_vllm_connector.plan) cat '{}' ;;\n  *) printf '%s\\n' \"$@\" > '{}'; echo 'stub vLLM stops' >&2; exit 3 ;;\nesac\n",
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
async fn without_the_engine_kv_reservation_an_exact_launch_is_unsupported() {
    let runtime = tempfile::tempdir().unwrap();
    let model = model_dir();
    let python = stub_python(runtime.path(), &plan_for(model.path()));
    let backend = new_backend(NoKvGrants, python, runtime.path());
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
    assert_eq!(failure.code, ErrorCode::Unsupported, "{failure:?}");
    assert!(failure.message.contains("legacy_fraction"));
    assert!(
        !runtime.path().join("vllm-args").exists(),
        "vLLM never started"
    );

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
}
