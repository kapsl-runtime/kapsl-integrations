use std::path::PathBuf;
use std::time::Duration;

use super::*;
use crate::settings::LiveResizeSettings;

fn connection() -> KvConnection {
    KvConnection {
        control_endpoint: "unix:///tmp/kapsl.sock".to_string(),
        participant_base: "worker".to_string(),
        lease_ttl_ms: 30_000,
        target_concurrency: None,
    }
}

fn eager_settings() -> VllmSettings {
    VllmSettings {
        enforce_eager: true,
        max_model_len: 512,
        ..VllmSettings::default()
    }
}

fn live_resize_settings() -> LiveResizeSettings {
    LiveResizeSettings {
        maximum_concurrency: 8,
        grow_utilization_percent: 80,
        shrink_utilization_percent: 25,
        shrink_idle: Duration::from_secs(60),
    }
}

fn arguments(launch: &Launch<'_>) -> Vec<String> {
    launch
        .command()
        .unwrap()
        .get_args()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect()
}

fn launch<'a>(settings: &'a VllmSettings, model_root: &'a Path) -> Launch<'a> {
    Launch {
        python: Path::new("python"),
        model_root,
        served_model_name: "test-model",
        port: 12345,
        settings,
        capabilities: ConnectorCapabilities::default(),
        tensor_parallel_size: 1,
        cuda_visible_devices: "0",
        kv_transfer_config: "{\"exact\":true}",
        memory: MemoryArgument::ExactBytes(316_416),
    }
}

#[test]
fn the_kv_connection_comes_from_initialize() {
    let value = serde_json::json!({
        "kapsl_control_endpoint": "unix:///run/kapsl/kv.sock",
        "kapsl_participant_id": "kapsl-chat-7-0",
        "lease_ttl_ms": 30_000,
        "a_later_field": true,
    });
    assert_eq!(
        KvConnection::from_initialize(Some(&value)).unwrap(),
        KvConnection {
            control_endpoint: "unix:///run/kapsl/kv.sock".to_string(),
            participant_base: "kapsl-chat-7-0".to_string(),
            lease_ttl_ms: 30_000,
            target_concurrency: None,
        }
    );
    assert!(KvConnection::from_initialize(None)
        .unwrap_err()
        .contains("needs the KV connection"));
    let mut empty = value.clone();
    empty["kapsl_participant_id"] = serde_json::json!(" ");
    assert!(KvConnection::from_initialize(Some(&empty)).is_err());
    let mut no_lease = value;
    no_lease["lease_ttl_ms"] = serde_json::json!(0);
    assert!(KvConnection::from_initialize(Some(&no_lease)).is_err());
}

#[test]
fn the_kv_config_uses_tagged_cuda_domains_and_a_rank_map() {
    let encoded =
        kv_transfer_config(&connection(), "sha256:model", &[0, 2], None, false, false).unwrap();
    let value: serde_json::Value = serde_json::from_str(&encoded).unwrap();
    assert_eq!(value["kv_connector"], "KapslConnectorV1");
    let extra = &value["kv_connector_extra_config"];
    assert_eq!(extra["kapsl_control_endpoint"], "unix:///tmp/kapsl.sock");
    assert_eq!(extra["kapsl_participant_id"], "worker");
    assert_eq!(extra["kapsl_memory_domains"][0]["kind"], "cuda");
    assert_eq!(extra["kapsl_memory_domains"][1]["device_id"], 2);
    assert_eq!(extra["kapsl_rank_device_map"]["0"], 0);
    assert_eq!(extra["kapsl_rank_device_map"]["1"], 2);
    assert_eq!(extra["kapsl_kv_mode"], "shared_pool");
    assert_eq!(extra["kapsl_vmm_conformance"], false);
    assert!(kv_transfer_config(&connection(), "sha256:model", &[0], None, false, true).is_err());
}

#[test]
fn an_exact_kv_config_carries_the_single_use_authority_proof() {
    let proof = KvProvisioningGrant {
        token: "opaque-token".to_string(),
        geometry_digest: format!("sha256:{}", "a".repeat(64)),
        authority_generation: 7,
        expires_at_unix_ms: 42,
    };
    let encoded = kv_transfer_config(
        &connection(),
        "sha256:model",
        &[0],
        Some(&proof),
        false,
        false,
    )
    .unwrap();
    let value: serde_json::Value = serde_json::from_str(&encoded).unwrap();
    assert_eq!(
        value["kv_connector_extra_config"]["kapsl_provisioning_grant"],
        serde_json::to_value(proof).unwrap()
    );

    let live = kv_transfer_config(&connection(), "sha256:model", &[0], None, true, true).unwrap();
    let live: serde_json::Value = serde_json::from_str(&live).unwrap();
    assert_eq!(live["kv_connector_extra_config"]["kapsl_live_resize"], true);
    assert_eq!(
        live["kv_connector_extra_config"]["kapsl_vmm_conformance"],
        true
    );
}

#[test]
fn cuda_visibility_maps_through_the_inherited_devices() {
    assert_eq!(cuda_visibility(&[0, 2], None).unwrap(), "0,2");
    assert_eq!(cuda_visibility(&[0, 2], Some(" ")).unwrap(), "0,2");
    assert_eq!(cuda_visibility(&[1], Some("3, 5")).unwrap(), "5");
    assert!(cuda_visibility(&[2], Some("3,5"))
        .unwrap_err()
        .contains("outside CUDA_VISIBLE_DEVICES=3,5"));
}

#[test]
fn the_model_fingerprint_follows_the_manifest_and_the_files() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("config.json"), "{}").unwrap();
    std::fs::create_dir(directory.path().join("subdir")).unwrap();
    let manifest = serde_json::json!({"project_name": "chat"});
    let first = model_fingerprint(&manifest, directory.path()).unwrap();
    assert!(first.starts_with("sha256:"));
    assert_eq!(
        model_fingerprint(&manifest, directory.path()).unwrap(),
        first
    );

    let other_manifest = serde_json::json!({"project_name": "chat2"});
    assert_ne!(
        model_fingerprint(&other_manifest, directory.path()).unwrap(),
        first
    );
    std::fs::write(directory.path().join("config.json"), "{ }").unwrap();
    assert_ne!(
        model_fingerprint(&manifest, directory.path()).unwrap(),
        first
    );
}

#[test]
fn the_model_is_a_named_vllm_argument() {
    let settings = eager_settings();
    let model_root = PathBuf::from("models").join("chat");
    let mut legacy = launch(&settings, &model_root);
    legacy.memory = MemoryArgument::LegacyFraction(0.25);
    let arguments = arguments(&legacy);
    assert!(arguments
        .windows(2)
        .any(|pair| pair[0] == "--model" && Path::new(&pair[1]) == model_root));
    assert!(arguments
        .windows(2)
        .any(|pair| pair == ["--gpu-memory-utilization", "0.25"]));
    assert!(!arguments
        .iter()
        .any(|argument| argument == "--kv-cache-memory-bytes"));
}

#[test]
fn an_exact_launch_uses_the_byte_flag_and_only_the_startup_sentinel() {
    let settings = eager_settings();
    let model_root = PathBuf::from("model");
    let arguments = arguments(&launch(&settings, &model_root));

    assert!(arguments
        .windows(2)
        .any(|pair| pair == ["--kv-cache-memory-bytes", "316416"]));
    assert!(arguments.windows(2).any(|pair| {
        pair == [
            "--gpu-memory-utilization",
            EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL,
        ]
    }));
    assert_eq!(
        arguments
            .iter()
            .filter(|argument| *argument == "--gpu-memory-utilization")
            .count(),
        1
    );
    assert!(arguments
        .iter()
        .any(|argument| argument == "--enable-prefix-caching"));
    assert!(!arguments
        .iter()
        .any(|argument| argument == "--no-async-scheduling"));

    let mut zero = launch(&settings, &model_root);
    zero.memory = MemoryArgument::ExactBytes(0);
    assert!(zero.command().unwrap_err().contains("zero-byte"));
    let mut unconfigured = launch(&settings, &model_root);
    unconfigured.kv_transfer_config = " ";
    assert!(unconfigured.command().is_err());
}

#[test]
fn the_eager_flag_follows_the_setting() {
    let model_root = PathBuf::from("model");
    let count = |settings: &VllmSettings| {
        arguments(&launch(settings, &model_root))
            .iter()
            .filter(|argument| *argument == "--enforce-eager")
            .count()
    };
    let mut settings = eager_settings();
    assert_eq!(count(&settings), 1);
    settings.enforce_eager = false;
    assert_eq!(count(&settings), 0);
}

/// Number of `--no-async-scheduling` arguments in an elastic launch for a
/// connector with the given capabilities.
fn elastic_sync_scheduling_flags(capabilities: ConnectorCapabilities) -> usize {
    let settings = VllmSettings {
        live_resize: Some(live_resize_settings()),
        ..eager_settings()
    };
    let model_root = PathBuf::from("model");
    let mut elastic = launch(&settings, &model_root);
    elastic.capabilities = capabilities;
    arguments(&elastic)
        .iter()
        .filter(|argument| *argument == "--no-async-scheduling")
        .count()
}

#[test]
fn an_elastic_launch_disables_overlapping_vllm_batches() {
    // A connector that declares nothing is safe only with one model batch
    // in flight. This is the launch every connector up to 0.7.1 gets.
    assert_eq!(
        elastic_sync_scheduling_flags(ConnectorCapabilities::default()),
        1
    );
}

#[test]
fn an_elastic_launch_keeps_async_scheduling_for_a_connector_that_fences_it() {
    assert_eq!(
        elastic_sync_scheduling_flags(ConnectorCapabilities {
            live_resize_async_scheduling: true,
            ..Default::default()
        }),
        0
    );
}

#[test]
fn a_fixed_pool_launch_never_changes_vllm_scheduling() {
    let settings = eager_settings();
    let model_root = PathBuf::from("model");
    for live_resize_async_scheduling in [false, true] {
        let mut fixed = launch(&settings, &model_root);
        fixed.capabilities = ConnectorCapabilities {
            live_resize_async_scheduling,
            ..Default::default()
        };
        assert!(!arguments(&fixed)
            .iter()
            .any(|argument| argument == "--no-async-scheduling"));
    }
}

#[test]
fn tensor_parallel_launches_name_their_size_and_the_python_goes_first_on_path() {
    let settings = eager_settings();
    let model_root = PathBuf::from("model");
    let python = PathBuf::from("pack").join("bin").join("python");
    let mut parallel = launch(&settings, &model_root);
    parallel.tensor_parallel_size = 2;
    parallel.python = &python;
    let command = parallel.command().unwrap();
    let parallel_arguments: Vec<_> = command
        .get_args()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect();
    assert!(parallel_arguments
        .windows(2)
        .any(|pair| pair == ["--tensor-parallel-size", "2"]));
    let path = command
        .get_envs()
        .find(|(key, _)| *key == "PATH")
        .and_then(|(_, value)| value)
        .expect("PATH is set");
    assert_eq!(
        std::env::split_paths(path).next().unwrap(),
        PathBuf::from("pack").join("bin")
    );
    assert!(arguments(&launch(&settings, &model_root))
        .iter()
        .all(|argument| argument != "--tensor-parallel-size"));
}

#[test]
fn a_loopback_port_is_reserved() {
    assert_ne!(reserve_loopback_port().unwrap(), 0);
}
