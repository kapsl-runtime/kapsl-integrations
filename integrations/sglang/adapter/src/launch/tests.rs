use std::path::PathBuf;

use super::*;

fn launch<'a>(model_root: &'a Path, python: &'a Path) -> Launch<'a> {
    Launch {
        python,
        model_root,
        served_model_name: "chat",
        port: 12345,
        max_total_tokens: 8192,
        context_length: None,
        cuda_visible_devices: "3",
        participant_config: "{\"opaque\":true}",
    }
}

fn arguments(command: &Command) -> Vec<String> {
    command
        .get_args()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect()
}

fn env<'a>(command: &'a Command, name: &str) -> Option<&'a std::ffi::OsStr> {
    command
        .get_envs()
        .find(|(key, _)| *key == name)
        .and_then(|(_, value)| value)
}

#[test]
fn the_launcher_runs_sglang_on_loopback_with_its_pool_size() {
    let model_root = PathBuf::from("models").join("chat");
    let python = PathBuf::from("pack").join("bin").join("python");
    let command = launch(&model_root, &python).command().unwrap();
    let arguments = arguments(&command);
    assert_eq!(arguments[..2], ["-m", LAUNCH_MODULE]);
    for pair in [
        ["--served-model-name", "chat"],
        ["--host", "127.0.0.1"],
        ["--port", "12345"],
        ["--max-total-tokens", "8192"],
    ] {
        assert!(
            arguments.windows(2).any(|window| window == pair),
            "{pair:?}"
        );
    }
    assert!(arguments
        .windows(2)
        .any(|pair| pair[0] == "--model-path" && Path::new(&pair[1]) == model_root));
    assert!(!arguments
        .iter()
        .any(|argument| argument == "--context-length"));
    assert_eq!(
        env(&command, KV_PARTICIPANT_CONFIG_ENV).unwrap(),
        "{\"opaque\":true}"
    );
    assert_eq!(env(&command, "CUDA_VISIBLE_DEVICES").unwrap(), "3");
    assert_eq!(
        env(&command, "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION").unwrap(),
        "false"
    );
    let path = env(&command, "PATH").expect("PATH is set");
    assert_eq!(
        std::env::split_paths(path).next().unwrap(),
        PathBuf::from("pack").join("bin")
    );
}

#[test]
fn a_context_length_is_passed_and_a_missing_participant_is_refused() {
    let model_root = PathBuf::from("model");
    let python = PathBuf::from("python3");
    let mut bounded = launch(&model_root, &python);
    bounded.context_length = Some(4096);
    assert!(arguments(&bounded.command().unwrap())
        .windows(2)
        .any(|pair| pair == ["--context-length", "4096"]));
    let mut unconfigured = launch(&model_root, &python);
    unconfigured.participant_config = " ";
    assert!(unconfigured.command().is_err());
}

#[test]
fn the_opaque_participant_registers_one_cuda_device() {
    let connection = KvConnection::from_initialize(
        Some(&serde_json::json!({
            "kapsl_control_endpoint": "unix:///run/kapsl/kv.sock",
            "kapsl_participant_id": "kapsl-chat-7-1",
            "lease_ttl_ms": 30_000,
        })),
        "SGLang",
    )
    .unwrap();
    let encoded = opaque_participant_config(&connection, "sha256:model", 2).unwrap();
    let value: serde_json::Value = serde_json::from_str(&encoded).unwrap();
    assert_eq!(value["kapsl_kv_mode"], "opaque");
    assert_eq!(value["kapsl_participant_id"], "kapsl-chat-7-1");
    assert_eq!(value["kapsl_model_fingerprint"], "sha256:model");
    assert_eq!(value["kapsl_memory_domains"][0]["device_id"], 2);
    assert_eq!(value["kapsl_rank_device_map"]["0"], 2);
    assert_eq!(value["kapsl_live_resize"], false);
}
