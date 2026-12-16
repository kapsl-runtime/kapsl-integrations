use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::thread::JoinHandle;

use kapsl_kv_abi::KvAdapterProfile;

use super::*;

fn connection(socket: &Path) -> KvConnection {
    KvConnection::from_initialize(
        Some(&serde_json::json!({
            "kapsl_control_endpoint": format!("unix://{}", socket.display()),
            "kapsl_participant_id": "kapsl-chat-7-0",
            "lease_ttl_ms": 30_000,
        })),
        "Demo",
    )
    .unwrap()
}

/// A control socket that answers one request with `answer` and returns the
/// request. `{id}` in the answer becomes the id of the request.
fn engine(socket: &Path, answer: &str) -> JoinHandle<serde_json::Value> {
    let listener = UnixListener::bind(socket).unwrap();
    let answer = answer.to_string();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut line = String::new();
        BufReader::new(stream.try_clone().unwrap())
            .read_line(&mut line)
            .unwrap();
        let request: serde_json::Value = serde_json::from_str(&line).unwrap();
        let answer = answer.replace("{id}", request["request_id"].as_str().unwrap());
        stream.write_all(answer.as_bytes()).unwrap();
        request
    })
}

fn answered(result: &str) -> String {
    format!("{{\"abi_version\":{{\"major\":1,\"minor\":7}},\"request_id\":\"{{id}}\",{result}}}\n")
}

fn request() -> KvProvisionalGrantRequest {
    let candidate = |block_count, effective_target_concurrency| KvProvisionalCandidate {
        block_count,
        bytes_per_block: 4096,
        effective_target_concurrency,
    };
    KvProvisionalGrantRequest {
        participant_base: "kapsl-chat-7-0".to_string(),
        backend: "demo".to_string(),
        model_fingerprint: "sha256:model".to_string(),
        geometry_digest: format!("sha256:{}", "a".repeat(64)),
        adapter_profile: KvAdapterProfile {
            adapter_id: "demo-plugin".to_string(),
            adapter_version: "1.0.0".to_string(),
            backend_version: "2.0.0".to_string(),
            profile_id: "demo-v1".to_string(),
        },
        capacity_pool_id: "demo.pool.0".to_string(),
        group_ids: BTreeSet::from(["demo.kv.0".to_string()]),
        memory_domains: BTreeSet::from([KvMemoryDomain::Cuda { device_id: 2 }]),
        candidates: vec![candidate(64, 4), candidate(16, 1)],
        maximum_block_count: None,
        stripe_count: None,
        ttl_ms: 60_000,
    }
}

#[test]
fn a_grant_is_asked_for_and_names_the_candidate_that_fit() {
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("kv.sock");
    let engine = engine(
        &socket,
        &answered(&format!(
            "\"result\":\"provisional_grant\",\"grant\":{{\"proof\":{{\"token\":\"kvg1_x\",\"geometry_digest\":\"sha256:{}\",\"authority_generation\":3,\"expires_at_unix_ms\":42}},\"selected_candidate_index\":1}}",
            "a".repeat(64)
        )),
    );
    let request = request();
    let grant = EngineKvGrants
        .reserve(&connection(&socket), &request)
        .unwrap();
    assert_eq!(grant.proof.token, "kvg1_x");
    assert_eq!(
        selected_candidate(&request, &grant).unwrap().block_count,
        16
    );

    let sent = engine.join().unwrap();
    assert_eq!(sent["operation"], "reserve_provisional");
    assert_eq!(
        sent["abi_version"],
        serde_json::json!({"major": 1, "minor": 7})
    );
    assert_eq!(sent["request"]["participant_base"], "kapsl-chat-7-0");
    assert_eq!(sent["request"]["candidates"][0]["block_count"], 64);
}

#[test]
fn a_refusal_says_whether_the_memory_is_in_use() {
    let directory = tempfile::tempdir().unwrap();
    for (name, error, code) in [
        (
            "full",
            "{\"kind\":\"capacity_exhausted\",\"message\":\"cuda:2 has no room\"}",
            ErrorCode::ResourceExhausted,
        ),
        (
            "old",
            "{\"kind\":\"unsupported\",\"operation\":\"reserve_provisional\"}",
            ErrorCode::Unsupported,
        ),
        (
            "stranger",
            "{\"kind\":\"not_found\",\"message\":\"no backend that this engine started\"}",
            ErrorCode::BackendError,
        ),
    ] {
        let socket = directory.path().join(name);
        let engine = engine(
            &socket,
            &answered(&format!("\"result\":\"error\",\"error\":{error}")),
        );
        let failure = EngineKvGrants
            .reserve(&connection(&socket), &request())
            .unwrap_err();
        assert_eq!(failure.code, code, "{failure:?}");
        assert!(
            failure.message.contains("granted no KV memory"),
            "{failure:?}"
        );
        engine.join().unwrap();
    }
}

#[test]
fn the_alignment_comes_from_the_engine() {
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("kv.sock");
    let engine = engine(
        &socket,
        &answered("\"result\":\"live_resize_alignment\",\"block_count\":8192"),
    );
    let domains = BTreeSet::from([KvMemoryDomain::Cuda { device_id: 2 }]);
    assert_eq!(
        EngineKvGrants
            .alignment_blocks(&connection(&socket), &domains, 256)
            .unwrap(),
        8192
    );
    let sent = engine.join().unwrap();
    assert_eq!(sent["operation"], "live_resize_alignment");
    assert_eq!(sent["bytes_per_block"], 256);
}

#[test]
fn an_answer_that_is_cut_or_for_another_request_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    for (name, answer, expected) in [
        (
            "cut",
            "{\"abi_version\"".to_string(),
            "closed the connection",
        ),
        (
            "other",
            answered("\"result\":\"ack\"").replace("{id}", "someone-else"),
            "someone-else",
        ),
        ("ack", answered("\"result\":\"ack\""), "another answer"),
    ] {
        let socket = directory.path().join(name);
        let engine = engine(&socket, &answer);
        let failure = EngineKvGrants
            .reserve(&connection(&socket), &request())
            .unwrap_err();
        assert_eq!(failure.code, ErrorCode::BackendError, "{failure:?}");
        assert!(failure.message.contains(expected), "{failure:?}");
        engine.join().unwrap();
    }
    let missing = EngineKvGrants
        .reserve(&connection(&directory.path().join("none")), &request())
        .unwrap_err();
    assert!(missing.message.contains("connect"), "{missing:?}");
}

#[test]
fn an_unused_grant_is_given_back_by_its_participant_base() {
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("kv.sock");
    let engine = engine(&socket, &answered("\"result\":\"ack\""));
    EngineKvGrants.cancel(&connection(&socket));
    let sent = engine.join().unwrap();
    assert_eq!(sent["operation"], "cancel_provisional");
    assert_eq!(sent["participant_base"], "kapsl-chat-7-0");
}
