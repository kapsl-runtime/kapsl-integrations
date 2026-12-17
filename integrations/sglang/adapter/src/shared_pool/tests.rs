use super::*;

fn connection() -> KvConnection {
    KvConnection::from_initialize(
        Some(&serde_json::json!({
            "kapsl_control_endpoint": "unix:///run/kapsl/kv.sock",
            "kapsl_participant_id": "kapsl-model-1-0",
            "lease_ttl_ms": 30_000,
        })),
        "SGLang",
    )
    .unwrap()
}

/// Qwen2.5-0.5B.
const GEOMETRY: KvGeometry = KvGeometry {
    layers: 24,
    kv_heads: 2,
    head_dim: 64,
    row_bytes: 256,
    bytes_per_token: 48 * 256,
    max_position_embeddings: Some(32768),
    plain_attention: true,
};

fn plan<'a>(connection: &'a KvConnection, geometry: &'a KvGeometry) -> PoolPlan<'a> {
    PoolPlan {
        connection,
        model_fingerprint: "sha256:model",
        device_id: 2,
        geometry,
        context_length: 8191,
        pool_tokens: 65535,
        target_concurrency: 8,
        startup_timeout: Duration::from_secs(600),
    }
}

#[test]
fn the_pool_holds_one_context_and_ends_one_token_past_the_limit() {
    // Qwen2.5-0.5B rows are 256 bytes, so 2 MiB granules give 8192 blocks.
    assert_eq!(pool_bounds(8192, 8191, 65535).unwrap(), (8192, 65536));
    // Both ends round up to whole granules in every stripe.
    assert_eq!(pool_bounds(8192, 8192, 40_000).unwrap(), (16384, 40960));
    // The maximum is never below the minimum.
    assert_eq!(pool_bounds(8192, 32768, 4096).unwrap(), (40960, 40960));
    assert!(pool_bounds(0, 8191, 65535).is_err());
    assert!(pool_bounds(8192, 8191, u64::from(u32::MAX) + 1)
        .unwrap_err()
        .contains("max_total_tokens"));
}

#[test]
fn the_grant_request_is_striped_and_starts_at_the_minimum() {
    let connection = connection();
    let plan = plan(&connection, &GEOMETRY);
    let request = plan.grant_request(8192).unwrap();
    request.validate().unwrap();
    assert_eq!(request.backend, "sglang");
    assert_eq!(request.participant_base, "kapsl-model-1-0");
    assert_eq!(request.capacity_pool_id, "sglang.pool.0");
    assert_eq!(
        request.group_ids,
        BTreeSet::from(["sglang.kv.0".to_string()])
    );
    assert_eq!(
        request.memory_domains,
        BTreeSet::from([KvMemoryDomain::Cuda { device_id: 2 }])
    );
    assert_eq!(
        request.adapter_profile,
        KvAdapterProfile {
            adapter_id: "kapsl-sglang-adapter".to_string(),
            adapter_version: "0.3.0".to_string(),
            backend_version: "0.5.23".to_string(),
            profile_id: "sglang-v1-striped-cuda-vmm/mha-nhd-token".to_string(),
        }
    );
    assert_eq!(
        request.candidates,
        [KvProvisionalCandidate {
            block_count: 8192,
            bytes_per_block: 12_288,
            effective_target_concurrency: 8,
        }]
    );
    assert_eq!(request.maximum_block_count, Some(65536));
    assert_eq!(request.stripe_count, Some(48));
    assert_eq!(request.ttl_ms, 660_000);
    // The digest is canonical and changes with what it certifies.
    assert_eq!(
        request.geometry_digest,
        plan.grant_request(8192).unwrap().geometry_digest
    );
    assert_ne!(
        request.geometry_digest,
        plan.grant_request(16384).unwrap().geometry_digest
    );
}

#[test]
fn a_model_with_more_buffers_than_one_pool_can_carry_is_refused() {
    let connection = connection();
    let geometry = KvGeometry {
        layers: 127,
        ..GEOMETRY
    };
    assert!(plan(&connection, &geometry)
        .grant_request(8192)
        .unwrap_err()
        .contains("127 layers"));
}

#[test]
fn the_participant_gets_the_grant_for_a_pool_the_engine_resizes() {
    let connection = connection();
    let plan = plan(&connection, &GEOMETRY);
    let digest = plan.grant_request(8192).unwrap().geometry_digest;
    let config = plan
        .participant_config(&KvProvisioningGrant {
            token: "kvg1_x".to_string(),
            geometry_digest: digest.clone(),
            authority_generation: 3,
            expires_at_unix_ms: 42,
        })
        .unwrap();
    let value: serde_json::Value = serde_json::from_str(&config).unwrap();
    assert_eq!(value["kapsl_kv_mode"], "shared_pool");
    assert_eq!(value["kapsl_live_resize"], true);
    assert_eq!(value["kapsl_rank_device_map"]["0"], 2);
    assert_eq!(value["kapsl_provisioning_grant"]["token"], "kvg1_x");
    assert_eq!(value["kapsl_provisioning_grant"]["geometry_digest"], digest);
}
