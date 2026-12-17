use super::*;

const MIB: usize = 1024 * 1024;

fn owner() -> InstanceIdentity {
    InstanceIdentity {
        instance_id: "instance-1".to_string(),
        model_id: 7,
        replica_id: 1,
    }
}

/// A model directory with `config` as config.json and `weight_bytes` of
/// weights.
fn model(config: serde_json::Value, weight_bytes: usize) -> tempfile::TempDir {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("config.json"), config.to_string()).unwrap();
    std::fs::write(
        directory.path().join("model.safetensors"),
        vec![0_u8; weight_bytes],
    )
    .unwrap();
    directory
}

/// Qwen2.5-0.5B's attention: 24 layers, 14 query heads, 2 KV heads of 64.
fn qwen_config() -> serde_json::Value {
    serde_json::json!({
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "hidden_size": 896,
        "max_position_embeddings": 32768,
    })
}

#[test]
fn the_geometry_comes_from_config_json() {
    let directory = model(qwen_config(), 1);
    let geometry = kv_geometry(directory.path()).unwrap();
    assert_eq!(
        geometry,
        KvGeometry {
            layers: 24,
            kv_heads: 2,
            head_dim: 64,
            row_bytes: 2 * 64 * 2,
            bytes_per_token: 24 * 2 * 256,
            max_position_embeddings: Some(32768),
            plain_attention: false,
        }
    );
}

#[test]
fn only_architectures_with_a_plain_attention_pool_are_known_to_suit_an_elastic_one() {
    let plain = |architectures: serde_json::Value| {
        let directory = tempfile::tempdir().unwrap();
        let mut config = serde_json::json!({
            "num_hidden_layers": 24,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "hidden_size": 896,
        });
        if !architectures.is_null() {
            config["architectures"] = architectures;
        }
        std::fs::write(directory.path().join("config.json"), config.to_string()).unwrap();
        kv_geometry(directory.path()).unwrap().plain_attention
    };
    assert!(plain(serde_json::json!(["Qwen2ForCausalLM"])));
    assert!(plain(serde_json::json!(["LlamaForCausalLM"])));
    for other in [
        serde_json::Value::Null,
        serde_json::json!([]),
        serde_json::json!(["DeepseekV3ForCausalLM"]),
        serde_json::json!(["Gemma4ForCausalLM"]),
        serde_json::json!(["LlamaForCausalLM", "SomethingElse"]),
    ] {
        assert!(!plain(other.clone()), "{other}");
    }
}

#[test]
fn kv_heads_and_head_dim_have_fallbacks() {
    let directory = model(
        serde_json::json!({
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "hidden_size": 64,
            "head_dim": 32,
        }),
        1,
    );
    let geometry = kv_geometry(directory.path()).unwrap();
    // No num_key_value_heads: every query head has its own K and V.
    assert_eq!(geometry.kv_heads, 4);
    // An explicit head_dim wins over hidden_size / heads (16).
    assert_eq!(geometry.head_dim, 32);
    assert_eq!(geometry.max_position_embeddings, None);
}

#[test]
fn a_config_without_the_attention_shape_is_refused() {
    for config in [
        serde_json::json!({"num_attention_heads": 4, "hidden_size": 64}),
        serde_json::json!({"num_hidden_layers": 2, "hidden_size": 64}),
        serde_json::json!({"num_hidden_layers": 2, "num_attention_heads": 3, "hidden_size": 64}),
    ] {
        let directory = model(config.clone(), 1);
        let error = kv_geometry(directory.path()).unwrap_err();
        assert!(
            error.contains("set metadata.serving.sglang.kv_pool_bytes"),
            "{config}: {error}"
        );
    }
    let directory = tempfile::tempdir().unwrap();
    assert!(kv_geometry(directory.path()).is_err());
}

#[test]
fn the_pool_claim_counts_the_padding_page_and_rounding() {
    assert_eq!(kv_pool_claim_bytes(4096, 100).unwrap(), 4097 * 100 + 4096);
    assert!(kv_pool_claim_bytes(u64::MAX, 2).is_err());
}

#[test]
fn an_opaque_server_plans_weights_workspace_and_its_pool() {
    let directory = model(qwen_config(), 3 * MIB);
    let report = planned_memory(directory.path(), 4096, None, 2, &owner()).unwrap();
    let pool = kv_pool_claim_bytes(4096, 24 * 2 * 256).unwrap() as usize;
    let summary: Vec<_> = report
        .allocations
        .iter()
        .map(|allocation| {
            (
                allocation.allocation_id.as_str(),
                allocation.class,
                allocation.bytes,
                allocation.domain.clone(),
                allocation.source,
            )
        })
        .collect();
    let cuda = MemoryDomain::Cuda { device_id: 2 };
    let managed = MemoryAllocationSource::BackendManaged;
    assert_eq!(
        summary,
        vec![
            (
                "managed-sglang:7:1:weights:2",
                MemoryAllocationClass::PersistentWeights,
                3 * MIB,
                cuda.clone(),
                managed
            ),
            (
                "managed-sglang:7:1:workspace:2",
                MemoryAllocationClass::TransientWorkspace,
                256 * MIB,
                cuda.clone(),
                managed
            ),
            (
                "managed-sglang:7:1:kv-pool:2",
                MemoryAllocationClass::KvCache,
                pool,
                cuda,
                managed
            ),
        ]
    );
}

#[test]
fn kv_pool_bytes_replace_the_estimate_and_need_no_geometry() {
    // No attention shape in config.json: only the explicit size can plan it.
    let directory = model(serde_json::json!({}), 1);
    let report = planned_memory(directory.path(), 4096, Some(12_345), 0, &owner()).unwrap();
    assert_eq!(report.allocations[2].bytes, 12_345);
    assert!(planned_memory(directory.path(), 4096, None, 0, &owner()).is_err());
}

#[test]
fn the_workspace_is_an_eighth_of_large_weights() {
    let report = memory_report(4096 * MIB, None, 0, &owner()).unwrap();
    assert_eq!(report.allocations.len(), 2);
    assert_eq!(report.allocations[1].bytes, 512 * MIB);
}
