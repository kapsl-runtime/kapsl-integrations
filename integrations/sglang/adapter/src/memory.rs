//! What an SGLang server holds on its device, for the engine's admission:
//! its weights, a workspace and, in the opaque tier, the whole KV pool it
//! allocates at startup. A shared pool is the engine's and is charged
//! through its grant. Moved from the engine's managed SGLang
//! `memory_report.rs`.

use std::path::Path;

use kapsl_managed_adapter::kapsl_engine_api::{
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain, MemoryReport,
};
use kapsl_managed_adapter::kapsl_managed_abi::InstanceIdentity;
use kapsl_managed_adapter::model::safetensors_bytes;
use serde::Deserialize;

/// SGLang stores K and V in the model's 16-bit float type unless told
/// otherwise, and this adapter never tells it otherwise.
pub const KV_ELEMENT_BYTES: u64 = 2;
/// SGLang allocates one padding page beyond the schedulable pool; its
/// default page is one token.
pub const KV_PADDING_TOKENS: u64 = 1;
/// The smallest workspace charge.
const WORKSPACE_MIN_BYTES: usize = 256 * 1024 * 1024;

/// Architectures whose KV SGLang keeps in its plain multi-head-attention
/// pool, the one pool the elastic tier takes. SGLang finds out only after it
/// has loaded the weights, too late for the engine's admission, so a model
/// of another architecture gets an elastic pool only if its package asks.
const PLAIN_ATTENTION: &[&str] = &[
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "Qwen2ForCausalLM",
    "Qwen3ForCausalLM",
];

#[derive(Debug, Deserialize)]
struct ModelConfig {
    #[serde(default)]
    architectures: Vec<String>,
    num_hidden_layers: Option<u64>,
    num_attention_heads: Option<u64>,
    num_key_value_heads: Option<u64>,
    hidden_size: Option<u64>,
    head_dim: Option<u64>,
    max_position_embeddings: Option<u64>,
}

/// Shape of SGLang's multi-head-attention KV pool, read from config.json:
/// one K and one V buffer per layer, each a row per token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvGeometry {
    pub layers: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// Bytes of one token in one K or V buffer.
    pub row_bytes: u64,
    /// Bytes of one token over every buffer.
    pub bytes_per_token: u64,
    pub max_position_embeddings: Option<u64>,
    /// Every architecture config.json names is one of [`PLAIN_ATTENTION`].
    pub plain_attention: bool,
}

impl KvGeometry {
    /// One stripe of an elastic pool per K and per V buffer.
    pub fn stripe_count(&self) -> u64 {
        2 * self.layers
    }
}

pub fn kv_geometry(model_root: &Path) -> Result<KvGeometry, String> {
    let path = model_root.join("config.json");
    let raw = std::fs::read(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let config: ModelConfig = serde_json::from_slice(&raw)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let unsupported = |field: &str| {
        format!(
            "{} has no usable {field}, so the KV pool cannot be sized from it; set metadata.serving.sglang.kv_pool_bytes",
            path.display()
        )
    };
    let layers = config
        .num_hidden_layers
        .filter(|value| *value > 0)
        .ok_or_else(|| unsupported("num_hidden_layers"))?;
    let attention_heads = config.num_attention_heads.filter(|value| *value > 0);
    let kv_heads = config
        .num_key_value_heads
        .filter(|value| *value > 0)
        .or(attention_heads)
        .ok_or_else(|| unsupported("num_key_value_heads"))?;
    let head_dim = config
        .head_dim
        .filter(|value| *value > 0)
        .or_else(|| {
            let heads = attention_heads?;
            config
                .hidden_size
                .filter(|hidden| *hidden > 0 && hidden % heads == 0)
                .map(|hidden| hidden / heads)
        })
        .ok_or_else(|| unsupported("head_dim"))?;
    let implausible = || {
        format!(
            "{} describes an implausibly large KV geometry",
            path.display()
        )
    };
    let row_bytes = [kv_heads, head_dim]
        .into_iter()
        .try_fold(KV_ELEMENT_BYTES, u64::checked_mul)
        .ok_or_else(implausible)?;
    let bytes_per_token = layers
        .checked_mul(2)
        .and_then(|buffers| buffers.checked_mul(row_bytes))
        .ok_or_else(implausible)?;
    Ok(KvGeometry {
        layers,
        kv_heads,
        head_dim,
        row_bytes,
        bytes_per_token,
        max_position_embeddings: config.max_position_embeddings.filter(|value| *value > 0),
        plain_attention: !config.architectures.is_empty()
            && config
                .architectures
                .iter()
                .all(|architecture| PLAIN_ATTENTION.contains(&architecture.as_str())),
    })
}

/// Bytes to plan for a pool of `pool_tokens`. The plugin charges a fully
/// leased pool at its physical size rounded up to whole bytes per page,
/// which the last term covers.
pub fn kv_pool_claim_bytes(pool_tokens: u64, bytes_per_token: u64) -> Result<u64, String> {
    pool_tokens
        .checked_add(KV_PADDING_TOKENS)
        .and_then(|tokens| tokens.checked_mul(bytes_per_token))
        .and_then(|bytes| bytes.checked_add(pool_tokens))
        .ok_or_else(|| "the SGLang KV pool size overflowed".to_string())
}

/// The static footprint of one SGLang server on `device_id`. Allocation ids
/// are `managed-sglang:{model_id}:{replica_id}:{part}:{device_id}`, as the
/// engine named them before the adapter existed.
pub fn memory_report(
    weight_bytes: usize,
    kv_pool_bytes: Option<u64>,
    device_id: usize,
    owner: &InstanceIdentity,
) -> Result<MemoryReport, String> {
    let workspace_bytes = (weight_bytes / 8).max(WORKSPACE_MIN_BYTES);
    let kv_pool_bytes = kv_pool_bytes
        .map(usize::try_from)
        .transpose()
        .map_err(|_| "the SGLang KV pool is too large for this host".to_string())?;
    let allocation = |part: &str, class, bytes| MemoryAllocation {
        allocation_id: format!(
            "managed-sglang:{}:{}:{part}:{device_id}",
            owner.model_id, owner.replica_id
        ),
        domain: MemoryDomain::Cuda { device_id },
        class,
        source: MemoryAllocationSource::BackendManaged,
        bytes,
    };
    let mut allocations = vec![
        allocation(
            "weights",
            MemoryAllocationClass::PersistentWeights,
            weight_bytes,
        ),
        allocation(
            "workspace",
            MemoryAllocationClass::TransientWorkspace,
            workspace_bytes,
        ),
    ];
    if let Some(kv_pool_bytes) = kv_pool_bytes {
        allocations.push(allocation(
            "kv-pool",
            MemoryAllocationClass::KvCache,
            kv_pool_bytes,
        ));
    }
    Ok(MemoryReport { allocations })
}

/// The planned memory of an opaque-tier server: weights from the model
/// directory, and a pool of `kv_pool_bytes` if given, else one sized for
/// `pool_tokens` from config.json.
pub fn planned_memory(
    model_root: &Path,
    pool_tokens: u64,
    kv_pool_bytes: Option<u64>,
    device_id: usize,
    owner: &InstanceIdentity,
) -> Result<MemoryReport, String> {
    let weight_bytes = safetensors_bytes(model_root)?;
    let kv_pool_bytes = match kv_pool_bytes {
        Some(bytes) => bytes,
        None => kv_pool_claim_bytes(pool_tokens, kv_geometry(model_root)?.bytes_per_token)?,
    };
    memory_report(weight_bytes, Some(kv_pool_bytes), device_id, owner)
}

#[cfg(test)]
mod tests;
