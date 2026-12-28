//! The planner's wire types: what the engine asks the connector's planner
//! and what it answers.

use super::*;

use serde::Deserialize;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct PlannerInvocation {
    pub model_root: PathBuf,
    pub model_fingerprint: String,
    pub participant_base: String,
    /// The device of each rank, as the KV control plane names it.
    pub device_ids: Vec<usize>,
    pub tensor_parallel_size: usize,
    pub max_model_len: usize,
    pub resolved_target_concurrency: usize,
    pub policy: KvCachePolicy,
    pub live_resize: Option<LiveResizeSettings>,
    pub connector_capabilities: ConnectorCapabilities,
    pub timeout: Duration,
    pub cuda_visible_devices: String,
    pub output_path: PathBuf,
    pub log_path: PathBuf,
}

#[derive(Clone, Debug)]
pub struct PlanTemplate {
    pub grant_request: GrantRequest,
    pub requested_bytes_per_rank: u64,
    pub minimum_bytes_per_rank: u64,
    pub target_concurrency: u64,
    pub maximum_bytes_per_rank: u64,
    pub maximum_block_count: u64,
    pub live_resize: bool,
    pub fixed_overhead_blocks: u64,
    pub sequence_blocks: u64,
    pub maximum_concurrency: Option<u64>,
    pub maximum_byte_cap: Option<u64>,
    pub strict_concurrency: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannerEnvelope {
    pub schema_version: u64,
    pub status: String,
    pub supported: bool,
    pub geometry_digest: String,
    pub geometry: serde_json::Value,
    pub policy: PlannerPolicy,
    pub sizing: PlannerSizing,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PlannerPolicy {
    pub target_concurrency: u64,
    #[serde(default)]
    pub maximum_concurrency: Option<u64>,
    pub headroom_percent: u64,
    pub prefix_blocks: u64,
    pub alignment_blocks: u64,
    #[serde(default)]
    pub min_bytes: Option<u64>,
    #[serde(default)]
    pub max_bytes: Option<u64>,
    pub strict_concurrency: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannerSizing {
    pub ranks: Vec<PlannerRankSizing>,
    pub total_desired_bytes: u64,
    pub total_maximum_bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PlannerRankSizing {
    pub rank: u64,
    pub device_id: u64,
    pub bytes_per_block: u64,
    pub sequence_blocks: u64,
    pub minimum_blocks: u64,
    pub minimum_bytes: u64,
    pub base_blocks: u64,
    pub headroom_blocks: u64,
    pub desired_blocks: u64,
    pub desired_bytes: u64,
    pub maximum_blocks: u64,
    pub maximum_bytes: u64,
    pub effective_target_concurrency: u64,
    pub concurrency_reduced: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PlannerGeometry {
    pub identity: PlannerIdentity,
    pub model_fingerprint: String,
    pub max_model_len: u64,
    pub tensor_parallel_size: u64,
    pub attention_backend: String,
    pub layout_id: String,
    pub total_pool_bytes_per_block: u64,
    pub ranks: Vec<PlannerRankGeometry>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PlannerIdentity {
    pub adapter_id: String,
    pub adapter_version: String,
    pub backend_version: String,
    pub profile_id: String,
    pub layout_version: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PlannerRankGeometry {
    pub rank: u64,
    pub device_id: u64,
    pub pool_bytes_per_block: u64,
    pub fixed_overhead_blocks: u64,
    pub required_blocks_per_sequence: u64,
    pub cache_groups: Vec<PlannerCacheGroup>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PlannerCacheGroup {
    pub group_id: String,
    pub layers: Vec<String>,
    pub block_size_tokens: u64,
    pub bytes_per_group_block: u64,
    pub required_blocks_per_sequence: u64,
    pub kv_heads: u64,
    pub key_head_dim: u64,
    pub value_head_dim: u64,
    pub element_type: PlannerElementType,
    pub policy: PlannerCachePolicy,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PlannerElementType {
    pub name: String,
    pub bits: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PlannerCachePolicy {
    pub kind: String,
    #[serde(default)]
    pub window_tokens: Option<u64>,
    #[serde(default)]
    pub extra_retained_tokens: Option<u64>,
}
