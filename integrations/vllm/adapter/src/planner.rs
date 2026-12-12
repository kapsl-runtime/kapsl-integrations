//! The connector's KV planner: running `kapsl_vllm_connector.plan`, checking
//! its answer against the launch and turning it into the KV grant request
//! the engine reserves before vLLM starts.
//!
//! Ported from the engine's managed vLLM planner. The grant request is the
//! adapter's own type until the KV ABI carries a provisional reservation.

use std::collections::BTreeSet;
use std::time::Duration;

use kapsl_kv_abi::{KvAdapterProfile, KvMemoryDomain};

use crate::environment::{
    ConnectorCapabilities, CONNECTOR_ID, CONNECTOR_VERSION, ELASTIC_PROFILE_ID,
    PLANNER_SCHEMA_VERSION, PROFILE_ID, VLLM_VERSION,
};
use crate::settings::{KvCachePolicy, LiveResizeSettings};

mod checks;
mod grant;
mod output;
mod run;
mod types;

#[cfg(test)]
pub(crate) mod tests;

pub use checks::*;
pub use grant::*;
pub use output::*;
pub use run::*;
pub use types::*;

/// One KV pool size the engine may grant: `block_count` blocks of
/// `bytes_per_block` on every rank, which hold
/// `effective_target_concurrency` full `max_model_len` sequences.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrantCandidate {
    pub block_count: u64,
    pub bytes_per_block: u64,
    pub effective_target_concurrency: u64,
}

/// What the engine reserves before vLLM starts: the largest candidate that
/// fits, in order. Mirrors the engine's provisional KV grant request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrantRequest {
    pub participant_base: String,
    /// The backend the participant registers as.
    pub backend: String,
    pub model_fingerprint: String,
    pub geometry_digest: String,
    pub adapter_profile: KvAdapterProfile,
    pub capacity_pool_id: String,
    pub group_ids: BTreeSet<String>,
    pub memory_domains: BTreeSet<KvMemoryDomain>,
    /// Largest first.
    pub candidates: Vec<GrantCandidate>,
    /// The virtual maximum of an elastic pool; the selected candidate is its
    /// initial physical size.
    pub maximum_block_count: Option<u64>,
    /// Stripes of a striped elastic pool; chosen by the engine only.
    pub stripe_count: Option<u32>,
    pub ttl: Duration,
}
