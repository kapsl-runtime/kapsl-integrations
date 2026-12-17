//! The connector's KV planner: running `kapsl_vllm_connector.plan`, checking
//! its answer against the launch and turning it into the KV grant request
//! the engine reserves before vLLM starts.
//!
//! Ported from the engine's managed vLLM planner.

use kapsl_kv_abi::KV_PROVISIONAL_GRANT_TTL_MS;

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
pub use kapsl_kv_abi::KvProvisionalCandidate as GrantCandidate;
/// What the engine reserves before vLLM starts: the first candidate that
/// fits, largest first. `maximum_block_count` is the virtual maximum of an
/// elastic pool; the selected candidate is its initial physical size.
pub use kapsl_kv_abi::KvProvisionalGrantRequest as GrantRequest;
