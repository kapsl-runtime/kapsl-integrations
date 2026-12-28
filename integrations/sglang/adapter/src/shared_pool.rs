//! The elastic tier: a KV pool the engine owns, maps into SGLang and grows
//! or shrinks while SGLang serves. The adapter sizes the pool's range, asks
//! the engine for the memory it starts with and hands the proof to SGLang's
//! Kapsl plugin. Moved from the engine's managed SGLang `shared_pool.rs`.

use std::collections::BTreeSet;
use std::time::Duration;

use kapsl_kv_abi::{
    KvAdapterProfile, KvMemoryDomain, KvParticipantMode, KvProvisionalCandidate,
    KvProvisionalGrantRequest, KvProvisioningGrant, KV_MAX_POOL_STRIPES,
    KV_PROVISIONAL_GRANT_TTL_MS,
};
use kapsl_managed_adapter::kv::KvConnection;
use sha2::{Digest, Sha256};

use crate::backend::BACKEND;
use crate::environment::{PLUGIN_ID, PLUGIN_VERSION, SGLANG_VERSION, SHARED_POOL_PROFILE_ID};
use crate::memory::{KvGeometry, KV_ELEMENT_BYTES, KV_PADDING_TOKENS};

/// What the plugin registers its pool and its cache group as.
const POOL_ID: &str = "sglang.pool.0";
const GROUP_ID: &str = "sglang.kv.0";
/// How long the engine holds a grant after the startup timeout ran out.
const GRANT_MARGIN: Duration = Duration::from_secs(60);

/// Minimum and maximum pool in blocks (one token each) for `alignment`, the
/// fewest blocks whose bytes in one stripe fill whole CUDA VMM granules.
///
/// The minimum holds one full context plus SGLang's padding page: SGLang
/// fixes its longest request from the pool it starts with, so the pool must
/// never shrink below that. The maximum is the pool SGLang reserves address
/// space for; `--max-total-tokens` is one less, since the padding page is
/// not schedulable.
pub fn pool_bounds(
    alignment: u64,
    context_length: u64,
    pool_tokens: u64,
) -> Result<(u64, u64), String> {
    if alignment == 0 {
        return Err("the CUDA VMM block alignment is zero".to_string());
    }
    let round_up = |blocks: u64| {
        blocks
            .checked_add(alignment - 1)
            .map(|blocks| blocks / alignment * alignment)
    };
    let minimum = context_length
        .checked_add(KV_PADDING_TOKENS)
        .and_then(round_up)
        .ok_or_else(|| "the SGLang minimum KV pool overflowed".to_string())?;
    let maximum = pool_tokens
        .checked_add(KV_PADDING_TOKENS)
        .map(|blocks| blocks.max(minimum))
        .and_then(round_up)
        .filter(|maximum| maximum - 1 <= u64::from(u32::MAX))
        .ok_or_else(|| {
            "the SGLang maximum KV pool exceeds SGLang's token limit; lower metadata.serving.sglang.max_total_tokens or context_length".to_string()
        })?;
    Ok((minimum, maximum))
}

/// Whether an elastic pool saves memory for a package that does not ask for
/// one: at its smallest it holds at most half of the `pool_tokens` SGLang
/// would allocate itself and keep.
pub fn saves_memory(minimum: u64, pool_tokens: u64) -> bool {
    minimum <= pool_tokens / 2
}

/// Digest of what the grant certifies, bound into its proof.
fn geometry_digest(geometry: &KvGeometry, minimum: u64, maximum: u64) -> String {
    let canonical = format!(
        "{SHARED_POOL_PROFILE_ID};layers={};kv_heads={};head_dim={};element_bytes={KV_ELEMENT_BYTES};page_tokens=1;stripes={};row_bytes={};minimum_blocks={minimum};maximum_blocks={maximum}",
        geometry.layers,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.stripe_count(),
        geometry.row_bytes,
    );
    format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()))
}

/// What one start of an elastic server is sized with.
#[derive(Clone, Copy, Debug)]
pub struct PoolPlan<'a> {
    pub connection: &'a KvConnection,
    pub model_fingerprint: &'a str,
    /// The device, as the KV control plane names it.
    pub device_id: u32,
    pub geometry: &'a KvGeometry,
    /// Longest request, and with it the smallest pool.
    pub context_length: u64,
    /// Tokens the pool may grow to.
    pub pool_tokens: u64,
    pub target_concurrency: u64,
    pub startup_timeout: Duration,
}

impl PoolPlan<'_> {
    pub fn memory_domains(&self) -> BTreeSet<KvMemoryDomain> {
        BTreeSet::from([KvMemoryDomain::Cuda {
            device_id: self.device_id,
        }])
    }

    /// The grant request for one start. The engine names the `alignment`.
    pub fn grant_request(&self, alignment: u64) -> Result<KvProvisionalGrantRequest, String> {
        let (minimum, maximum) = pool_bounds(alignment, self.context_length, self.pool_tokens)?;
        let stripe_count = u32::try_from(self.geometry.stripe_count())
            .ok()
            .filter(|stripes| *stripes <= KV_MAX_POOL_STRIPES)
            .ok_or_else(|| {
                format!(
                    "a model with {} layers has more K and V buffers than the {KV_MAX_POOL_STRIPES} stripes one pool can carry",
                    self.geometry.layers
                )
            })?;
        let ttl_ms = u64::try_from((self.startup_timeout + GRANT_MARGIN).as_millis())
            .unwrap_or(u64::MAX)
            .min(*KV_PROVISIONAL_GRANT_TTL_MS.end());
        Ok(KvProvisionalGrantRequest {
            participant_base: self.connection.participant_base.clone(),
            backend: BACKEND.to_string(),
            model_fingerprint: self.model_fingerprint.to_string(),
            geometry_digest: geometry_digest(self.geometry, minimum, maximum),
            adapter_profile: KvAdapterProfile {
                adapter_id: PLUGIN_ID.to_string(),
                adapter_version: PLUGIN_VERSION.to_string(),
                backend_version: SGLANG_VERSION.to_string(),
                profile_id: SHARED_POOL_PROFILE_ID.to_string(),
            },
            capacity_pool_id: POOL_ID.to_string(),
            group_ids: BTreeSet::from([GROUP_ID.to_string()]),
            memory_domains: self.memory_domains(),
            // The pool starts at its minimum: the headroom above it is
            // mapped by growth, as separate segments the pool can shrink
            // back from.
            candidates: vec![KvProvisionalCandidate {
                block_count: minimum,
                bytes_per_block: self.geometry.bytes_per_token,
                effective_target_concurrency: self.target_concurrency.max(1),
            }],
            maximum_block_count: Some(maximum),
            stripe_count: Some(stripe_count),
            ttl_ms,
        })
    }

    /// The participant configuration that hands the grant to the plugin.
    pub fn participant_config(&self, proof: &KvProvisioningGrant) -> Result<String, String> {
        let mut config = self.connection.participant_config(
            self.model_fingerprint,
            KvParticipantMode::SharedPool,
            &[self.device_id as usize],
        )?;
        config.live_resize = true;
        config.provisioning_grant = Some(proof.clone());
        config
            .validate()
            .map_err(|error| format!("SGLang KV participant config: {error}"))?;
        serde_json::to_string(&config)
            .map_err(|error| format!("serialize the SGLang KV participant config: {error}"))
    }
}

#[cfg(test)]
mod tests;
