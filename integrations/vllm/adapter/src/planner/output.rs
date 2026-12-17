//! Reading the planner's answer: the policy sent with a request, parsing
//! the output and aligning an elastic plan.

use super::*;

use std::collections::BTreeSet;

pub fn planner_policy_for_invocation(
    policy: &KvCachePolicy,
    resolved_target_concurrency: usize,
    live_resize: Option<&LiveResizeSettings>,
) -> Result<PlannerPolicy, String> {
    let to_u64 = |value: usize, field: &str| {
        u64::try_from(value).map_err(|_| format!("managed vLLM {field} exceeds uint64"))
    };
    match policy {
        KvCachePolicy::LegacyFraction { .. } => {
            Err("legacy_fraction does not invoke the exact managed vLLM planner".to_string())
        }
        KvCachePolicy::Fixed { bytes } => {
            let bytes = to_u64(*bytes, "fixed KV bytes")?;
            // The size is sent as a cap only. The planner rounds a byte floor
            // up to whole blocks and a byte cap down, so the same bytes as
            // both conflict unless they are an exact multiple of the model's
            // block size, which nobody can know before the planner has run.
            // `fixed_grant_candidate` turns the cap into the pool.
            Ok(PlannerPolicy {
                target_concurrency: 1,
                maximum_concurrency: None,
                headroom_percent: 0,
                prefix_blocks: 0,
                alignment_blocks: 1,
                min_bytes: None,
                max_bytes: Some(bytes),
                strict_concurrency: true,
            })
        }
        KvCachePolicy::Auto {
            target_concurrency,
            headroom_percent,
            min_bytes,
            max_bytes,
            strict,
        } => Ok(PlannerPolicy {
            target_concurrency: to_u64(
                target_concurrency.unwrap_or(resolved_target_concurrency),
                "target concurrency",
            )?,
            maximum_concurrency: live_resize
                .map(|settings| to_u64(settings.maximum_concurrency, "maximum live KV concurrency"))
                .transpose()?,
            headroom_percent: to_u64(*headroom_percent, "KV headroom percent")?,
            prefix_blocks: 0,
            alignment_blocks: 1,
            min_bytes: min_bytes
                .map(|value| to_u64(value, "minimum KV bytes"))
                .transpose()?,
            max_bytes: max_bytes
                .map(|value| to_u64(value, "maximum KV bytes"))
                .transpose()?,
            strict_concurrency: *strict,
        }),
    }
}

pub fn parse_planner_output(
    encoded: &str,
    invocation: &PlannerInvocation,
) -> Result<PlanTemplate, String> {
    let envelope: PlannerEnvelope = serde_json::from_str(encoded)
        .map_err(|error| format!("managed vLLM planner emitted invalid JSON: {error}"))?;
    if envelope.schema_version != PLANNER_SCHEMA_VERSION
        || envelope.status != "planned"
        || !envelope.supported
    {
        return Err(format!(
            "managed vLLM planner did not emit supported schema {} output",
            PLANNER_SCHEMA_VERSION
        ));
    }
    let expected_digest = geometry_digest(&envelope.geometry)?;
    if envelope.geometry_digest != expected_digest {
        return Err("managed vLLM planner geometry digest does not match its payload".to_string());
    }
    let geometry: PlannerGeometry = serde_json::from_value(envelope.geometry)
        .map_err(|error| format!("managed vLLM planner geometry is malformed: {error}"))?;
    let expected_policy = planner_policy_for_invocation(
        &invocation.policy,
        invocation.resolved_target_concurrency,
        invocation.live_resize.as_ref(),
    )?;
    if envelope.policy != expected_policy {
        return Err(format!(
            "managed vLLM planner policy drifted from the requested policy: {:?} != {:?}",
            envelope.policy, expected_policy
        ));
    }
    validate_planner_geometry(&geometry, &envelope.sizing, invocation, &envelope.policy)?;
    // A fixed pool is one size or nothing: the configured bytes rounded down
    // to whole blocks, never the ladder of smaller grants an automatic pool
    // accepts. Every other policy takes its sizes from the planner.
    let fixed = match &invocation.policy {
        KvCachePolicy::Fixed { .. } => Some(fixed_grant_candidate(
            &geometry.ranks[0],
            &envelope.sizing.ranks[0],
            &envelope.policy,
        )?),
        _ => None,
    };
    let candidates = match &fixed {
        Some(candidate) => vec![candidate.clone()],
        None => grant_candidates(
            &geometry.ranks[0],
            &envelope.sizing.ranks[0],
            &envelope.policy,
        )?,
    };
    let memory_domains = invocation
        .device_ids
        .iter()
        .map(|device_id| {
            u32::try_from(*device_id)
                .map(|device_id| kapsl_kv_abi::KvMemoryDomain::Cuda { device_id })
                .map_err(|_| format!("managed vLLM CUDA device {device_id} exceeds uint32"))
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    let group_ids = geometry.ranks[0]
        .cache_groups
        .iter()
        .map(|group| group.group_id.clone())
        .collect::<BTreeSet<_>>();
    let live_resize = invocation.live_resize.is_some();
    let (requested_bytes_per_rank, maximum_block_count, maximum_bytes_per_rank) = match &fixed {
        Some(candidate) => {
            let bytes = checked_u64_mul(
                candidate.block_count,
                candidate.bytes_per_block,
                "fixed KV pool bytes",
            )?;
            (bytes, candidate.block_count, bytes)
        }
        None => (
            envelope.sizing.ranks[0].desired_bytes,
            envelope.sizing.ranks[0].maximum_blocks,
            envelope.sizing.ranks[0].maximum_bytes,
        ),
    };
    Ok(PlanTemplate {
        grant_request: GrantRequest {
            participant_base: invocation.participant_base.clone(),
            backend: "vllm".to_string(),
            model_fingerprint: invocation.model_fingerprint.clone(),
            geometry_digest: envelope.geometry_digest,
            adapter_profile: kapsl_kv_abi::KvAdapterProfile {
                adapter_id: CONNECTOR_ID.to_string(),
                adapter_version: CONNECTOR_VERSION.to_string(),
                backend_version: VLLM_VERSION.to_string(),
                profile_id: if live_resize {
                    ELASTIC_PROFILE_ID
                } else {
                    PROFILE_ID
                }
                .to_string(),
            },
            capacity_pool_id: "vllm.pool.0".to_string(),
            group_ids,
            memory_domains,
            candidates,
            maximum_block_count: live_resize.then_some(maximum_block_count),
            stripe_count: None,
            ttl_ms: u64::try_from(invocation.timeout.as_millis())
                .unwrap_or(u64::MAX)
                .clamp(
                    *KV_PROVISIONAL_GRANT_TTL_MS.start(),
                    *KV_PROVISIONAL_GRANT_TTL_MS.end(),
                ),
        },
        requested_bytes_per_rank,
        minimum_bytes_per_rank: envelope.sizing.ranks[0].minimum_bytes,
        target_concurrency: envelope.policy.target_concurrency,
        maximum_bytes_per_rank,
        maximum_block_count,
        live_resize,
        fixed_overhead_blocks: geometry.ranks[0].fixed_overhead_blocks,
        sequence_blocks: geometry.ranks[0].required_blocks_per_sequence,
        maximum_concurrency: envelope.policy.maximum_concurrency,
        maximum_byte_cap: envelope.policy.max_bytes,
        strict_concurrency: envelope.policy.strict_concurrency,
    })
}

pub fn align_elastic_plan(
    template: &mut PlanTemplate,
    alignment_blocks: u64,
) -> Result<(), String> {
    if !template.live_resize || alignment_blocks == 0 {
        return Err(
            "managed vLLM elastic alignment requires a live plan and non-zero alignment"
                .to_string(),
        );
    }
    let bytes_per_block = template
        .grant_request
        .candidates
        .first()
        .map(|candidate| candidate.bytes_per_block)
        .filter(|stride| *stride > 0)
        .ok_or_else(|| "managed vLLM elastic plan has no block stride".to_string())?;
    let minimum_blocks = checked_u64_round_up(
        checked_u64_ceil_div(
            template.minimum_bytes_per_rank,
            bytes_per_block,
            "elastic minimum blocks",
        )?,
        alignment_blocks,
        "elastic minimum alignment",
    )?;
    let cap_blocks = template
        .maximum_byte_cap
        .map(|cap| (cap / bytes_per_block / alignment_blocks).saturating_mul(alignment_blocks));
    if cap_blocks.is_some_and(|cap| cap < minimum_blocks) {
        return Err(
            "managed vLLM max_bytes cannot satisfy CUDA VMM allocation granularity".to_string(),
        );
    }

    let mut aligned = Vec::new();
    for candidate in &template.grant_request.candidates {
        let rounded_up = checked_u64_round_up(
            candidate.block_count,
            alignment_blocks,
            "elastic grant alignment",
        )?;
        let block_count = cap_blocks
            .filter(|cap| rounded_up > *cap)
            .unwrap_or(rounded_up);
        if block_count < minimum_blocks
            || aligned
                .last()
                .is_some_and(|previous: &GrantCandidate| previous.block_count == block_count)
        {
            continue;
        }
        let effective = template.target_concurrency.min(
            block_count.saturating_sub(template.fixed_overhead_blocks) / template.sequence_blocks,
        );
        if effective == 0 {
            continue;
        }
        aligned.push(GrantCandidate {
            block_count,
            bytes_per_block,
            effective_target_concurrency: effective,
        });
    }
    let preferred = aligned.first().ok_or_else(|| {
        "managed vLLM CUDA VMM alignment removed every valid grant candidate".to_string()
    })?;
    if template.strict_concurrency
        && preferred.effective_target_concurrency < template.target_concurrency
    {
        return Err(format!(
            "managed vLLM CUDA VMM alignment reduces strict target concurrency from {} to {}",
            template.target_concurrency, preferred.effective_target_concurrency
        ));
    }

    let mut maximum_blocks = checked_u64_round_up(
        template.maximum_block_count,
        alignment_blocks,
        "elastic virtual maximum alignment",
    )?;
    if let Some(cap) = cap_blocks {
        maximum_blocks = maximum_blocks.min(cap);
    }
    if maximum_blocks < preferred.block_count {
        return Err(
            "managed vLLM aligned virtual maximum is below initial physical capacity".to_string(),
        );
    }
    if let Some(maximum_concurrency) = template.maximum_concurrency {
        let effective_maximum = maximum_blocks.saturating_sub(template.fixed_overhead_blocks)
            / template.sequence_blocks;
        if effective_maximum < maximum_concurrency {
            return Err(format!(
                "managed vLLM aligned maximum can hold {effective_maximum} full sequences, below configured maximum_concurrency {maximum_concurrency}"
            ));
        }
    }
    template.requested_bytes_per_rank = preferred
        .block_count
        .checked_mul(bytes_per_block)
        .ok_or_else(|| "managed vLLM aligned desired bytes overflowed".to_string())?;
    template.minimum_bytes_per_rank = minimum_blocks
        .checked_mul(bytes_per_block)
        .ok_or_else(|| "managed vLLM aligned minimum bytes overflowed".to_string())?;
    template.maximum_block_count = maximum_blocks;
    template.maximum_bytes_per_rank = maximum_blocks
        .checked_mul(bytes_per_block)
        .ok_or_else(|| "managed vLLM aligned maximum bytes overflowed".to_string())?;
    template.grant_request.maximum_block_count = Some(maximum_blocks);
    template.grant_request.candidates = aligned;
    Ok(())
}
