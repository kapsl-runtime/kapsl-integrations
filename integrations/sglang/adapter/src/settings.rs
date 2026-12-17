//! Settings of one SGLang model: the KV pool size, live resize and the
//! startup timeout.
//!
//! The package's `metadata.serving.sglang`, with the operator's overrides
//! merged in by the engine, arrives at `initialize` as `options`. Moved from
//! the engine's managed SGLang `settings.rs`; error messages keep the
//! `metadata.serving.sglang` paths package authors write.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::Value;

pub const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(300);
/// KV pool tokens per concurrent request when the package sets no
/// `max_total_tokens`.
pub const DEFAULT_TOKENS_PER_REQUEST: u64 = 4096;
pub const DEFAULT_GROW_UTILIZATION_PERCENT: u64 = 80;
pub const DEFAULT_SHRINK_UTILIZATION_PERCENT: u64 = 25;
pub const DEFAULT_SHRINK_IDLE: Duration = Duration::from_secs(60);

const PATH: &str = "metadata.serving.sglang";

/// When an elastic pool grows or shrinks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveResizePolicy {
    pub grow_utilization_percent: u64,
    pub shrink_utilization_percent: u64,
    /// How long utilization stays at the shrink threshold before a shrink.
    pub shrink_idle: Duration,
}

/// Launch settings read from `options`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SglangSettings {
    /// Size of SGLang's KV pool in tokens (`--max-total-tokens`).
    pub max_total_tokens: Option<u64>,
    /// Longest context a request may use (`--context-length`).
    pub context_length: Option<u64>,
    /// Bytes to plan for the KV pool instead of the config.json estimate.
    pub kv_pool_bytes: Option<u64>,
    pub startup_timeout: Duration,
    /// The elastic shared-pool tier, under this policy, instead of the
    /// opaque tier.
    pub live_resize: Option<LiveResizePolicy>,
    /// The package turns elastic KV off in the 0.3.2 spelling.
    pub live_resize_off: bool,
}

impl Default for SglangSettings {
    fn default() -> Self {
        Self {
            max_total_tokens: None,
            context_length: None,
            kv_pool_bytes: None,
            startup_timeout: DEFAULT_STARTUP_TIMEOUT,
            live_resize: None,
            live_resize_off: false,
        }
    }
}

impl SglangSettings {
    pub fn from_options(options: &BTreeMap<String, Value>) -> Result<Self, String> {
        let mut settings = Self::default();
        for (key, value) in options {
            let path = format!("{PATH}.{key}");
            match key.as_str() {
                "max_total_tokens" => {
                    let tokens = positive_integer(value, &path)?;
                    if tokens > u64::from(u32::MAX) {
                        return Err(format!("{path} must not exceed {}", u32::MAX));
                    }
                    settings.max_total_tokens = Some(tokens);
                }
                "context_length" => {
                    settings.context_length = Some(positive_integer(value, &path)?);
                }
                "kv_pool_bytes" => {
                    settings.kv_pool_bytes = Some(positive_integer(value, &path)?);
                }
                "startup_timeout_seconds" => {
                    let seconds = positive_integer(value, &path)?;
                    if !(30..=1800).contains(&seconds) {
                        return Err(format!("{path} must be between 30 and 1800"));
                    }
                    settings.startup_timeout = Duration::from_secs(seconds);
                }
                "live_resize" => {
                    settings.live_resize = parse_live_resize(value, &path)?;
                    settings.live_resize_off = settings.live_resize.is_none();
                }
                // A misspelled limit must not silently launch with a default.
                _ => {
                    return Err(format!(
                        "{path} is not an SGLang setting; expected max_total_tokens, context_length, kv_pool_bytes, startup_timeout_seconds, or live_resize"
                    ));
                }
            }
        }
        if settings.live_resize.is_some() && settings.kv_pool_bytes.is_some() {
            return Err(format!(
                "{PATH}.kv_pool_bytes sizes the opaque pool SGLang allocates itself; with live_resize the engine sizes and owns the pool, so remove one of them"
            ));
        }
        Ok(settings)
    }

    /// SGLang's KV pool in tokens: `max_total_tokens`, else
    /// [`DEFAULT_TOKENS_PER_REQUEST`] for each of the engine's
    /// `target_concurrency` requests.
    pub fn pool_tokens(&self, target_concurrency: Option<usize>) -> Result<u64, String> {
        if let Some(tokens) = self.max_total_tokens {
            return Ok(tokens);
        }
        let concurrency = target_concurrency.ok_or_else(|| {
            format!("SGLang sizes its KV pool from the engine's target concurrency, and the engine sends none; set {PATH}.max_total_tokens")
        })?;
        u64::try_from(concurrency.max(1))
            .ok()
            .and_then(|concurrency| concurrency.checked_mul(DEFAULT_TOKENS_PER_REQUEST))
            .filter(|tokens| *tokens <= u64::from(u32::MAX))
            .ok_or_else(|| {
                format!("the default SGLang KV pool size overflowed; set {PATH}.max_total_tokens")
            })
    }
}

/// `live_resize: true`, `false`, or an object of policy thresholds.
fn parse_live_resize(raw: &Value, path: &str) -> Result<Option<LiveResizePolicy>, String> {
    let mut policy = LiveResizePolicy {
        grow_utilization_percent: DEFAULT_GROW_UTILIZATION_PERCENT,
        shrink_utilization_percent: DEFAULT_SHRINK_UTILIZATION_PERCENT,
        shrink_idle: DEFAULT_SHRINK_IDLE,
    };
    if let Some(enabled) = raw.as_bool() {
        return Ok(enabled.then_some(policy));
    }
    let object = raw
        .as_object()
        .ok_or_else(|| format!("{path} must be a boolean or an object"))?;
    let mut enabled = true;
    for (key, value) in object {
        let field = format!("{path}.{key}");
        match key.as_str() {
            "enabled" => {
                enabled = value
                    .as_bool()
                    .ok_or_else(|| format!("{field} must be a boolean"))?;
            }
            "grow_utilization_percent" => {
                policy.grow_utilization_percent = positive_integer(value, &field)?;
            }
            "shrink_utilization_percent" => {
                policy.shrink_utilization_percent = value
                    .as_u64()
                    .ok_or_else(|| format!("{field} must be a non-negative integer"))?;
            }
            "shrink_idle_seconds" => {
                let seconds = positive_integer(value, &field)?;
                if seconds > 3600 {
                    return Err(format!("{field} must not exceed 3600"));
                }
                policy.shrink_idle = Duration::from_secs(seconds);
            }
            _ => {
                return Err(format!(
                    "{field} is not supported; expected enabled, grow_utilization_percent, shrink_utilization_percent, or shrink_idle_seconds"
                ));
            }
        }
    }
    if !enabled {
        if object.len() != 1 {
            return Err(format!(
                "{path} cannot configure resize thresholds when enabled is false"
            ));
        }
        return Ok(None);
    }
    if policy.grow_utilization_percent > 100
        || policy.shrink_utilization_percent >= policy.grow_utilization_percent
    {
        return Err(format!(
            "{path} requires 0 <= shrink_utilization_percent < grow_utilization_percent <= 100"
        ));
    }
    Ok(Some(policy))
}

fn positive_integer(raw: &Value, path: &str) -> Result<u64, String> {
    raw.as_u64()
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("{path} must be a positive integer"))
}

#[cfg(test)]
mod tests;
