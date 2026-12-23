//! Settings of one SGLang model: the KV pool size and the startup timeout.
//! Elastic KV is not one of them: the engine passes the package's
//! `metadata.serving.kv.live_resize` with the KV connection.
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

const PATH: &str = "metadata.serving.sglang";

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
}

impl Default for SglangSettings {
    fn default() -> Self {
        Self {
            max_total_tokens: None,
            context_length: None,
            kv_pool_bytes: None,
            startup_timeout: DEFAULT_STARTUP_TIMEOUT,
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
                // The 0.3.2 spelling, which Kapsl 0.3.3 still honoured with a warning.
                "live_resize" => {
                    return Err(format!(
                        "{path} was removed in Kapsl 0.3.4; turn elastic KV on or off with metadata.serving.kv.live_resize"
                    ));
                }
                // A misspelled limit must not silently launch with a default.
                _ => {
                    return Err(format!(
                        "{path} is not an SGLang setting; expected max_total_tokens, context_length, kv_pool_bytes, or startup_timeout_seconds"
                    ));
                }
            }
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

fn positive_integer(raw: &Value, path: &str) -> Result<u64, String> {
    raw.as_u64()
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("{path} must be a positive integer"))
}

#[cfg(test)]
mod tests;
