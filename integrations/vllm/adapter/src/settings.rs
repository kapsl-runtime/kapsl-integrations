//! Settings of one vLLM model.
//!
//! The package's `metadata.serving.vllm`, with the operator's overrides
//! merged in by the engine, arrives at `initialize` as `options`. Moved from
//! the engine's managed vLLM `settings.rs`; unlike the engine, unknown keys
//! are refused, as the contract requires (§4). Error messages keep the
//! `metadata.serving.vllm` paths package authors write.

use std::collections::BTreeMap;
use std::time::Duration;

use kapsl_managed_adapter::kv::KvLiveResize;
use serde_json::Value;

use crate::environment::ConnectorCapabilities;

pub const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(300);
/// Compiled launches capture CUDA graphs first, so they start slower.
pub const DEFAULT_COMPILED_STARTUP_TIMEOUT: Duration = Duration::from_secs(600);
pub const DEFAULT_LEGACY_GPU_MEMORY_UTILIZATION: f64 = 0.5;
pub const DEFAULT_KV_HEADROOM_PERCENT: usize = 20;
pub const MAX_KV_HEADROOM_PERCENT: usize = 100;
pub const DEFAULT_KV_GROW_UTILIZATION_PERCENT: usize = 80;
pub const DEFAULT_KV_SHRINK_UTILIZATION_PERCENT: usize = 25;
pub const DEFAULT_KV_SHRINK_IDLE_SECONDS: u64 = 60;
pub const DEFAULT_MAX_MODEL_LEN: usize = 1024;
/// What one vLLM process holds on each device besides weights, KV and CUDA
/// graphs: the CUDA context, allocator slack and NCCL buffers.
pub const DEFAULT_PROCESS_OVERHEAD_BYTES: usize = 768 * 1024 * 1024;

/// 0.3.2 engine variables, read for one release with a warning. Their
/// replacements are the settings `kv_cache.mode` and `process_overhead_bytes`.
pub const MEMORY_MODE_ENV: &str = "KAPSL_VLLM_MEMORY_MODE";
pub const PROCESS_OVERHEAD_ENV: &str = "KAPSL_VLLM_PROCESS_OVERHEAD_BYTES";

const PATH: &str = "metadata.serving.vllm";
const TOP_LEVEL: &[&str] = &[
    "gpu_memory_utilization",
    "kv_cache",
    "max_model_len",
    "enforce_eager",
    "startup_timeout_seconds",
    "process_overhead_bytes",
];

#[derive(Clone, Debug, PartialEq)]
pub enum KvCachePolicy {
    Auto {
        target_concurrency: Option<usize>,
        headroom_percent: usize,
        min_bytes: Option<usize>,
        max_bytes: Option<usize>,
        strict: bool,
    },
    Fixed {
        bytes: usize,
    },
    LegacyFraction {
        gpu_memory_utilization: f64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveResizeSettings {
    pub maximum_concurrency: usize,
    pub grow_utilization_percent: usize,
    pub shrink_utilization_percent: usize,
    pub shrink_idle: Duration,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VllmSettings {
    /// Used only by legacy-fraction launches.
    pub gpu_memory_utilization: f64,
    pub kv_cache_policy: KvCachePolicy,
    pub live_resize: Option<LiveResizeSettings>,
    pub max_model_len: usize,
    pub startup_timeout: Duration,
    /// `--enforce-eager`: no `torch.compile`, no CUDA graphs. Off by default:
    /// small models decode two to three times faster compiled.
    pub enforce_eager: bool,
    pub process_overhead_bytes: usize,
}

impl Default for VllmSettings {
    fn default() -> Self {
        Self {
            gpu_memory_utilization: DEFAULT_LEGACY_GPU_MEMORY_UTILIZATION,
            kv_cache_policy: KvCachePolicy::Auto {
                target_concurrency: None,
                headroom_percent: DEFAULT_KV_HEADROOM_PERCENT,
                min_bytes: None,
                max_bytes: None,
                strict: false,
            },
            live_resize: None,
            max_model_len: DEFAULT_MAX_MODEL_LEN,
            startup_timeout: DEFAULT_COMPILED_STARTUP_TIMEOUT,
            enforce_eager: false,
            process_overhead_bytes: DEFAULT_PROCESS_OVERHEAD_BYTES,
        }
    }
}

/// Settings and the warnings parsing them produced.
#[derive(Debug)]
pub struct Parsed {
    pub settings: VllmSettings,
    pub warnings: Vec<String>,
    /// The package turns elastic KV off in the 0.3.2 spelling.
    pub live_resize_off: bool,
}

impl VllmSettings {
    /// Parses `options`. `env` reads the 0.3.2 environment variables.
    pub fn from_options(
        options: &BTreeMap<String, Value>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Parsed, String> {
        let mut settings = Self::default();
        let mut warnings = Vec::new();
        let mut live_resize_off = false;
        for key in options.keys() {
            if !TOP_LEVEL.contains(&key.as_str()) {
                return Err(format!("{PATH}.{key} is not a vLLM setting"));
            }
        }
        let legacy_fraction = options.get("gpu_memory_utilization");
        let kv_cache = options.get("kv_cache");
        if legacy_fraction.is_some() && kv_cache.is_some() {
            return Err(format!(
                "{PATH}.gpu_memory_utilization conflicts with {PATH}.kv_cache"
            ));
        }
        if let Some(raw) = legacy_fraction {
            let utilization =
                parse_gpu_memory_utilization(raw, &format!("{PATH}.gpu_memory_utilization"))?;
            settings.gpu_memory_utilization = utilization;
            settings.kv_cache_policy = KvCachePolicy::LegacyFraction {
                gpu_memory_utilization: utilization,
            };
        } else if let Some(raw) = kv_cache {
            let (policy, fraction, live_resize) = parse_kv_cache_policy(raw)?;
            settings.kv_cache_policy = policy;
            live_resize_off = live_resize.is_none() && raw.get("live_resize").is_some();
            if live_resize.is_some() {
                warnings.push(format!(
                    "{PATH}.kv_cache.live_resize is the 0.3.2 spelling of elastic KV and a later release stops reading it; use metadata.serving.kv.live_resize"
                ));
            }
            settings.live_resize = live_resize;
            if let Some(utilization) = fraction {
                settings.gpu_memory_utilization = utilization;
            }
        }
        if let Some(raw) = options.get("max_model_len") {
            settings.max_model_len = parse_positive_usize(raw, &format!("{PATH}.max_model_len"))?;
        }
        if let Some(raw) = options.get("enforce_eager") {
            settings.enforce_eager = raw
                .as_bool()
                .ok_or_else(|| format!("{PATH}.enforce_eager must be a boolean"))?;
            if settings.enforce_eager {
                settings.startup_timeout = DEFAULT_STARTUP_TIMEOUT;
            }
        }
        if let Some(raw) = options.get("startup_timeout_seconds") {
            let seconds = raw
                .as_u64()
                .ok_or_else(|| format!("{PATH}.startup_timeout_seconds must be an integer"))?;
            if !(30..=1800).contains(&seconds) {
                return Err(format!(
                    "{PATH}.startup_timeout_seconds must be between 30 and 1800"
                ));
            }
            settings.startup_timeout = Duration::from_secs(seconds);
        }
        if let Some(raw) = options.get("process_overhead_bytes") {
            settings.process_overhead_bytes =
                parse_usize(raw, &format!("{PATH}.process_overhead_bytes"))?;
        } else if let Some(raw) = env(PROCESS_OVERHEAD_ENV) {
            settings.process_overhead_bytes = parse_byte_size(&raw).ok_or_else(|| {
                format!("invalid byte size `{raw}` for {PROCESS_OVERHEAD_ENV}; use a byte count or a k/m/g suffix")
            })?;
            warnings.push(format!(
                "{PROCESS_OVERHEAD_ENV} is deprecated; set the pack setting process_overhead_bytes instead"
            ));
        }
        if let Some(mode) = env(MEMORY_MODE_ENV) {
            if settings.apply_memory_mode_override(&mode)? {
                warnings.push(format!(
                    "{MEMORY_MODE_ENV} is deprecated; set the pack setting kv_cache.mode instead"
                ));
            }
        }
        settings.validate_launch_policy()?;
        if matches!(
            settings.kv_cache_policy,
            KvCachePolicy::LegacyFraction { .. }
        ) {
            warnings.push(
                "legacy_fraction memory sizing is deprecated; use kv_cache.mode: auto".to_string(),
            );
        }
        Ok(Parsed {
            settings,
            warnings,
            live_resize_off,
        })
    }

    /// Applies the 0.3.2 `KAPSL_VLLM_MEMORY_MODE`. Returns whether it was set.
    fn apply_memory_mode_override(&mut self, mode: &str) -> Result<bool, String> {
        let mode = mode.trim();
        if mode.is_empty() {
            return Ok(false);
        }
        match mode.to_ascii_lowercase().as_str() {
            "exact" | "auto" => {
                if matches!(self.kv_cache_policy, KvCachePolicy::LegacyFraction { .. }) {
                    return Err(format!(
                        "{MEMORY_MODE_ENV}={mode} conflicts with explicitly configured legacy_fraction memory sizing"
                    ));
                }
            }
            "legacy" | "legacy-fraction" | "legacy_fraction" => {
                self.kv_cache_policy = KvCachePolicy::LegacyFraction {
                    gpu_memory_utilization: self.gpu_memory_utilization,
                };
            }
            _ => {
                return Err(format!(
                    "{MEMORY_MODE_ENV} must be exact or legacy-fraction"
                ))
            }
        }
        Ok(true)
    }

    /// Take elastic KV as the engine set it for this model: the package's
    /// `metadata.serving.kv.live_resize`, which arrives with the KV
    /// connection. It stands over `kv_cache.live_resize`, the 0.3.2
    /// spelling, which the engine reads too and passes on the same way.
    ///
    /// vLLM reserves the address range of its KV pool at launch. Without a
    /// `maximum_concurrency` the range holds the target concurrency: the
    /// pool starts at the size a fixed one has, and never grows past it.
    /// `engine_target` is the target for a package that sets none.
    pub fn take_engine_live_resize(
        &mut self,
        engine: &KvLiveResize,
        engine_target: usize,
    ) -> Result<(), String> {
        let package_target = match &self.kv_cache_policy {
            KvCachePolicy::Auto {
                target_concurrency, ..
            } => *target_concurrency,
            _ => None,
        };
        let maximum_concurrency = engine
            .maximum_concurrency
            .or(package_target)
            .unwrap_or(engine_target);
        let percent = |value: Option<u64>, default: usize| {
            value.map_or(default, |value| {
                usize::try_from(value).unwrap_or(usize::MAX)
            })
        };
        self.live_resize = Some(LiveResizeSettings {
            maximum_concurrency,
            grow_utilization_percent: percent(
                engine.grow_utilization_percent,
                DEFAULT_KV_GROW_UTILIZATION_PERCENT,
            ),
            shrink_utilization_percent: percent(
                engine.shrink_utilization_percent,
                DEFAULT_KV_SHRINK_UTILIZATION_PERCENT,
            ),
            shrink_idle: Duration::from_secs(
                engine
                    .shrink_idle_seconds
                    .unwrap_or(DEFAULT_KV_SHRINK_IDLE_SECONDS),
            ),
        });
        self.validate_launch_policy()
    }

    /// Whether the KV pool is elastic for a package that does not say: on
    /// one GPU, with automatic sizing, for a connector that keeps vLLM's
    /// async scheduling. `min_bytes` and `strict` ask for memory the model
    /// can count on, which an elastic pool gives back while it is idle, so
    /// with either the pool keeps its size.
    pub fn elastic_by_default(&self, devices: usize, connector: ConnectorCapabilities) -> bool {
        devices == 1
            && connector.live_resize_async_scheduling
            && matches!(
                self.kv_cache_policy,
                KvCachePolicy::Auto {
                    min_bytes: None,
                    strict: false,
                    ..
                }
            )
    }

    fn validate_launch_policy(&self) -> Result<(), String> {
        let Some(live_resize) = &self.live_resize else {
            return Ok(());
        };
        let KvCachePolicy::Auto {
            target_concurrency, ..
        } = &self.kv_cache_policy
        else {
            return Err("vLLM live_resize is supported only with kv_cache.mode: auto".to_string());
        };
        if target_concurrency.is_some_and(|target| live_resize.maximum_concurrency < target) {
            return Err(
                "vLLM live_resize.maximum_concurrency cannot be below target_concurrency"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Whether the launch captures CUDA graphs, which admission charges.
    pub fn uses_cuda_graphs(&self) -> bool {
        !self.enforce_eager
    }
}

/// A byte count with an optional k/m/g suffix (binary), as the engine's
/// `parse_cuda_memory_limit`.
pub fn parse_byte_size(value: &str) -> Option<usize> {
    let lowered = value.trim().to_ascii_lowercase();
    if lowered == "0" {
        return Some(0);
    }
    let digits = lowered.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let multiplier: usize = match &lowered[digits.len()..] {
        "" | "b" => 1,
        "k" | "kb" => 1024,
        "m" | "mb" => 1024 * 1024,
        "g" | "gb" => 1024 * 1024 * 1024,
        _ => return None,
    };
    digits
        .parse::<usize>()
        .ok()
        .filter(|amount| *amount > 0)
        .map(|amount| amount.saturating_mul(multiplier))
}

fn object<'a>(raw: &'a Value, path: &str) -> Result<&'a serde_json::Map<String, Value>, String> {
    raw.as_object()
        .ok_or_else(|| format!("{path} must be an object"))
}

fn parse_gpu_memory_utilization(raw: &Value, path: &str) -> Result<f64, String> {
    let utilization = raw
        .as_f64()
        .ok_or_else(|| format!("{path} must be a number"))?;
    if !(0.1..=0.9).contains(&utilization) {
        return Err(format!("{path} must be between 0.1 and 0.9"));
    }
    Ok(utilization)
}

type KvCacheParts = (KvCachePolicy, Option<f64>, Option<LiveResizeSettings>);

fn parse_kv_cache_policy(raw: &Value) -> Result<KvCacheParts, String> {
    let path = format!("{PATH}.kv_cache");
    let fields = object(raw, &path)?;
    let mode = fields
        .get("mode")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{path}.mode must be one of auto, fixed, or legacy_fraction"))?;
    let allowed: &[&str] = match mode {
        "auto" => &[
            "mode",
            "target_concurrency",
            "headroom_percent",
            "min_bytes",
            "max_bytes",
            "strict",
            "live_resize",
        ],
        "fixed" => &["mode", "bytes"],
        "legacy_fraction" => &["mode", "gpu_memory_utilization"],
        _ => {
            return Err(format!(
                "{path}.mode must be one of auto, fixed, or legacy_fraction"
            ))
        }
    };
    if let Some(key) = fields.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(format!("{path}.{key} conflicts with mode {mode}"));
    }
    match mode {
        "auto" => {
            let target_concurrency = fields
                .get("target_concurrency")
                .map(|raw| parse_positive_usize(raw, &format!("{path}.target_concurrency")))
                .transpose()?;
            let headroom_percent = fields
                .get("headroom_percent")
                .map(|raw| parse_usize(raw, &format!("{path}.headroom_percent")))
                .transpose()?
                .unwrap_or(DEFAULT_KV_HEADROOM_PERCENT);
            if headroom_percent > MAX_KV_HEADROOM_PERCENT {
                return Err(format!(
                    "{path}.headroom_percent must be between 0 and {MAX_KV_HEADROOM_PERCENT}"
                ));
            }
            let min_bytes = fields
                .get("min_bytes")
                .map(|raw| parse_positive_usize(raw, &format!("{path}.min_bytes")))
                .transpose()?;
            let max_bytes = fields
                .get("max_bytes")
                .map(|raw| parse_positive_usize(raw, &format!("{path}.max_bytes")))
                .transpose()?;
            if min_bytes.zip(max_bytes).is_some_and(|(min, max)| min > max) {
                return Err(format!("{path}.min_bytes must not exceed {path}.max_bytes"));
            }
            let strict = fields
                .get("strict")
                .map(|raw| {
                    raw.as_bool()
                        .ok_or_else(|| format!("{path}.strict must be a boolean"))
                })
                .transpose()?
                .unwrap_or(false);
            let live_resize = fields
                .get("live_resize")
                .map(parse_live_resize_settings)
                .transpose()?
                .flatten();
            Ok((
                KvCachePolicy::Auto {
                    target_concurrency,
                    headroom_percent,
                    min_bytes,
                    max_bytes,
                    strict,
                },
                None,
                live_resize,
            ))
        }
        "fixed" => {
            let bytes = fields
                .get("bytes")
                .ok_or_else(|| format!("{path}.bytes is required when mode is fixed"))
                .and_then(|raw| parse_positive_usize(raw, &format!("{path}.bytes")))?;
            Ok((KvCachePolicy::Fixed { bytes }, None, None))
        }
        _ => {
            let utilization = fields
                .get("gpu_memory_utilization")
                .map(|raw| {
                    parse_gpu_memory_utilization(raw, &format!("{path}.gpu_memory_utilization"))
                })
                .transpose()?
                .unwrap_or(DEFAULT_LEGACY_GPU_MEMORY_UTILIZATION);
            Ok((
                KvCachePolicy::LegacyFraction {
                    gpu_memory_utilization: utilization,
                },
                Some(utilization),
                None,
            ))
        }
    }
}

fn parse_live_resize_settings(raw: &Value) -> Result<Option<LiveResizeSettings>, String> {
    let path = format!("{PATH}.kv_cache.live_resize");
    let fields = object(raw, &path)?;
    let allowed = [
        "enabled",
        "maximum_concurrency",
        "grow_utilization_percent",
        "shrink_utilization_percent",
        "shrink_idle_seconds",
    ];
    if let Some(key) = fields.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(format!("{path}.{key} is not supported"));
    }
    let enabled = fields
        .get("enabled")
        .map(|raw| {
            raw.as_bool()
                .ok_or_else(|| format!("{path}.enabled must be a boolean"))
        })
        .transpose()?
        .unwrap_or(true);
    if !enabled {
        if fields.len() != 1 {
            return Err(format!(
                "{path} cannot configure resize thresholds when enabled is false"
            ));
        }
        return Ok(None);
    }
    let maximum_concurrency = fields
        .get("maximum_concurrency")
        .ok_or_else(|| format!("{path}.maximum_concurrency is required when enabled"))
        .and_then(|raw| parse_positive_usize(raw, &format!("{path}.maximum_concurrency")))?;
    let grow_utilization_percent = fields
        .get("grow_utilization_percent")
        .map(|raw| parse_positive_usize(raw, &format!("{path}.grow_utilization_percent")))
        .transpose()?
        .unwrap_or(DEFAULT_KV_GROW_UTILIZATION_PERCENT);
    let shrink_utilization_percent = fields
        .get("shrink_utilization_percent")
        .map(|raw| parse_usize(raw, &format!("{path}.shrink_utilization_percent")))
        .transpose()?
        .unwrap_or(DEFAULT_KV_SHRINK_UTILIZATION_PERCENT);
    if grow_utilization_percent > 100 || shrink_utilization_percent >= grow_utilization_percent {
        return Err(format!(
            "{path} requires 0 <= shrink_utilization_percent < grow_utilization_percent <= 100"
        ));
    }
    let shrink_idle_seconds = fields
        .get("shrink_idle_seconds")
        .map(|raw| parse_positive_usize(raw, &format!("{path}.shrink_idle_seconds")))
        .transpose()?
        .unwrap_or(DEFAULT_KV_SHRINK_IDLE_SECONDS as usize);
    if shrink_idle_seconds > 3600 {
        return Err(format!("{path}.shrink_idle_seconds must not exceed 3600"));
    }
    Ok(Some(LiveResizeSettings {
        maximum_concurrency,
        grow_utilization_percent,
        shrink_utilization_percent,
        shrink_idle: Duration::from_secs(shrink_idle_seconds as u64),
    }))
}

fn parse_usize(raw: &Value, path: &str) -> Result<usize, String> {
    let value = raw
        .as_u64()
        .ok_or_else(|| format!("{path} must be a non-negative integer"))?;
    usize::try_from(value).map_err(|_| format!("{path} is too large"))
}

fn parse_positive_usize(raw: &Value, path: &str) -> Result<usize, String> {
    match parse_usize(raw, path)? {
        0 => Err(format!("{path} must be a positive integer")),
        value => Ok(value),
    }
}

#[cfg(test)]
mod tests;
