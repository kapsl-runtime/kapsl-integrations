use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{json, Value};

use super::*;

fn options(value: Value) -> BTreeMap<String, Value> {
    serde_json::from_value(value).unwrap()
}

fn parse(value: Value) -> Result<Parsed, String> {
    VllmSettings::from_options(&options(value), |_| None)
}

#[test]
fn no_settings_give_the_compiled_auto_defaults() {
    let parsed = parse(json!({})).unwrap();
    assert_eq!(parsed.settings, VllmSettings::default());
    assert!(parsed.settings.uses_cuda_graphs());
    assert_eq!(
        parsed.settings.startup_timeout,
        DEFAULT_COMPILED_STARTUP_TIMEOUT
    );
    assert!(parsed.warnings.is_empty());
}

#[test]
fn unknown_keys_are_refused_at_every_level() {
    let error = parse(json!({"tensor_parallel": 2})).unwrap_err();
    assert!(
        error.contains("metadata.serving.vllm.tensor_parallel"),
        "{error}"
    );
    let error =
        parse(json!({"kv_cache": {"mode": "fixed", "bytes": 1, "strict": true}})).unwrap_err();
    assert!(
        error.contains("strict conflicts with mode fixed"),
        "{error}"
    );
    let error =
        parse(json!({"kv_cache": {"mode": "auto", "live_resize": {"step": 1}}})).unwrap_err();
    assert!(error.contains("live_resize.step"), "{error}");
}

#[test]
fn auto_policy_with_live_resize() {
    let parsed = parse(json!({
        "max_model_len": 4096,
        "enforce_eager": true,
        "kv_cache": {
            "mode": "auto",
            "target_concurrency": 8,
            "headroom_percent": 10,
            "strict": true,
            "live_resize": {"maximum_concurrency": 16, "shrink_idle_seconds": 30}
        }
    }))
    .unwrap();
    let settings = parsed.settings;
    assert_eq!(settings.max_model_len, 4096);
    assert!(!settings.uses_cuda_graphs());
    assert_eq!(settings.startup_timeout, DEFAULT_STARTUP_TIMEOUT);
    assert_eq!(
        settings.kv_cache_policy,
        KvCachePolicy::Auto {
            target_concurrency: Some(8),
            headroom_percent: 10,
            min_bytes: None,
            max_bytes: None,
            strict: true,
        }
    );
    assert_eq!(
        settings.live_resize,
        Some(LiveResizeSettings {
            maximum_concurrency: 16,
            grow_utilization_percent: DEFAULT_KV_GROW_UTILIZATION_PERCENT,
            shrink_utilization_percent: DEFAULT_KV_SHRINK_UTILIZATION_PERCENT,
            shrink_idle: Duration::from_secs(30),
        })
    );
}

#[test]
fn elastic_kv_is_taken_from_the_engine() {
    use kapsl_managed_adapter::kv::KvLiveResize;

    let engine = KvLiveResize {
        maximum_concurrency: Some(16),
        grow_utilization_percent: Some(70),
        shrink_utilization_percent: None,
        shrink_idle_seconds: Some(30),
    };
    let taken = LiveResizeSettings {
        maximum_concurrency: 16,
        grow_utilization_percent: 70,
        shrink_utilization_percent: DEFAULT_KV_SHRINK_UTILIZATION_PERCENT,
        shrink_idle: Duration::from_secs(30),
    };

    // A package that sets no vLLM setting at all gets an elastic pool.
    let mut settings = parse(json!({})).unwrap().settings;
    settings.take_engine_live_resize(&engine, 4).unwrap();
    assert_eq!(settings.live_resize, Some(taken.clone()));

    // The engine's value stands over the 0.3.2 spelling, which warns.
    let parsed = parse(json!({"kv_cache": {"mode": "auto",
        "live_resize": {"maximum_concurrency": 4}}}))
    .unwrap();
    assert_eq!(parsed.warnings.len(), 1, "{:?}", parsed.warnings);
    assert!(parsed.warnings[0].contains("metadata.serving.kv.live_resize"));
    let mut settings = parsed.settings;
    settings.take_engine_live_resize(&engine, 4).unwrap();
    assert_eq!(settings.live_resize, Some(taken));

    // Without a maximum the pool may grow to what a fixed one holds: the
    // package's target, or else the engine's.
    for (options, maximum_concurrency) in [
        (json!({}), 4),
        (
            json!({"kv_cache": {"mode": "auto", "target_concurrency": 6}}),
            6,
        ),
    ] {
        let mut settings = parse(options).unwrap().settings;
        settings
            .take_engine_live_resize(&KvLiveResize::default(), 4)
            .unwrap();
        assert_eq!(
            settings.live_resize,
            Some(LiveResizeSettings {
                maximum_concurrency,
                grow_utilization_percent: DEFAULT_KV_GROW_UTILIZATION_PERCENT,
                shrink_utilization_percent: DEFAULT_KV_SHRINK_UTILIZATION_PERCENT,
                shrink_idle: Duration::from_secs(DEFAULT_KV_SHRINK_IDLE_SECONDS),
            })
        );
    }

    // The launch rules of an elastic pool hold for the engine's switch.
    let mut fixed = parse(json!({"kv_cache": {"mode": "fixed", "bytes": 1073741824}}))
        .unwrap()
        .settings;
    assert!(fixed
        .take_engine_live_resize(&engine, 4)
        .unwrap_err()
        .contains("kv_cache.mode: auto"));
    let mut above = parse(json!({"kv_cache": {"mode": "auto", "target_concurrency": 32}}))
        .unwrap()
        .settings;
    assert!(above
        .take_engine_live_resize(&engine, 4)
        .unwrap_err()
        .contains("cannot be below target_concurrency"));
}

#[test]
fn a_pool_is_elastic_by_default_where_that_costs_nothing_asked_for() {
    use crate::environment::ConnectorCapabilities;

    let connector = ConnectorCapabilities {
        live_resize_async_scheduling: true,
        ..Default::default()
    };
    let elastic = |options: Value, devices: usize, connector: ConnectorCapabilities| {
        parse(options)
            .unwrap()
            .settings
            .elastic_by_default(devices, connector)
    };
    for options in [
        json!({}),
        json!({"max_model_len": 4096}),
        json!({"kv_cache": {"mode": "auto", "target_concurrency": 8, "max_bytes": 1073741824}}),
    ] {
        assert!(elastic(options.clone(), 1, connector), "{options}");
        // Several GPUs, or a connector that would cost async scheduling.
        assert!(!elastic(options.clone(), 2, connector), "{options}");
        assert!(
            !elastic(options.clone(), 1, ConnectorCapabilities::default()),
            "{options}"
        );
    }
    // Another sizing mode, or memory the package wants to keep.
    for options in [
        json!({"kv_cache": {"mode": "fixed", "bytes": 1073741824}}),
        json!({"kv_cache": {"mode": "legacy_fraction"}}),
        json!({"kv_cache": {"mode": "auto", "min_bytes": 1073741824}}),
        json!({"kv_cache": {"mode": "auto", "strict": true}}),
    ] {
        assert!(!elastic(options.clone(), 1, connector), "{options}");
    }
}

#[test]
fn elastic_kv_turned_off_in_the_0_3_2_spelling_is_not_the_same_as_not_set() {
    let off = |options: Value| parse(options).unwrap().live_resize_off;
    assert!(off(
        json!({"kv_cache": {"mode": "auto", "live_resize": {"enabled": false}}})
    ));
    assert!(!off(json!({})));
    assert!(!off(json!({"kv_cache": {"mode": "auto"}})));
    assert!(!off(
        json!({"kv_cache": {"mode": "auto", "live_resize": {"maximum_concurrency": 4}}})
    ));
}

#[test]
fn launch_policy_conflicts_are_refused() {
    assert!(parse(json!({"gpu_memory_utilization": 0.5, "kv_cache": {"mode": "auto"}})).is_err());
    assert!(
        parse(json!({"kv_cache": {"mode": "auto", "target_concurrency": 8,
        "live_resize": {"maximum_concurrency": 4}}}))
        .is_err()
    );
    assert!(parse(json!({"kv_cache": {"mode": "auto", "min_bytes": 9, "max_bytes": 3}})).is_err());
    assert!(parse(json!({"kv_cache": {"mode": "auto",
        "live_resize": {"enabled": false, "maximum_concurrency": 4}}}))
    .is_err());
    assert!(parse(json!({"startup_timeout_seconds": 10})).is_err());
    assert!(parse(json!({"max_model_len": 0})).is_err());
}

#[test]
fn legacy_fraction_is_accepted_with_a_warning() {
    let parsed = parse(json!({"kv_cache": {"mode": "legacy_fraction"}})).unwrap();
    assert_eq!(
        parsed.settings.kv_cache_policy,
        KvCachePolicy::LegacyFraction {
            gpu_memory_utilization: DEFAULT_LEGACY_GPU_MEMORY_UTILIZATION
        }
    );
    assert_eq!(parsed.warnings.len(), 1);
}

#[test]
fn the_0_3_2_environment_still_works_with_warnings() {
    let env = |name: &str| match name {
        PROCESS_OVERHEAD_ENV => Some("1g".to_string()),
        MEMORY_MODE_ENV => Some("legacy".to_string()),
        _ => None,
    };
    let parsed = VllmSettings::from_options(&options(json!({})), env).unwrap();
    assert_eq!(parsed.settings.process_overhead_bytes, 1024 * 1024 * 1024);
    assert!(matches!(
        parsed.settings.kv_cache_policy,
        KvCachePolicy::LegacyFraction { .. }
    ));
    assert_eq!(parsed.warnings.len(), 3, "{:?}", parsed.warnings);

    // The setting wins over the variable.
    let parsed =
        VllmSettings::from_options(&options(json!({"process_overhead_bytes": 0})), env).unwrap();
    assert_eq!(parsed.settings.process_overhead_bytes, 0);

    let exact_over_legacy = |name: &str| (name == MEMORY_MODE_ENV).then(|| "exact".to_string());
    assert!(VllmSettings::from_options(
        &options(json!({"gpu_memory_utilization": 0.4})),
        exact_over_legacy
    )
    .is_err());
}

#[test]
fn byte_sizes_match_the_engine_parser() {
    assert_eq!(parse_byte_size("512"), Some(512));
    assert_eq!(parse_byte_size("2k"), Some(2048));
    assert_eq!(parse_byte_size(" 3MB "), Some(3 * 1024 * 1024));
    assert_eq!(parse_byte_size("0"), Some(0));
    assert_eq!(parse_byte_size("1t"), None);
    assert_eq!(parse_byte_size(""), None);
}

#[test]
fn the_settings_schema_names_exactly_the_accepted_keys() {
    let schema: Value = serde_json::from_str(include_str!("../../settings-schema.json")).unwrap();
    assert_eq!(schema["additionalProperties"], false);
    let mut names: Vec<&str> = schema["properties"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    names.sort_unstable();
    let mut expected = TOP_LEVEL.to_vec();
    expected.sort_unstable();
    assert_eq!(names, expected);
}
