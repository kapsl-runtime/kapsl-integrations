use super::*;

fn options(value: serde_json::Value) -> BTreeMap<String, Value> {
    serde_json::from_value(value).unwrap()
}

fn parse(value: serde_json::Value) -> Result<SglangSettings, String> {
    SglangSettings::from_options(&options(value))
}

#[test]
fn no_settings_run_the_opaque_tier_with_defaults() {
    assert_eq!(
        parse(serde_json::json!({})).unwrap(),
        SglangSettings::default()
    );
}

#[test]
fn every_setting_is_read() {
    let settings = parse(serde_json::json!({
        "max_total_tokens": 8192,
        "context_length": 4096,
        "kv_pool_bytes": 1_000_000,
        "startup_timeout_seconds": 60,
    }))
    .unwrap();
    assert_eq!(settings.max_total_tokens, Some(8192));
    assert_eq!(settings.context_length, Some(4096));
    assert_eq!(settings.kv_pool_bytes, Some(1_000_000));
    assert_eq!(settings.startup_timeout, Duration::from_secs(60));
}

#[test]
fn an_unknown_or_out_of_range_setting_is_refused() {
    let unknown = parse(serde_json::json!({"max_tokens": 1})).unwrap_err();
    assert!(
        unknown.starts_with("metadata.serving.sglang.max_tokens is not an SGLang setting"),
        "{unknown}"
    );
    assert!(parse(serde_json::json!({"max_total_tokens": 0})).is_err());
    assert!(parse(serde_json::json!({"max_total_tokens": 4_294_967_296_u64})).is_err());
    assert!(parse(serde_json::json!({"context_length": "4096"})).is_err());
    assert!(parse(serde_json::json!({"startup_timeout_seconds": 29})).is_err());
    assert!(parse(serde_json::json!({"startup_timeout_seconds": 1801})).is_err());
}

#[test]
fn the_0_3_2_spelling_of_elastic_kv_is_refused_with_its_replacement() {
    for value in [
        serde_json::json!(true),
        serde_json::json!(false),
        serde_json::json!({"enabled": false}),
    ] {
        let error = parse(serde_json::json!({ "live_resize": value })).unwrap_err();
        assert!(
            error.starts_with("metadata.serving.sglang.live_resize was removed")
                && error.contains("metadata.serving.kv.live_resize"),
            "{error}"
        );
    }
}

#[test]
fn the_pool_follows_max_total_tokens_or_the_target_concurrency() {
    let explicit = parse(serde_json::json!({"max_total_tokens": 1234})).unwrap();
    assert_eq!(explicit.pool_tokens(None).unwrap(), 1234);
    assert_eq!(explicit.pool_tokens(Some(8)).unwrap(), 1234);
    let default = SglangSettings::default();
    assert_eq!(default.pool_tokens(Some(3)).unwrap(), 3 * 4096);
    assert!(default
        .pool_tokens(None)
        .unwrap_err()
        .contains("set metadata.serving.sglang.max_total_tokens"));
    assert!(default.pool_tokens(Some(2_000_000)).is_err());
}
