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
    assert_eq!(settings.live_resize, None);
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
fn elastic_kv_turned_off_in_the_0_3_2_spelling_is_not_the_same_as_not_set() {
    let off = |options| parse(options).unwrap().live_resize_off;
    assert!(off(serde_json::json!({"live_resize": false})));
    assert!(off(serde_json::json!({"live_resize": {"enabled": false}})));
    assert!(!off(serde_json::json!({"live_resize": true})));
    assert!(!off(serde_json::json!({})));
}

#[test]
fn live_resize_is_a_switch_or_a_policy() {
    let on = parse(serde_json::json!({"live_resize": true})).unwrap();
    assert_eq!(
        on.live_resize,
        Some(LiveResizePolicy {
            grow_utilization_percent: 80,
            shrink_utilization_percent: 25,
            shrink_idle: Duration::from_secs(60),
        })
    );
    assert_eq!(
        parse(serde_json::json!({"live_resize": false}))
            .unwrap()
            .live_resize,
        None
    );
    assert_eq!(
        parse(serde_json::json!({"live_resize": {"enabled": false}}))
            .unwrap()
            .live_resize,
        None
    );
    let tuned = parse(serde_json::json!({"live_resize": {
        "grow_utilization_percent": 90,
        "shrink_utilization_percent": 0,
        "shrink_idle_seconds": 5,
    }}))
    .unwrap();
    assert_eq!(
        tuned.live_resize,
        Some(LiveResizePolicy {
            grow_utilization_percent: 90,
            shrink_utilization_percent: 0,
            shrink_idle: Duration::from_secs(5),
        })
    );
    for refused in [
        serde_json::json!({"live_resize": "yes"}),
        serde_json::json!({"live_resize": {"enabled": false, "shrink_idle_seconds": 5}}),
        serde_json::json!({"live_resize": {"grow_utilization_percent": 20}}),
        serde_json::json!({"live_resize": {"grow_utilization_percent": 101}}),
        serde_json::json!({"live_resize": {"shrink_idle_seconds": 3601}}),
        serde_json::json!({"live_resize": {"maximum": 3}}),
        serde_json::json!({"live_resize": true, "kv_pool_bytes": 1}),
    ] {
        assert!(parse(refused.clone()).is_err(), "{refused}");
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
