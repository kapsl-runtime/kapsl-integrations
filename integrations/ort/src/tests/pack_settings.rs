use super::*;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct SettingsCases {
    valid: Vec<Value>,
    valid_by_profile: std::collections::BTreeMap<String, Vec<Value>>,
    invalid: Vec<Value>,
}

fn cases() -> SettingsCases {
    serde_json::from_str(include_str!("../../tests/fixtures/pack-settings.json")).unwrap()
}

fn initialize(fixture: &mut InitFixture, settings: &Value) -> Result<*mut c_void, (i32, String)> {
    let api = api();
    fixture._options = serde_json::to_vec(settings).unwrap();
    fixture.config.options_json = KapslSlice::from_bytes(&fixture._options);
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: the fixture owns the config, host, and JSON buffers through shutdown.
    let status = unsafe { api.initialize.unwrap()(&fixture.config, &mut handle, &mut error) };
    let detail = take_error(api, error);
    if status == KAPSL_STATUS_OK {
        assert!(!handle.is_null());
        Ok(handle)
    } else {
        assert!(handle.is_null(), "failed initialization returned a handle");
        Err((status, detail))
    }
}

#[test]
fn cpu_accepts_default_and_explicit_pack_settings() {
    let cases = cases();
    let mut fixture = InitFixture::new(0);
    for settings in cases.valid.iter().chain(&cases.valid_by_profile["cpu"]) {
        let handle = initialize(&mut fixture, settings)
            .unwrap_or_else(|error| panic!("valid settings {settings}: {error:?}"));
        // SAFETY: this handle was returned by initialize and is consumed once.
        unsafe { api().shutdown.unwrap()(handle) };
    }
}

#[test]
fn cpu_checks_host_metadata_and_pack_settings_together() {
    let mut fixture = InitFixture::new(0);
    let mut input: Value = serde_json::from_slice(&fixture._options).unwrap();
    input["descriptor"] = json!({"backend": "onnxruntime"});
    input["preferred_provider"] = json!("cuda");
    input["fallback_providers"] = json!(["cpu"]);
    for tuning in [
        Value::Null,
        json!({"memory_pattern": null, "session_buckets": 2}),
    ] {
        input["onnx_tuning"] = tuning;
        let handle = initialize(&mut fixture, &input).expect("host options plus pack settings");
        // SAFETY: initialize returned this live handle, now consumed once.
        unsafe { api().shutdown.unwrap()(handle) };
    }

    let outside_pack = tempfile::NamedTempFile::new().unwrap();
    for (key, value, expected) in [
        (
            "entrypoint",
            json!(outside_pack.path()),
            "escapes its signed pack root",
        ),
        ("pack_version", json!(""), "version may not be empty"),
        ("provider", json!("cuda"), "requires provider"),
        (
            "fallback_providers",
            json!([]),
            "requested providers exclude",
        ),
        (
            "onnx_tuning",
            json!({"session_buckets": 0}),
            "must be positive",
        ),
        ("extra_setting", json!(true), "unknown field"),
    ] {
        let mut invalid = input.clone();
        invalid[key] = value;
        let (status, message) = initialize(&mut fixture, &invalid).unwrap_err();
        assert_eq!(status, KAPSL_STATUS_INVALID_ARGUMENT);
        assert!(message.contains(expected), "{key}: {message}");
    }
}

#[test]
fn cpu_rejects_invalid_pack_settings() {
    let mut fixture = InitFixture::new(0);
    // Establish that the same config can initialize before testing rejection.
    let handle = initialize(&mut fixture, &json!({})).expect("default pack settings");
    // SAFETY: initialize returned a live handle.
    unsafe { api().shutdown.unwrap()(handle) };

    let mut invalid = cases().invalid;
    invalid.push(json!({"preferred_provider": "cuda", "fallback_providers": ["tensorrt"]}));
    for settings in invalid {
        match initialize(&mut fixture, &settings) {
            Err((status, detail)) => {
                assert_eq!(
                    status, KAPSL_STATUS_INVALID_ARGUMENT,
                    "{settings}: {detail}"
                );
                assert!(!detail.is_empty(), "no error detail for {settings}");
            }
            Ok(handle) => {
                // SAFETY: the adapter unexpectedly accepted the settings and owns this handle.
                unsafe { api().shutdown.unwrap()(handle) };
                panic!("accepted invalid settings {settings}");
            }
        }
    }
}

#[test]
fn cpu_applies_pack_session_tuning() {
    let api = api();
    let mut fixture = InitFixture::new(0);
    let handle = initialize(
        &mut fixture,
        &json!({"onnx_tuning": {"peak_concurrency_hint": 2}}),
    )
    .expect("pack session tuning");
    let model = fixture.root.path().join("model.onnx");
    std::fs::write(
        &model,
        include_bytes!("../../tests/fixtures/profile-matmul.onnx"),
    )
    .unwrap();
    let mut error = KapslOwnedBuffer::empty();
    let path = KapslSlice::from_bytes(model.to_str().unwrap().as_bytes());
    // SAFETY: the model path and initialized handle are live for this call.
    let status = unsafe { api.load_model.unwrap()(handle, path, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let info: kapsl_engine_api::EngineModelInfo = json_report(api, api.model_info.unwrap(), handle);
    // SAFETY: shutdown consumes the initialized handle.
    unsafe { api.shutdown.unwrap()(handle) };
    assert_eq!(info.peak_concurrency, Some(2));
}
