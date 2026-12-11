use crate::model::OrtTuning;
use crate::{invalid_argument, profile, FfiResult, InitOptions};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{Map, Value};

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct OrtPackSettings {
    preferred_provider: Option<String>,
    fallback_providers: Vec<String>,
    pub(crate) onnx_tuning: Option<OrtTuning>,
}

// The existing native host puts its metadata and the adapter's settings in one object.
#[derive(Deserialize)]
struct HostInput {
    #[serde(flatten)]
    options: InitOptions,
    #[serde(rename = "descriptor")]
    _descriptor: Option<IgnoredAny>,
    #[serde(flatten)]
    settings: Map<String, Value>,
}

pub(super) fn decode_init_options(
    fields: Map<String, Value>,
) -> FfiResult<(Option<InitOptions>, OrtPackSettings)> {
    let (options, fields) = if fields.contains_key("provider") {
        let host: HostInput = serde_json::from_value(Value::Object(fields))
            .map_err(|err| invalid_argument(format!("invalid native ORT host options: {err}")))?;
        (Some(host.options), host.settings)
    } else {
        (None, fields)
    };

    if fields.get("preferred_provider") == Some(&Value::Null) {
        return Err(invalid_argument(
            "preferred_provider must be a provider name",
        ));
    }
    if let Some(tuning) = fields.get("onnx_tuning") {
        match tuning {
            // The existing host serializes unset tuning values as JSON null.
            Value::Null if options.is_some() => {}
            Value::Object(values) => {
                if options.is_none() && values.values().any(Value::is_null) {
                    return Err(invalid_argument("omit unset ONNX tuning fields"));
                }
            }
            _ => return Err(invalid_argument("onnx_tuning must be an object")),
        }
    }
    let settings = serde_json::from_value(Value::Object(fields))
        .map_err(|err| invalid_argument(format!("invalid native ORT pack settings: {err}")))?;
    Ok((options, settings))
}

impl OrtPackSettings {
    pub(crate) fn validate_provider_preference(&self, actual: &str) -> FfiResult<()> {
        let known_providers = profile::ProviderProfile::ALL.map(|p| p.provider());
        for provider in self
            .preferred_provider
            .iter()
            .chain(&self.fallback_providers)
        {
            if !known_providers.contains(&provider.as_str()) {
                return Err(invalid_argument(format!(
                    "unknown ORT provider `{provider}`"
                )));
            }
        }
        if self
            .preferred_provider
            .as_deref()
            .is_some_and(|p| p != actual)
            && !self.fallback_providers.iter().any(|p| p == actual)
        {
            return Err(invalid_argument(format!(
                "ORT pack provides `{actual}`, but the requested providers exclude it"
            )));
        }

        Ok(())
    }
}
