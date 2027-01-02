//! A conformance case: the model and requests a pack is exercised with.

use std::path::{Path, PathBuf};

use kapsl_engine_api::{BinaryTensorPacket, InferenceRequest};
use serde::Deserialize;
use serde_json::{Map, Value};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Device {
    pub kind: String,
    pub device_id: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// A model the pack loads. Relative paths are relative to the case file.
    pub model: PathBuf,
    /// A file the pack must refuse to load.
    #[serde(default)]
    pub invalid_model: Option<PathBuf>,
    /// Devices assigned at initialize.
    #[serde(default = "cpu_device")]
    pub devices: Vec<Device>,
    /// Pack settings passed at initialize.
    #[serde(default)]
    pub settings: Map<String, Value>,
    /// The model package's manifest, as the engine passes it.
    #[serde(default = "empty_object")]
    pub model_manifest: Value,
    /// The KV connection a managed pack gets at initialize, for packs that
    /// share the engine's KV memory. Native packs ignore it.
    #[serde(default)]
    pub kv_connection: Option<Value>,
    /// A request the model serves.
    pub request: InferenceRequest,
    /// A request that streams at least two chunks, slowly enough to cancel
    /// after the first. Required when the pack declares streaming and
    /// cancellation.
    #[serde(default)]
    pub stream_request: Option<InferenceRequest>,
    /// A request that needs more than the smallest elastic memory the pack
    /// starts with. `request` itself must fit it.
    #[serde(default)]
    pub elastic_request: Option<InferenceRequest>,
    /// The exact output `request` must produce, if known.
    #[serde(default)]
    pub expect_output: Option<BinaryTensorPacket>,
}

fn cpu_device() -> Vec<Device> {
    vec![Device {
        kind: "cpu".into(),
        device_id: 0,
    }]
}

fn empty_object() -> Value {
    Value::Object(Map::new())
}

impl Case {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("read case {}: {error}", path.display()))?;
        let mut case: Case = serde_json::from_slice(&bytes)
            .map_err(|error| format!("parse case {}: {error}", path.display()))?;
        // The engine sends absolute paths, and a container mounts them.
        let path = std::path::absolute(path)
            .map_err(|error| format!("resolve case {}: {error}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        case.model = base.join(&case.model);
        case.invalid_model = case.invalid_model.map(|model| base.join(model));
        if !case.model_manifest.is_object() {
            return Err("case model_manifest must be a JSON object".into());
        }
        if case.devices.is_empty() {
            return Err("case devices must not be empty".into());
        }
        Ok(case)
    }

    pub fn device_id(&self) -> u32 {
        self.devices[0].device_id
    }
}
