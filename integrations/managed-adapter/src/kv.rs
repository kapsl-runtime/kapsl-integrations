//! The engine's KV control connection and the KV ABI participant
//! configuration a server's Kapsl plugin registers with.

use std::collections::BTreeMap;

use kapsl_kv_abi::{KvMemoryDomain, KvParticipantConfig, KvParticipantMode};
use serde::Deserialize;

/// What the model package says about elastic KV, a pool the engine grows and
/// shrinks while the model serves: its `metadata.serving.kv.live_resize`, as
/// the engine passes it on.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "serde_json::Value")]
pub enum LiveResize {
    /// The package does not say. The backend chooses, and the engine resizes
    /// a pool that can be resized.
    #[default]
    Unset,
    /// The package turns it off: the pool keeps its size.
    Off,
    /// The package turns it on. The backend registers a KV pool the engine
    /// can resize, or refuses initialize as unsupported.
    On(KvLiveResize),
}

impl LiveResize {
    /// How the package wants the pool resized, when it turns elastic KV on.
    pub fn on(&self) -> Option<&KvLiveResize> {
        match self {
            Self::On(live_resize) => Some(live_resize),
            Self::Unset | Self::Off => None,
        }
    }
}

impl TryFrom<serde_json::Value> for LiveResize {
    type Error = String;

    fn try_from(value: serde_json::Value) -> Result<Self, Self::Error> {
        match value {
            serde_json::Value::Null => Ok(Self::Unset),
            serde_json::Value::Bool(false) => Ok(Self::Off),
            serde_json::Value::Object(_) => serde_json::from_value(value)
                .map(Self::On)
                .map_err(|error| format!("live_resize: {error}")),
            _ => Err("live_resize must be an object or false".to_string()),
        }
    }
}

/// How a pool is resized, in a package that turns elastic KV on.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct KvLiveResize {
    /// The most requests at once the pool may grow to hold. Without it the
    /// size of the pool's range is the backend's to choose.
    #[serde(default)]
    pub maximum_concurrency: Option<usize>,
    /// The engine's thresholds. The engine resizes the pool, so it acts on
    /// them; a backend only reports them.
    #[serde(default)]
    pub grow_utilization_percent: Option<u64>,
    #[serde(default)]
    pub shrink_utilization_percent: Option<u64>,
    #[serde(default)]
    pub shrink_idle_seconds: Option<u64>,
}

/// The engine's KV control connection, from `Initialize.kv_connection`.
/// Field names follow the KV ABI participant configuration; other fields
/// are ignored, as participants ignore fields they do not know.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct KvConnection {
    /// For example `unix:///run/kapsl/kv-control.sock`.
    #[serde(rename = "kapsl_control_endpoint")]
    pub control_endpoint: String,
    /// The base identity the server's participant registers as.
    #[serde(rename = "kapsl_participant_id")]
    pub participant_base: String,
    pub lease_ttl_ms: u64,
    /// The engine's concurrency target for this replica, which KV sizing
    /// uses when the package sets none.
    #[serde(default)]
    pub target_concurrency: Option<usize>,
    /// What the model package says about elastic KV.
    #[serde(default)]
    pub live_resize: LiveResize,
    /// The memory of the assigned devices as the KV control plane names it:
    /// under the engine's device ids, in the order of `devices` at
    /// initialize. An engine before Kapsl 0.3.4 sends none.
    #[serde(default, rename = "kapsl_memory_domains")]
    pub memory_domains: Option<Vec<KvMemoryDomain>>,
}

impl KvConnection {
    /// The connection a backend that shares the engine's KV memory needs;
    /// `backend` names it in the error when the engine sent none.
    pub fn from_initialize(
        value: Option<&serde_json::Value>,
        backend: &str,
    ) -> Result<Self, String> {
        let value = value.ok_or_else(|| {
            format!(
                "{backend} shares the engine's KV memory and needs the KV connection at initialize"
            )
        })?;
        let connection: Self = serde_json::from_value(value.clone())
            .map_err(|error| format!("kv_connection: {error}"))?;
        if connection.control_endpoint.trim().is_empty() {
            return Err("kv_connection.kapsl_control_endpoint is empty".to_string());
        }
        if connection.participant_base.trim().is_empty() {
            return Err("kv_connection.kapsl_participant_id is empty".to_string());
        }
        if connection.lease_ttl_ms == 0 {
            return Err("kv_connection.lease_ttl_ms must be positive".to_string());
        }
        if connection.target_concurrency == Some(0) {
            return Err("kv_connection.target_concurrency must be positive".to_string());
        }
        let live_resize = connection.live_resize.on();
        if live_resize.is_some_and(|resize| resize.maximum_concurrency == Some(0)) {
            return Err(
                "kv_connection.live_resize.maximum_concurrency must be positive".to_string(),
            );
        }
        Ok(connection)
    }

    /// The ids the KV control plane knows the assigned CUDA devices by, in
    /// the order of `assigned`.
    ///
    /// The control plane uses the engine's device ids. An adapter in a
    /// container numbers its devices from 0, so those are not its own
    /// numbers there, and the engine names the memory of the replica's
    /// devices in `kapsl_memory_domains`. Everything a backend sends the
    /// control plane names its memory by these ids: the participant
    /// configuration, a request for a grant, a question about alignment.
    /// An engine that sends no memory domains numbers the devices as the
    /// adapter does.
    pub fn device_ids(&self, assigned: &[usize]) -> Result<Vec<usize>, String> {
        let Some(domains) = &self.memory_domains else {
            return Ok(assigned.to_vec());
        };
        if domains.len() != assigned.len() {
            return Err(format!(
                "kv_connection.kapsl_memory_domains names {} memory domains for {} assigned devices",
                domains.len(),
                assigned.len()
            ));
        }
        domains
            .iter()
            .map(|domain| match domain {
                KvMemoryDomain::Cuda { device_id } => Ok(*device_id as usize),
                other => Err(format!(
                    "kv_connection.kapsl_memory_domains names {other:?}, which is not the memory of a CUDA device"
                )),
            })
            .collect()
    }

    /// The participant configuration for a server whose ranks run on
    /// `device_ids`, rank `n` on the `n`th: CUDA memory domains, the rank
    /// map, no live resize and no grant. Callers set those and validate.
    /// The ids are the control plane's ([`Self::device_ids`]).
    pub fn participant_config(
        &self,
        model_fingerprint: &str,
        mode: KvParticipantMode,
        device_ids: &[usize],
    ) -> Result<KvParticipantConfig, String> {
        let mut memory_domains = Vec::with_capacity(device_ids.len());
        let mut rank_device_map = BTreeMap::new();
        for (rank, device_id) in device_ids.iter().enumerate() {
            let device_id = u32::try_from(*device_id)
                .map_err(|_| format!("CUDA device {device_id} does not fit the KV contract"))?;
            memory_domains.push(KvMemoryDomain::Cuda { device_id });
            rank_device_map.insert(rank.to_string(), device_id);
        }
        Ok(KvParticipantConfig {
            control_endpoint: self.control_endpoint.clone(),
            participant_id: self.participant_base.clone(),
            model_fingerprint: model_fingerprint.to_string(),
            mode,
            memory_domains,
            rank_device_map,
            lease_ttl_ms: self.lease_ttl_ms,
            timeout_ms: None,
            live_resize: false,
            vmm_conformance: false,
            provisioning_grant: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value() -> serde_json::Value {
        serde_json::json!({
            "kapsl_control_endpoint": "unix:///run/kapsl/kv.sock",
            "kapsl_participant_id": "kapsl-chat-7-0",
            "lease_ttl_ms": 30_000,
            "a_later_field": true,
        })
    }

    #[test]
    fn the_kv_connection_comes_from_initialize() {
        assert_eq!(
            KvConnection::from_initialize(Some(&value()), "vLLM").unwrap(),
            KvConnection {
                control_endpoint: "unix:///run/kapsl/kv.sock".to_string(),
                participant_base: "kapsl-chat-7-0".to_string(),
                lease_ttl_ms: 30_000,
                target_concurrency: None,
                live_resize: LiveResize::Unset,
                memory_domains: None,
            }
        );
        assert!(KvConnection::from_initialize(None, "SGLang")
            .unwrap_err()
            .starts_with("SGLang shares the engine's KV memory and needs the KV connection"));
        let mut empty = value();
        empty["kapsl_participant_id"] = serde_json::json!(" ");
        assert!(KvConnection::from_initialize(Some(&empty), "vLLM").is_err());
        let mut no_lease = value();
        no_lease["lease_ttl_ms"] = serde_json::json!(0);
        assert!(KvConnection::from_initialize(Some(&no_lease), "vLLM").is_err());
        let mut no_concurrency = value();
        no_concurrency["target_concurrency"] = serde_json::json!(0);
        assert!(KvConnection::from_initialize(Some(&no_concurrency), "vLLM").is_err());
    }

    #[test]
    fn what_the_package_says_about_elastic_kv_comes_with_the_connection() {
        let with = |live_resize: serde_json::Value| {
            let mut value = value();
            value["live_resize"] = live_resize;
            KvConnection::from_initialize(Some(&value), "vLLM")
        };
        assert_eq!(
            with(serde_json::json!({
                "maximum_concurrency": 16,
                "grow_utilization_percent": 70,
                "shrink_utilization_percent": 10,
                "shrink_idle_seconds": 15,
                "a_later_field": 1,
            }))
            .unwrap()
            .live_resize,
            LiveResize::On(KvLiveResize {
                maximum_concurrency: Some(16),
                grow_utilization_percent: Some(70),
                shrink_utilization_percent: Some(10),
                shrink_idle_seconds: Some(15),
            })
        );
        // The switch alone: the backend chooses the size of the range.
        assert_eq!(
            with(serde_json::json!({})).unwrap().live_resize,
            LiveResize::On(KvLiveResize::default())
        );
        // Off is not the same as not said.
        assert_eq!(
            with(serde_json::json!(false)).unwrap().live_resize,
            LiveResize::Off
        );
        assert_eq!(
            with(serde_json::Value::Null).unwrap().live_resize,
            LiveResize::Unset
        );
        assert!(with(serde_json::json!({"maximum_concurrency": 0}))
            .unwrap_err()
            .contains("live_resize.maximum_concurrency"));
        assert!(with(serde_json::json!({"maximum_concurrency": "many"}))
            .unwrap_err()
            .contains("live_resize: "));
        assert!(with(serde_json::json!(true))
            .unwrap_err()
            .contains("an object or false"));
    }

    #[test]
    fn the_control_plane_knows_the_devices_by_the_engines_ids() {
        let with = |domains: serde_json::Value| {
            let mut value = value();
            value["kapsl_memory_domains"] = domains;
            KvConnection::from_initialize(Some(&value), "vLLM").unwrap()
        };
        // An adapter in a container has devices 0 and 1, which are the
        // engine's 3 and 1.
        let connection = with(serde_json::json!([
            { "kind": "cuda", "device_id": 3 },
            { "kind": "cuda", "device_id": 1 },
        ]));
        assert_eq!(connection.device_ids(&[0, 1]).unwrap(), [3, 1]);
        let config = connection
            .participant_config(
                "sha256:model",
                KvParticipantMode::SharedPool,
                &connection.device_ids(&[0, 1]).unwrap(),
            )
            .unwrap();
        assert_eq!(
            config.memory_domains,
            [
                KvMemoryDomain::Cuda { device_id: 3 },
                KvMemoryDomain::Cuda { device_id: 1 }
            ]
        );
        assert_eq!(config.rank_device_map["0"], 3);
        assert_eq!(config.rank_device_map["1"], 1);

        // An engine that names no memory numbers the devices as the adapter
        // does.
        let unnamed = KvConnection::from_initialize(Some(&value()), "vLLM").unwrap();
        assert_eq!(unnamed.device_ids(&[2, 0]).unwrap(), [2, 0]);

        // One memory domain per device, and each the memory of a GPU.
        assert!(connection
            .device_ids(&[0])
            .unwrap_err()
            .contains("2 memory domains for 1 assigned devices"));
        assert!(with(serde_json::json!([{ "kind": "host" }]))
            .device_ids(&[0])
            .unwrap_err()
            .contains("not the memory of a CUDA device"));
    }

    #[test]
    fn the_participant_config_maps_ranks_to_cuda_domains() {
        let connection = KvConnection::from_initialize(Some(&value()), "SGLang").unwrap();
        let config = connection
            .participant_config("sha256:model", KvParticipantMode::Opaque, &[3, 1])
            .unwrap();
        config.validate().unwrap();
        let encoded = serde_json::to_value(&config).unwrap();
        assert_eq!(
            encoded["kapsl_control_endpoint"],
            "unix:///run/kapsl/kv.sock"
        );
        assert_eq!(encoded["kapsl_participant_id"], "kapsl-chat-7-0");
        assert_eq!(encoded["kapsl_kv_mode"], "opaque");
        assert_eq!(encoded["kapsl_memory_domains"][0]["kind"], "cuda");
        assert_eq!(encoded["kapsl_memory_domains"][0]["device_id"], 3);
        assert_eq!(encoded["kapsl_rank_device_map"]["1"], 1);
        assert_eq!(encoded["kapsl_live_resize"], false);
        assert!(config.provisioning_grant.is_none());
    }
}
