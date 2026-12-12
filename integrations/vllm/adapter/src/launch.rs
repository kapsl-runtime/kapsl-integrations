//! Starting vLLM: its command line, the KV transfer configuration its
//! connector reads, the model fingerprint, CUDA visibility and the loopback
//! port. Ported from the engine's managed vLLM launch.
//!
//! vLLM is not put in a process group of its own: it stays in the
//! adapter's, so the engine's group kill reaches it and its workers.

use std::collections::BTreeMap;
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;

use kapsl_kv_abi::{KvMemoryDomain, KvParticipantConfig, KvParticipantMode, KvProvisioningGrant};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::environment::ConnectorCapabilities;
use crate::planner::live_resize_keeps_async_scheduling;
use crate::settings::VllmSettings;

/// The `--gpu-memory-utilization` an exact launch passes beside
/// `--kv-cache-memory-bytes`: vLLM's startup check needs a fraction, and the
/// KV size comes from the bytes alone.
pub const EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL: &str = "0.000000001";
/// `1` asks the connector of an elastic launch to run its CUDA VMM
/// conformance checks. A test hook, read from the adapter's environment.
pub const VMM_CONFORMANCE_ENV: &str = "KAPSL_VLLM_VMM_CONFORMANCE";

/// The engine's KV control connection, from `Initialize.kv_connection`.
/// Field names follow the KV ABI participant configuration; other fields
/// are ignored, as participants ignore fields they do not know.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct KvConnection {
    /// For example `unix:///run/kapsl/kv-control.sock`.
    #[serde(rename = "kapsl_control_endpoint")]
    pub control_endpoint: String,
    /// The base identity vLLM's participant registers as.
    #[serde(rename = "kapsl_participant_id")]
    pub participant_base: String,
    pub lease_ttl_ms: u64,
    /// The engine's concurrency target for this replica, which automatic KV
    /// sizing uses when the package sets none.
    #[serde(default)]
    pub target_concurrency: Option<usize>,
}

impl KvConnection {
    pub fn from_initialize(value: Option<&serde_json::Value>) -> Result<Self, String> {
        let value = value.ok_or_else(|| {
            "vLLM shares the engine's KV memory and needs the KV connection at initialize"
                .to_string()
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
        Ok(connection)
    }
}

/// How vLLM is told its KV cache size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MemoryArgument {
    /// `--gpu-memory-utilization`: the deprecated fraction of the device.
    LegacyFraction(f64),
    /// `--kv-cache-memory-bytes`: the granted bytes per rank.
    ExactBytes(u64),
}

/// Everything one vLLM server launch needs.
#[derive(Clone, Debug)]
pub struct Launch<'a> {
    pub python: &'a Path,
    pub model_root: &'a Path,
    pub served_model_name: &'a str,
    pub port: u16,
    pub settings: &'a VllmSettings,
    pub capabilities: ConnectorCapabilities,
    pub tensor_parallel_size: usize,
    pub cuda_visible_devices: &'a str,
    pub kv_transfer_config: &'a str,
    pub memory: MemoryArgument,
}

impl Launch<'_> {
    /// The vLLM OpenAI server command, with the pack's Python first on PATH.
    pub fn command(&self) -> Result<Command, String> {
        if self.kv_transfer_config.trim().is_empty() {
            return Err("vLLM launch has no KV transfer configuration".to_string());
        }
        let mut command = Command::new(self.python);
        command
            .arg("-m")
            .arg("vllm.entrypoints.openai.api_server")
            .arg("--model")
            .arg(self.model_root)
            .args(["--served-model-name", self.served_model_name])
            .args(["--host", "127.0.0.1"])
            .args(["--port", &self.port.to_string()])
            .args(["--attention-backend", "FLASH_ATTN"])
            .args(["--max-model-len", &self.settings.max_model_len.to_string()])
            .arg("--enable-prefix-caching")
            .args(["--kv-transfer-config", self.kv_transfer_config])
            .env("CUDA_VISIBLE_DEVICES", self.cuda_visible_devices)
            .env("VLLM_WORKER_MULTIPROC_METHOD", "spawn");
        match self.memory {
            MemoryArgument::LegacyFraction(utilization) => {
                command.args(["--gpu-memory-utilization", &utilization.to_string()]);
            }
            MemoryArgument::ExactBytes(0) => {
                return Err("exact vLLM launch has a zero-byte KV grant".to_string());
            }
            MemoryArgument::ExactBytes(bytes) => {
                command
                    .args(["--kv-cache-memory-bytes", &bytes.to_string()])
                    .args([
                        "--gpu-memory-utilization",
                        EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL,
                    ]);
            }
        }
        if self.settings.enforce_eager {
            command.arg("--enforce-eager");
        }
        if self.settings.live_resize.is_some()
            && !live_resize_keeps_async_scheduling(
                self.settings.live_resize.as_ref(),
                self.capabilities,
            )
        {
            // Pinned vLLM overlaps two model batches by default. A KV tail
            // may be unmapped only when no batch scheduled earlier can still
            // write it. A connector that does not declare that it waits for
            // those batches is safe only with one batch in flight.
            command.arg("--no-async-scheduling");
        }
        if self.tensor_parallel_size > 1 {
            command.args([
                "--tensor-parallel-size",
                &self.tensor_parallel_size.to_string(),
            ]);
        }
        if let Some(bin_dir) = self
            .python
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
        {
            let mut paths = vec![bin_dir.to_path_buf()];
            if let Some(existing) = std::env::var_os("PATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            let path = std::env::join_paths(paths)
                .map_err(|error| format!("build the vLLM PATH: {error}"))?;
            command.env("PATH", path);
        }
        Ok(command)
    }
}

/// The `--kv-transfer-config` document: Kapsl's connector, with the KV ABI
/// participant configuration as its extra config.
pub fn kv_transfer_config(
    connection: &KvConnection,
    model_fingerprint: &str,
    device_ids: &[usize],
    provisioning_grant: Option<&KvProvisioningGrant>,
    live_resize: bool,
    vmm_conformance: bool,
) -> Result<String, String> {
    if vmm_conformance && !live_resize {
        return Err("vLLM VMM conformance requires live resize".to_string());
    }
    let mut memory_domains = Vec::with_capacity(device_ids.len());
    let mut rank_device_map = BTreeMap::new();
    for (rank, device_id) in device_ids.iter().enumerate() {
        let device_id = u32::try_from(*device_id)
            .map_err(|_| format!("CUDA device {device_id} does not fit the KV contract"))?;
        memory_domains.push(KvMemoryDomain::Cuda { device_id });
        rank_device_map.insert(rank.to_string(), device_id);
    }
    let extra = KvParticipantConfig {
        control_endpoint: connection.control_endpoint.clone(),
        participant_id: connection.participant_base.clone(),
        model_fingerprint: model_fingerprint.to_string(),
        mode: KvParticipantMode::SharedPool,
        memory_domains,
        rank_device_map,
        lease_ttl_ms: connection.lease_ttl_ms,
        timeout_ms: None,
        live_resize,
        vmm_conformance,
        provisioning_grant: provisioning_grant.cloned(),
    };
    extra
        .validate()
        .map_err(|error| format!("vLLM KV participant config: {error}"))?;
    let extra = serde_json::to_value(&extra)
        .map_err(|error| format!("serialize the vLLM KV participant config: {error}"))?;
    serde_json::to_string(&serde_json::json!({
        "kv_connector": "KapslConnectorV1",
        "kv_role": "kv_both",
        "kv_connector_module_path": "kapsl_vllm_connector",
        "kv_connector_extra_config": extra,
    }))
    .map_err(|error| format!("serialize the vLLM KV transfer config: {error}"))
}

/// A digest of the package manifest and the model directory's file names
/// and sizes. The planner and the KV participant both carry it, so a grant
/// made for one model cannot be used by another.
pub fn model_fingerprint(
    manifest: &serde_json::Value,
    model_root: &Path,
) -> Result<String, String> {
    let mut hasher = Sha256::new();
    let manifest = serde_json::to_vec(manifest)
        .map_err(|error| format!("serialize the model manifest for its fingerprint: {error}"))?;
    hasher.update(&manifest);
    let entries = std::fs::read_dir(model_root)
        .map_err(|error| format!("read model directory {}: {error}", model_root.display()))?;
    let mut assets = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "read an entry in model directory {}: {error}",
                model_root.display()
            )
        })?;
        let metadata = entry
            .metadata()
            .map_err(|error| format!("stat model asset {}: {error}", entry.path().display()))?;
        if metadata.is_file() {
            assets.push((
                entry.file_name().to_string_lossy().into_owned(),
                metadata.len(),
            ));
        }
    }
    assets.sort();
    for (name, bytes) in assets {
        hasher.update(name.as_bytes());
        hasher.update([0]);
        hasher.update(bytes.to_le_bytes());
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

/// `CUDA_VISIBLE_DEVICES` for vLLM. The assigned ids are positions in the
/// adapter's own visible devices (`inherited`, its `CUDA_VISIBLE_DEVICES`),
/// so they are mapped through it when it is set.
pub fn cuda_visibility(device_ids: &[usize], inherited: Option<&str>) -> Result<String, String> {
    let inherited = inherited
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|values| !values.is_empty());
    match inherited {
        Some(physical) => device_ids
            .iter()
            .map(|device_id| {
                physical
                    .get(*device_id)
                    .map(|id| id.to_string())
                    .ok_or_else(|| {
                        format!(
                            "assigned CUDA device {device_id} is outside CUDA_VISIBLE_DEVICES={}",
                            physical.join(",")
                        )
                    })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|values| values.join(",")),
        None => Ok(device_ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")),
    }
}

/// A free loopback port for vLLM's server.
pub fn reserve_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|error| format!("reserve a loopback port for vLLM: {error}"))?;
    listener
        .local_addr()
        .map(|address| address.port())
        .map_err(|error| format!("resolve the vLLM loopback port: {error}"))
}

#[cfg(test)]
mod tests;
