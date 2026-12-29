//! Starting vLLM: its command line and the KV transfer configuration its
//! connector reads. Ported from the engine's managed vLLM launch.
//!
//! vLLM is not put in a process group of its own: it stays in the
//! adapter's, so the engine's group kill reaches it and its workers.

use std::path::Path;
use std::process::Command;

use kapsl_kv_abi::{KvParticipantMode, KvProvisioningGrant};
use kapsl_managed_adapter::child::path_with_python_first;
use kapsl_managed_adapter::kv::KvConnection;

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
/// vLLM's own switch for FlashInfer's top-k/top-p sampler. FlashInfer
/// compiles that sampler on first use, during vLLM's warm-up, and needs an
/// `nvcc` that fits the CUDA headers. A host with only the NVIDIA driver and
/// the pack's container image have none, and the model would not start.
/// PyTorch's sampler draws from the same distribution without a compiler.
pub const FLASHINFER_SAMPLER_ENV: &str = "VLLM_USE_FLASHINFER_SAMPLER";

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
        // Set in the engine's environment, it is the operator's choice.
        if std::env::var_os(FLASHINFER_SAMPLER_ENV).is_none() {
            command.env(FLASHINFER_SAMPLER_ENV, "0");
        }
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
        if let Some(path) = path_with_python_first(self.python)? {
            command.env("PATH", path);
        }
        Ok(command)
    }
}

/// The `--kv-transfer-config` document: Kapsl's connector, with the KV ABI
/// participant configuration as its extra config. `device_ids` are the ids
/// the KV control plane knows the devices by.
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
    let mut extra = connection.participant_config(
        model_fingerprint,
        KvParticipantMode::SharedPool,
        device_ids,
    )?;
    extra.live_resize = live_resize;
    extra.vmm_conformance = vmm_conformance;
    extra.provisioning_grant = provisioning_grant.cloned();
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

#[cfg(test)]
mod tests;
