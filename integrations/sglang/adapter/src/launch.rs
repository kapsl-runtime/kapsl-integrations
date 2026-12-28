//! Starting SGLang: the launcher command line and the KV participant
//! configuration its Kapsl plugin reads. Moved from the engine's managed
//! SGLang driver.
//!
//! SGLang is not put in a process group of its own: it stays in the
//! adapter's, so the engine's group kill reaches it and its scheduler.

use std::path::Path;
use std::process::Command;

use kapsl_kv_abi::{KvParticipantMode, KV_PARTICIPANT_CONFIG_ENV};
use kapsl_managed_adapter::child::path_with_python_first;
use kapsl_managed_adapter::kv::KvConnection;

/// The plugin's launcher, which refuses to start SGLang unless the plugin
/// will govern it, then hands over to `sglang.launch_server`.
pub const LAUNCH_MODULE: &str = "kapsl_sglang_adapter.launch";

/// Everything one SGLang launch needs.
#[derive(Clone, Debug)]
pub struct Launch<'a> {
    pub python: &'a Path,
    pub model_root: &'a Path,
    pub served_model_name: &'a str,
    pub port: u16,
    /// The KV pool in tokens; the most an elastic pool may grow to.
    pub max_total_tokens: u64,
    pub context_length: Option<u64>,
    pub cuda_visible_devices: &'a str,
    /// The KV participant configuration, as JSON.
    pub participant_config: &'a str,
}

impl Launch<'_> {
    /// The launcher command, with the pack's Python first on PATH.
    pub fn command(&self) -> Result<Command, String> {
        if self.participant_config.trim().is_empty() {
            return Err("SGLang launch has no KV participant configuration".to_string());
        }
        let mut command = Command::new(self.python);
        command
            .arg("-m")
            .arg(LAUNCH_MODULE)
            .arg("--model-path")
            .arg(self.model_root)
            .args(["--served-model-name", self.served_model_name])
            .args(["--host", "127.0.0.1"])
            .args(["--port", &self.port.to_string()])
            .args(["--max-total-tokens", &self.max_total_tokens.to_string()])
            .env(KV_PARTICIPANT_CONFIG_ENV, self.participant_config)
            .env("CUDA_VISIBLE_DEVICES", self.cuda_visible_devices)
            // SGLang's default /health runs a one-token generation. That
            // request needs a KV lease like any other, so a device with no
            // lease capacity left would read as a dead server and be
            // restarted. Liveness is /health; governance is the participant.
            .env("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "false");
        if let Some(context_length) = self.context_length {
            command.args(["--context-length", &context_length.to_string()]);
        }
        if let Some(path) = path_with_python_first(self.python)? {
            command.env("PATH", path);
        }
        Ok(command)
    }
}

/// The participant configuration of an opaque-tier server on `device_id`,
/// the id the KV control plane knows the device by: SGLang owns its pool,
/// and the plugin registers it and takes a lease per request.
pub fn opaque_participant_config(
    connection: &KvConnection,
    model_fingerprint: &str,
    device_id: usize,
) -> Result<String, String> {
    let config = connection.participant_config(
        model_fingerprint,
        KvParticipantMode::Opaque,
        &[device_id],
    )?;
    config
        .validate()
        .map_err(|error| format!("SGLang KV participant config: {error}"))?;
    serde_json::to_string(&config)
        .map_err(|error| format!("serialize the SGLang KV participant config: {error}"))
}

#[cfg(test)]
mod tests;
