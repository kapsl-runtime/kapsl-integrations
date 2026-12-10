//! The certified Python environment vLLM runs in: where it is found and how
//! it is checked.
//!
//! Moved from the engine's managed vLLM `environment.rs`. The environment now
//! ships in the same pack as this adapter, so it is looked for next to the
//! adapter's executable first. Every version is pinned exactly: the pack is
//! certified as a whole.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

pub const CONNECTOR_ID: &str = "kapsl-vllm-connector";
pub const CONNECTOR_VERSION: &str = "0.7.3";
pub const VLLM_VERSION: &str = "0.26.1rc1.dev1130+g2ec6f0d71";
pub const PROFILE_ID: &str = "vllm-v1-packed-cuda-ipc/flash-attn";
pub const ELASTIC_PROFILE_ID: &str = "vllm-v1-packed-cuda-vmm/flash-attn-blnhc";
pub const PYTHON_VERSION: &str = "3.12.3";
pub const TORCH_VERSION: &str = "2.13.0+cu130";
pub const TORCHVISION_VERSION: &str = "0.28.0+cu130";
pub const TORCHAUDIO_VERSION: &str = "2.11.0+cu130";
pub const CUDA_RUNTIME_VERSION: &str = "13.0";
pub const KV_ABI_MAJOR: u64 = 1;
pub const KV_ABI_MINOR: u64 = 5;
pub const PLANNER_SCHEMA_VERSION: u64 = 1;

/// An operator's own Python, used instead of the pack's.
pub const PYTHON_ENV: &str = "KAPSL_VLLM_PYTHON";

/// The connector profile a fixed-pool launch is certified for.
pub fn certified_profile() -> String {
    format!("{CONNECTOR_ID},{CONNECTOR_VERSION},{VLLM_VERSION},{PROFILE_ID}")
}

/// The connector profile a live-resize launch is certified for.
pub fn certified_elastic_profile() -> String {
    format!("{CONNECTOR_ID},{CONNECTOR_VERSION},{VLLM_VERSION},{ELASTIC_PROFILE_ID}")
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct Environment {
    python: String,
    torch: String,
    torchvision: String,
    torchaudio: String,
    vllm: String,
    connector_distribution: String,
    connector: String,
    profile: String,
    elastic_profile: String,
    kv_abi_major: u64,
    kv_abi_minor: u64,
    cuda_runtime: String,
    cuda_available: bool,
    planner_schema_version: u64,
    exact_cache_memory_flag: bool,
    exact_cache_memory_guard_compatible: bool,
    no_async_scheduling_flag: bool,
}

/// What the installed connector declares about itself beyond its exact
/// version. A connector that declares nothing is launched as it always was.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ConnectorCapabilities {
    /// The connector acknowledges a KV tail retirement only after every model
    /// batch scheduled before it ran, so live resize is safe with vLLM's async
    /// scheduling. Without it vLLM is started with `--no-async-scheduling`.
    pub live_resize_async_scheduling: bool,
    /// The connector drains a shrinking pool's tail while requests still use
    /// part of it.
    pub live_resize_drains_tail: bool,
}

/// The checked Python and what its connector declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertifiedPython {
    pub python: PathBuf,
    pub capabilities: ConnectorCapabilities,
}

/// Where Python is looked for: the operator's override alone, or the pack's
/// own environment next to the adapter and then `python3` on `PATH`.
pub fn python_candidates(explicit: Option<PathBuf>, adapter_dir: Option<&Path>) -> Vec<PathBuf> {
    if let Some(python) = explicit {
        return vec![python];
    }
    let mut candidates = Vec::new();
    if let Some(dir) = adapter_dir {
        candidates.push(dir.join("python"));
        candidates.push(dir.join("python3"));
        candidates.push(dir.join("../bin/python"));
    }
    candidates.push(PathBuf::from("python3"));
    let mut seen = HashSet::new();
    candidates
        .into_iter()
        .filter(|candidate| seen.insert(candidate.clone()))
        .collect()
}

/// Finds the first candidate that passes the certification probe. Runs
/// Python; call it from a blocking task.
pub fn find_certified_python() -> Result<CertifiedPython, String> {
    let explicit = std::env::var_os(PYTHON_ENV).map(PathBuf::from);
    let adapter_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let explicit_set = explicit.is_some();
    let mut failures = Vec::new();
    for candidate in python_candidates(explicit, adapter_dir.as_deref()) {
        match probe(&candidate) {
            Ok(capabilities) => {
                return Ok(CertifiedPython {
                    python: candidate,
                    capabilities,
                })
            }
            Err(error) => failures.push(format!("{}: {error}", candidate.display())),
        }
    }
    let note = if explicit_set {
        format!(" Fix or remove {PYTHON_ENV}.")
    } else {
        format!(" Reinstall the vLLM pack or set {PYTHON_ENV} to a certified Python.")
    };
    Err(format!(
        "no certified vLLM environment is available. Expected Python {PYTHON_VERSION}, PyTorch {TORCH_VERSION}, torchvision {TORCHVISION_VERSION}, torchaudio {TORCHAUDIO_VERSION}, CUDA runtime {CUDA_RUNTIME_VERSION}, vLLM {VLLM_VERSION}, and {CONNECTOR_ID} {CONNECTOR_VERSION} (profile {PROFILE_ID}).{note} Checked: {}",
        if failures.is_empty() {
            "no Python candidates found".to_string()
        } else {
            failures.join("; ")
        }
    ))
}

const PROBE: &str = r#"
import argparse
import importlib.metadata as md
import json
import platform
import torch
import kapsl_vllm_connector
from kapsl_vllm_connector import ADAPTER_PROFILE_ID, ADAPTER_VERSION, ELASTIC_ADAPTER_PROFILE_ID
from kapsl_vllm_connector.contract import ABI_VERSION
from kapsl_vllm_connector.planning import PLANNER_SCHEMA_VERSION, planner_json_schema
from vllm.engine.arg_utils import EngineArgs
parser = argparse.ArgumentParser(add_help=False)
EngineArgs.add_cli_args(parser)
exact_cache_memory_flag = any(
    "--kv-cache-memory-bytes" in action.option_strings
    for action in parser._actions
)
exact_cache_memory_guard_compatible = False
if exact_cache_memory_flag:
    exact_args = EngineArgs(
        model="__kapsl_exact_probe__",
        kv_cache_memory_bytes=4096,
        gpu_memory_utilization=1e-9,
    )
    exact_cache_memory_guard_compatible = (
        exact_args.kv_cache_memory_bytes == 4096
        and exact_args.gpu_memory_utilization == 1e-9
    )
no_async_scheduling_flag = any(
    "--no-async-scheduling" in action.option_strings
    for action in parser._actions
)
planner_schema = planner_json_schema()
print(json.dumps({
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": md.version("torchvision"),
    "torchaudio": md.version("torchaudio"),
    "vllm": md.version("vllm"),
    "connector_distribution": md.version("kapsl-vllm-connector"),
    "connector": ADAPTER_VERSION,
    "profile": ADAPTER_PROFILE_ID,
    "elastic_profile": ELASTIC_ADAPTER_PROFILE_ID,
    "kv_abi_major": ABI_VERSION["major"],
    "kv_abi_minor": ABI_VERSION["minor"],
    "cuda_runtime": str(torch.version.cuda),
    "cuda_available": bool(torch.cuda.is_available()),
    "planner_schema_version": PLANNER_SCHEMA_VERSION,
    "planner_schema_const": planner_schema["properties"]["schema_version"]["const"],
    "exact_cache_memory_flag": exact_cache_memory_flag,
    "exact_cache_memory_guard_compatible": exact_cache_memory_guard_compatible,
    "no_async_scheduling_flag": no_async_scheduling_flag,
    "live_resize_async_scheduling": getattr(
        kapsl_vllm_connector, "LIVE_RESIZE_ASYNC_SCHEDULING", False
    ) is True,
    "live_resize_drains_tail": getattr(
        kapsl_vllm_connector, "LIVE_RESIZE_DRAINS_TAIL", False
    ) is True,
}, sort_keys=True))
"#;

fn probe(python: &Path) -> Result<ConnectorCapabilities, String> {
    let output = Command::new(python)
        .args(["-c", PROBE])
        .output()
        .map_err(|error| format!("could not execute Python: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("environment probe exited with {}", output.status)
        } else {
            stderr
        });
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|error| format!("environment probe emitted non-UTF-8 output: {error}"))?;
    parse_probe(&stdout)
}

/// Checks the probe's report against the certified environment and returns
/// what the connector declared. Versions and flags must match exactly; the
/// capabilities are the connector's own statement, so they are read, not
/// compared.
pub fn parse_probe(stdout: &str) -> Result<ConnectorCapabilities, String> {
    let mut value: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|error| format!("environment probe emitted invalid JSON: {error}"))?;
    let report = value
        .as_object_mut()
        .ok_or_else(|| "environment probe did not emit a JSON object".to_string())?;
    let schema_const = report
        .remove("planner_schema_const")
        .and_then(|value| value.as_u64())
        .ok_or_else(|| "environment probe omitted planner schema const".to_string())?;
    let schema_version = report
        .get("planner_schema_version")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| "environment probe omitted planner schema version".to_string())?;
    if schema_const != schema_version {
        return Err(format!(
            "connector planner schema mismatch: module={schema_version} schema={schema_const}"
        ));
    }
    let mut declared = |name: &str| {
        report
            .remove(name)
            .and_then(|value| value.as_bool())
            .ok_or_else(|| format!("environment probe omitted the capability {name}"))
    };
    let capabilities = ConnectorCapabilities {
        live_resize_async_scheduling: declared("live_resize_async_scheduling")?,
        live_resize_drains_tail: declared("live_resize_drains_tail")?,
    };
    let actual: Environment = serde_json::from_value(value)
        .map_err(|error| format!("environment probe emitted invalid fields: {error}"))?;
    let expected = Environment {
        python: PYTHON_VERSION.to_string(),
        torch: TORCH_VERSION.to_string(),
        torchvision: TORCHVISION_VERSION.to_string(),
        torchaudio: TORCHAUDIO_VERSION.to_string(),
        vllm: VLLM_VERSION.to_string(),
        connector_distribution: CONNECTOR_VERSION.to_string(),
        connector: CONNECTOR_VERSION.to_string(),
        profile: PROFILE_ID.to_string(),
        elastic_profile: ELASTIC_PROFILE_ID.to_string(),
        kv_abi_major: KV_ABI_MAJOR,
        kv_abi_minor: KV_ABI_MINOR,
        cuda_runtime: CUDA_RUNTIME_VERSION.to_string(),
        cuda_available: true,
        planner_schema_version: PLANNER_SCHEMA_VERSION,
        exact_cache_memory_flag: true,
        exact_cache_memory_guard_compatible: true,
        no_async_scheduling_flag: true,
    };
    if actual != expected {
        return Err(format!(
            "binary environment mismatch: {actual:?} != {expected:?}"
        ));
    }
    Ok(capabilities)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn report() -> serde_json::Value {
        json!({
            "python": PYTHON_VERSION, "torch": TORCH_VERSION,
            "torchvision": TORCHVISION_VERSION, "torchaudio": TORCHAUDIO_VERSION,
            "vllm": VLLM_VERSION, "connector_distribution": CONNECTOR_VERSION,
            "connector": CONNECTOR_VERSION, "profile": PROFILE_ID,
            "elastic_profile": ELASTIC_PROFILE_ID, "kv_abi_major": KV_ABI_MAJOR,
            "kv_abi_minor": KV_ABI_MINOR, "cuda_runtime": CUDA_RUNTIME_VERSION,
            "cuda_available": true, "planner_schema_version": 1, "planner_schema_const": 1,
            "exact_cache_memory_flag": true, "exact_cache_memory_guard_compatible": true,
            "no_async_scheduling_flag": true, "live_resize_async_scheduling": true,
            "live_resize_drains_tail": false,
        })
    }

    #[test]
    fn the_certified_environment_passes_and_reports_capabilities() {
        let capabilities = parse_probe(&report().to_string()).unwrap();
        assert_eq!(
            capabilities,
            ConnectorCapabilities {
                live_resize_async_scheduling: true,
                live_resize_drains_tail: false,
            }
        );
    }

    #[test]
    fn any_difference_fails() {
        let mut other = report();
        other["vllm"] = json!("0.11.0");
        assert!(parse_probe(&other.to_string())
            .unwrap_err()
            .contains("mismatch"));
        let mut no_cuda = report();
        no_cuda["cuda_available"] = json!(false);
        assert!(parse_probe(&no_cuda.to_string()).is_err());
        let mut schema = report();
        schema["planner_schema_const"] = json!(2);
        assert!(parse_probe(&schema.to_string())
            .unwrap_err()
            .contains("planner schema"));
        let mut missing = report();
        missing
            .as_object_mut()
            .unwrap()
            .remove("live_resize_drains_tail");
        assert!(parse_probe(&missing.to_string()).is_err());
        assert!(parse_probe("not json").is_err());
    }

    #[test]
    fn candidates_prefer_the_override_then_the_pack() {
        assert_eq!(
            python_candidates(Some(PathBuf::from("/opt/py")), Some(Path::new("/pack/bin"))),
            vec![PathBuf::from("/opt/py")]
        );
        let candidates = python_candidates(None, Some(Path::new("/pack/bin")));
        assert_eq!(candidates[0], Path::new("/pack/bin").join("python"));
        assert_eq!(candidates.last().unwrap(), &PathBuf::from("python3"));
    }
}
