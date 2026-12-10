//! The certified Python environment SGLang runs in: where it is found and
//! how it is checked.
//!
//! Moved from the engine's managed SGLang `environment.rs`. The environment
//! now ships in the same pack as this adapter, so it is looked for next to
//! the adapter's executable first. The probe imports only the Kapsl plugin's
//! metadata, not SGLang or torch; the launcher and the scheduler hook repeat
//! the checks that need the real modules.

use std::path::{Path, PathBuf};
use std::process::Command;

use kapsl_managed_adapter::python;
use serde::Deserialize;

/// The Kapsl plugin distribution that runs inside SGLang.
pub const PLUGIN_ID: &str = "kapsl-sglang-adapter";
pub const PLUGIN_VERSION: &str = "0.3.0";
pub const SGLANG_VERSION: &str = "0.5.23";
/// KV ABI the plugin's participant speaks.
pub const KV_ABI: (u64, u64) = (1, 5);
/// Profile the plugin claims for the elastic shared-pool tier, and the KV
/// ABI it registers that tier at: the first with striped pools.
pub const SHARED_POOL_PROFILE_ID: &str = "sglang-v1-striped-cuda-vmm/mha-nhd-token";
pub const SHARED_POOL_ABI: (u64, u64) = (1, 6);

/// An operator's own Python, used instead of the pack's.
pub const PYTHON_ENV: &str = "KAPSL_SGLANG_PYTHON";

#[derive(Debug, Deserialize, PartialEq, Eq)]
pub struct Environment {
    pub sglang: String,
    pub adapter_distribution: String,
    pub adapter: String,
    pub pinned_sglang: Vec<String>,
    pub kv_abi_major: u64,
    pub kv_abi_minor: u64,
    pub participant_config_env: String,
    pub shared_pool_profile_id: String,
    pub shared_pool_abi_major: u64,
    pub shared_pool_abi_minor: u64,
}

/// Finds the first candidate that passes the certification probe. Runs
/// Python; call it from a blocking task.
pub fn find_certified_python() -> Result<PathBuf, String> {
    let explicit = std::env::var_os(PYTHON_ENV).map(PathBuf::from);
    let explicit_set = explicit.is_some();
    let candidates = python::candidates(explicit, python::adapter_dir().as_deref());
    let failures = match python::first_passing(candidates, probe) {
        Ok((python, ())) => return Ok(python),
        Err(failures) => failures,
    };
    let note = if explicit_set {
        format!(" Fix or remove {PYTHON_ENV}.")
    } else {
        format!(" Reinstall the SGLang pack or set {PYTHON_ENV} to a certified Python.")
    };
    Err(format!(
        "no certified SGLang environment is available. Expected SGLang {SGLANG_VERSION} with {PLUGIN_ID} {PLUGIN_VERSION}.{note} Checked: {}",
        if failures.is_empty() {
            "no Python candidates found".to_string()
        } else {
            failures.join("; ")
        }
    ))
}

const PROBE: &str = r#"
import importlib.metadata as md
import json
import kapsl_sglang_adapter as adapter
from kapsl_sglang_adapter.config import PARTICIPANT_CONFIG_ENV
print(json.dumps({
    "sglang": md.version("sglang"),
    "adapter_distribution": md.version("kapsl-sglang-adapter"),
    "adapter": adapter.ADAPTER_VERSION,
    "pinned_sglang": list(adapter.PINNED_SGLANG_VERSIONS),
    "kv_abi_major": adapter.ABI_VERSION["major"],
    "kv_abi_minor": adapter.ABI_VERSION["minor"],
    "participant_config_env": PARTICIPANT_CONFIG_ENV,
    "shared_pool_profile_id": adapter.SHARED_POOL_PROFILE_ID,
    "shared_pool_abi_major": adapter.SHARED_POOL_ABI_VERSION["major"],
    "shared_pool_abi_minor": adapter.SHARED_POOL_ABI_VERSION["minor"],
}, sort_keys=True))
"#;

fn probe(python: &Path) -> Result<(), String> {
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
    let environment: Environment = serde_json::from_str(stdout.trim())
        .map_err(|error| format!("environment probe emitted invalid fields: {error}"))?;
    check(&environment)
}

/// Every pin the adapter was certified with, or one message naming each
/// mismatch.
pub fn check(actual: &Environment) -> Result<(), String> {
    let mut problems = Vec::new();
    if actual.sglang != SGLANG_VERSION {
        problems.push(format!(
            "SGLang {} is installed, but exactly {SGLANG_VERSION} is supported",
            actual.sglang
        ));
    }
    if actual.adapter != PLUGIN_VERSION || actual.adapter_distribution != PLUGIN_VERSION {
        problems.push(format!(
            "{PLUGIN_ID} {} (distribution {}) is installed, but exactly {PLUGIN_VERSION} is supported",
            actual.adapter, actual.adapter_distribution
        ));
    }
    if !actual
        .pinned_sglang
        .iter()
        .any(|version| version == SGLANG_VERSION)
    {
        problems.push(format!("the plugin does not pin SGLang {SGLANG_VERSION}"));
    }
    if (actual.kv_abi_major, actual.kv_abi_minor) != KV_ABI {
        problems.push(format!(
            "the plugin speaks KV ABI {}.{}, but this adapter speaks {}.{}",
            actual.kv_abi_major, actual.kv_abi_minor, KV_ABI.0, KV_ABI.1
        ));
    }
    if actual.participant_config_env != kapsl_kv_abi::KV_PARTICIPANT_CONFIG_ENV {
        problems.push(format!(
            "the plugin reads its configuration from {}, but this adapter writes {}",
            actual.participant_config_env,
            kapsl_kv_abi::KV_PARTICIPANT_CONFIG_ENV
        ));
    }
    if actual.shared_pool_profile_id != SHARED_POOL_PROFILE_ID
        || (actual.shared_pool_abi_major, actual.shared_pool_abi_minor) != SHARED_POOL_ABI
    {
        problems.push(format!(
            "the plugin's shared-pool tier is {} at KV ABI {}.{}, but this adapter provisions {SHARED_POOL_PROFILE_ID} at {}.{}",
            actual.shared_pool_profile_id,
            actual.shared_pool_abi_major,
            actual.shared_pool_abi_minor,
            SHARED_POOL_ABI.0,
            SHARED_POOL_ABI.1,
        ));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn certified() -> Environment {
        Environment {
            sglang: SGLANG_VERSION.to_string(),
            adapter_distribution: PLUGIN_VERSION.to_string(),
            adapter: PLUGIN_VERSION.to_string(),
            pinned_sglang: vec![SGLANG_VERSION.to_string()],
            kv_abi_major: KV_ABI.0,
            kv_abi_minor: KV_ABI.1,
            participant_config_env: kapsl_kv_abi::KV_PARTICIPANT_CONFIG_ENV.to_string(),
            shared_pool_profile_id: SHARED_POOL_PROFILE_ID.to_string(),
            shared_pool_abi_major: SHARED_POOL_ABI.0,
            shared_pool_abi_minor: SHARED_POOL_ABI.1,
        }
    }

    #[test]
    fn the_certified_environment_passes() {
        check(&certified()).unwrap();
    }

    #[test]
    fn each_mismatch_is_named() {
        let mut wrong = certified();
        wrong.sglang = "0.5.22".to_string();
        wrong.adapter_distribution = "0.2.9".to_string();
        wrong.pinned_sglang = vec!["0.5.22".to_string()];
        wrong.kv_abi_minor = 4;
        wrong.participant_config_env = "OTHER".to_string();
        wrong.shared_pool_abi_minor = 5;
        let error = check(&wrong).unwrap_err();
        for expected in [
            "SGLang 0.5.22 is installed",
            "distribution 0.2.9",
            "does not pin SGLang 0.5.23",
            "KV ABI 1.4",
            "reads its configuration from OTHER",
            "shared-pool tier",
        ] {
            assert!(error.contains(expected), "{expected}: {error}");
        }
    }

    #[test]
    fn the_probe_report_parses_into_the_environment() {
        let report = serde_json::json!({
            "sglang": SGLANG_VERSION,
            "adapter_distribution": PLUGIN_VERSION,
            "adapter": PLUGIN_VERSION,
            "pinned_sglang": [SGLANG_VERSION],
            "kv_abi_major": KV_ABI.0,
            "kv_abi_minor": KV_ABI.1,
            "participant_config_env": kapsl_kv_abi::KV_PARTICIPANT_CONFIG_ENV,
            "shared_pool_profile_id": SHARED_POOL_PROFILE_ID,
            "shared_pool_abi_major": SHARED_POOL_ABI.0,
            "shared_pool_abi_minor": SHARED_POOL_ABI.1,
        });
        let parsed: Environment = serde_json::from_value(report).unwrap();
        assert_eq!(parsed, certified());
    }
}
