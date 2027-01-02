//! The signed pack manifest, as far as conformance needs it, and the checks
//! the engine runs on an installed pack's files.
//!
//! The manifest's full shape is checked by `contract/tools/check_pack_manifest.py`
//! against the JSON Schema; this module reads only the fields the kit uses.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::report::Report;

#[derive(Debug, Clone, Deserialize)]
pub struct Capabilities {
    pub batching: bool,
    pub streaming: bool,
    pub cancellation: bool,
    pub memory_reporting: bool,
    pub governed_device_allocator: bool,
    pub scoped_device_allocator: bool,
    pub kv_participation: bool,
    pub concurrent_inference: bool,
    #[serde(default)]
    pub openai_wire: bool,
    #[serde(default)]
    pub elastic_memory: bool,
}

/// The image a managed pack's entrypoint runs in.
#[derive(Debug, Clone, Deserialize)]
pub struct ContainerImage {
    pub image: String,
    /// Size of the container's `/dev/shm`, or Docker's default.
    #[serde(default)]
    pub shm_bytes: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PackManifest {
    pub backend: String,
    pub profile: String,
    pub pack_version: String,
    pub adapter_abi: String,
    pub execution_mode: String,
    #[serde(default)]
    pub accelerator_profile: Option<String>,
    pub formats: Vec<String>,
    #[serde(default)]
    pub model_types: Vec<String>,
    pub tasks: Vec<String>,
    pub capabilities: Capabilities,
    pub entrypoint: String,
    #[serde(default)]
    pub container: Option<ContainerImage>,
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    #[serde(skip)]
    pub raw: Map<String, Value>,
}

impl PackManifest {
    /// Read a manifest file: an index entry, the packager's
    /// `<artifact>.manifest.json`, or an installed `.kapsl-backend.json`
    /// record (`{"manifest": {...}}`).
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("read manifest {}: {error}", path.display()))?;
        let mut value: Value = serde_json::from_slice(&bytes)
            .map_err(|error| format!("parse manifest {}: {error}", path.display()))?;
        if let Some(inner) = value.get_mut("manifest").filter(|inner| inner.is_object()) {
            value = inner.take();
        }
        let raw = value
            .as_object()
            .cloned()
            .ok_or_else(|| "the manifest is not a JSON object".to_string())?;
        let mut manifest: PackManifest = serde_json::from_value(value)
            .map_err(|error| format!("manifest {}: {error}", path.display()))?;
        manifest.raw = raw;
        Ok(manifest)
    }

    pub fn is_native(&self) -> bool {
        self.adapter_abi == "kapsl-backend-v1" && self.execution_mode == "native"
    }

    pub fn is_managed(&self) -> bool {
        self.adapter_abi == "kapsl-managed-v1" && self.execution_mode == "managed"
    }

    /// The entrypoint, resolved under `root`. It must not leave the pack.
    pub fn entrypoint_path(&self, root: &Path) -> Result<PathBuf, String> {
        let root = root
            .canonicalize()
            .map_err(|error| format!("pack root {}: {error}", root.display()))?;
        let path = root
            .join(&self.entrypoint)
            .canonicalize()
            .map_err(|error| format!("entrypoint {}: {error}", self.entrypoint))?;
        if !path.starts_with(&root) {
            return Err(format!("entrypoint {} leaves the pack", self.entrypoint));
        }
        Ok(path)
    }
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file =
        std::fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 16];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Every file the manifest lists is in the pack with its SHA-256, and the
/// entrypoint is one of them.
pub fn check_files(manifest: &PackManifest, root: &Path, report: &mut Report) {
    let mut problems = Vec::new();
    if !manifest.files.contains_key(&manifest.entrypoint) {
        problems.push(format!(
            "the entrypoint {} is not listed in files",
            manifest.entrypoint
        ));
    }
    for (name, expected) in &manifest.files {
        let path = root.join(name);
        match sha256_file(&path) {
            Ok(actual) if actual.eq_ignore_ascii_case(expected) => {}
            Ok(actual) => problems.push(format!(
                "{name}: SHA-256 {actual}, manifest says {expected}"
            )),
            Err(error) => problems.push(error),
        }
    }
    report.record(
        "manifest.files",
        if problems.is_empty() {
            Ok(format!("{} files match", manifest.files.len()))
        } else {
            Err(problems.join("; "))
        },
    );
}

/// The pack's own `backend-pack.json` agrees with the signed manifest on
/// every field it carries.
pub fn check_payload(manifest: &PackManifest, root: &Path, report: &mut Report) {
    let path = root.join("backend-pack.json");
    let outcome = std::fs::read(&path)
        .map_err(|error| format!("{}: {error}", path.display()))
        .and_then(|bytes| {
            serde_json::from_slice::<Map<String, Value>>(&bytes)
                .map_err(|error| format!("backend-pack.json: {error}"))
        })
        .and_then(|payload| {
            let differing: Vec<&str> = payload
                .iter()
                .filter(|(key, value)| manifest.raw.get(*key) != Some(value))
                .map(|(key, _)| key.as_str())
                .collect();
            if differing.is_empty() {
                Ok(format!("{} fields agree", payload.len()))
            } else {
                Err(format!(
                    "backend-pack.json differs from the signed manifest in: {}",
                    differing.join(", ")
                ))
            }
        });
    report.record("manifest.payload", outcome);
}

/// Lowercased, trimmed and sorted, the way the engine compares lists.
pub fn normalized(values: &[String]) -> Vec<String> {
    let mut values: Vec<String> = values
        .iter()
        .map(|value| value.trim().to_ascii_lowercase())
        .collect();
    values.sort();
    values
}
