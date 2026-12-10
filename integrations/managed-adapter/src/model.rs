//! The model directory a Python server loads: where it is, how many weight
//! bytes it holds, and its fingerprint.

use std::path::Path;

use sha2::{Digest, Sha256};

/// The model directory for `model_path`: the path itself when it is a
/// directory, else the directory holding the file (a package's primary
/// model file).
pub fn model_root(model_path: &Path) -> &Path {
    if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or(model_path)
    }
}

/// The bytes of every `.safetensors` file directly in `model_root`. A
/// directory with none is refused: a Hugging Face server would load nothing.
pub fn safetensors_bytes(model_root: &Path) -> Result<usize, String> {
    let entries = std::fs::read_dir(model_root)
        .map_err(|error| format!("read model directory {}: {error}", model_root.display()))?;
    let mut total = 0usize;
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "read an entry in model directory {}: {error}",
                model_root.display()
            )
        })?;
        let path = entry.path();
        if path.extension().and_then(|value| value.to_str()) != Some("safetensors") {
            continue;
        }
        let metadata = entry
            .metadata()
            .map_err(|error| format!("stat model shard {}: {error}", path.display()))?;
        let bytes = usize::try_from(metadata.len())
            .map_err(|_| format!("model shard {} is too large for this host", path.display()))?;
        total = total.checked_add(bytes).ok_or_else(|| {
            format!(
                "SafeTensors weight bytes overflowed for model directory {}",
                model_root.display()
            )
        })?;
    }
    if total == 0 {
        return Err(format!(
            "model directory {} contains no .safetensors weights",
            model_root.display()
        ));
    }
    Ok(total)
}

/// A digest of the package manifest and the model directory's file names
/// and sizes. KV participants carry it, so a grant or a pool made for one
/// model cannot be used by another.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_file_names_its_directory() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("model.safetensors");
        std::fs::write(&file, [0_u8; 3]).unwrap();
        assert_eq!(model_root(&file), directory.path());
        assert_eq!(model_root(directory.path()), directory.path());
        assert_eq!(safetensors_bytes(directory.path()).unwrap(), 3);
    }

    #[test]
    fn a_directory_without_weights_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("config.json"), "{}").unwrap();
        let error = safetensors_bytes(directory.path()).unwrap_err();
        assert!(error.contains("no .safetensors weights"), "{error}");
    }

    #[test]
    fn the_model_fingerprint_follows_the_manifest_and_the_files() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("config.json"), "{}").unwrap();
        std::fs::create_dir(directory.path().join("subdir")).unwrap();
        let manifest = serde_json::json!({"project_name": "chat"});
        let first = model_fingerprint(&manifest, directory.path()).unwrap();
        assert!(first.starts_with("sha256:"));
        assert_eq!(
            model_fingerprint(&manifest, directory.path()).unwrap(),
            first
        );

        let other_manifest = serde_json::json!({"project_name": "chat2"});
        assert_ne!(
            model_fingerprint(&other_manifest, directory.path()).unwrap(),
            first
        );
        std::fs::write(directory.path().join("config.json"), "{ }").unwrap();
        assert_ne!(
            model_fingerprint(&manifest, directory.path()).unwrap(),
            first
        );
    }
}
