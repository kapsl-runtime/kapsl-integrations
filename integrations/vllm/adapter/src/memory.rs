//! What a vLLM launch holds on its devices, for the engine's admission:
//! weights, workspace, the process's own overhead and, for a compiled launch,
//! the CUDA graph memory. The KV cache is not in this report; the engine
//! charges it through its KV grant.

use std::path::Path;

use kapsl_managed_adapter::kapsl_engine_api::{
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain, MemoryReport,
};
use kapsl_managed_adapter::kapsl_managed_abi::InstanceIdentity;

/// CUDA graph memory per decoder layer for a compiled launch. Measured on
/// Qwen2.5 0.5B and 1.5B (24 and 28 layers, 0.40 and 0.48 GiB captured).
pub const CUDA_GRAPH_BYTES_PER_LAYER: usize = 24 * 1024 * 1024;
/// The smallest CUDA graph charge, for shallow models.
pub const CUDA_GRAPH_MIN_BYTES: usize = 512 * 1024 * 1024;
/// The charge when config.json does not give the decoder depth.
pub const CUDA_GRAPH_UNKNOWN_DEPTH_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// The smallest per-device workspace charge.
const WORKSPACE_MIN_BYTES: usize = 256 * 1024 * 1024;

/// The planned memory of one vLLM launch on `device_ids`.
///
/// `model_path` may be the package's primary model file or the Hugging Face
/// directory beside it; vLLM reads the whole directory. Allocation ids are
/// `managed-vllm:{model_id}:{replica_id}:{kind}:{device_id}`, as the engine
/// named them before the adapter existed.
pub fn planned_memory(
    model_path: &Path,
    device_ids: &[usize],
    owner: &InstanceIdentity,
    cuda_graphs: bool,
    process_overhead_bytes: usize,
) -> Result<MemoryReport, String> {
    if device_ids.is_empty() {
        return Err("a vLLM launch needs at least one CUDA device".to_string());
    }
    if !model_path.exists() {
        return Err(format!(
            "model path {} does not exist",
            model_path.display()
        ));
    }
    let model_root = model_root(model_path);
    let weight_bytes = safetensors_bytes(model_root)?;
    let cuda_graph_bytes = cuda_graphs.then(|| cuda_graph_bytes(model_root));
    Ok(memory_report(
        weight_bytes,
        cuda_graph_bytes,
        process_overhead_bytes,
        device_ids,
        owner,
    ))
}

/// The report for `weight_bytes` of weights split across `device_ids`, with
/// `cuda_graph_bytes` on each device for a compiled launch.
pub fn memory_report(
    weight_bytes: usize,
    cuda_graph_bytes: Option<usize>,
    process_overhead_bytes: usize,
    device_ids: &[usize],
    owner: &InstanceIdentity,
) -> MemoryReport {
    // Tensor parallelism splits the weights; round each rank's share up.
    let per_device_weights = weight_bytes.div_ceil(device_ids.len().max(1));
    let workspace_bytes = (per_device_weights / 8).max(WORKSPACE_MIN_BYTES);
    let id = |kind: &str, device_id: usize| {
        format!(
            "managed-vllm:{}:{}:{kind}:{device_id}",
            owner.model_id, owner.replica_id
        )
    };
    let mut report = MemoryReport::default();
    for &device_id in device_ids {
        let mut push = |kind: &str, class: MemoryAllocationClass, bytes: usize| {
            report.push(MemoryAllocation {
                allocation_id: id(kind, device_id),
                domain: MemoryDomain::Cuda { device_id },
                class,
                source: MemoryAllocationSource::BackendManaged,
                bytes,
            });
        };
        push(
            "weights",
            MemoryAllocationClass::PersistentWeights,
            per_device_weights,
        );
        push(
            "workspace",
            MemoryAllocationClass::TransientWorkspace,
            workspace_bytes,
        );
        if let Some(bytes) = cuda_graph_bytes {
            // The graph pool lives as long as the vLLM process.
            push("cuda-graphs", MemoryAllocationClass::ModelSession, bytes);
        }
        if process_overhead_bytes > 0 {
            // Every tensor-parallel rank is a process with a CUDA context of
            // its own on its device.
            push(
                "process",
                MemoryAllocationClass::ModelSession,
                process_overhead_bytes,
            );
        }
    }
    report
}

/// The directory vLLM loads: `model_path` itself, or the directory holding
/// the package's primary model file.
pub fn model_root(model_path: &Path) -> &Path {
    if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or(model_path)
    }
}

fn safetensors_bytes(model_root: &Path) -> Result<usize, String> {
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

/// CUDA graph memory to charge on each device of a compiled launch, from the
/// decoder depth in config.json. Every tensor-parallel rank captures graphs
/// for every layer, so the charge does not shrink with the rank count.
pub fn cuda_graph_bytes(model_root: &Path) -> usize {
    match decoder_layers(model_root) {
        Some(layers) => layers
            .saturating_mul(CUDA_GRAPH_BYTES_PER_LAYER)
            .max(CUDA_GRAPH_MIN_BYTES),
        None => CUDA_GRAPH_UNKNOWN_DEPTH_BYTES,
    }
}

/// Decoder layer count from a Hugging Face config.json, including the text
/// model of a multimodal config.
fn decoder_layers(model_root: &Path) -> Option<usize> {
    let raw = std::fs::read_to_string(model_root.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let layers_in = |object: &serde_json::Value| {
        ["num_hidden_layers", "n_layer", "num_layers", "n_layers"]
            .iter()
            .find_map(|key| object.get(*key).and_then(serde_json::Value::as_u64))
            .filter(|layers| *layers > 0)
            .and_then(|layers| usize::try_from(layers).ok())
    };
    layers_in(&config).or_else(|| {
        ["text_config", "llm_config", "language_config"]
            .iter()
            .find_map(|key| config.get(*key).and_then(layers_in))
    })
}

/// The largest CUDA graph capture figure vLLM logged ("Graph capturing
/// finished in N secs, took X GiB"), one line per worker. vLLM measures it as
/// the drop in free device memory while it captures, so another process
/// allocating at the same time inflates it. Only for logging: admission keeps
/// the planned charge.
pub fn logged_cuda_graph_bytes(log: &str) -> Option<usize> {
    const MARKER: &str = "Graph capturing finished in ";
    log.lines()
        .filter_map(|line| {
            let rest = &line[line.find(MARKER)? + MARKER.len()..];
            let mut words = rest[rest.find("took ")? + "took ".len()..].split_whitespace();
            let gib = words.next()?.parse::<f64>().ok()?;
            let unit = words.next()?;
            (unit.starts_with("GiB") && gib.is_finite() && gib >= 0.0)
                .then(|| (gib * (1024.0 * 1024.0 * 1024.0)).round() as usize)
        })
        .max()
}

#[cfg(test)]
mod tests;
