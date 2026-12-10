use super::*;

const MIB: usize = 1024 * 1024;
/// The engine's default per-process charge.
const PROCESS_OVERHEAD: usize = 768 * MIB;

fn owner(model_id: u32) -> InstanceIdentity {
    InstanceIdentity {
        instance_id: "instance-1".to_string(),
        model_id,
        replica_id: 0,
    }
}

fn total(report: &MemoryReport) -> usize {
    report
        .allocations
        .iter()
        .map(|allocation| allocation.bytes)
        .sum()
}

fn with_kind<'a>(report: &'a MemoryReport, kind: &str) -> Vec<&'a MemoryAllocation> {
    let marker = format!(":{kind}:");
    report
        .allocations
        .iter()
        .filter(|allocation| allocation.allocation_id.contains(&marker))
        .collect()
}

#[test]
fn the_package_primary_model_file_and_its_directory_plan_the_same() {
    let directory = tempfile::tempdir().unwrap();
    let model_file = directory.path().join("model.safetensors");
    std::fs::write(&model_file, vec![0_u8; 123]).unwrap();

    let from_directory = planned_memory(directory.path(), &[0], &owner(7), false, 0).unwrap();
    let from_model_file = planned_memory(&model_file, &[0], &owner(7), false, 0).unwrap();

    assert_eq!(from_model_file, from_directory);
    assert_eq!(
        from_directory.allocations[0].allocation_id,
        "managed-vllm:7:0:weights:0"
    );
    assert_eq!(from_directory.allocations[0].bytes, 123);
    assert!(from_directory
        .allocations
        .iter()
        .all(|allocation| allocation.source == MemoryAllocationSource::BackendManaged));
    assert!(planned_memory(&model_file, &[], &owner(7), false, 0).is_err());
}

#[test]
fn a_directory_without_weights_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("config.json"), "{}").unwrap();
    let error = planned_memory(directory.path(), &[0], &owner(7), false, 0).unwrap_err();
    assert!(error.contains("no .safetensors weights"), "{error}");
}

#[test]
fn a_missing_model_path_is_named_in_the_error() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("model.safetensors"), [0_u8; 4]).unwrap();
    let missing = directory.path().join("no-model");
    let error = planned_memory(&missing, &[0], &owner(7), false, 0).unwrap_err();
    assert!(
        error.contains("no-model") && error.contains("does not exist"),
        "{error}"
    );
}

#[test]
fn tensor_parallel_ranks_split_the_weights_and_round_up() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("a.safetensors"), vec![0_u8; 100]).unwrap();
    std::fs::write(directory.path().join("b.safetensors"), vec![0_u8; 1]).unwrap();
    std::fs::write(directory.path().join("README.md"), vec![0_u8; 1000]).unwrap();

    let report = planned_memory(directory.path(), &[0, 1], &owner(7), false, 0).unwrap();
    let weights = with_kind(&report, "weights");
    assert_eq!(weights.len(), 2);
    for (allocation, device_id) in weights.iter().zip([0, 1]) {
        assert_eq!(allocation.domain, MemoryDomain::Cuda { device_id });
        assert_eq!(allocation.class, MemoryAllocationClass::PersistentWeights);
        assert_eq!(allocation.bytes, 51);
    }
    // Small models still get the workspace floor.
    for allocation in with_kind(&report, "workspace") {
        assert_eq!(allocation.class, MemoryAllocationClass::TransientWorkspace);
        assert_eq!(allocation.bytes, 256 * MIB);
    }
}

#[test]
fn every_vllm_process_is_charged_its_own_overhead_on_its_device() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("model.safetensors"), vec![0_u8; 64]).unwrap();

    // Two tensor-parallel ranks are two processes.
    let report = planned_memory(
        directory.path(),
        &[0, 1],
        &owner(7),
        false,
        PROCESS_OVERHEAD,
    )
    .unwrap();
    let process: Vec<_> = with_kind(&report, "process")
        .into_iter()
        .map(|allocation| {
            (
                allocation.domain.clone(),
                allocation.class,
                allocation.bytes,
            )
        })
        .collect();
    assert_eq!(
        process,
        vec![
            (
                MemoryDomain::Cuda { device_id: 0 },
                MemoryAllocationClass::ModelSession,
                PROCESS_OVERHEAD
            ),
            (
                MemoryDomain::Cuda { device_id: 1 },
                MemoryAllocationClass::ModelSession,
                PROCESS_OVERHEAD
            ),
        ]
    );

    // The 1.5B model of engine issue #324: weights, an eighth of them as
    // workspace and 28 layers of CUDA graphs, then the process overhead.
    // The byte count is passed in: a 3 GB file is not sparse on Windows.
    let weights = 3_087_467_144;
    let graphs = Some(28 * 24 * MIB);
    let before = memory_report(weights, graphs, 0, &[0], &owner(2));
    assert_eq!(total(&before), 4_178_043_609);
    assert!(with_kind(&before, "process").is_empty());
    let after = memory_report(weights, graphs, PROCESS_OVERHEAD, &[0], &owner(2));
    assert_eq!(total(&after), 4_178_043_609 + PROCESS_OVERHEAD);
}

#[test]
fn a_compiled_launch_charges_cuda_graph_memory_on_every_device() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("model.safetensors"), vec![0_u8; 64]).unwrap();
    std::fs::write(
        directory.path().join("config.json"),
        r#"{"model_type": "qwen2", "num_hidden_layers": 28}"#,
    )
    .unwrap();

    let eager = planned_memory(directory.path(), &[0, 1], &owner(7), false, 0).unwrap();
    assert!(with_kind(&eager, "cuda-graphs").is_empty());

    let compiled = planned_memory(directory.path(), &[0, 1], &owner(7), true, 0).unwrap();
    let graphs = with_kind(&compiled, "cuda-graphs");
    assert_eq!(graphs.len(), 2);
    for (allocation, device_id) in graphs.iter().zip([0, 1]) {
        assert_eq!(allocation.domain, MemoryDomain::Cuda { device_id });
        assert_eq!(allocation.class, MemoryAllocationClass::ModelSession);
        // 28 layers at 24 MiB: above the 512 MiB floor and above the
        // 0.48 GiB vLLM captured for 28-layer Qwen2.5 1.5B.
        assert_eq!(allocation.bytes, 672 * MIB);
    }
    assert_eq!(compiled.allocations.len(), eager.allocations.len() + 2);
}

#[test]
fn the_cuda_graph_charge_follows_decoder_depth() {
    let directory = tempfile::tempdir().unwrap();
    let charge = |config: &str| {
        std::fs::write(directory.path().join("config.json"), config).unwrap();
        cuda_graph_bytes(directory.path())
    };

    // Shallow models get the floor; 24-layer Qwen2.5 0.5B captured 0.40 GiB.
    assert_eq!(charge(r#"{"num_hidden_layers": 24}"#), 576 * MIB);
    assert_eq!(charge(r#"{"num_hidden_layers": 4}"#), 512 * MIB);
    assert_eq!(charge(r#"{"num_hidden_layers": 80}"#), 1920 * MIB);
    assert_eq!(charge(r#"{"n_layer": 32}"#), 768 * MIB);
    // A multimodal config keeps the decoder depth in its text config.
    assert_eq!(
        charge(r#"{"vision_config": {"depth": 32}, "text_config": {"num_hidden_layers": 36}}"#),
        864 * MIB
    );
    assert_eq!(charge(r#"{"hidden_size": 1536}"#), 2048 * MIB);
    assert_eq!(charge(r#"{"num_hidden_layers": 0}"#), 2048 * MIB);
    assert_eq!(charge("not json"), 2048 * MIB);
    std::fs::remove_file(directory.path().join("config.json")).unwrap();
    assert_eq!(cuda_graph_bytes(directory.path()), 2048 * MIB);
}

#[test]
fn the_logged_cuda_graph_figure_is_the_largest_worker_figure() {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let log = "\
(EngineCore pid=1) INFO 11-27 02:08:11 [gpu_worker.py:512] Initial free memory 23.01 GiB
(Worker_TP0 pid=2) INFO 11-27 02:08:17 [model_runner.py:895] Graph capturing finished in 5 secs, took 0.48 GiB
(Worker_TP1 pid=3) INFO 11-27 02:08:17 [model_runner.py:895] Graph capturing finished in 5 secs, took 0.52 GiB\x1b[0m
(Worker_TP1 pid=3) INFO Graph capturing finished in 5 secs, took -0.10 GiB
(Worker_TP1 pid=3) INFO Graph capturing finished in 5 secs, took 9.0 MiB
";
    assert_eq!(
        logged_cuda_graph_bytes(log),
        Some((0.52 * GIB).round() as usize)
    );
    assert_eq!(logged_cuda_graph_bytes("no capture here\n"), None);
}
