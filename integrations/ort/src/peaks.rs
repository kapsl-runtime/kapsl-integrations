//! How much device memory a run of a stateless model holds beside the weights,
//! by the size of its input.
//!
//! The working memory of a run depends only on the size of the tensors ONNX
//! Runtime receives, so the pack keeps the highest peak it has seen for each
//! size and plans a request's memory from it. A session needs the most from its
//! second run of a size on: ONNX Runtime then takes one block for most of the
//! run. A size is therefore measured once one session has run it twice.
//!
//! A size that is not measured gets an estimate. An estimate may be many times
//! too high, so the two kinds of row carry different IDs: the engine may refuse
//! a request for a measured peak, but an estimate may only make room.

use crate::profile::ProviderProfile;
use crate::tensor::BorrowedTensor;
use kapsl_core::Manifest;
use kapsl_engine_api::{
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain,
};
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

/// The ID of a request's row when a run of its size was measured.
pub(crate) const MEASURED_WORKSPACE: &str = "request:device-workspace:measured";
/// The ID of a request's row when its size was not measured yet.
pub(crate) const ESTIMATED_WORKSPACE: &str = "request:device-workspace:estimated";

/// The least working memory a model is expected to need.
const MIN_WORKSPACE_BYTES: usize = 256 << 20;
/// The most input sizes a model remembers. The one not run for the longest
/// time makes room for a new one.
const MAX_INPUT_SIZES: usize = 256;

/// The working memory of a model that has not run yet, from the bytes of its
/// file. The engine plans the same bytes for a pack that reports none
/// (`estimated_model_memory` in kapsl-engine-core), so a load that reports
/// this row is admitted exactly as one that does not.
pub(crate) fn workspace_estimate(model_bytes: usize) -> usize {
    (model_bytes / 4).max(MIN_WORKSPACE_BYTES)
}

/// A report row for working memory the engine's device allocator hands out.
pub(crate) fn workspace_row(
    allocation_id: impl Into<String>,
    device_id: usize,
    bytes: usize,
) -> MemoryAllocation {
    MemoryAllocation {
        allocation_id: allocation_id.into(),
        domain: MemoryDomain::Cuda { device_id },
        class: MemoryAllocationClass::TransientWorkspace,
        source: MemoryAllocationSource::RuntimeManaged,
        bytes,
    }
}

/// The size of the tensors a request gives ONNX Runtime: the position and the
/// shape of each model input. An input of one element, such as the length the
/// audio preprocessor derives, says nothing about the size.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct InputSize(Vec<(usize, Vec<i64>)>);

impl InputSize {
    /// The size of a request whose primary tensor reaches ONNX Runtime as
    /// `primary_shape`. `inputs` are its tensors, the primary one first.
    pub(crate) fn of(
        model_inputs: &[String],
        primary_shape: &[i64],
        inputs: &[BorrowedTensor<'_>],
    ) -> Self {
        let mut size = vec![(0, primary_shape.to_vec())];
        for (position, name) in model_inputs.iter().enumerate().skip(1) {
            let named = inputs.iter().skip(1).find(|input| input.name == name);
            if let Some(input) = named.filter(|input| input.shape.iter().any(|length| *length > 1))
            {
                size.push((position, input.shape.to_vec()));
            }
        }
        Self(size)
    }

    /// How many times the memory of `known` this size may need: in proportion
    /// to the batch, and squared for every other dimension that is larger. A
    /// smaller one does not lower it, because memory need not fall with the
    /// square. `None` when the two sizes do not have the same inputs and ranks.
    fn growth_from(&self, known: &Self) -> Option<f64> {
        if self.0.len() != known.0.len() {
            return None;
        }
        let mut growth = 0.0_f64;
        for ((position, shape), (known_position, known_shape)) in self.0.iter().zip(&known.0) {
            if position != known_position || shape.len() != known_shape.len() {
                return None;
            }
            let of_input = shape
                .iter()
                .zip(known_shape)
                .enumerate()
                .map(|(dimension, (length, known))| {
                    let ratio = (*length).max(1) as f64 / (*known).max(1) as f64;
                    if dimension == 0 {
                        ratio
                    } else {
                        ratio.max(1.0).powi(2)
                    }
                })
                .product::<f64>();
            // The inputs of a request grow together: an attention mask has the
            // shape of its tokens. Multiplying them would count that twice.
            growth = growth.max(of_input);
        }
        Some(growth)
    }
}

/// What the runs of one input size held.
#[derive(Default)]
struct Seen {
    peak: usize,
    /// The sessions that ran the size once, until one runs it again.
    ran_once: Vec<usize>,
    measured: bool,
    last_run: u64,
}

impl Seen {
    /// The bytes to expect of the next run. A first run holds less than the
    /// ones after it, up to 1.58 times less where it was measured.
    fn expected(&self) -> usize {
        if self.measured {
            self.peak
        } else {
            self.peak.saturating_mul(2)
        }
    }
}

#[derive(Default)]
struct Sizes {
    seen: HashMap<InputSize, Seen>,
    runs: u64,
}

/// The working memory of a loaded model's runs.
#[derive(Default)]
pub(crate) struct WorkspacePeaks {
    sizes: Mutex<Sizes>,
}

impl WorkspacePeaks {
    /// The peaks of a model whose package turns elastic memory on
    /// (`metadata.serving.kv.live_resize`), and `None` for any other.
    ///
    /// Without them a request plans no device memory. An engine that does not
    /// know these rows would hold every request to them, estimates included,
    /// and refuse requests that run today. TensorRT stays on the engine's fixed
    /// pool: a refused allocation does not end only its run there.
    pub(crate) fn of_model(profile: ProviderProfile, manifest: &Manifest) -> Option<Self> {
        (profile == ProviderProfile::Cuda12 && turns_elastic_memory_on(manifest))
            .then(Self::default)
    }

    /// Note that a run on `session` ended well and held up to `peak` bytes.
    pub(crate) fn record(&self, size: InputSize, session: usize, peak: usize) {
        let mut sizes = self.lock();
        sizes.runs += 1;
        let run = sizes.runs;
        if !sizes.seen.contains_key(&size) && sizes.seen.len() >= MAX_INPUT_SIZES {
            let oldest = sizes
                .seen
                .iter()
                .min_by_key(|(_, seen)| seen.last_run)
                .map(|(size, _)| size.clone());
            if let Some(oldest) = oldest {
                sizes.seen.remove(&oldest);
            }
        }
        let seen = sizes.seen.entry(size).or_default();
        seen.last_run = run;
        seen.peak = seen.peak.max(peak);
        if seen.measured {
            return;
        }
        if seen.ran_once.contains(&session) {
            seen.measured = true;
            seen.ran_once = Vec::new();
        } else {
            seen.ran_once.push(session);
        }
    }

    /// The row of a request of `size`, for a model whose file has
    /// `model_bytes`: what its run is expected to hold, and an eighth more for
    /// the gaps between allocations.
    pub(crate) fn request_row(
        &self,
        size: &InputSize,
        device_id: usize,
        model_bytes: usize,
    ) -> MemoryAllocation {
        let sizes = self.lock();
        let (allocation_id, bytes) = match sizes.seen.get(size) {
            Some(seen) if seen.measured => (MEASURED_WORKSPACE, seen.expected()),
            Some(seen) => (ESTIMATED_WORKSPACE, seen.expected()),
            None => {
                let from_known = sizes
                    .seen
                    .iter()
                    .filter_map(|(known, seen)| {
                        let growth = size.growth_from(known)?;
                        // A float beyond the range of usize becomes its maximum.
                        Some((seen.expected() as f64 * growth).ceil() as usize)
                    })
                    .min();
                (
                    ESTIMATED_WORKSPACE,
                    from_known.unwrap_or_else(|| workspace_estimate(model_bytes)),
                )
            }
        };
        let bytes = bytes.saturating_add(bytes.div_ceil(8));
        workspace_row(allocation_id, device_id, bytes)
    }

    /// Forget every size: the sessions they were measured on are gone.
    pub(crate) fn clear(&self) {
        *self.lock() = Sizes::default();
    }

    fn lock(&self) -> MutexGuard<'_, Sizes> {
        self.sizes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Whether the package sets `metadata.serving.kv.live_resize`, to `true` or to
/// an object that does not say `enabled: false`. The engine checks the value.
fn turns_elastic_memory_on(manifest: &Manifest) -> bool {
    let live_resize = manifest
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get("serving"))
        .and_then(|serving| serving.get("kv"))
        .and_then(|kv| kv.get("live_resize"));
    match live_resize {
        Some(serde_yaml::Value::Bool(on)) => *on,
        Some(settings @ serde_yaml::Value::Mapping(_)) => settings
            .get("enabled")
            .and_then(serde_yaml::Value::as_bool)
            .unwrap_or(true),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::InputPreprocessor;
    use kapsl_backend_abi::{KAPSL_DTYPE_F32, KAPSL_DTYPE_I64, KAPSL_DTYPE_U8};

    const MIB: usize = 1 << 20;
    const DEVICE: usize = 3;
    const MODEL_BYTES: usize = 100 * MIB;

    fn manifest(metadata: serde_json::Value) -> Manifest {
        serde_json::from_value(serde_json::json!({
            "project_name": "peaks-test", "framework": "onnx", "version": "1",
            "created_at": "2026-12-26", "model_file": "model.onnx",
            "format": "onnx", "model_type": "opaque", "task": "forward",
            "metadata": metadata
        }))
        .unwrap()
    }

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(ToString::to_string).collect()
    }

    /// The size of a request with one tensor of `shape`.
    fn size(shape: &[i64]) -> InputSize {
        InputSize::of(&names(&["input"]), shape, &[])
    }

    /// `size` ran twice on one session and held `peak` bytes.
    fn measure(peaks: &WorkspacePeaks, size: &InputSize, peak: usize) {
        peaks.record(size.clone(), 1, peak);
        peaks.record(size.clone(), 1, peak);
    }

    fn planned(peaks: &WorkspacePeaks, size: &InputSize) -> (String, usize) {
        let row = peaks.request_row(size, DEVICE, MODEL_BYTES);
        assert_eq!(row.domain, MemoryDomain::Cuda { device_id: DEVICE });
        assert_eq!(row.class, MemoryAllocationClass::TransientWorkspace);
        assert_eq!(row.source, MemoryAllocationSource::RuntimeManaged);
        (row.allocation_id, row.bytes)
    }

    fn measured(bytes: usize) -> (String, usize) {
        (MEASURED_WORKSPACE.to_string(), bytes)
    }

    fn estimated(bytes: usize) -> (String, usize) {
        (ESTIMATED_WORKSPACE.to_string(), bytes)
    }

    #[test]
    fn a_model_that_never_ran_is_expected_to_need_a_quarter_of_its_file() {
        assert_eq!(workspace_estimate(0), 256 * MIB);
        assert_eq!(workspace_estimate(1024 * MIB), 256 * MIB);
        assert_eq!(workspace_estimate(4096 * MIB), 1024 * MIB);
        let peaks = WorkspacePeaks::default();
        assert_eq!(planned(&peaks, &size(&[1, 128])), estimated(288 * MIB));
    }

    #[test]
    fn a_size_is_measured_once_a_session_ran_it_twice() {
        let peaks = WorkspacePeaks::default();
        let size = size(&[8, 128]);
        peaks.record(size.clone(), 1, 800);
        assert_eq!(planned(&peaks, &size), estimated(1800), "twice, and 1/8");
        // The first run of another session is not a second run.
        peaks.record(size.clone(), 2, 800);
        assert_eq!(planned(&peaks, &size), estimated(1800));
        peaks.record(size.clone(), 1, 1200);
        assert_eq!(planned(&peaks, &size), measured(1350));
        // The highest peak stays, also after a session's lower first run.
        peaks.record(size.clone(), 3, 800);
        assert_eq!(planned(&peaks, &size), measured(1350));
        peaks.record(size.clone(), 3, 1600);
        assert_eq!(planned(&peaks, &size), measured(1800));

        peaks.clear();
        assert_eq!(planned(&peaks, &size), estimated(288 * MIB));
    }

    #[test]
    fn a_new_size_is_estimated_from_the_closest_known_one() {
        let peaks = WorkspacePeaks::default();
        measure(&peaks, &size(&[8, 128]), 8000);
        // In proportion to the batch, up and down.
        assert_eq!(planned(&peaks, &size(&[16, 128])), estimated(18_000));
        assert_eq!(planned(&peaks, &size(&[1, 128])), estimated(1125));
        // Squared for another dimension that is larger, never less for a
        // smaller one.
        assert_eq!(planned(&peaks, &size(&[8, 256])), estimated(36_000));
        assert_eq!(planned(&peaks, &size(&[8, 64])), estimated(9000));
        // The smallest estimate counts: 16 times from the first size, and
        // twice from this one.
        measure(&peaks, &size(&[4, 512]), 10_000);
        assert_eq!(planned(&peaks, &size(&[8, 512])), estimated(22_500));
        // Nothing is known about another rank.
        assert_eq!(planned(&peaks, &size(&[8, 128, 2])), estimated(288 * MIB));
    }

    #[test]
    fn a_size_that_ran_once_counts_twice_in_an_estimate_too() {
        let peaks = WorkspacePeaks::default();
        peaks.record(size(&[1, 128]), 1, 800);
        assert_eq!(planned(&peaks, &size(&[2, 128])), estimated(3600));
    }

    #[test]
    fn estimates_cover_the_peaks_measured_on_the_cpu() {
        // MiB of the second run, ONNX Runtime 1.23.2 (2026-12-17).
        let models: [&[(&[i64], f64)]; 3] = [
            &[
                (&[1, 128], 3.2),
                (&[1, 512], 31.3),
                (&[8, 128], 25.7),
                (&[32, 128], 102.2),
            ],
            &[(&[1, 512], 29.3), (&[8, 512], 234.8)],
            &[(&[1, 3, 224, 224], 12.4), (&[8, 3, 224, 224], 92.8)],
        ];
        let bytes = |mib: f64| (mib * MIB as f64) as usize;
        for model in models {
            for (known, known_peak) in model {
                let peaks = WorkspacePeaks::default();
                measure(&peaks, &size(known), bytes(*known_peak));
                for (other, peak) in model {
                    let (_, planned) = planned(&peaks, &size(other));
                    assert!(
                        planned >= bytes(*peak),
                        "{other:?} from {known:?}: {planned} bytes for {peak} MiB"
                    );
                }
            }
        }
    }

    #[test]
    fn an_estimate_beyond_the_address_space_is_the_largest_number() {
        let peaks = WorkspacePeaks::default();
        measure(&peaks, &size(&[1, 1]), usize::MAX / 4);
        assert_eq!(
            planned(&peaks, &size(&[i64::MAX, i64::MAX])),
            estimated(usize::MAX)
        );
    }

    #[test]
    fn the_size_not_run_for_the_longest_time_is_forgotten() {
        let peaks = WorkspacePeaks::default();
        let sizes = (0..=MAX_INPUT_SIZES as i64)
            .map(|length| size(&[1, length + 1]))
            .collect::<Vec<_>>();
        for size in &sizes[..MAX_INPUT_SIZES] {
            measure(&peaks, size, 800);
        }
        // The first size runs again, so the second is the oldest.
        peaks.record(sizes[0].clone(), 1, 800);
        measure(&peaks, &sizes[MAX_INPUT_SIZES], 800);
        assert_eq!(peaks.lock().seen.len(), MAX_INPUT_SIZES);
        assert_eq!(planned(&peaks, &sizes[0]), measured(900));
        assert_eq!(planned(&peaks, &sizes[1]).0, ESTIMATED_WORKSPACE);
        assert_eq!(planned(&peaks, &sizes[MAX_INPUT_SIZES]), measured(900));
    }

    #[test]
    fn only_inputs_the_model_declares_make_up_its_size() {
        let tensor = |name, shape| BorrowedTensor {
            name,
            dtype: KAPSL_DTYPE_I64,
            shape,
            data: &[],
        };
        let model = names(&["input_ids", "attention_mask", "length"]);
        let request = [
            tensor("input", &[2, 16]),
            tensor("length", &[1]),
            tensor("undeclared", &[7, 7]),
            tensor("attention_mask", &[2, 16]),
        ];
        let size = InputSize::of(&model, &[2, 16], &request);
        assert_eq!(size.0, [(0, vec![2, 16]), (1, vec![2, 16])]);

        // Tokens and mask grow together, and that counts once.
        let peaks = WorkspacePeaks::default();
        measure(&peaks, &size, 800);
        let longer = [
            tensor("input", &[2, 32]),
            tensor("attention_mask", &[2, 32]),
        ];
        let longer = InputSize::of(&model, &[2, 32], &longer);
        assert_eq!(planned(&peaks, &longer), estimated(3600));
        // Without the mask it is another kind of request.
        let without_mask = InputSize::of(&model, &[2, 16], &request[..1]);
        assert_eq!(planned(&peaks, &without_mask), estimated(288 * MIB));
    }

    /// The size planned from the tensors of a request is the size of the
    /// tensors the run gets.
    fn planned_and_prepared_sizes(
        metadata: serde_json::Value,
        model_inputs: &[&str],
        inputs: &[BorrowedTensor<'_>],
    ) -> InputSize {
        let preprocessor = InputPreprocessor::from_manifest(&manifest(metadata)).unwrap();
        let model_inputs = names(model_inputs);
        let primary_shape = preprocessor.planned_primary_shape(inputs).unwrap();
        let planned = InputSize::of(&model_inputs, &primary_shape, inputs);

        let prepared = preprocessor.prepare(inputs).unwrap().unwrap();
        let views = prepared.views(inputs);
        assert_eq!(
            InputSize::of(&model_inputs, views[0].shape, &views),
            planned
        );
        planned
    }

    #[test]
    fn an_image_is_as_large_as_the_tensor_made_from_it() {
        let png = |width, height| {
            let mut encoded = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(image::RgbImage::new(width, height))
                .write_to(&mut encoded, image::ImageFormat::Png)
                .unwrap();
            encoded.into_inner()
        };
        for encoded in [png(40, 20), png(8, 8)] {
            let shape = [encoded.len() as i64];
            let size = planned_and_prepared_sizes(
                serde_json::json!({"preprocess": {"kind": "vision", "width": 16, "height": 8}}),
                &["input"],
                &[BorrowedTensor {
                    name: "input",
                    dtype: KAPSL_DTYPE_U8,
                    shape: &shape,
                    data: &encoded,
                }],
            );
            assert_eq!(size.0, [(0, vec![1, 3, 8, 16])]);
        }
    }

    #[test]
    fn audio_is_as_large_as_the_features_made_from_it() {
        let samples = [0.0_f32, 0.5, -0.5, 0.25, -0.25, 0.0]
            .iter()
            .flat_map(|sample| sample.to_ne_bytes())
            .collect::<Vec<_>>();
        // The model takes the number of frames too, which the pack derives.
        let size = planned_and_prepared_sizes(
            serde_json::json!({"preprocess": {
                "kind": "audio", "sample_rate": 16000, "n_fft": 4, "hop_length": 2,
                "n_mels": 2, "f_min": 0.0, "f_max": 8000.0, "log": "none",
                "center": false, "layout": "time_mel", "length_input": "length"
            }}),
            &["input", "length"],
            &[BorrowedTensor {
                name: "input",
                dtype: KAPSL_DTYPE_F32,
                shape: &[6],
                data: &samples,
            }],
        );
        assert_eq!(size.0, [(0, vec![1, 2, 2])]);
    }

    #[test]
    fn only_a_cuda_model_with_elastic_memory_on_has_peaks() {
        let with = |live_resize: serde_json::Value| {
            manifest(serde_json::json!({"serving": {"kv": {"live_resize": live_resize}}}))
        };
        let on = [
            with(serde_json::json!(true)),
            with(serde_json::json!({})),
            with(serde_json::json!({"shrink_idle_seconds": 5})),
            with(serde_json::json!({"enabled": true})),
        ];
        let off = [
            manifest(serde_json::Value::Null),
            manifest(serde_json::json!({"serving": {"backend": "onnx"}})),
            with(serde_json::Value::Null),
            with(serde_json::json!(false)),
            with(serde_json::json!({"enabled": false})),
        ];
        for profile in ProviderProfile::ALL {
            for manifest in &on {
                assert_eq!(
                    WorkspacePeaks::of_model(profile, manifest).is_some(),
                    profile == ProviderProfile::Cuda12,
                    "{profile:?}"
                );
            }
            for manifest in &off {
                assert!(WorkspacePeaks::of_model(profile, manifest).is_none());
            }
        }
    }
}
