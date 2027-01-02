//! Manifest-selected ONNX task postprocessing.
//!
//! The generic engine host deliberately does not know ORT task semantics. This
//! module keeps embedding pooling, classification softmax, YOLO decoding/NMS,
//! and greedy CTC decoding (with the package's vocabulary, when it has one) on
//! the integration side of the ABI.

use crate::preprocess::ImagePlacement;
use crate::tensor::{BorrowedTensor, OwnedTensor};
use crate::{backend_error, invalid_argument, FfiResult};
use kapsl_backend_abi::{KAPSL_DTYPE_F32, KAPSL_DTYPE_I32, KAPSL_DTYPE_I64, KAPSL_DTYPE_UTF8};
use kapsl_core::loader::Manifest;
use kapsl_core::ModelContract;
use kapsl_engine_api::EngineModelInfo;
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, RwLock};

/// Largest vocabulary file a transcription package may ship.
const MAX_VOCABULARY_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug)]
pub(crate) enum TaskProcessor {
    Generate,
    Forward,
    Embed { normalize: bool },
    Classify { apply_softmax: bool },
    Detect(DetectConfig),
    Transcribe(Transcriber),
}

impl TaskProcessor {
    pub(crate) fn from_manifest(manifest: &Manifest) -> FfiResult<Self> {
        let contract = ModelContract::from_manifest(manifest);
        check_contract(&contract, &manifest.model_file)
            .map_err(|error| invalid_argument(format!("invalid model contract: {error}")))?;
        match contract.task.as_str() {
            "forward" => Ok(Self::Forward),
            "embed" => Ok(Self::Embed {
                normalize: metadata_bool(manifest, "embed", "normalize", true),
            }),
            "classify" => Ok(Self::Classify {
                apply_softmax: metadata_bool(manifest, "classify", "apply_softmax", true),
            }),
            "detect" => {
                let value = metadata_section(manifest, "detect").ok_or_else(|| {
                    invalid_argument(
                        "ONNX detect task requires a metadata.detect configuration block",
                    )
                })?;
                let config: DetectConfig =
                    yaml_serde::from_value(value.clone()).map_err(|error| {
                        invalid_argument(format!("decode metadata.detect configuration: {error}"))
                    })?;
                config.validate()?;
                Ok(Self::Detect(config))
            }
            "transcribe" => {
                let config = metadata_section(manifest, "transcribe")
                    .map(|value| yaml_serde::from_value(value.clone()))
                    .transpose()
                    .map_err(|error| {
                        invalid_argument(format!(
                            "decode metadata.transcribe configuration: {error}"
                        ))
                    })?
                    .unwrap_or_default();
                Ok(Self::Transcribe(Transcriber::new(
                    config,
                    &manifest.model_file,
                )?))
            }
            "generate" => Ok(Self::Generate),
            other => Err(invalid_argument(format!(
                "ORT adapter cannot execute task `{other}`"
            ))),
        }
    }

    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Generate => "generate",
            Self::Forward => "forward",
            Self::Embed { .. } => "embed",
            Self::Classify { .. } => "classify",
            Self::Detect(_) => "detect",
            Self::Transcribe(_) => "transcribe",
        }
    }

    /// Turn one raw model output into the task result.
    ///
    /// `inputs` are the tensors ONNX Runtime consumed for the request. `image`
    /// is how the request's image was fitted into the model input; it is
    /// present only when the manifest selects vision preprocessing.
    pub(crate) fn postprocess(
        &self,
        output: OwnedTensor,
        inputs: &[BorrowedTensor<'_>],
        image: Option<&ImagePlacement>,
    ) -> FfiResult<OwnedTensor> {
        match self {
            Self::Generate => Err(backend_error(
                "ONNX generation cannot use the stateless postprocessor",
            )),
            Self::Forward => Ok(output),
            Self::Embed { normalize } => embed(output, inputs, *normalize),
            Self::Classify { apply_softmax } => classify(output, *apply_softmax),
            Self::Detect(config) => detect(output, config, image),
            Self::Transcribe(transcriber) => transcriber.transcribe(output),
        }
    }

    pub(crate) fn postprocess_batch(
        &self,
        outputs: Vec<OwnedTensor>,
        inputs: &[Vec<BorrowedTensor<'_>>],
        images: &[Option<ImagePlacement>],
    ) -> FfiResult<Vec<OwnedTensor>> {
        if outputs.len() != inputs.len() || images.len() != inputs.len() {
            return Err(backend_error(format!(
                "{} batch result length mismatch: expected {}, got {} outputs and {} image placements",
                self.label(),
                inputs.len(),
                outputs.len(),
                images.len()
            )));
        }
        outputs
            .into_iter()
            .zip(inputs)
            .zip(images)
            .map(|((output, request_inputs), image)| {
                self.postprocess(output, request_inputs, image.as_ref())
            })
            .collect()
    }

    pub(crate) fn adjust_model_info(&self, info: &mut EngineModelInfo) {
        match self {
            Self::Generate => {
                info.input_names = vec!["input".to_string()];
                info.output_names = vec!["token".to_string()];
                info.input_shapes = vec![vec![-1, -1]];
                info.output_shapes = vec![vec![-1, -1]];
                info.input_dtypes = vec!["string".to_string()];
                info.output_dtypes = vec!["string".to_string()];
            }
            Self::Forward => {}
            Self::Embed { .. } => {
                info.output_names = vec!["embedding".to_string()];
                if let Some(shape) = info.output_shapes.first() {
                    info.output_shapes = vec![match shape.as_slice() {
                        [batch, dim] => vec![*batch, *dim],
                        [batch, _, dim] => vec![*batch, *dim],
                        _ => vec![-1, -1],
                    }];
                }
                info.output_dtypes = vec!["float32".to_string()];
            }
            Self::Classify { .. } => {
                info.output_names = vec!["probabilities".to_string()];
                if let Some(shape) = info.output_shapes.first() {
                    if let [classes] = shape.as_slice() {
                        info.output_shapes = vec![vec![1, *classes]];
                    }
                }
                info.output_dtypes = vec!["float32".to_string()];
            }
            Self::Detect(config) => {
                info.output_names = vec!["detections".to_string()];
                if config.output_format == OutputFormat::Json {
                    info.output_shapes = vec![vec![-1]];
                    info.output_dtypes = vec!["string".to_string()];
                } else {
                    info.output_shapes = vec![vec![-1, 6]];
                    info.output_dtypes = vec!["float32".to_string()];
                }
            }
            Self::Transcribe(transcriber) if transcriber.returns_text() => {
                info.output_names = vec!["text".to_string()];
                info.output_shapes = vec![vec![-1]];
                info.output_dtypes = vec!["string".to_string()];
            }
            Self::Transcribe(_) => {
                info.output_names = vec!["tokens".to_string()];
                info.output_shapes = vec![vec![-1]];
                info.output_dtypes = vec!["int32".to_string()];
            }
        }
    }

    pub(crate) const fn is_generation(&self) -> bool {
        matches!(self, Self::Generate)
    }

    /// Read the package files the task needs, once the model at `model_path`
    /// is loaded.
    pub(crate) fn load_assets(&self, model_path: &Path) -> FfiResult<()> {
        match self {
            Self::Transcribe(transcriber) => transcriber.load(model_path),
            _ => Ok(()),
        }
    }
}

/// Check that the package holds an ONNX graph and that its task is one this
/// adapter runs for its model type.
fn check_contract(contract: &ModelContract, model_file: &str) -> Result<(), String> {
    let is_onnx = |name: &str| name.eq_ignore_ascii_case("onnx");
    if !is_onnx(&contract.format) {
        return Err(format!(
            "format `{}` is not ONNX, the one format of this pack",
            contract.format
        ));
    }
    let extension = Path::new(model_file).extension();
    if !extension
        .and_then(|name| name.to_str())
        .is_some_and(is_onnx)
    {
        return Err(format!("model_file `{model_file}` is not an `.onnx` file"));
    }
    let tasks: &[&str] = match contract.model_type.as_str() {
        "causal-lm" => &["generate", "embed", "forward"],
        "embedding" => &["embed"],
        "seq-classifier" => &["classify"],
        "detector" => &["detect"],
        "asr" => &["transcribe"],
        "seq2seq" => &["generate", "forward"],
        "opaque" => &["forward"],
        other => return Err(format!("unknown model_type `{other}`")),
    };
    if !tasks.contains(&contract.task.as_str()) {
        return Err(format!(
            "task `{}` is not valid for model_type `{}`; expected one of {tasks:?}",
            contract.task, contract.model_type
        ));
    }
    Ok(())
}

fn metadata_section<'a>(manifest: &'a Manifest, section: &str) -> Option<&'a yaml_serde::Value> {
    manifest.metadata.as_ref()?.get(section)
}

fn metadata_bool(manifest: &Manifest, section: &str, key: &str, default: bool) -> bool {
    metadata_section(manifest, section)
        .and_then(|value| value.get(key))
        .and_then(yaml_serde::Value::as_bool)
        .unwrap_or(default)
}

fn embed(
    output: OwnedTensor,
    inputs: &[BorrowedTensor<'_>],
    normalize: bool,
) -> FfiResult<OwnedTensor> {
    let values = f32_values(&output, "embedding")?;
    match output.shape.as_slice() {
        [batch, dim] => {
            let batch = dimension(*batch, "embedding batch")?;
            let dim = dimension(*dim, "embedding width")?;
            require_nonzero(batch, "embedding batch")?;
            require_nonzero(dim, "embedding width")?;
            require_elements(values.len(), &[batch, dim], "embedding")?;
            let mut pooled = values;
            if normalize {
                l2_normalize_rows(&mut pooled, batch, dim);
            }
            Ok(f32_tensor(
                "embedding",
                vec![batch as i64, dim as i64],
                pooled,
            ))
        }
        [batch, sequence, dim] => {
            let batch = dimension(*batch, "embedding batch")?;
            let sequence = dimension(*sequence, "embedding sequence")?;
            let dim = dimension(*dim, "embedding width")?;
            require_nonzero(batch, "embedding batch")?;
            require_nonzero(sequence, "embedding sequence")?;
            require_nonzero(dim, "embedding width")?;
            require_elements(values.len(), &[batch, sequence, dim], "embedding")?;
            let mask = attention_mask(inputs, batch, sequence);
            let mut pooled = masked_mean_pool(&values, batch, sequence, dim, &mask);
            if normalize {
                l2_normalize_rows(&mut pooled, batch, dim);
            }
            Ok(f32_tensor(
                "embedding",
                vec![batch as i64, dim as i64],
                pooled,
            ))
        }
        shape => Err(backend_error(format!(
            "embedding expects [batch, dim] or [batch, sequence, dim], got {shape:?}"
        ))),
    }
}

fn masked_mean_pool(
    hidden: &[f32],
    batch: usize,
    sequence: usize,
    dim: usize,
    mask: &[f32],
) -> Vec<f32> {
    let mut pooled = vec![0.0; batch.saturating_mul(dim)];
    for batch_index in 0..batch {
        let mut denominator = 0.0_f32;
        for sequence_index in 0..sequence {
            let weight = mask
                .get(batch_index * sequence + sequence_index)
                .copied()
                .unwrap_or(1.0);
            if weight == 0.0 {
                continue;
            }
            denominator += weight;
            let hidden_offset = (batch_index * sequence + sequence_index) * dim;
            let output_offset = batch_index * dim;
            for column in 0..dim {
                pooled[output_offset + column] += weight * hidden[hidden_offset + column];
            }
        }
        let denominator = denominator.max(1e-9);
        let output_offset = batch_index * dim;
        for column in 0..dim {
            pooled[output_offset + column] /= denominator;
        }
    }
    pooled
}

fn l2_normalize_rows(values: &mut [f32], rows: usize, columns: usize) {
    for row in values.chunks_exact_mut(columns).take(rows) {
        let norm = row
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt()
            .max(1e-12);
        for value in row {
            *value /= norm;
        }
    }
}

/// Pooling weights for one request. As in embedded ORT, the first additional
/// input whose name mentions `attention_mask` *and* whose element count is
/// `batch * sequence` wins; a missing or wrong-sized mask means a plain mean.
fn attention_mask(inputs: &[BorrowedTensor<'_>], batch: usize, sequence: usize) -> Vec<f32> {
    let expected = batch.saturating_mul(sequence);
    for mask in inputs
        .iter()
        .skip(1)
        .filter(|input| input.name.contains("attention_mask"))
    {
        let values: Vec<f32> = match mask.dtype {
            KAPSL_DTYPE_F32 => parse_f32(mask.data),
            KAPSL_DTYPE_I64 => mask
                .data
                .chunks_exact(8)
                .map(|bytes| i64::from_ne_bytes(bytes.try_into().expect("eight bytes")) as f32)
                .collect(),
            KAPSL_DTYPE_I32 => mask
                .data
                .chunks_exact(4)
                .map(|bytes| i32::from_ne_bytes(bytes.try_into().expect("four bytes")) as f32)
                .collect(),
            _ => Vec::new(),
        };
        if values.len() == expected {
            return values;
        }
    }
    vec![1.0; expected]
}

fn classify(output: OwnedTensor, apply_softmax: bool) -> FfiResult<OwnedTensor> {
    let mut values = f32_values(&output, "classification")?;
    let (batch, classes, shape) = match output.shape.as_slice() {
        [classes] => {
            let classes = dimension(*classes, "classification classes")?;
            (1, classes, vec![1, classes as i64])
        }
        [batch, classes] => {
            let batch = dimension(*batch, "classification batch")?;
            let classes = dimension(*classes, "classification classes")?;
            (batch, classes, output.shape.clone())
        }
        shape => {
            return Err(backend_error(format!(
                "classification expects [classes] or [batch, classes], got {shape:?}"
            )))
        }
    };
    if classes == 0 {
        return Err(backend_error("classification output has zero classes"));
    }
    require_elements(values.len(), &[batch, classes], "classification")?;
    if apply_softmax {
        softmax_rows(&mut values, classes);
    }
    Ok(f32_tensor("probabilities", shape, values))
}

fn softmax_rows(values: &mut [f32], classes: usize) {
    for row in values.chunks_exact_mut(classes) {
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        for value in row.iter_mut() {
            *value = (*value - maximum).exp();
            sum += *value;
        }
        let sum = sum.max(1e-12);
        for value in row {
            *value /= sum;
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum BoxFormat {
    #[default]
    Xywh,
    Xyxy,
}

fn default_score_threshold() -> f32 {
    0.25
}

fn default_iou_threshold() -> f32 {
    0.45
}

fn default_max_detections() -> usize {
    300
}

fn default_objectness() -> bool {
    true
}

/// Coordinate space of reported boxes when the manifest selects vision
/// preprocessing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Coordinates {
    /// Pixels of the original image sent by the client (resize/pad undone).
    #[default]
    Original,
    /// Pixels of the model input tensor (after resize and letterbox pad).
    Model,
}

/// Wire format of the detection result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum OutputFormat {
    /// `[N, 6]` float32 rows `[x1, y1, x2, y2, score, class_id]`.
    #[default]
    Tensor,
    /// UTF-8 JSON array of objects that include the class label.
    Json,
}

/// Parsed `metadata.detect` block. Unknown keys are rejected at load time so a
/// typo cannot silently change behavior.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DetectConfig {
    num_classes: usize,
    #[serde(default = "default_score_threshold")]
    score_threshold: f32,
    #[serde(default = "default_iou_threshold")]
    iou_threshold: f32,
    #[serde(default = "default_max_detections")]
    max_detections: usize,
    #[serde(default)]
    box_format: BoxFormat,
    #[serde(default = "default_objectness")]
    objectness: bool,
    #[serde(default)]
    transposed: bool,
    #[serde(default)]
    class_agnostic: bool,
    /// Class names indexed by class id. When set, its length must equal
    /// `num_classes`. Used in the output only when `output_format` is `json`.
    #[serde(default)]
    labels: Option<Vec<String>>,
    /// Box coordinate space when vision preprocessing is configured.
    #[serde(default)]
    coordinates: Coordinates,
    /// Result encoding: `tensor` (default) or `json`.
    #[serde(default)]
    output_format: OutputFormat,
}

impl DetectConfig {
    fn validate(&self) -> FfiResult<()> {
        if self.num_classes == 0 {
            return Err(invalid_argument("detect num_classes must be non-zero"));
        }
        if let Some(labels) = &self.labels {
            if labels.len() != self.num_classes {
                return Err(invalid_argument(format!(
                    "detect labels has {} entries but num_classes is {}",
                    labels.len(),
                    self.num_classes
                )));
            }
        }
        if self.output_format == OutputFormat::Json && self.labels.is_none() {
            return Err(invalid_argument(
                "detect output_format `json` requires `labels` (the JSON carries class names)",
            ));
        }
        if !self.score_threshold.is_finite()
            || !self.iou_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.iou_threshold)
        {
            return Err(invalid_argument(
                "detect thresholds must be finite and iou_threshold must be within 0..=1",
            ));
        }
        if self.max_detections == 0 {
            return Err(invalid_argument("detect max_detections must be non-zero"));
        }
        Ok(())
    }

    fn channels(&self) -> usize {
        4 + usize::from(self.objectness) + self.num_classes
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
    class: usize,
}

/// Decode, place and encode one request's detections.
///
/// With vision preprocessing (`image` is present) boxes are reported in the
/// original image's pixel coordinates, undoing the resize, scale and letterbox
/// pad, and clipped to the image; `coordinates: model` keeps them in the
/// model-input pixel space, clipped to the input. Without it (tensor-in) boxes
/// stay in model-input space and unclipped, since the image size is unknown.
fn detect(
    output: OwnedTensor,
    config: &DetectConfig,
    image: Option<&ImagePlacement>,
) -> FfiResult<OwnedTensor> {
    let mut detections = decode_detections(&output, config)?;
    if let Some(image) = image {
        detections = place_boxes(detections, image, config.coordinates);
    }
    encode_detections(&detections, config)
}

/// Move boxes into the reported coordinate space and clip them to it. Boxes
/// left with no area after clipping (entirely in the letterbox padding or
/// outside the image) are dropped.
fn place_boxes(
    detections: Vec<Candidate>,
    image: &ImagePlacement,
    coordinates: Coordinates,
) -> Vec<Candidate> {
    let (bound_width, bound_height) = match coordinates {
        Coordinates::Original => image.source_size(),
        Coordinates::Model => image.model_size(),
    };
    detections
        .into_iter()
        .filter_map(|mut detection| {
            if coordinates == Coordinates::Original {
                (detection.x1, detection.y1) = image.to_source(detection.x1, detection.y1);
                (detection.x2, detection.y2) = image.to_source(detection.x2, detection.y2);
            }
            detection.x1 = detection.x1.clamp(0.0, bound_width);
            detection.x2 = detection.x2.clamp(0.0, bound_width);
            detection.y1 = detection.y1.clamp(0.0, bound_height);
            detection.y2 = detection.y2.clamp(0.0, bound_height);
            (detection.x2 > detection.x1 && detection.y2 > detection.y1).then_some(detection)
        })
        .collect()
}

#[derive(Serialize)]
struct DetectionJson<'a> {
    #[serde(rename = "box")]
    bbox: [f32; 4],
    score: f32,
    class_id: usize,
    label: &'a str,
}

/// Encode detections as `[N, 6]` float32 rows (`tensor`) or as a labeled UTF-8
/// JSON array of shape `[byte_len]` (`json`), since a numeric tensor cannot
/// carry class names.
fn encode_detections(detections: &[Candidate], config: &DetectConfig) -> FfiResult<OwnedTensor> {
    if config.output_format == OutputFormat::Json {
        // validate() guarantees labels are present and cover every class id.
        let labels = config.labels.as_deref().unwrap_or_default();
        let rows = detections
            .iter()
            .map(|detection| {
                let label = labels.get(detection.class).ok_or_else(|| {
                    backend_error(format!(
                        "detection class {} has no configured label",
                        detection.class
                    ))
                })?;
                Ok(DetectionJson {
                    bbox: [detection.x1, detection.y1, detection.x2, detection.y2],
                    score: detection.score,
                    class_id: detection.class,
                    label,
                })
            })
            .collect::<FfiResult<Vec<_>>>()?;
        let data = serde_json::to_vec(&rows)
            .map_err(|error| backend_error(format!("encode detection JSON: {error}")))?;
        return Ok(OwnedTensor {
            name: "detections".to_string(),
            dtype: KAPSL_DTYPE_UTF8,
            shape: vec![data.len() as i64],
            data,
        });
    }
    let mut values = Vec::with_capacity(detections.len() * 6);
    for detection in detections {
        values.extend_from_slice(&[
            detection.x1,
            detection.y1,
            detection.x2,
            detection.y2,
            detection.score,
            detection.class as f32,
        ]);
    }
    Ok(f32_tensor(
        "detections",
        vec![detections.len() as i64, 6],
        values,
    ))
}

/// Decode a raw YOLO-style prediction tensor into post-NMS detections in
/// model-input space.
fn decode_detections(output: &OwnedTensor, config: &DetectConfig) -> FfiResult<Vec<Candidate>> {
    let values = f32_values(output, "detection")?;
    let (first, second) = match output.shape.as_slice() {
        [first, second] => (
            dimension(*first, "detection grid")?,
            dimension(*second, "detection grid")?,
        ),
        [1, first, second] => (
            dimension(*first, "detection grid")?,
            dimension(*second, "detection grid")?,
        ),
        shape => {
            return Err(backend_error(format!(
                "detection expects [anchors, channels] or [1, anchors, channels], got {shape:?}"
            )))
        }
    };
    let (anchors, channels) = if config.transposed {
        (second, first)
    } else {
        (first, second)
    };
    if channels != config.channels() {
        return Err(backend_error(format!(
            "detection output has {channels} channels, configuration requires {}",
            config.channels()
        )));
    }
    require_elements(values.len(), &[anchors, channels], "detection")?;
    let at = |anchor: usize, channel: usize| {
        values[if config.transposed {
            channel * anchors + anchor
        } else {
            anchor * channels + channel
        }]
    };
    let class_offset = 4 + usize::from(config.objectness);
    let mut candidates = Vec::new();
    for anchor in 0..anchors {
        let mut best_class = 0;
        let mut best_score = f32::NEG_INFINITY;
        for class in 0..config.num_classes {
            let score = at(anchor, class_offset + class);
            if score > best_score {
                best_score = score;
                best_class = class;
            }
        }
        let score = if config.objectness {
            at(anchor, 4) * best_score
        } else {
            best_score
        };
        if score < config.score_threshold {
            continue;
        }
        let (a, b, c, d) = (at(anchor, 0), at(anchor, 1), at(anchor, 2), at(anchor, 3));
        let (x1, y1, x2, y2) = match config.box_format {
            BoxFormat::Xywh => (a - c / 2.0, b - d / 2.0, a + c / 2.0, b + d / 2.0),
            BoxFormat::Xyxy => (a, b, c, d),
        };
        candidates.push(Candidate {
            x1,
            y1,
            x2,
            y2,
            score,
            class: best_class,
        });
    }
    let mut kept = non_max_suppression(candidates, config.iou_threshold, config.class_agnostic);
    kept.truncate(config.max_detections);
    Ok(kept)
}

fn non_max_suppression(
    mut candidates: Vec<Candidate>,
    iou_threshold: f32,
    class_agnostic: bool,
) -> Vec<Candidate> {
    candidates.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<Candidate> = Vec::new();
    'candidate: for candidate in candidates {
        for existing in &kept {
            if (class_agnostic || existing.class == candidate.class)
                && intersection_over_union(existing, &candidate) > iou_threshold
            {
                continue 'candidate;
            }
        }
        kept.push(candidate);
    }
    kept
}

fn intersection_over_union(left: &Candidate, right: &Candidate) -> f32 {
    let width = (left.x2.min(right.x2) - left.x1.max(right.x1)).max(0.0);
    let height = (left.y2.min(right.y2) - left.y1.max(right.y1)).max(0.0);
    let intersection = width * height;
    let left_area = (left.x2 - left.x1).max(0.0) * (left.y2 - left.y1).max(0.0);
    let right_area = (right.x2 - right.x1).max(0.0) * (right.y2 - right.y1).max(0.0);
    let union = left_area + right_area - intersection;
    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

fn default_collapse_repeats() -> bool {
    true
}

fn default_word_delimiter() -> String {
    "|".to_string()
}

#[derive(Debug, Deserialize)]
pub(crate) struct TranscribeConfig {
    #[serde(default)]
    blank_id: usize,
    #[serde(default = "default_collapse_repeats")]
    collapse_repeats: bool,
    /// Token strings by id. With it the result is text instead of token ids.
    #[serde(default)]
    vocabulary: Option<VocabularySource>,
    /// The token that separates words; it is written as a space.
    #[serde(default = "default_word_delimiter")]
    word_delimiter: String,
}

impl Default for TranscribeConfig {
    fn default() -> Self {
        Self {
            blank_id: 0,
            collapse_repeats: true,
            vocabulary: None,
            word_delimiter: default_word_delimiter(),
        }
    }
}

/// Where a transcription vocabulary comes from.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum VocabularySource {
    /// The tokens in id order, in the manifest itself.
    Inline(Vec<String>),
    /// A file in the package, relative to its root: a JSON object of token to
    /// id (Hugging Face's `vocab.json`), a JSON array of tokens in id order,
    /// or plain text with one token per line in id order.
    File(String),
}

/// Greedy CTC decoding, and the vocabulary that turns its token ids into text.
#[derive(Debug)]
pub(crate) struct Transcriber {
    config: TranscribeConfig,
    /// The manifest's `model_file`: the package root is the loaded model's
    /// path without it.
    model_file: String,
    vocabulary: RwLock<Option<Arc<Vec<String>>>>,
}

impl Transcriber {
    fn new(config: TranscribeConfig, model_file: &str) -> FfiResult<Self> {
        let vocabulary = match &config.vocabulary {
            Some(VocabularySource::Inline(tokens)) => {
                if tokens.is_empty() {
                    return Err(invalid_argument(
                        "metadata.transcribe.vocabulary must not be empty",
                    ));
                }
                Some(Arc::new(tokens.clone()))
            }
            Some(VocabularySource::File(relative)) => {
                package_relative(relative)?;
                None
            }
            None => None,
        };
        Ok(Self {
            config,
            model_file: model_file.to_string(),
            vocabulary: RwLock::new(vocabulary),
        })
    }

    fn returns_text(&self) -> bool {
        self.config.vocabulary.is_some()
    }

    fn load(&self, model_path: &Path) -> FfiResult<()> {
        let Some(VocabularySource::File(relative)) = &self.config.vocabulary else {
            return Ok(());
        };
        let path = package_root(model_path, &self.model_file).join(package_relative(relative)?);
        let tokens = read_vocabulary(&path)?;
        *self
            .vocabulary
            .write()
            .map_err(|_| backend_error("transcription vocabulary lock is poisoned"))? =
            Some(Arc::new(tokens));
        Ok(())
    }

    fn transcribe(&self, output: OwnedTensor) -> FfiResult<OwnedTensor> {
        let tokens = greedy_ctc(output, &self.config)?;
        if !self.returns_text() {
            return Ok(i32_tensor("tokens", vec![tokens.len() as i64], tokens));
        }
        let vocabulary = self
            .vocabulary
            .read()
            .map_err(|_| backend_error("transcription vocabulary lock is poisoned"))?
            .clone()
            .ok_or_else(|| backend_error("transcription vocabulary is not loaded"))?;
        let text = detokenize(&tokens, &vocabulary, &self.config.word_delimiter)?;
        Ok(OwnedTensor {
            name: "text".to_string(),
            dtype: KAPSL_DTYPE_UTF8,
            shape: vec![text.len() as i64],
            data: text.into_bytes(),
        })
    }
}

fn greedy_ctc(output: OwnedTensor, config: &TranscribeConfig) -> FfiResult<Vec<i32>> {
    let values = f32_values(&output, "transcription")?;
    let (time, vocabulary) = match output.shape.as_slice() {
        [time, vocabulary] => (
            dimension(*time, "transcription time")?,
            dimension(*vocabulary, "transcription vocabulary")?,
        ),
        [1, time, vocabulary] => (
            dimension(*time, "transcription time")?,
            dimension(*vocabulary, "transcription vocabulary")?,
        ),
        shape => {
            return Err(backend_error(format!(
                "transcription expects [time, vocabulary] or [1, time, vocabulary], got {shape:?}"
            )))
        }
    };
    if vocabulary == 0 || config.blank_id >= vocabulary {
        return Err(backend_error(format!(
            "transcription blank_id {} is invalid for vocabulary size {vocabulary}",
            config.blank_id
        )));
    }
    require_elements(values.len(), &[time, vocabulary], "transcription")?;
    let mut tokens = Vec::new();
    let mut previous = None;
    for row in values.chunks_exact(vocabulary).take(time) {
        let mut best = 0;
        for index in 1..row.len() {
            if row[index] > row[best] {
                best = index;
            }
        }
        if config.collapse_repeats && previous == Some(best) {
            continue;
        }
        previous = Some(best);
        if best != config.blank_id {
            tokens.push(best as i32);
        }
    }
    Ok(tokens)
}

/// Token strings joined into text. Special tokens (`<pad>`, `<unk>`,
/// `[PAD]` …) are dropped, the word delimiter and SentencePiece's `▁` become
/// spaces, and runs of whitespace collapse to one space.
fn detokenize(tokens: &[i32], vocabulary: &[String], delimiter: &str) -> FfiResult<String> {
    let mut text = String::new();
    for token in tokens {
        let piece = usize::try_from(*token)
            .ok()
            .and_then(|index| vocabulary.get(index))
            .ok_or_else(|| {
                backend_error(format!(
                    "transcription token {token} is outside the vocabulary of {} entries",
                    vocabulary.len()
                ))
            })?;
        if is_special_token(piece) {
            continue;
        }
        if piece == delimiter {
            text.push(' ');
        } else {
            text.push_str(&piece.replace('\u{2581}', " "));
        }
    }
    Ok(text.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn is_special_token(piece: &str) -> bool {
    piece.len() > 2
        && ((piece.starts_with('<') && piece.ends_with('>'))
            || (piece.starts_with('[') && piece.ends_with(']')))
}

/// A path inside the package: relative, without `..` or a root.
fn package_relative(relative: &str) -> FfiResult<PathBuf> {
    let path = Path::new(relative);
    let inside = !relative.trim().is_empty()
        && path
            .components()
            .all(|component| matches!(component, Component::Normal(_) | Component::CurDir));
    if !inside {
        return Err(invalid_argument(format!(
            "metadata.transcribe.vocabulary `{relative}` must be a relative path inside the package"
        )));
    }
    Ok(path.to_path_buf())
}

/// The package root: the model's path without the manifest's `model_file`,
/// or the model's directory when the path does not end with it.
fn package_root(model_path: &Path, model_file: &str) -> PathBuf {
    let model_file = Path::new(model_file);
    if model_path.ends_with(model_file) {
        let mut root = model_path;
        for _ in model_file.components() {
            root = root.parent().unwrap_or(root);
        }
        root.to_path_buf()
    } else {
        model_path.parent().unwrap_or(model_path).to_path_buf()
    }
}

fn read_vocabulary(path: &Path) -> FfiResult<Vec<String>> {
    let size = std::fs::metadata(path)
        .map_err(|error| {
            invalid_argument(format!(
                "read transcription vocabulary {}: {error}",
                path.display()
            ))
        })?
        .len();
    if size > MAX_VOCABULARY_BYTES {
        return Err(invalid_argument(format!(
            "transcription vocabulary {} is {size} bytes; at most {MAX_VOCABULARY_BYTES} are supported",
            path.display()
        )));
    }
    let text = std::fs::read_to_string(path).map_err(|error| {
        invalid_argument(format!(
            "read transcription vocabulary {}: {error}",
            path.display()
        ))
    })?;
    let tokens = parse_vocabulary(&text).map_err(|error| {
        invalid_argument(format!(
            "transcription vocabulary {}: {error}",
            path.display()
        ))
    })?;
    if tokens.is_empty() {
        return Err(invalid_argument(format!(
            "transcription vocabulary {} has no tokens",
            path.display()
        )));
    }
    Ok(tokens)
}

fn parse_vocabulary(text: &str) -> Result<Vec<String>, String> {
    let trimmed = text.trim_start_matches('\u{feff}');
    match trimmed.trim_start().chars().next() {
        Some('{') => {
            let map: std::collections::BTreeMap<String, u64> =
                serde_json::from_str(trimmed).map_err(|error| error.to_string())?;
            let size = map.values().max().map_or(0, |largest| largest + 1);
            if size > map.len() as u64 * 4 + 1024 {
                return Err(format!(
                    "token ids run up to {size} for {} tokens",
                    map.len()
                ));
            }
            let mut tokens = vec![String::new(); size as usize];
            for (token, id) in map {
                let slot = &mut tokens[id as usize];
                if !slot.is_empty() {
                    return Err(format!("token id {id} appears twice"));
                }
                *slot = token;
            }
            Ok(tokens)
        }
        Some('[') => serde_json::from_str(trimmed).map_err(|error| error.to_string()),
        _ => Ok(trimmed
            .lines()
            .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
            .collect()),
    }
}

fn f32_values(output: &OwnedTensor, task: &str) -> FfiResult<Vec<f32>> {
    if output.dtype != KAPSL_DTYPE_F32 || !output.data.len().is_multiple_of(4) {
        return Err(backend_error(format!(
            "{task} requires a float32 ONNX output"
        )));
    }
    Ok(parse_f32(&output.data))
}

fn parse_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("four bytes")))
        .collect()
}

fn dimension(value: i64, label: &str) -> FfiResult<usize> {
    usize::try_from(value).map_err(|_| backend_error(format!("{label} dimension is {value}")))
}

fn require_nonzero(value: usize, label: &str) -> FfiResult<()> {
    if value == 0 {
        return Err(backend_error(format!("{label} dimension is zero")));
    }
    Ok(())
}

fn require_elements(actual: usize, dimensions: &[usize], label: &str) -> FfiResult<()> {
    let expected = dimensions.iter().try_fold(1_usize, |total, dimension| {
        total
            .checked_mul(*dimension)
            .ok_or_else(|| backend_error(format!("{label} shape overflows")))
    })?;
    if actual != expected {
        return Err(backend_error(format!(
            "{label} output has {actual} values, shape implies {expected}"
        )));
    }
    Ok(())
}

fn f32_tensor(name: &str, shape: Vec<i64>, values: Vec<f32>) -> OwnedTensor {
    let mut data = Vec::with_capacity(values.len() * 4);
    for value in values {
        data.extend_from_slice(&value.to_ne_bytes());
    }
    OwnedTensor {
        name: name.to_string(),
        dtype: KAPSL_DTYPE_F32,
        shape,
        data,
    }
}

fn i32_tensor(name: &str, shape: Vec<i64>, values: Vec<i32>) -> OwnedTensor {
    let mut data = Vec::with_capacity(values.len() * 4);
    for value in values {
        data.extend_from_slice(&value.to_ne_bytes());
    }
    OwnedTensor {
        name: name.to_string(),
        dtype: KAPSL_DTYPE_I32,
        shape,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_output(shape: Vec<i64>, values: &[f32]) -> OwnedTensor {
        f32_tensor("raw", shape, values.to_vec())
    }

    fn values(output: &OwnedTensor) -> Vec<f32> {
        parse_f32(&output.data)
    }

    /// The error of a package with these axes, or the label of its task.
    fn contract(
        framework: &str,
        axes: [Option<&str>; 3],
        model_file: &str,
    ) -> Result<&'static str, String> {
        let [format, model_type, task] = axes;
        let manifest = serde_json::from_value(serde_json::json!({
            "project_name": "contract", "framework": framework, "version": "1",
            "created_at": "2026-12-29", "model_file": model_file,
            "format": format, "model_type": model_type, "task": task
        }))
        .unwrap();
        TaskProcessor::from_manifest(&manifest)
            .map(|task| task.label())
            .map_err(|error| error.1)
    }

    #[test]
    fn a_package_selects_its_task_by_contract_or_by_legacy_framework() {
        let onnx = |model_type, task| {
            contract("onnx", [Some("onnx"), model_type, task], "model.onnx").unwrap()
        };
        assert_eq!(onnx(None, None), "forward");
        assert_eq!(onnx(Some("embedding"), None), "embed");
        assert_eq!(onnx(Some("causal-lm"), Some("embed")), "embed");
        assert_eq!(onnx(Some("seq-classifier"), None), "classify");
        assert_eq!(onnx(Some(" ASR "), Some("Transcribe")), "transcribe");
        assert_eq!(onnx(Some("seq2seq"), None), "generate");
        assert_eq!(
            contract("onnx", [None; 3], "model.ONNX").unwrap(),
            "forward"
        );
        assert_eq!(
            contract("llm", [None; 3], "model.onnx").unwrap(),
            "generate"
        );
    }

    #[test]
    fn a_package_this_adapter_cannot_run_is_refused() {
        for (framework, axes, model_file, reason) in [
            ("gguf", [None; 3], "model.gguf", "format `gguf`"),
            ("pytorch", [None; 3], "model.pt", "format `pytorch`"),
            ("onnx", [None; 3], "model.gguf", "model_file `model.gguf`"),
            ("onnx", [None; 3], "model", "model_file `model`"),
            (
                "onnx",
                [None, Some("diffusion"), None],
                "model.onnx",
                "unknown model_type `diffusion`",
            ),
            (
                "onnx",
                [None, Some("seq-classifier"), Some("rerank")],
                "model.onnx",
                "task `rerank` is not valid for model_type `seq-classifier`",
            ),
        ] {
            let error = contract(framework, axes, model_file).unwrap_err();
            assert!(error.starts_with("invalid model contract: "), "{error}");
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn classification_softmax_is_stable() {
        let output = classify(f32_output(vec![1, 3], &[1000.0, 1001.0, 999.0]), true).unwrap();
        let probabilities = values(&output);
        assert!(probabilities.iter().all(|value| value.is_finite()));
        assert!((probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(probabilities[1] > probabilities[0]);
    }

    #[test]
    fn embedding_uses_attention_mask_and_normalizes() {
        let mask_data = [1_i64, 0]
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect::<Vec<_>>();
        let mask_shape = [1_i64, 2];
        let mask = BorrowedTensor {
            name: "attention_mask",
            dtype: KAPSL_DTYPE_I64,
            shape: &mask_shape,
            data: &mask_data,
        };
        let output = embed(
            f32_output(vec![1, 2, 2], &[3.0, 4.0, 30.0, 40.0]),
            &[
                BorrowedTensor {
                    name: "input",
                    dtype: KAPSL_DTYPE_I64,
                    shape: &mask_shape,
                    data: &mask_data,
                },
                mask,
            ],
            true,
        )
        .unwrap();
        assert_eq!(output.shape, vec![1, 2]);
        assert_eq!(values(&output), vec![0.6, 0.8]);
    }

    #[test]
    fn embedding_uses_the_first_attention_mask_with_a_matching_length() {
        // Embedded ORT skips a mask-named tensor of the wrong size and keeps
        // looking, so `decoder_attention_mask` cannot shadow the real mask.
        let i64_bytes = |values: &[i64]| {
            values
                .iter()
                .flat_map(|value| value.to_ne_bytes())
                .collect::<Vec<_>>()
        };
        let (short, mask) = (i64_bytes(&[1]), i64_bytes(&[0, 1]));
        let (short_shape, mask_shape) = ([1_i64, 1], [1_i64, 2]);
        let tensor = |name, shape, data| BorrowedTensor {
            name,
            dtype: KAPSL_DTYPE_I64,
            shape,
            data,
        };
        let pooled = |inputs: &[BorrowedTensor<'_>]| {
            values(
                &embed(
                    f32_output(vec![1, 2, 2], &[3.0, 4.0, 30.0, 40.0]),
                    inputs,
                    false,
                )
                .unwrap(),
            )
        };
        let primary = tensor("input", &mask_shape, &mask);
        assert_eq!(
            pooled(&[
                primary,
                tensor("decoder_attention_mask", &short_shape, &short),
                tensor("attention_mask", &mask_shape, &mask),
            ]),
            vec![30.0, 40.0]
        );
        // No usable mask: plain mean over the sequence.
        assert_eq!(
            pooled(&[
                primary,
                tensor("decoder_attention_mask", &short_shape, &short)
            ]),
            vec![16.5, 22.0]
        );
    }

    #[test]
    fn detection_applies_per_class_nms() {
        let config = DetectConfig {
            num_classes: 2,
            score_threshold: 0.25,
            iou_threshold: 0.45,
            max_detections: 300,
            box_format: BoxFormat::Xyxy,
            objectness: false,
            transposed: false,
            class_agnostic: false,
            labels: None,
            coordinates: Coordinates::default(),
            output_format: OutputFormat::default(),
        };
        let output = detect(
            f32_output(
                vec![3, 6],
                &[
                    0.0, 0.0, 10.0, 10.0, 0.9, 0.1, 0.5, 0.5, 10.5, 10.5, 0.8, 0.1, 0.5, 0.5, 10.5,
                    10.5, 0.1, 0.7,
                ],
            ),
            &config,
            None,
        )
        .unwrap();
        assert_eq!(output.shape, vec![2, 6]);
        let rows = values(&output);
        assert_eq!(rows[4], 0.9);
        assert_eq!(rows[11], 1.0);
    }

    #[test]
    fn transcription_collapses_repeats_and_blanks() {
        let transcriber = Transcriber::new(TranscribeConfig::default(), "model.onnx").unwrap();
        let output = transcriber
            .transcribe(f32_output(
                vec![5, 3],
                &[
                    0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
                ],
            ))
            .unwrap();
        let tokens = output
            .data
            .chunks_exact(4)
            .map(|bytes| i32::from_ne_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(tokens, vec![1, 2]);
    }

    fn ctc_output(best: &[usize], vocabulary: usize) -> OwnedTensor {
        let mut values = vec![0.0_f32; best.len() * vocabulary];
        for (step, token) in best.iter().enumerate() {
            values[step * vocabulary + token] = 1.0;
        }
        f32_output(vec![best.len() as i64, vocabulary as i64], &values)
    }

    fn text(output: &OwnedTensor) -> &str {
        assert_eq!(output.dtype, KAPSL_DTYPE_UTF8);
        assert_eq!(output.shape, vec![output.data.len() as i64]);
        std::str::from_utf8(&output.data).unwrap()
    }

    fn transcriber(yaml: &str) -> FfiResult<Transcriber> {
        let config: TranscribeConfig = yaml_serde::from_str(yaml).unwrap();
        Transcriber::new(config, "graphs/model.onnx")
    }

    #[test]
    fn an_inline_vocabulary_turns_tokens_into_text() {
        // wav2vec2's layout: <pad> is the blank, | separates words.
        let transcriber =
            transcriber("vocabulary: [\"<pad>\", \"<unk>\", \"|\", \"H\", \"I\", \"T\", \"E\"]")
                .unwrap();
        assert!(transcriber.returns_text());
        // H H <pad> I | <unk> T H E E |
        let output = transcriber
            .transcribe(ctc_output(&[3, 3, 0, 4, 2, 1, 5, 3, 6, 6, 2], 7))
            .unwrap();
        assert_eq!(text(&output), "HI THE");
    }

    #[test]
    fn sentencepiece_pieces_and_special_tokens_are_spelled_out() {
        let vocabulary = ["<blk>", "▁he", "llo", "▁wor", "ld", "[UNK]"].map(String::from);
        assert_eq!(
            detokenize(&[1, 2, 5, 3, 4], &vocabulary, "|").unwrap(),
            "hello world"
        );
        let (_, error) = detokenize(&[9], &vocabulary, "|").unwrap_err();
        assert!(error.contains("outside the vocabulary of 6"), "{error}");
    }

    #[test]
    fn a_vocabulary_file_is_read_from_the_package_root_once_loaded() {
        let root = std::env::temp_dir().join(format!(
            "kapsl-ort-vocab-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(root.join("graphs")).unwrap();
        std::fs::write(
            root.join("vocab.json"),
            r#"{"<pad>": 0, "|": 1, "O": 2, "K": 3}"#,
        )
        .unwrap();
        let transcriber = transcriber("vocabulary: vocab.json").unwrap();
        let (_, error) = transcriber
            .transcribe(ctc_output(&[2, 3], 4))
            .err()
            .unwrap();
        assert!(error.contains("not loaded"), "{error}");
        transcriber
            .load(&root.join("graphs").join("model.onnx"))
            .unwrap();
        let output = transcriber
            .transcribe(ctc_output(&[2, 3, 1, 2], 4))
            .unwrap();
        assert_eq!(text(&output), "OK O");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn vocabulary_formats_and_refusals() {
        assert_eq!(
            parse_vocabulary("[\"<pad>\", \"a\"]").unwrap(),
            vec!["<pad>", "a"]
        );
        assert_eq!(
            parse_vocabulary("<blank>\r\na\r\n \r\n").unwrap(),
            vec!["<blank>", "a", " "]
        );
        assert_eq!(
            parse_vocabulary("{\"b\": 2, \"a\": 0}").unwrap(),
            vec!["a", "", "b"]
        );
        assert!(parse_vocabulary("{\"a\": 0, \"b\": 0}")
            .unwrap_err()
            .contains("twice"));
        assert!(parse_vocabulary("{\"a\": 99999999}").is_err());
        for outside in ["../vocab.json", "/etc/vocab.json", ""] {
            assert!(
                transcriber(&format!("vocabulary: \"{outside}\"")).is_err(),
                "{outside}"
            );
        }
        assert!(transcriber("vocabulary: []").is_err());
        assert_eq!(
            package_root(Path::new("/pkg/graphs/model.onnx"), "graphs/model.onnx"),
            Path::new("/pkg")
        );
        assert_eq!(
            package_root(Path::new("/cache/abc.onnx"), "graphs/model.onnx"),
            Path::new("/cache")
        );
    }

    fn empty_model_info() -> EngineModelInfo {
        serde_json::from_value(serde_json::json!({
            "input_names": [], "output_names": [], "input_shapes": [], "output_shapes": []
        }))
        .unwrap()
    }

    #[test]
    fn without_a_vocabulary_the_model_info_still_promises_token_ids() {
        let mut info = empty_model_info();
        TaskProcessor::Transcribe(transcriber("blank_id: 0").unwrap()).adjust_model_info(&mut info);
        assert_eq!(info.output_names, ["tokens"]);
        assert_eq!(info.output_dtypes, ["int32"]);
        let mut info = empty_model_info();
        TaskProcessor::Transcribe(transcriber("vocabulary: [\"<pad>\", \"a\"]").unwrap())
            .adjust_model_info(&mut info);
        assert_eq!(info.output_names, ["text"]);
        assert_eq!(info.output_dtypes, ["string"]);
    }
}

#[cfg(test)]
mod detect_tests;
