//! Audio input to the tensor an ONNX audio model takes.
//!
//! A request carries float32 mono PCM samples at the model's rate, or the
//! bytes of a WAV file as `uint8`, which [`super::wav`] decodes, mixes to mono
//! and resamples. `features` then picks what the model gets: log-mel features
//! (the default, for models such as NeMo's) or the waveform itself (for
//! wav2vec2-style models).

use super::wav;
use crate::tensor::{BorrowedTensor, OwnedTensor};
use crate::{invalid_argument, FfiResult};
use kapsl_backend_abi::{KAPSL_DTYPE_F32, KAPSL_DTYPE_I32, KAPSL_DTYPE_I64, KAPSL_DTYPE_U8};
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use serde::Deserialize;
use std::sync::Arc;

const MAX_FFT_SIZE: usize = 1 << 20;
const MAX_MEL_BINS: usize = 65_536;
const MAX_STATIC_ELEMENTS: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum MelScale {
    #[default]
    Htk,
    Slaney,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum MelNorm {
    #[default]
    None,
    Slaney,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum LogKind {
    None,
    Ln,
    #[default]
    Log10,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum AudioLayout {
    #[default]
    MelTime,
    TimeMel,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum AudioFeatures {
    /// `[1, n_mels, frames]` or `[1, frames, n_mels]` log-mel features.
    #[default]
    LogMel,
    /// `[1, samples]`: the waveform itself, at `sample_rate`.
    Waveform,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FeatureNormalization {
    #[default]
    None,
    /// Each mel row to zero mean and unit (sample) deviation; log-mel only.
    PerFeature,
    /// The whole waveform to zero mean and unit variance,
    /// `(x - mean) / sqrt(variance + normalize_eps)`; waveform only. With
    /// `normalize_eps: 1e-7` this matches Hugging Face's wav2vec2 feature
    /// extractor.
    PerUtterance,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum LengthDtype {
    Int32,
    #[default]
    Int64,
}

fn default_sample_rate() -> u32 {
    16_000
}

fn default_n_fft() -> usize {
    400
}

fn default_hop_length() -> usize {
    160
}

fn default_n_mels() -> usize {
    80
}

fn default_power() -> f32 {
    2.0
}

fn default_center() -> bool {
    true
}

fn default_log_eps() -> f32 {
    1e-10
}

fn default_normalize_eps() -> f32 {
    1e-5
}

#[derive(Debug, Deserialize)]
pub(super) struct AudioConfig {
    #[serde(default)]
    features: AudioFeatures,
    #[serde(default = "default_sample_rate")]
    sample_rate: u32,
    #[serde(default = "default_n_fft")]
    n_fft: usize,
    #[serde(default = "default_hop_length")]
    hop_length: usize,
    #[serde(default = "default_n_mels")]
    n_mels: usize,
    #[serde(default)]
    f_min: f32,
    #[serde(default)]
    f_max: Option<f32>,
    #[serde(default)]
    mel_scale: MelScale,
    #[serde(default)]
    norm: MelNorm,
    #[serde(default)]
    log: LogKind,
    #[serde(default = "default_power")]
    power: f32,
    #[serde(default = "default_center")]
    center: bool,
    #[serde(default)]
    layout: AudioLayout,
    #[serde(default = "default_log_eps")]
    log_eps: f32,
    #[serde(default, alias = "normalize_type")]
    normalize: FeatureNormalization,
    #[serde(default = "default_normalize_eps")]
    normalize_eps: f32,
    #[serde(default)]
    length_input: Option<String>,
    #[serde(default)]
    length_dtype: LengthDtype,
}

/// The waveform a request carries, before it is decoded.
enum Waveform<'a> {
    /// Float32 samples at the model's rate.
    Samples(&'a [u8]),
    /// A WAV file.
    Wav(wav::WavHeader, &'a [u8]),
}

pub(crate) struct AudioPreprocessor {
    config: AudioConfig,
    window: Vec<f32>,
    mel_filterbank: Vec<f32>,
    frequencies: usize,
    fft: Arc<dyn Fft<f32>>,
}

impl AudioPreprocessor {
    pub(super) fn new(config: AudioConfig) -> FfiResult<Self> {
        config.validate()?;
        let frequencies = config.n_fft / 2 + 1;
        let window = hann_window(config.n_fft);
        let mel_filterbank = mel_filterbank(&config, frequencies)?;
        let fft = FftPlanner::new().plan_fft_forward(config.n_fft);
        Ok(Self {
            config,
            window,
            mel_filterbank,
            frequencies,
            fft,
        })
    }

    pub(super) fn apply(&self, input: &BorrowedTensor<'_>) -> FfiResult<OwnedTensor> {
        let samples = self.samples(input)?;
        if self.config.features == AudioFeatures::Waveform {
            return Ok(self.waveform(samples));
        }
        let signal = self.maybe_center(&samples)?;
        let frames = self.frame_count(signal.len())?;
        let elements = self
            .config
            .n_mels
            .checked_mul(frames)
            .ok_or_else(|| invalid_argument("audio feature tensor size overflows"))?;
        let mut mels = vec![0.0; elements];
        let mut buffer = vec![Complex::<f32>::new(0.0, 0.0); self.config.n_fft];
        let mut scratch = vec![Complex::<f32>::new(0.0, 0.0); self.fft.get_inplace_scratch_len()];
        for frame in 0..frames {
            let start = frame
                .checked_mul(self.config.hop_length)
                .ok_or_else(|| invalid_argument("audio frame offset overflows"))?;
            for index in 0..self.config.n_fft {
                buffer[index] = Complex::new(signal[start + index] * self.window[index], 0.0);
            }
            self.fft.process_with_scratch(&mut buffer, &mut scratch);
            for mel in 0..self.config.n_mels {
                let filter =
                    &self.mel_filterbank[mel * self.frequencies..(mel + 1) * self.frequencies];
                let mut energy = 0.0;
                for (bin, weight) in filter.iter().copied().enumerate() {
                    if weight == 0.0 {
                        continue;
                    }
                    let value = buffer[bin];
                    let square = value.re * value.re + value.im * value.im;
                    let magnitude = if self.config.power == 1.0 {
                        square.sqrt()
                    } else {
                        square
                    };
                    energy += weight * magnitude;
                }
                mels[mel * frames + frame] = self.compress(energy);
            }
        }
        self.normalize(&mut mels, frames);

        let (shape, values) = match self.config.layout {
            AudioLayout::MelTime => (vec![1, self.config.n_mels as i64, frames as i64], mels),
            AudioLayout::TimeMel => {
                let mut transposed = vec![0.0; elements];
                for mel in 0..self.config.n_mels {
                    for frame in 0..frames {
                        transposed[frame * self.config.n_mels + mel] = mels[mel * frames + frame];
                    }
                }
                (
                    vec![1, frames as i64, self.config.n_mels as i64],
                    transposed,
                )
            }
        };
        Ok(OwnedTensor {
            name: "input".to_string(),
            dtype: KAPSL_DTYPE_F32,
            shape,
            data: encode_f32(values),
        })
    }

    pub(super) fn derived_inputs(&self, output: &OwnedTensor) -> FfiResult<Vec<OwnedTensor>> {
        let Some(name) = self.config.length_input.as_ref() else {
            return Ok(Vec::new());
        };
        let axis = match (self.config.features, self.config.layout) {
            (AudioFeatures::Waveform, _) | (AudioFeatures::LogMel, AudioLayout::TimeMel) => 1,
            (AudioFeatures::LogMel, AudioLayout::MelTime) => 2,
        };
        let frames = output.shape.get(axis).copied().ok_or_else(|| {
            invalid_argument(format!(
                "audio preprocessing cannot derive length from shape {:?}",
                output.shape
            ))
        })?;
        let (dtype, data) = match self.config.length_dtype {
            LengthDtype::Int64 => (KAPSL_DTYPE_I64, frames.to_ne_bytes().to_vec()),
            LengthDtype::Int32 => {
                let frames = i32::try_from(frames).map_err(|_| {
                    invalid_argument(format!("audio frame count {frames} does not fit int32"))
                })?;
                (KAPSL_DTYPE_I32, frames.to_ne_bytes().to_vec())
            }
        };
        Ok(vec![OwnedTensor {
            name: name.clone(),
            dtype,
            shape: vec![1],
            data,
        }])
    }

    pub(super) fn planned_bytes(&self, input: &BorrowedTensor<'_>) -> FfiResult<usize> {
        let waveform = self.waveform_input(input)?;
        let samples = self.sample_count(&waveform)?;
        let decode_bytes = match &waveform {
            Waveform::Samples(_) => 0,
            // The mono signal at the file's rate, before resampling.
            Waveform::Wav(header, _) => header
                .frames
                .checked_mul(4)
                .ok_or_else(|| invalid_argument("audio decode memory estimate overflows"))?,
        };
        let length_bytes = if self.config.length_input.is_some() {
            8
        } else {
            0
        };
        if self.config.features == AudioFeatures::Waveform {
            // The samples, then the tensor encoded from them.
            return samples
                .checked_mul(8)
                .and_then(|bytes| bytes.checked_add(decode_bytes))
                .and_then(|bytes| bytes.checked_add(length_bytes))
                .ok_or_else(|| invalid_argument("audio preprocessing memory estimate overflows"));
        }
        let signal = self.centered_length(samples)?;
        let frames = self.frame_count(signal)?;
        let mel_elements = self
            .config
            .n_mels
            .checked_mul(frames)
            .ok_or_else(|| invalid_argument("audio feature tensor size overflows"))?;
        let sample_bytes = samples
            .checked_mul(4)
            .ok_or_else(|| invalid_argument("audio sample memory estimate overflows"))?;
        let centered_bytes = signal
            .checked_mul(4)
            .ok_or_else(|| invalid_argument("audio centered signal estimate overflows"))?;
        let fft_bytes = self
            .config
            .n_fft
            .checked_mul(std::mem::size_of::<Complex<f32>>())
            .ok_or_else(|| invalid_argument("audio FFT memory estimate overflows"))?;
        let scratch_bytes = self
            .fft
            .get_inplace_scratch_len()
            .checked_mul(std::mem::size_of::<Complex<f32>>())
            .ok_or_else(|| invalid_argument("audio FFT scratch estimate overflows"))?;
        let feature_copies = if self.config.layout == AudioLayout::TimeMel {
            3
        } else {
            2
        };
        let feature_bytes = mel_elements
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_mul(feature_copies))
            .ok_or_else(|| invalid_argument("audio feature memory estimate overflows"))?;
        sample_bytes
            .checked_add(decode_bytes)
            .and_then(|bytes| bytes.checked_add(centered_bytes))
            .and_then(|bytes| bytes.checked_add(fft_bytes))
            .and_then(|bytes| bytes.checked_add(scratch_bytes))
            .and_then(|bytes| bytes.checked_add(feature_bytes))
            .and_then(|bytes| bytes.checked_add(length_bytes))
            .ok_or_else(|| invalid_argument("audio preprocessing memory estimate overflows"))
    }

    /// Shape `apply` will emit for this waveform, without computing features.
    pub(super) fn planned_shape(&self, input: &BorrowedTensor<'_>) -> FfiResult<Vec<i64>> {
        let samples = self.sample_count(&self.waveform_input(input)?)?;
        if self.config.features == AudioFeatures::Waveform {
            return Ok(vec![1, samples as i64]);
        }
        let frames = self.frame_count(self.centered_length(samples)?)? as i64;
        let mels = self.config.n_mels as i64;
        Ok(match self.config.layout {
            AudioLayout::MelTime => vec![1, mels, frames],
            AudioLayout::TimeMel => vec![1, frames, mels],
        })
    }

    pub(super) fn resident_bytes(&self) -> usize {
        let window = self
            .window
            .capacity()
            .saturating_mul(std::mem::size_of::<f32>());
        let filterbank = self
            .mel_filterbank
            .capacity()
            .saturating_mul(std::mem::size_of::<f32>());
        // RustFFT does not expose the heap retained by a concrete plan. Use a
        // conservative linear allowance in addition to its dynamic object.
        let plan = std::mem::size_of_val(self.fft.as_ref()).saturating_add(
            self.config
                .n_fft
                .saturating_mul(4 * std::mem::size_of::<Complex<f32>>()),
        );
        window.saturating_add(filterbank).saturating_add(plan)
    }

    pub(super) fn expected_shape(&self) -> Vec<i64> {
        match (self.config.features, self.config.layout) {
            (AudioFeatures::Waveform, _) => vec![1, -1],
            (AudioFeatures::LogMel, AudioLayout::MelTime) => vec![1, self.config.n_mels as i64, -1],
            (AudioFeatures::LogMel, AudioLayout::TimeMel) => vec![1, -1, self.config.n_mels as i64],
        }
    }

    pub(super) fn length_contract(&self) -> Option<(&str, &str)> {
        self.config.length_input.as_deref().map(|name| {
            let dtype = match self.config.length_dtype {
                LengthDtype::Int32 => "int32",
                LengthDtype::Int64 => "int64",
            };
            (name, dtype)
        })
    }

    fn samples(&self, input: &BorrowedTensor<'_>) -> FfiResult<Vec<f32>> {
        let samples = match self.waveform_input(input)? {
            Waveform::Samples(data) => data
                .chunks_exact(4)
                .map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("four bytes")))
                .collect::<Vec<_>>(),
            Waveform::Wav(header, data) => wav::resample(
                &wav::decode_mono(data, &header),
                header.sample_rate,
                self.config.sample_rate,
            )?,
        };
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(invalid_argument(
                "audio preprocessing requires finite PCM samples",
            ));
        }
        Ok(samples)
    }

    fn waveform_input<'a>(&self, input: &BorrowedTensor<'a>) -> FfiResult<Waveform<'a>> {
        match input.dtype {
            KAPSL_DTYPE_F32 => {
                if input.data.is_empty() || !input.data.len().is_multiple_of(4) {
                    return Err(invalid_argument(
                        "audio preprocessing requires a non-empty float32 waveform",
                    ));
                }
                Ok(Waveform::Samples(input.data))
            }
            KAPSL_DTYPE_U8 => Ok(Waveform::Wav(wav::parse_header(input.data)?, input.data)),
            dtype => Err(invalid_argument(format!(
                "audio preprocessing expects float32 PCM samples or the bytes of a WAV file \
                 (uint8), received dtype {dtype}"
            ))),
        }
    }

    /// Samples at the model's rate once the waveform is decoded.
    fn sample_count(&self, waveform: &Waveform<'_>) -> FfiResult<usize> {
        match waveform {
            Waveform::Samples(data) => Ok(data.len() / 4),
            Waveform::Wav(header, _) => {
                wav::resampled_len(header.frames, header.sample_rate, self.config.sample_rate)
            }
        }
    }

    fn waveform(&self, mut samples: Vec<f32>) -> OwnedTensor {
        if self.config.normalize == FeatureNormalization::PerUtterance {
            normalize_utterance(&mut samples, self.config.normalize_eps);
        }
        OwnedTensor {
            name: "input".to_string(),
            dtype: KAPSL_DTYPE_F32,
            shape: vec![1, samples.len() as i64],
            data: encode_f32(samples),
        }
    }

    fn centered_length(&self, samples: usize) -> FfiResult<usize> {
        if self.config.center {
            samples
                .checked_add(2 * (self.config.n_fft / 2))
                .ok_or_else(|| invalid_argument("centered audio length overflows"))
        } else {
            Ok(samples)
        }
    }

    fn frame_count(&self, signal_length: usize) -> FfiResult<usize> {
        if signal_length < self.config.n_fft {
            return Err(invalid_argument(format!(
                "audio waveform is too short for n_fft={} after centering",
                self.config.n_fft
            )));
        }
        Ok(1 + (signal_length - self.config.n_fft) / self.config.hop_length)
    }

    fn maybe_center(&self, samples: &[f32]) -> FfiResult<Vec<f32>> {
        if !self.config.center {
            return Ok(samples.to_vec());
        }
        let pad = self.config.n_fft / 2;
        let mut output = Vec::with_capacity(self.centered_length(samples.len())?);
        for index in 0..pad {
            output.push(samples[reflect_index((pad - index) as isize, samples.len())]);
        }
        output.extend_from_slice(samples);
        for index in 0..pad {
            output.push(
                samples[reflect_index(samples.len() as isize - 2 - index as isize, samples.len())],
            );
        }
        Ok(output)
    }

    fn compress(&self, energy: f32) -> f32 {
        match self.config.log {
            LogKind::None => energy,
            LogKind::Ln => (energy + self.config.log_eps).ln(),
            LogKind::Log10 => (energy + self.config.log_eps).log10(),
        }
    }

    fn normalize(&self, mels: &mut [f32], frames: usize) {
        if self.config.normalize != FeatureNormalization::PerFeature {
            return;
        }
        for row in mels.chunks_exact_mut(frames) {
            let mean = row.iter().copied().sum::<f32>() / frames as f32;
            let variance = if frames > 1 {
                row.iter()
                    .map(|value| {
                        let centered = *value - mean;
                        centered * centered
                    })
                    .sum::<f32>()
                    / (frames - 1) as f32
            } else {
                0.0
            };
            let denominator = variance.sqrt() + self.config.normalize_eps;
            for value in row {
                *value = (*value - mean) / denominator;
            }
        }
    }
}

impl AudioConfig {
    fn validate(&self) -> FfiResult<()> {
        if self.sample_rate == 0 || self.n_fft == 0 || self.hop_length == 0 || self.n_mels == 0 {
            return Err(invalid_argument(
                "audio sample_rate, n_fft, hop_length, and n_mels must be non-zero",
            ));
        }
        if self.n_fft > MAX_FFT_SIZE || self.n_mels > MAX_MEL_BINS {
            return Err(invalid_argument(format!(
                "audio preprocessing supports n_fft <= {MAX_FFT_SIZE} and n_mels <= {MAX_MEL_BINS}"
            )));
        }
        let frequencies = self.n_fft / 2 + 1;
        let static_elements = self
            .n_mels
            .checked_mul(frequencies)
            .ok_or_else(|| invalid_argument("audio mel filterbank size overflows"))?;
        if static_elements > MAX_STATIC_ELEMENTS {
            return Err(invalid_argument(format!(
                "audio mel filterbank exceeds {MAX_STATIC_ELEMENTS} elements"
            )));
        }
        let maximum_frequency = self.f_max();
        let nyquist = self.sample_rate as f32 / 2.0;
        if !self.f_min.is_finite()
            || !maximum_frequency.is_finite()
            || self.f_min < 0.0
            || maximum_frequency <= self.f_min
            || maximum_frequency > nyquist
        {
            return Err(invalid_argument(format!(
                "audio frequencies must satisfy 0 <= f_min < f_max <= Nyquist ({nyquist})"
            )));
        }
        match (self.features, self.normalize) {
            (AudioFeatures::Waveform, FeatureNormalization::PerFeature) => {
                return Err(invalid_argument(
                    "audio normalize `per_feature` applies to log_mel features; use `per_utterance` \
                     for a waveform",
                ))
            }
            (AudioFeatures::LogMel, FeatureNormalization::PerUtterance) => {
                return Err(invalid_argument(
                    "audio normalize `per_utterance` applies to waveform features; use \
                     `per_feature` for log_mel",
                ))
            }
            _ => {}
        }
        if !matches!(self.power, 1.0 | 2.0) {
            return Err(invalid_argument("audio power must be 1.0 or 2.0"));
        }
        if !self.log_eps.is_finite() || self.log_eps <= 0.0 {
            return Err(invalid_argument(
                "audio log_eps must be finite and greater than zero",
            ));
        }
        if !self.normalize_eps.is_finite() || self.normalize_eps <= 0.0 {
            return Err(invalid_argument(
                "audio normalize_eps must be finite and greater than zero",
            ));
        }
        if self
            .length_input
            .as_ref()
            .is_some_and(|name| name.trim().is_empty() || name == "input")
        {
            return Err(invalid_argument(
                "audio length_input must be non-empty and may not use the reserved name `input`",
            ));
        }
        Ok(())
    }

    fn f_max(&self) -> f32 {
        self.f_max.unwrap_or(self.sample_rate as f32 / 2.0)
    }
}

fn hz_to_mel(frequency: f32, scale: MelScale) -> f32 {
    match scale {
        MelScale::Htk => 2595.0 * (1.0 + frequency / 700.0).log10(),
        MelScale::Slaney => {
            let spacing = 200.0 / 3.0;
            let logarithmic_start = 1000.0;
            let logarithmic_mel = logarithmic_start / spacing;
            let logarithmic_step = 6.4_f32.ln() / 27.0;
            if frequency < logarithmic_start {
                frequency / spacing
            } else {
                logarithmic_mel + (frequency / logarithmic_start).ln() / logarithmic_step
            }
        }
    }
}

fn mel_to_hz(mel: f32, scale: MelScale) -> f32 {
    match scale {
        MelScale::Htk => 700.0 * (10_f32.powf(mel / 2595.0) - 1.0),
        MelScale::Slaney => {
            let spacing = 200.0 / 3.0;
            let logarithmic_start = 1000.0;
            let logarithmic_mel = logarithmic_start / spacing;
            let logarithmic_step = 6.4_f32.ln() / 27.0;
            if mel < logarithmic_mel {
                mel * spacing
            } else {
                logarithmic_start * (logarithmic_step * (mel - logarithmic_mel)).exp()
            }
        }
    }
}

fn hann_window(length: usize) -> Vec<f32> {
    (0..length)
        .map(|index| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * index as f32 / length as f32).cos())
        .collect()
}

fn mel_filterbank(config: &AudioConfig, frequencies: usize) -> FfiResult<Vec<f32>> {
    let minimum = hz_to_mel(config.f_min, config.mel_scale);
    let maximum = hz_to_mel(config.f_max(), config.mel_scale);
    let edges = (0..config.n_mels + 2)
        .map(|index| {
            let mel = minimum + (maximum - minimum) * index as f32 / (config.n_mels + 1) as f32;
            mel_to_hz(mel, config.mel_scale)
        })
        .collect::<Vec<_>>();
    let elements = config
        .n_mels
        .checked_mul(frequencies)
        .ok_or_else(|| invalid_argument("audio mel filterbank size overflows"))?;
    let mut filterbank = vec![0.0; elements];
    for mel in 0..config.n_mels {
        let (left, center, right) = (edges[mel], edges[mel + 1], edges[mel + 2]);
        let left_width = (center - left).max(f32::EPSILON);
        let right_width = (right - center).max(f32::EPSILON);
        for bin in 0..frequencies {
            let frequency = bin as f32 * config.sample_rate as f32 / config.n_fft as f32;
            let weight = if frequency >= left && frequency <= center {
                (frequency - left) / left_width
            } else if frequency > center && frequency <= right {
                (right - frequency) / right_width
            } else {
                0.0
            };
            filterbank[mel * frequencies + bin] = weight;
        }
        if config.norm == MelNorm::Slaney {
            let normalization = 2.0 / (right - left).max(f32::EPSILON);
            for bin in 0..frequencies {
                filterbank[mel * frequencies + bin] *= normalization;
            }
        }
    }
    Ok(filterbank)
}

fn reflect_index(index: isize, length: usize) -> usize {
    if length == 1 {
        return 0;
    }
    let length = length as i128;
    let period = 2 * (length - 1);
    let folded = (index as i128).rem_euclid(period);
    if folded >= length {
        (period - folded) as usize
    } else {
        folded as usize
    }
}

fn normalize_utterance(samples: &mut [f32], epsilon: f32) {
    let count = samples.len() as f64;
    let mean = samples.iter().map(|sample| f64::from(*sample)).sum::<f64>() / count;
    let variance = samples
        .iter()
        .map(|sample| (f64::from(*sample) - mean).powi(2))
        .sum::<f64>()
        / count;
    let scale = 1.0 / (variance + f64::from(epsilon)).sqrt();
    for sample in samples {
        *sample = ((f64::from(*sample) - mean) * scale) as f32;
    }
}

fn encode_f32(values: Vec<f32>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len().saturating_mul(4));
    for value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::super::wav::tests::{pcm16, wav_bytes};
    use super::*;

    fn config() -> AudioConfig {
        AudioConfig {
            features: AudioFeatures::LogMel,
            sample_rate: 16_000,
            n_fft: 4,
            hop_length: 2,
            n_mels: 2,
            f_min: 0.0,
            f_max: Some(8_000.0),
            mel_scale: MelScale::Htk,
            norm: MelNorm::None,
            log: LogKind::None,
            power: 2.0,
            center: false,
            layout: AudioLayout::MelTime,
            log_eps: 1e-10,
            normalize: FeatureNormalization::None,
            normalize_eps: 1e-5,
            length_input: Some("length".to_string()),
            length_dtype: LengthDtype::Int64,
        }
    }

    #[test]
    fn emits_mel_features_and_derived_frame_count() {
        let bytes = [1.0_f32, 0.0, -1.0, 0.0]
            .iter()
            .flat_map(|sample| sample.to_ne_bytes())
            .collect::<Vec<_>>();
        let shape = [4_i64];
        let input = BorrowedTensor {
            name: "input",
            dtype: KAPSL_DTYPE_F32,
            shape: &shape,
            data: &bytes,
        };
        let preprocessor = AudioPreprocessor::new(config()).unwrap();
        let output = preprocessor.apply(&input).unwrap();
        assert_eq!(output.shape, [1, 2, 1]);
        assert!(output
            .data
            .chunks_exact(4)
            .map(|chunk| f32::from_ne_bytes(chunk.try_into().unwrap()))
            .all(f32::is_finite));
        let derived = preprocessor.derived_inputs(&output).unwrap();
        assert_eq!(derived.len(), 1);
        assert_eq!(derived[0].name, "length");
        assert_eq!(derived[0].dtype, KAPSL_DTYPE_I64);
        assert_eq!(
            i64::from_ne_bytes(derived[0].data.clone().try_into().unwrap()),
            1
        );
        assert!(preprocessor.planned_bytes(&input).unwrap() >= output.data.len());
    }

    #[test]
    fn reflection_is_constant_time_for_short_waveforms() {
        assert_eq!(reflect_index(1_000_000, 2), 0);
        assert_eq!(reflect_index(-1_000_001, 2), 1);
        assert_eq!(reflect_index(8, 4), 2);
    }

    #[test]
    fn log10_silence_matches_embedded_profile() {
        let mut config = config();
        config.log = LogKind::Log10;
        config.length_input = None;
        let bytes = [0.0_f32; 4]
            .iter()
            .flat_map(|sample| sample.to_ne_bytes())
            .collect::<Vec<_>>();
        let shape = [4_i64];
        let input = BorrowedTensor {
            name: "input",
            dtype: KAPSL_DTYPE_F32,
            shape: &shape,
            data: &bytes,
        };
        let output = AudioPreprocessor::new(config)
            .unwrap()
            .apply(&input)
            .unwrap();
        assert!(output
            .data
            .chunks_exact(4)
            .map(|chunk| f32::from_ne_bytes(chunk.try_into().unwrap()))
            .all(|value| (value + 10.0).abs() < 1e-3));
    }

    fn tensor<'a>(dtype: u32, shape: &'a [i64], data: &'a [u8]) -> BorrowedTensor<'a> {
        BorrowedTensor {
            name: "input",
            dtype,
            shape,
            data,
        }
    }

    fn floats(tensor: &OwnedTensor) -> Vec<f32> {
        tensor
            .data
            .chunks_exact(4)
            .map(|chunk| f32::from_ne_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn a_wav_file_gives_the_same_features_as_its_samples() {
        let mut config = config();
        config.length_input = None;
        let preprocessor = AudioPreprocessor::new(config).unwrap();
        let pcm = [0_i16, 16_384, 0, -16_384, 0, 16_384];
        let wav = wav_bytes(1, 1, 16_000, 16, &pcm16(&pcm));
        let samples = pcm
            .iter()
            .flat_map(|sample| (f32::from(*sample) / 32_768.0).to_ne_bytes())
            .collect::<Vec<_>>();
        let wav_shape = [wav.len() as i64];
        let sample_shape = [pcm.len() as i64];
        let from_wav = tensor(KAPSL_DTYPE_U8, &wav_shape, &wav);
        let from_samples = tensor(KAPSL_DTYPE_F32, &sample_shape, &samples);
        let left = preprocessor.apply(&from_wav).unwrap();
        let right = preprocessor.apply(&from_samples).unwrap();
        assert_eq!(left.shape, right.shape);
        assert_eq!(left.data, right.data);
        assert_eq!(
            preprocessor.planned_shape(&from_wav).unwrap(),
            preprocessor.planned_shape(&from_samples).unwrap()
        );
        // Planning also counts the decoded signal.
        assert!(
            preprocessor.planned_bytes(&from_wav).unwrap()
                > preprocessor.planned_bytes(&from_samples).unwrap()
        );
    }

    #[test]
    fn a_wav_file_at_another_rate_is_resampled_to_the_model_rate() {
        let mut config = config();
        config.features = AudioFeatures::Waveform;
        config.length_input = Some("length".to_string());
        let preprocessor = AudioPreprocessor::new(config).unwrap();
        // One second of stereo at 48 kHz becomes 16 000 mono samples.
        let pcm = vec![1_000_i16; 2 * 48_000];
        let wav = wav_bytes(1, 2, 48_000, 16, &pcm16(&pcm));
        let shape = [wav.len() as i64];
        let input = tensor(KAPSL_DTYPE_U8, &shape, &wav);
        let output = preprocessor.apply(&input).unwrap();
        assert_eq!(output.shape, [1, 16_000]);
        assert_eq!(preprocessor.planned_shape(&input).unwrap(), [1, 16_000]);
        let middle = floats(&output)[8_000];
        assert!((middle - 1_000.0 / 32_768.0).abs() < 1e-4, "{middle}");
        let derived = preprocessor.derived_inputs(&output).unwrap();
        assert_eq!(
            i64::from_ne_bytes(derived[0].data.clone().try_into().unwrap()),
            16_000
        );
        assert!(preprocessor.planned_bytes(&input).unwrap() >= 16_000 * 8);
    }

    #[test]
    fn waveform_features_pass_samples_through_or_normalize_the_utterance() {
        let mut shape_config = config();
        shape_config.features = AudioFeatures::Waveform;
        assert_eq!(
            AudioPreprocessor::new(shape_config)
                .unwrap()
                .expected_shape(),
            [1, -1]
        );
        let samples = [1.0_f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|sample| sample.to_ne_bytes())
            .collect::<Vec<_>>();
        let shape = [4_i64];
        let input = tensor(KAPSL_DTYPE_F32, &shape, &samples);

        let mut plain = config();
        plain.features = AudioFeatures::Waveform;
        let output = AudioPreprocessor::new(plain)
            .unwrap()
            .apply(&input)
            .unwrap();
        assert_eq!(output.shape, [1, 4]);
        assert_eq!(floats(&output), [1.0, 2.0, 3.0, 4.0]);

        let mut normalized = config();
        normalized.features = AudioFeatures::Waveform;
        normalized.normalize = FeatureNormalization::PerUtterance;
        normalized.normalize_eps = 1e-7;
        let values = floats(
            &AudioPreprocessor::new(normalized)
                .unwrap()
                .apply(&input)
                .unwrap(),
        );
        let mean = values.iter().sum::<f32>() / 4.0;
        let variance = values.iter().map(|value| value * value).sum::<f32>() / 4.0;
        assert!(
            mean.abs() < 1e-6 && (variance - 1.0).abs() < 1e-5,
            "{values:?}"
        );
    }

    #[test]
    fn refuses_a_normalization_that_does_not_fit_the_features() {
        let mut waveform = config();
        waveform.features = AudioFeatures::Waveform;
        waveform.normalize = FeatureNormalization::PerFeature;
        assert!(AudioPreprocessor::new(waveform).is_err());
        let mut log_mel = config();
        log_mel.normalize = FeatureNormalization::PerUtterance;
        assert!(AudioPreprocessor::new(log_mel).is_err());
    }

    #[test]
    fn refuses_bytes_that_are_not_a_wav_file_and_other_dtypes() {
        let preprocessor = AudioPreprocessor::new(config()).unwrap();
        let shape = [4_i64];
        let mp3 = tensor(KAPSL_DTYPE_U8, &shape, b"ID3\x04");
        let (_, error) = preprocessor.apply(&mp3).err().unwrap();
        assert!(error.contains("not a WAV file"), "{error}");
        let int32 = tensor(KAPSL_DTYPE_I32, &shape, &[0; 16]);
        let (_, error) = preprocessor.planned_bytes(&int32).unwrap_err();
        assert!(error.contains("WAV file (uint8)"), "{error}");
    }
}
