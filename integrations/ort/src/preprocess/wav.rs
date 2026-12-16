//! WAV decoding and band-limited resampling for audio preprocessing.
//!
//! Clients send an audio file's bytes as a `uint8` tensor, the way vision
//! clients send JPEG or PNG bytes. The decoder reads RIFF/WAVE files holding
//! integer PCM (8, 16, 24 or 32 bit), IEEE float (32 or 64 bit), or
//! `WAVE_FORMAT_EXTENSIBLE` around either. It averages the channels to mono and
//! resamples to the model's rate with a Kaiser-windowed sinc filter.
//!
//! A data chunk that claims more bytes than the file holds is read to the end
//! of the file: a WAV written to a pipe (`arecord … | …`) cannot go back and
//! fix the sizes in its header.

use crate::{invalid_argument, FfiResult};
use std::ops::Range;
use std::sync::OnceLock;

const FORMAT_PCM: u16 = 0x0001;
const FORMAT_IEEE_FLOAT: u16 = 0x0003;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const MAX_CHANNELS: u16 = 64;
const MAX_SAMPLE_RATE: u32 = 768_000;

/// Zero crossings of the sinc kernel on each side, at the filter's cutoff.
const ZERO_CROSSINGS: usize = 16;
/// Kernel table entries per zero crossing; the kernel is linearly
/// interpolated between them.
const TABLE_RESOLUTION: usize = 512;
/// Kaiser window shape: about 80 dB of stop-band attenuation.
const KAISER_BETA: f64 = 8.0;
/// Cutoff as a fraction of the lower Nyquist frequency, leaving room for the
/// transition band below it.
const ROLLOFF: f64 = 0.95;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampleFormat {
    UnsignedInt8,
    Int16,
    Int24,
    Int32,
    Float32,
    Float64,
}

impl SampleFormat {
    fn bytes(self) -> usize {
        match self {
            Self::UnsignedInt8 => 1,
            Self::Int16 => 2,
            Self::Int24 => 3,
            Self::Int32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }

    fn read(self, bytes: &[u8]) -> f32 {
        match self {
            Self::UnsignedInt8 => (f32::from(bytes[0]) - 128.0) / 128.0,
            Self::Int16 => f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32_768.0,
            Self::Int24 => {
                // Sign-extend through the top byte of an i32.
                let value = i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8;
                value as f32 / 8_388_608.0
            }
            Self::Int32 => {
                i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32
                    / 2_147_483_648.0
            }
            Self::Float32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            Self::Float64 => f64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]) as f32,
        }
    }
}

/// What a WAV file holds, read from its header without decoding samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct WavHeader {
    format: SampleFormat,
    channels: usize,
    pub(super) sample_rate: u32,
    data: Range<usize>,
    /// Samples per channel.
    pub(super) frames: usize,
}

/// Whether `bytes` start like a RIFF/WAVE file.
pub(super) fn looks_like_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

pub(super) fn parse_header(bytes: &[u8]) -> FfiResult<WavHeader> {
    if !looks_like_wav(bytes) {
        return Err(invalid_argument(
            "audio input is not a WAV file: send RIFF/WAVE bytes as uint8, or float32 PCM samples",
        ));
    }
    let mut format = None;
    let mut data = None;
    let mut offset = 12;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let declared = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let start = offset + 8;
        let available = bytes.len() - start;
        if id == b"data" {
            // A streamed WAV declares a placeholder size: read to the end.
            data = Some(start..start + declared.min(available));
            if declared >= available {
                break;
            }
        } else if id == b"fmt " {
            if declared > available {
                return Err(invalid_argument("WAV fmt chunk is truncated"));
            }
            format = Some(parse_format(&bytes[start..start + declared])?);
        }
        if declared >= available {
            break;
        }
        // Chunks are padded to an even length.
        offset = start + declared + (declared & 1);
    }
    let (format, channels, sample_rate) =
        format.ok_or_else(|| invalid_argument("WAV file has no fmt chunk"))?;
    let data = data.ok_or_else(|| invalid_argument("WAV file has no data chunk"))?;
    let frame_bytes = format.bytes() * channels;
    let frames = data.len() / frame_bytes;
    if frames == 0 {
        return Err(invalid_argument("WAV file holds no audio samples"));
    }
    Ok(WavHeader {
        format,
        channels,
        sample_rate,
        data: data.start..data.start + frames * frame_bytes,
        frames,
    })
}

fn parse_format(chunk: &[u8]) -> FfiResult<(SampleFormat, usize, u32)> {
    if chunk.len() < 16 {
        return Err(invalid_argument("WAV fmt chunk is shorter than 16 bytes"));
    }
    let read_u16 = |at: usize| u16::from_le_bytes([chunk[at], chunk[at + 1]]);
    let mut tag = read_u16(0);
    let channels = read_u16(2);
    let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
    let block_align = read_u16(12);
    let bits = read_u16(14);
    if tag == FORMAT_EXTENSIBLE {
        if chunk.len() < 26 {
            return Err(invalid_argument(
                "WAV extensible fmt chunk is missing its sub-format",
            ));
        }
        // The first two bytes of the sub-format GUID carry the format tag.
        tag = read_u16(24);
    }
    if channels == 0 || channels > MAX_CHANNELS {
        return Err(invalid_argument(format!(
            "WAV file has {channels} channels; 1 to {MAX_CHANNELS} are supported"
        )));
    }
    if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
        return Err(invalid_argument(format!(
            "WAV sample rate {sample_rate} Hz is outside 1 to {MAX_SAMPLE_RATE} Hz"
        )));
    }
    let format = match (tag, bits) {
        (FORMAT_PCM, 8) => SampleFormat::UnsignedInt8,
        (FORMAT_PCM, 16) => SampleFormat::Int16,
        (FORMAT_PCM, 24) => SampleFormat::Int24,
        (FORMAT_PCM, 32) => SampleFormat::Int32,
        (FORMAT_IEEE_FLOAT, 32) => SampleFormat::Float32,
        (FORMAT_IEEE_FLOAT, 64) => SampleFormat::Float64,
        (tag, bits) => {
            return Err(invalid_argument(format!(
                "WAV format tag {tag:#06x} with {bits}-bit samples is not supported; use \
                 8/16/24/32-bit PCM or 32/64-bit float"
            )))
        }
    };
    if usize::from(block_align) != format.bytes() * usize::from(channels) {
        return Err(invalid_argument(format!(
            "WAV block alignment {block_align} does not match {channels} channels of \
             {bits}-bit samples"
        )));
    }
    Ok((format, usize::from(channels), sample_rate))
}

/// The file's samples, channels averaged to mono, at the file's own rate.
pub(super) fn decode_mono(bytes: &[u8], header: &WavHeader) -> Vec<f32> {
    let sample_bytes = header.format.bytes();
    let scale = 1.0 / header.channels as f32;
    bytes[header.data.clone()]
        .chunks_exact(sample_bytes * header.channels)
        .map(|frame| {
            frame
                .chunks_exact(sample_bytes)
                .map(|sample| header.format.read(sample))
                .sum::<f32>()
                * scale
        })
        .collect()
}

/// Number of samples [`resample`] produces for `frames` input samples.
pub(super) fn resampled_len(frames: usize, from: u32, to: u32) -> FfiResult<usize> {
    if from == to {
        return Ok(frames);
    }
    let scaled = (frames as u128) * u128::from(to);
    usize::try_from(scaled.div_ceil(u128::from(from)))
        .map_err(|_| invalid_argument("resampled audio length overflows"))
}

/// Band-limited resampling from `from` Hz to `to` Hz.
///
/// Each output sample is a Kaiser-windowed sinc interpolation of the input
/// around its position. The cutoff sits just below the lower of the two
/// Nyquist frequencies, so downsampling removes what the new rate cannot hold
/// instead of folding it back as aliasing. Samples beyond either end count as
/// silence.
pub(super) fn resample(samples: &[f32], from: u32, to: u32) -> FfiResult<Vec<f32>> {
    if from == to {
        return Ok(samples.to_vec());
    }
    let length = resampled_len(samples.len(), from, to)?;
    let ratio = f64::from(to) / f64::from(from);
    let cutoff = ratio.min(1.0) * ROLLOFF;
    // Kernel half-width in input samples.
    let half_width = ZERO_CROSSINGS as f64 / cutoff;
    let table = kernel_table();
    let mut output = Vec::with_capacity(length);
    for index in 0..length {
        let position = index as f64 / ratio;
        let mut sum = 0.0_f64;
        // Weights over the whole window, inside the signal or not, so the
        // gain stays 1 for a constant signal and the ends fade to silence.
        let mut weights = 0.0_f64;
        let first = (position - half_width).ceil() as i64;
        let last = (position + half_width).floor() as i64;
        for tap in first..=last {
            let weight = kernel(table, (position - tap as f64) * cutoff);
            weights += weight;
            if let Some(sample) = usize::try_from(tap).ok().and_then(|tap| samples.get(tap)) {
                sum += weight * f64::from(*sample);
            }
        }
        output.push(if weights > 0.0 {
            (sum / weights) as f32
        } else {
            0.0
        });
    }
    Ok(output)
}

/// The windowed sinc at `x` zero crossings from its centre.
fn kernel(table: &[f64], x: f64) -> f64 {
    let position = x.abs() * TABLE_RESOLUTION as f64;
    let index = position as usize;
    if index + 1 >= table.len() {
        return 0.0;
    }
    let fraction = position - index as f64;
    table[index] + (table[index + 1] - table[index]) * fraction
}

fn kernel_table() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let entries = ZERO_CROSSINGS * TABLE_RESOLUTION + 1;
        let normalizer = bessel_i0(KAISER_BETA);
        (0..=entries)
            .map(|index| {
                let x = index as f64 / TABLE_RESOLUTION as f64;
                if x >= ZERO_CROSSINGS as f64 {
                    return 0.0;
                }
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                };
                let edge = x / ZERO_CROSSINGS as f64;
                let window = bessel_i0(KAISER_BETA * (1.0 - edge * edge).sqrt()) / normalizer;
                sinc * window
            })
            .collect()
    })
}

/// Modified Bessel function of the first kind, order zero (power series).
fn bessel_i0(x: f64) -> f64 {
    let half = x / 2.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..64 {
        let factor = half / k as f64;
        term *= factor * factor;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A RIFF/WAVE file around `samples` (already in the file's byte form).
    pub(in crate::preprocess) fn wav_bytes(
        tag: u16,
        channels: u16,
        sample_rate: u32,
        bits: u16,
        data: &[u8],
    ) -> Vec<u8> {
        let block_align = channels * bits / 8;
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate.to_le_bytes());
        fmt.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        let mut file = Vec::new();
        file.extend_from_slice(b"RIFF");
        file.extend_from_slice(&((4 + 8 + fmt.len() + 8 + data.len()) as u32).to_le_bytes());
        file.extend_from_slice(b"WAVE");
        file.extend_from_slice(b"fmt ");
        file.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        file.extend_from_slice(&fmt);
        file.extend_from_slice(b"data");
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
        file
    }

    pub(in crate::preprocess) fn pcm16(samples: &[i16]) -> Vec<u8> {
        samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect()
    }

    fn decode(bytes: &[u8]) -> (WavHeader, Vec<f32>) {
        let header = parse_header(bytes).unwrap();
        let samples = decode_mono(bytes, &header);
        (header, samples)
    }

    #[test]
    fn reads_each_sample_format_to_the_same_scale() {
        let cases = [
            (FORMAT_PCM, 8, vec![0x80, 0xC0, 0x40]),
            (FORMAT_PCM, 16, pcm16(&[0, 16_384, -16_384])),
            (
                FORMAT_PCM,
                24,
                vec![0, 0, 0, 0x00, 0x00, 0x40, 0x00, 0x00, 0xC0],
            ),
            (
                FORMAT_PCM,
                32,
                [0_i32, 1 << 30, -(1 << 30)]
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect(),
            ),
            (
                FORMAT_IEEE_FLOAT,
                32,
                [0.0_f32, 0.5, -0.5]
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect(),
            ),
            (
                FORMAT_IEEE_FLOAT,
                64,
                [0.0_f64, 0.5, -0.5]
                    .iter()
                    .flat_map(|sample| sample.to_le_bytes())
                    .collect(),
            ),
        ];
        for (tag, bits, data) in cases {
            let (header, samples) = decode(&wav_bytes(tag, 1, 8_000, bits, &data));
            assert_eq!(header.frames, 3, "{bits}-bit");
            assert_eq!(samples, vec![0.0, 0.5, -0.5], "{bits}-bit");
        }
    }

    #[test]
    fn averages_channels_to_mono() {
        let bytes = wav_bytes(1, 2, 16_000, 16, &pcm16(&[16_384, 0, -16_384, -16_384]));
        let (header, samples) = decode(&bytes);
        assert_eq!(header.frames, 2);
        assert_eq!(samples, vec![0.25, -0.5]);
    }

    #[test]
    fn reads_the_extensible_format_and_skips_other_chunks() {
        let data = pcm16(&[0, 16_384]);
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&FORMAT_EXTENSIBLE.to_le_bytes());
        fmt.extend_from_slice(&1_u16.to_le_bytes());
        fmt.extend_from_slice(&16_000_u32.to_le_bytes());
        fmt.extend_from_slice(&32_000_u32.to_le_bytes());
        fmt.extend_from_slice(&2_u16.to_le_bytes());
        fmt.extend_from_slice(&16_u16.to_le_bytes());
        fmt.extend_from_slice(&22_u16.to_le_bytes());
        fmt.extend_from_slice(&16_u16.to_le_bytes());
        fmt.extend_from_slice(&0_u32.to_le_bytes());
        fmt.extend_from_slice(&FORMAT_PCM.to_le_bytes());
        fmt.extend_from_slice(&[0; 14]);
        let mut file = b"RIFF\0\0\0\0WAVE".to_vec();
        // An odd-sized chunk before fmt, padded to an even length.
        file.extend_from_slice(b"LIST");
        file.extend_from_slice(&3_u32.to_le_bytes());
        file.extend_from_slice(b"abc\0");
        file.extend_from_slice(b"fmt ");
        file.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        file.extend_from_slice(&fmt);
        file.extend_from_slice(b"data");
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(&data);
        let (header, samples) = decode(&file);
        assert_eq!(header.sample_rate, 16_000);
        assert_eq!(samples, vec![0.0, 0.5]);
    }

    #[test]
    fn a_streamed_header_is_read_to_the_end_of_the_file() {
        let mut bytes = wav_bytes(1, 1, 16_000, 16, &pcm16(&[1, 2, 3]));
        let size_at = bytes.len() - 6 - 4;
        bytes[size_at..size_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        // A trailing odd byte is not a whole sample.
        bytes.push(0x7F);
        let (header, samples) = decode(&bytes);
        assert_eq!(header.frames, 3);
        assert_eq!(samples.len(), 3);
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        let refusals = [
            (b"OggS\0\0\0\0\0\0\0\0".to_vec(), "not a WAV file"),
            (b"RIFF\0\0\0\0WAVE".to_vec(), "no fmt chunk"),
            (wav_bytes(2, 1, 16_000, 4, &[0; 8]), "not supported"),
            (wav_bytes(1, 0, 16_000, 16, &[0; 8]), "channels"),
            (wav_bytes(1, 1, 0, 16, &[0; 8]), "sample rate"),
            (wav_bytes(1, 1, 16_000, 16, &[]), "no audio samples"),
        ];
        for (bytes, expected) in refusals {
            let (_, error) = parse_header(&bytes).unwrap_err();
            assert!(error.contains(expected), "{error}");
        }
    }

    fn tone(frequency: f64, rate: u32, seconds: f64) -> Vec<f32> {
        let count = (f64::from(rate) * seconds) as usize;
        (0..count)
            .map(|index| {
                (2.0 * std::f64::consts::PI * frequency * index as f64 / f64::from(rate)).sin()
                    as f32
            })
            .collect()
    }

    fn rms(samples: &[f32]) -> f64 {
        (samples
            .iter()
            .map(|sample| f64::from(*sample).powi(2))
            .sum::<f64>()
            / samples.len() as f64)
            .sqrt()
    }

    #[test]
    fn downsampling_keeps_what_fits_and_removes_what_would_alias() {
        let kept = resample(&tone(1_000.0, 48_000, 0.5), 48_000, 16_000).unwrap();
        assert_eq!(kept.len(), 8_000);
        let expected = tone(1_000.0, 16_000, 0.5);
        // Away from the ends, where the kernel runs past the signal.
        let worst = kept[200..7_800]
            .iter()
            .zip(&expected[200..7_800])
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f32, f32::max);
        assert!(worst < 2e-3, "worst error {worst}");

        // 12 kHz cannot exist at 16 kHz; it must not fold back to 4 kHz.
        let removed = resample(&tone(12_000.0, 48_000, 0.5), 48_000, 16_000).unwrap();
        assert!(rms(&removed[200..7_800]) < 1e-3, "{}", rms(&removed));
    }

    #[test]
    fn upsampling_interpolates_and_equal_rates_copy() {
        let up = resample(&tone(440.0, 8_000, 0.5), 8_000, 16_000).unwrap();
        assert_eq!(up.len(), 8_000);
        let expected = tone(440.0, 16_000, 0.5);
        let worst = up[400..7_600]
            .iter()
            .zip(&expected[400..7_600])
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f32, f32::max);
        assert!(worst < 2e-3, "worst error {worst}");

        let same = [0.1_f32, -0.2, 0.3];
        assert_eq!(resample(&same, 16_000, 16_000).unwrap(), same);
        assert_eq!(resampled_len(44_100, 44_100, 16_000).unwrap(), 16_000);
        assert_eq!(resampled_len(1, 44_100, 16_000).unwrap(), 1);
    }

    #[test]
    fn a_constant_signal_keeps_its_level() {
        let resampled = resample(&[0.5; 4_410], 44_100, 16_000).unwrap();
        assert!(resampled[100..1_500]
            .iter()
            .all(|sample| (sample - 0.5).abs() < 1e-4));
    }
}
