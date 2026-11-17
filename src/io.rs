//! I/Q sample sources: the [`SampleSource`] the demodulator reads, a source over any byte
//! stream ([`StreamSource`]), and with the `file` feature recordings ([`FileSource`]).

use num_complex::Complex32;
use std::io::{self, Read};
#[cfg(feature = "file")]
use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Seek, SeekFrom},
    path::Path,
};

/// Sample format of a byte stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    /// Interleaved int16 I/Q (PlutoSDR: 12-bit values, scaled by 1/2048).
    Cs16,
    /// Interleaved float32 I/Q.
    Cf32,
    /// Interleaved uint8 I/Q (RTL-SDR style, offset 127.5).
    Cu8,
}

impl SampleFormat {
    /// From its name: `cs16`, `cf32` (or `fc32`), `cu8`.
    pub fn parse(s: &str) -> Option<SampleFormat> {
        match s {
            "cs16" => Some(SampleFormat::Cs16),
            "cf32" | "fc32" => Some(SampleFormat::Cf32),
            "cu8" => Some(SampleFormat::Cu8),
            _ => None,
        }
    }
    /// Bytes of one complex sample.
    pub fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::Cs16 => 4,
            SampleFormat::Cf32 => 8,
            SampleFormat::Cu8 => 2,
        }
    }
}

/// A stream of complex baseband samples.
pub trait SampleSource: Send {
    /// Append up to `max` samples to `out`; returns the number appended, 0 at the end.
    fn read(&mut self, out: &mut Vec<Complex32>, max: usize) -> io::Result<usize>;
    /// Sample rate (Hz).
    fn sample_rate(&self) -> f64;
    /// RF centre frequency, if known (used to derive the sample clock error from the LO error).
    fn frequency(&self) -> Option<f64>;
}

/// Key=value sidecar written by the recorder (`<file>.txt`).
#[cfg(feature = "file")]
pub fn read_sidecar(path: &Path) -> HashMap<String, String> {
    let mut kv = HashMap::new();
    let mut p = path.as_os_str().to_owned();
    p.push(".txt");
    if let Ok(s) = std::fs::read_to_string(p) {
        for line in s.lines() {
            if let Some((k, v)) = line.split_once('=') {
                kv.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
    }
    kv
}

/// A recording: raw interleaved I/Q samples, described by an optional `<file>.txt` sidecar
/// (`format=cs16`, `sample_rate=…`, `frequency=…`).
#[cfg(feature = "file")]
pub struct FileSource {
    reader: BufReader<File>,
    format: SampleFormat,
    rate: f64,
    freq: Option<f64>,
    remaining: u64,
    raw: Vec<u8>,
}

#[cfg(feature = "file")]
impl FileSource {
    /// Opens `path`; format, rate and frequency default to the sidecar values (else cs16 at
    /// 9.2 MS/s). Reading starts `skip_s` seconds in and stops after `length_s` seconds.
    pub fn open(
        path: &Path,
        format: Option<SampleFormat>,
        rate: Option<f64>,
        freq: Option<f64>,
        skip_s: f64,
        length_s: Option<f64>,
    ) -> io::Result<FileSource> {
        let meta = read_sidecar(path);
        let format = format
            .or_else(|| meta.get("format").and_then(|f| SampleFormat::parse(f)))
            .unwrap_or(SampleFormat::Cs16);
        let rate = rate.or_else(|| meta.get("sample_rate").and_then(|r| r.parse().ok())).unwrap_or(9.2e6);
        let freq = freq.or_else(|| meta.get("frequency").and_then(|r| r.parse().ok()));
        let mut file = File::open(path)?;
        let bps = format.bytes_per_sample() as u64;
        let total = file.metadata()?.len() / bps;
        let first = ((skip_s * rate) as u64).min(total);
        file.seek(SeekFrom::Start(first * bps))?;
        let mut remaining = total - first;
        if let Some(l) = length_s {
            remaining = remaining.min((l * rate) as u64);
        }
        Ok(FileSource { reader: BufReader::with_capacity(1 << 20, file), format, rate, freq, remaining, raw: Vec::new() })
    }

    /// Samples left to read.
    pub fn remaining(&self) -> u64 {
        self.remaining
    }
}

#[cfg(feature = "file")]
impl SampleSource for FileSource {
    fn read(&mut self, out: &mut Vec<Complex32>, max: usize) -> io::Result<usize> {
        let n = (max as u64).min(self.remaining) as usize;
        if n == 0 {
            return Ok(0);
        }
        let bps = self.format.bytes_per_sample();
        self.raw.resize(n * bps, 0);
        let mut got = 0;
        while got < self.raw.len() {
            let r = self.reader.read(&mut self.raw[got..])?;
            if r == 0 {
                break;
            }
            got += r;
        }
        let n = got / bps;
        self.remaining = if got < self.raw.len() { 0 } else { self.remaining - n as u64 };
        convert(self.format, &self.raw[..n * bps], out);
        Ok(n)
    }

    fn sample_rate(&self) -> f64 {
        self.rate
    }

    fn frequency(&self) -> Option<f64> {
        self.freq
    }
}

/// Samples from a byte stream (stdin, a FIFO, a pipe from an SDR tool).
pub struct StreamSource<R: Read + Send> {
    reader: R,
    format: SampleFormat,
    rate: f64,
    freq: Option<f64>,
    raw: Vec<u8>,
    /// Bytes of an incomplete sample left from the previous read.
    carry: usize,
}

impl<R: Read + Send> StreamSource<R> {
    /// Samples of `format` from `reader`, at `rate` (Hz) and RF `freq` (Hz) if known.
    pub fn new(reader: R, format: SampleFormat, rate: f64, freq: Option<f64>) -> Self {
        StreamSource { reader, format, rate, freq, raw: Vec::new(), carry: 0 }
    }
}

impl<R: Read + Send> SampleSource for StreamSource<R> {
    fn read(&mut self, out: &mut Vec<Complex32>, max: usize) -> io::Result<usize> {
        let bps = self.format.bytes_per_sample();
        self.raw.resize(max * bps, 0);
        let mut got = self.carry;
        // at least one complete sample, as much as is available up to `max`
        while got < bps {
            let r = self.reader.read(&mut self.raw[got..])?;
            if r == 0 {
                return Ok(0);
            }
            got += r;
        }
        let n = got / bps;
        let start = out.len();
        convert(self.format, &self.raw[..n * bps], out);
        self.carry = got - n * bps;
        self.raw.copy_within(n * bps..got, 0);
        Ok(out.len() - start)
    }

    fn sample_rate(&self) -> f64 {
        self.rate
    }

    fn frequency(&self) -> Option<f64> {
        self.freq
    }
}

fn convert(format: SampleFormat, raw: &[u8], out: &mut Vec<Complex32>) {
    match format {
        SampleFormat::Cs16 => out.extend(raw.as_chunks::<4>().0.iter().map(|c| {
            Complex32::new(
                i16::from_le_bytes([c[0], c[1]]) as f32 / 2048.0,
                i16::from_le_bytes([c[2], c[3]]) as f32 / 2048.0,
            )
        })),
        SampleFormat::Cf32 => out.extend(raw.as_chunks::<8>().0.iter().map(|c| {
            Complex32::new(f32::from_le_bytes([c[0], c[1], c[2], c[3]]), f32::from_le_bytes([c[4], c[5], c[6], c[7]]))
        })),
        SampleFormat::Cu8 => out.extend(
            raw.as_chunks::<2>().0.iter().map(|c| Complex32::new((c[0] as f32 - 127.5) / 128.0, (c[1] as f32 - 127.5) / 128.0)),
        ),
    }
}
