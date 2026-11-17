//! Sample input: an `airspy_tcp` server or a recording (paced to real time), read on its own
//! thread into a bounded queue of chunks. The queue never blocks the input: when the decoder
//! falls behind, chunks are dropped (and counted), as a live receiver has to.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use airspy_net::{Control, Gain};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use dvbt2::io::{FileSource, SampleSource, StreamSource};
use num_complex::Complex32;
use rustfft::FftPlanner;

/// Samples per chunk (6.5 ms at 10 MS/s).
const CHUNK: usize = 1 << 16;
/// Queue length in chunks (about 1.7 s at 10 MS/s).
const QUEUE: usize = 256;
pub const SPECTRUM_BINS: usize = 2048;

#[derive(Clone, Debug)]
pub enum Input {
    /// `host:port` of an `airspy_tcp` server.
    Network(String),
    /// Recording with a sidecar (or explicit rate / frequency), looped.
    File { path: PathBuf, rate: Option<f64>, freq: Option<f64> },
}

impl Input {
    pub fn is_network(&self) -> bool {
        matches!(self, Input::Network(_))
    }

    pub fn describe(&self) -> String {
        match self {
            Input::Network(a) => format!("airspy_tcp {a}"),
            Input::File { path, .. } => format!("file {}", path.display()),
        }
    }
}

/// Tuner settings, applied on every (re)connect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuner {
    pub frequency: f64,
    pub gain: Gain,
    pub bias_tee: bool,
}

#[derive(Clone, Debug, Default)]
pub struct InputStats {
    pub connected: bool,
    pub sample_rate: f64,
    /// RF frequency of the samples (from the tuner or the recording).
    pub frequency: Option<f64>,
    pub samples: u64,
    pub dropped: u64,
    pub queued: usize,
    pub queue_capacity: usize,
    /// Measured input rate (samples/s) over the last second.
    pub measured_rate: f64,
    pub error: Option<String>,
}

pub struct Chunk {
    /// Tuning generation the samples were received in.
    pub generation: u64,
    pub samples: Vec<Complex32>,
}

/// State shared between the input thread and its users.
pub struct InputShared {
    pub stats: Mutex<InputStats>,
    /// Averaged power spectrum (dB, DC in the middle) and the time it was updated.
    pub spectrum: Mutex<(Vec<f32>, Instant)>,
    pub control: Mutex<Option<Control>>,
    pub tuner: Mutex<Tuner>,
    /// Incremented on every retune: samples of older generations are stale.
    pub generation: AtomicU64,
    pub stop: AtomicBool,
}

pub struct InputHandle {
    pub shared: Arc<InputShared>,
    pub chunks: Receiver<Chunk>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl InputHandle {
    pub fn start(input: Input, tuner: Tuner) -> InputHandle {
        let shared = Arc::new(InputShared {
            stats: Mutex::new(InputStats { queue_capacity: QUEUE, ..Default::default() }),
            spectrum: Mutex::new((Vec::new(), Instant::now())),
            control: Mutex::new(None),
            tuner: Mutex::new(tuner),
            generation: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        });
        let (tx, rx) = crossbeam_channel::bounded(QUEUE);
        let sh = shared.clone();
        let thread = std::thread::Builder::new()
            .name("input".into())
            .spawn(move || input_thread(input, sh, tx))
            .expect("spawn input thread");
        InputHandle { shared, chunks: rx, thread: Some(thread) }
    }

    /// Retunes (network input): the samples queued so far become stale.
    pub fn set_tuner(&self, t: Tuner) -> Result<(), String> {
        let old = std::mem::replace(&mut *self.shared.tuner.lock().unwrap(), t);
        let ctl = self.shared.control.lock().unwrap().clone();
        let Some(ctl) = ctl else { return Err("not connected".into()) };
        let r = (|| {
            if old.frequency != t.frequency {
                ctl.set_frequency(t.frequency)?;
                self.shared.stats.lock().unwrap().frequency = Some(t.frequency);
                self.shared.generation.fetch_add(1, Ordering::SeqCst);
            }
            if old.gain != t.gain {
                ctl.set_gain(t.gain)?;
            }
            if old.bias_tee != t.bias_tee {
                ctl.set_bias_tee(t.bias_tee)?;
            }
            Ok::<(), std::io::Error>(())
        })();
        r.map_err(|e| e.to_string())
    }
}

impl Drop for InputHandle {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            t.join().ok();
        }
    }
}

fn input_thread(input: Input, sh: Arc<InputShared>, tx: Sender<Chunk>) {
    let mut spec = Spectrum::new();
    while !sh.stop.load(Ordering::SeqCst) {
        let (mut src, paced): (Box<dyn SampleSource>, bool) = match open(&input, &sh) {
            Ok(s) => s,
            Err(e) => {
                let mut st = sh.stats.lock().unwrap();
                st.connected = false;
                st.error = Some(e);
                drop(st);
                sleep_unless_stopped(&sh, Duration::from_secs(2));
                continue;
            }
        };
        let rate = src.sample_rate();
        {
            let mut st = sh.stats.lock().unwrap();
            st.connected = true;
            st.error = None;
            st.sample_rate = rate;
            st.frequency = src.frequency();
        }
        let t0 = Instant::now();
        let mut read = 0u64;
        let (mut win_t, mut win_n) = (Instant::now(), 0u64);
        loop {
            if sh.stop.load(Ordering::SeqCst) {
                return;
            }
            let generation = sh.generation.load(Ordering::SeqCst);
            let mut buf = Vec::with_capacity(CHUNK);
            while buf.len() < CHUNK {
                let want = CHUNK - buf.len();
                match src.read(&mut buf, want) {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(e) => {
                        sh.stats.lock().unwrap().error = Some(e.to_string());
                        break;
                    }
                }
            }
            if buf.is_empty() {
                // end of the recording (loop) or connection lost (reconnect)
                if !input.is_network() {
                    break;
                }
                let mut st = sh.stats.lock().unwrap();
                st.connected = false;
                st.error.get_or_insert("connection closed".into());
                *sh.control.lock().unwrap() = None;
                break;
            }
            read += buf.len() as u64;
            win_n += buf.len() as u64;
            if paced {
                let due = t0 + Duration::from_secs_f64(read as f64 / rate);
                let now = Instant::now();
                if due > now {
                    std::thread::sleep(due - now);
                }
            }
            if let Some(s) = spec.push(&buf) {
                *sh.spectrum.lock().unwrap() = (s, Instant::now());
            }
            let n = buf.len() as u64;
            let dropped = tx.try_send(Chunk { generation, samples: buf }).is_err();
            let mut st = sh.stats.lock().unwrap();
            st.samples += n;
            if dropped {
                st.dropped += n;
            }
            st.queued = tx.len();
            let dt = win_t.elapsed().as_secs_f64();
            if dt >= 1.0 {
                st.measured_rate = win_n as f64 / dt;
                win_t = Instant::now();
                win_n = 0;
            }
        }
    }
}

fn open(input: &Input, sh: &InputShared) -> Result<(Box<dyn SampleSource>, bool), String> {
    match input {
        Input::Network(addr) => {
            let c = airspy_net::connect(addr).map_err(|e| format!("{addr}: {e}"))?;
            let t = *sh.tuner.lock().unwrap();
            // the server keeps its own settings between clients: apply ours
            c.control.set_frequency(t.frequency).map_err(|e| e.to_string())?;
            c.control.set_gain(t.gain).map_err(|e| e.to_string())?;
            c.control.set_bias_tee(t.bias_tee).map_err(|e| e.to_string())?;
            *sh.control.lock().unwrap() = Some(c.control.clone());
            sh.generation.fetch_add(1, Ordering::SeqCst);
            let src = StreamSource::new(c.samples, dvbt2::io::SampleFormat::Cs16, c.header.sample_rate, Some(t.frequency));
            Ok((Box::new(src), false))
        }
        Input::File { path, rate, freq } => {
            let s = FileSource::open(path, None, *rate, *freq, 0.0, None).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok((Box::new(s), true))
        }
    }
}

fn sleep_unless_stopped(sh: &InputShared, d: Duration) {
    let end = Instant::now() + d;
    while Instant::now() < end && !sh.stop.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Averaged power spectrum: one windowed FFT per chunk, published every 16 chunks.
struct Spectrum {
    fft: Arc<dyn rustfft::Fft<f32>>,
    window: Vec<f32>,
    acc: Vec<f32>,
    count: usize,
}

impl Spectrum {
    fn new() -> Spectrum {
        let n = SPECTRUM_BINS;
        let window = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect();
        Spectrum { fft: FftPlanner::new().plan_fft_forward(n), window, acc: vec![0.0; n], count: 0 }
    }

    fn push(&mut self, x: &[Complex32]) -> Option<Vec<f32>> {
        let n = SPECTRUM_BINS;
        if x.len() < n {
            return None;
        }
        let mut b: Vec<Complex32> = x[..n].iter().zip(&self.window).map(|(c, w)| c * w).collect();
        self.fft.process(&mut b);
        for (a, c) in self.acc.iter_mut().zip(&b) {
            *a += c.norm_sqr();
        }
        self.count += 1;
        if self.count < 16 {
            return None;
        }
        // window power gain and FFT size: a full scale tone reads about 0 dB
        let norm = 1.0 / (self.count as f32 * (n as f32 * 0.5).powi(2));
        let out = (0..n).map(|i| 10.0 * (self.acc[(i + n / 2) % n] * norm + 1e-20).log10()).collect();
        self.acc.iter_mut().for_each(|a| *a = 0.0);
        self.count = 0;
        Some(out)
    }
}

/// Samples for the demodulator from the chunk queue, for one tuning generation: reports the
/// end of the input when the tuning changes or the receiver stops.
pub struct ChunkSource {
    pub chunks: Receiver<Chunk>,
    pub shared: Arc<InputShared>,
    pub generation: u64,
    pub rate: f64,
    pub frequency: Option<f64>,
    pending: Vec<Complex32>,
    pos: usize,
}

impl ChunkSource {
    pub fn new(chunks: Receiver<Chunk>, shared: Arc<InputShared>, generation: u64, rate: f64, frequency: Option<f64>) -> Self {
        ChunkSource { chunks, shared, generation, rate, frequency, pending: Vec::new(), pos: 0 }
    }

    fn current(&self) -> bool {
        !self.shared.stop.load(Ordering::SeqCst) && self.shared.generation.load(Ordering::SeqCst) == self.generation
    }
}

impl SampleSource for ChunkSource {
    fn read(&mut self, out: &mut Vec<Complex32>, max: usize) -> std::io::Result<usize> {
        while self.pos >= self.pending.len() {
            if !self.current() {
                return Ok(0);
            }
            match self.chunks.recv_timeout(Duration::from_millis(100)) {
                Ok(c) if c.generation == self.generation => {
                    self.pending = c.samples;
                    self.pos = 0;
                }
                Ok(_) => {} // stale (before a retune)
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(0),
            }
        }
        let n = max.min(self.pending.len() - self.pos);
        out.extend_from_slice(&self.pending[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn sample_rate(&self) -> f64 {
        self.rate
    }

    fn frequency(&self) -> Option<f64> {
        self.frequency
    }
}
