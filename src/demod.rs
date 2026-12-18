//! OFDM demodulator: acquisition (P1), guard interval detection, P2/L1 decoding, symbol
//! tracking and channel estimation. Produces the equalised data cells of every T2 frame.
//!
//! Processing is frame based: the P2 symbol(s) are equalised with their own dense pilots and
//! give the L1 signalling; the data symbols of the frame are FFT'd and referred to the P2
//! symbol (common phase and timing drift removed symbol by symbol), then the channel is
//! estimated over the whole frame (time interpolation of the scattered pilots, delay centred
//! frequency interpolation) and the cells are equalised. The frequency and sample clock
//! corrections of the front end are updated once per frame.

use num_complex::Complex32;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

mod steady;

use crate::cell::Cell;
use crate::chanest::{mean_delay, FreqInterpolator};
use crate::dsp::{DcBlocker, Nco, Resampler};
use crate::error::{panic_message, Error};
use crate::fft::SymbolFft;
use crate::freq_deint::FreqDeinterleaver;
use crate::io::SampleSource;
use crate::l1::{L1Decoder, L1Post, L1Pre};
use crate::p1::{P1Detector, P1Signalling};
use crate::params::*;
use crate::pilots::{pn_chip, CarrierKind, FramePilots, SymbolMap};

/// Equalised data cells of one T2 frame (P2 data cells after the L1 signalling, data symbols,
/// frame closing symbol), in frame order.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FrameCells {
    /// Number of the frame since the demodulator started (1: the first).
    pub frame_no: u64,
    /// Frame structure.
    pub params: Arc<FrameParams>,
    /// L1-pre signalling of the frame.
    pub pre: Arc<L1Pre>,
    /// L1-post signalling of the frame (the dynamic part as received, repeated or predicted).
    pub post: Arc<L1Post>,
    /// Equalised data cells with their channel state information.
    pub cells: Vec<Cell>,
    /// Pilot based estimate of the noise variance of the unfaded channel.
    pub noise: f32,
    /// Symbol (upper 16 bits) and carrier (lower 16 bits) of every cell.
    pub origin: Arc<Vec<u32>>,
    /// Demodulator statistics after this frame.
    pub stats: DemodStats,
}

/// Demodulator statistics.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct DemodStats {
    /// T2 frames demodulated.
    pub frames: u64,
    /// Frames whose L1-pre could not be decoded.
    pub l1_pre_errors: u64,
    /// Frames whose L1-post could not be decoded.
    pub l1_post_errors: u64,
    /// Losses of lock.
    pub resyncs: u64,
    /// Frames that lost input samples (receiver overflow) and were demodulated around the gap.
    pub gaps: u64,
    /// Symbols destroyed by a disturbance (pilot phases unrelated to the previous symbol), erased.
    pub destroyed: u64,
    /// Total frequency offset (Hz).
    pub cfo_hz: f64,
    /// Sample clock offset (ppm).
    pub sco_ppm: f64,
    /// SNR at the continual pilots of the last frame (dB).
    pub snr_db: f32,
}

/// Demodulation setup of the P2 symbol(s) of one FFT size (independent of the L1 contents).
struct P2Config {
    params: Arc<FrameParams>,
    pilots: FramePilots,
    deint: FreqDeinterleaver,
    interp: FreqInterpolator,
    spacing: usize,
    /// MISO: interpolator of the pilots of one sign (every second P2 pilot)
    miso_interp: Option<FreqInterpolator>,
}

impl P2Config {
    fn new(params: Arc<FrameParams>) -> P2Config {
        let pilots = FramePilots::new(&params);
        let spacing = if params.fft == FftMode::K32 && !params.miso { 6 } else { 3 };
        let bw = interp_bandwidth(&params, spacing);
        P2Config {
            deint: FreqDeinterleaver::new(params.fft, params.c_p2),
            interp: FreqInterpolator::new(spacing, 12, bw),
            miso_interp: params.miso.then(|| FreqInterpolator::new(2 * spacing, 12, interp_bandwidth(&params, 2 * spacing))),
            pilots,
            params,
            spacing,
        }
    }
}

/// Symbol types for the common pilot lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SymKind {
    P2,
    Data(usize),
    Fc,
}

/// Demodulation setup of a frame whose L1-pre is known.
pub(crate) struct FrameConfig {
    params: Arc<FrameParams>,
    p2: P2Config,
    deint_data: FreqDeinterleaver,
    deint_fc: Option<FreqDeinterleaver>,
    interp: FreqInterpolator,
    /// MISO: interpolator of the grid pilots of one sign (every second grid carrier)
    miso_interp: Option<FreqInterpolator>,
    /// Taps on each side of the fitted (Wiener) frequency interpolator.
    interp_half: usize,
    /// Pilot positions shared by consecutive symbol kinds.
    common: HashMap<(SymKind, SymKind), Vec<u32>>,
    /// Tables for frames without disturbances.
    steady: Option<steady::Plan>,
    /// Origin of the cells of a frame, for the first P2 data cell it was made for.
    origin: std::sync::Mutex<Option<CellOrigin>>,
}

impl FrameConfig {
    pub(crate) fn new(params: FrameParams, interp_half: usize) -> FrameConfig {
        let params = Arc::new(params);
        let p2 = P2Config::new(params.clone());
        let (dx, dy) = params.pp.dx_dy();
        let mut kinds = vec![SymKind::P2];
        kinds.extend((0..dy).map(SymKind::Data));
        if params.fc {
            kinds.push(SymKind::Fc);
        }
        let map = |k: SymKind| -> &SymbolMap {
            match k {
                SymKind::P2 => &p2.pilots.p2,
                SymKind::Data(i) => &p2.pilots.data[i],
                SymKind::Fc => p2.pilots.fc.as_ref().unwrap(),
            }
        };
        let mut common = HashMap::new();
        for &a in &kinds {
            for &b in &kinds {
                let (ma, mb) = (map(a), map(b));
                // MISO: only pilots that transmitter 2 does not invert in either symbol (H1 + H2;
                // H1 - H2 can vanish, e.g. for equal paths)
                let l_of = |k: SymKind| match k {
                    SymKind::P2 => 0,
                    SymKind::Data(i) => params.n_p2 + i,
                    SymKind::Fc => params.symbols() - 1,
                };
                let c: Vec<u32> = (0..params.k_total as u32)
                    .filter(|&k| ma.pilot[k as usize] != 0.0 && mb.pilot[k as usize] != 0.0)
                    .filter(|&k| {
                        let k = k as usize;
                        !params.miso
                            || (k != 0
                                && k != params.k_total - 1
                                && !p2.pilots.tx2_inverted(&params, l_of(a), k)
                                && !p2.pilots.tx2_inverted(&params, l_of(b), k))
                    })
                    .collect();
                common.insert((a, b), c);
            }
        }
        let mut config = FrameConfig {
            steady: None,
            origin: std::sync::Mutex::new(None),
            deint_data: FreqDeinterleaver::new(params.fft, params.c_data),
            deint_fc: if params.fc { Some(FreqDeinterleaver::new(params.fft, params.n_fc)) } else { None },
            interp: FreqInterpolator::new(dx, 12, interp_bandwidth(&params, dx)),
            miso_interp: params.miso.then(|| FreqInterpolator::new(2 * dx, 12, interp_bandwidth(&params, 2 * dx))),
            interp_half,
            common,
            p2,
            params,
        };
        config.steady = steady::Plan::new(&config);
        config
    }

    /// Carrier of every data cell of symbol `l`.
    fn cell_carriers(&self, l: usize) -> impl Iterator<Item = u32> {
        let deint = match self.kind(l) {
            SymKind::P2 => &self.p2.deint,
            SymKind::Fc => self.deint_fc.as_ref().unwrap(),
            SymKind::Data(_) => &self.deint_data,
        };
        let data = &self.map(l).data;
        deint.positions(l).iter().map(|&i| data[i as usize])
    }

    /// Symbol and carrier of every cell of a frame: cells `p2_data` of the P2 symbols, then the
    /// data symbols.
    fn origin(&self, p2_data: &std::ops::Range<usize>) -> Arc<Vec<u32>> {
        let mut cached = self.origin.lock().unwrap();
        if let Some((r, o)) = &*cached
            && r == p2_data
        {
            return o.clone();
        }
        let mut origin = Vec::new();
        for l in 0..self.params.symbols() {
            let cells = self.cell_carriers(l).map(|k| ((l as u32) << 16) | k);
            if l < self.params.n_p2 {
                origin.extend(cells.skip(p2_data.start).take(p2_data.len()));
            } else {
                origin.extend(cells);
            }
        }
        let origin = Arc::new(origin);
        *cached = Some((p2_data.clone(), origin.clone()));
        origin
    }

    fn kind(&self, l: usize) -> SymKind {
        let p = &self.params;
        if l < p.n_p2 {
            SymKind::P2
        } else if p.fc && l == p.symbols() - 1 {
            SymKind::Fc
        } else {
            SymKind::Data(l % p.pp.dx_dy().1)
        }
    }

    fn map(&self, l: usize) -> &SymbolMap {
        self.p2.pilots.map(&self.params, l)
    }
}

/// Bandwidth of the frequency interpolation filter: the delay range of the guard interval
/// (plus margin) relative to the alias free range N/spacing of the pilot grid.
fn interp_bandwidth(p: &FrameParams, spacing: usize) -> f32 {
    let range = p.fft_size as f32 / spacing as f32;
    ((p.gi_len as f32 * 1.5 + 64.0) / range).clamp(0.3, 0.95)
}

struct Lock {
    sig: P1Signalling,
    /// Absolute position (T2 rate samples) of the P1 of the next frame to demodulate.
    p1_pos: f64,
    gi: Option<GuardInterval>,
    config: Option<Arc<FrameConfig>>,
    pre: Option<Arc<L1Pre>>,
    /// The last L1-post decoded, and frames since (0: this one).
    post: Option<Arc<L1Post>>,
    post_age: u32,
    p1_misses: u32,
    l1_misses: u32,
    /// End of the P1 of the last demodulated frame: a P1 found later must lie beyond it.
    min_p1: u64,
}

/// Equalised P2 cells of a frame.
struct P2Cells {
    cells: Vec<Complex32>,
    csi: Vec<f32>,
    origin: Vec<u32>,
    /// Mean channel delay (samples) from the P2 pilots.
    delay: f32,
    /// FFT outputs of the P2 symbols (reference for the data symbols).
    symbols: Vec<Vec<Complex32>>,
}

/// DVB-T2 OFDM demodulator: I/Q samples in, equalised cells of every T2 frame out.
///
/// See the [crate documentation](crate) for the overview.
pub struct Demodulator {
    fs_in: f64,
    /// Elementary sample rate 1/T of the channel bandwidth.
    fs_t2: f64,
    rf: Option<f64>,
    dc: DcBlocker,
    nco: Nco,
    rs: Resampler,
    raw: Vec<Complex32>,
    /// Raw input (after DC removal) kept while searching, to demodulate the first frame again
    /// with the frequency and clock corrections found on its P1.
    raw_hist: Vec<Complex32>,
    buf: Vec<Complex32>,
    /// Absolute index of buf[0].
    base: u64,
    eof: bool,
    p1: P1Detector,
    ffts: HashMap<usize, Arc<SymbolFft>>,
    p2_configs: HashMap<(FftMode, GuardInterval, bool), Arc<P2Config>>,
    lock: Option<Lock>,
    /// Frequency offset removed by the NCO, cycles per T2 sample.
    cfo: f64,
    /// Relative sample clock error (actual/nominal - 1) compensated by the resampler.
    sco: f64,
    /// Clock correction in use while the search buffer was filled.
    search_sco: f64,
    /// The lock was lost since the last frame: the equaliser forgets the typical symbol noise.
    new_lock: bool,
    frame_no: u64,
    l1: L1Decoder,
    stats: DemodStats,
    config: DemodConfig,
    /// T2-base and T2-Lite preambles seen while searching.
    seen: [u32; 2],
    stop: StopHandle,
}

/// T2 profile to demodulate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// T2-base, or T2-Lite when only T2-Lite preambles are found.
    #[default]
    Auto,
    /// T2-base only.
    Base,
    /// T2-Lite only.
    Lite,
}

/// Demodulator settings.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DemodConfig {
    /// Channel bandwidth (Hz): 1.7, 5, 6, 7, 8 (default) or 10 MHz.
    pub bandwidth_hz: f64,
    /// Profile to demodulate.
    pub profile: Profile,
    /// Channel interpolation length (see [`Effort`]).
    pub effort: Effort,
    /// Smooth the pilots in time, as wide as the measured channel allows (default); false:
    /// linear interpolation between pilots only.
    pub time_smoothing: bool,
    /// Thread pool for the parallel parts (FFTs, channel estimation, equalisation); None: the
    /// global rayon pool.
    pub thread_pool: Option<Arc<rayon::ThreadPool>>,
}

impl Default for DemodConfig {
    fn default() -> Self {
        DemodConfig { bandwidth_hz: 8e6, profile: Profile::Auto, effort: Effort::High, time_smoothing: true, thread_pool: None }
    }
}

/// Runs `f` in `pool`, or on the current thread with the global pool.
pub(crate) fn in_pool<R: Send>(pool: Option<&rayon::ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}

impl DemodConfig {
    /// Default settings for a channel bandwidth (Hz).
    pub fn with_bandwidth(bandwidth_hz: f64) -> Self {
        DemodConfig { bandwidth_hz, ..Default::default() }
    }
}

/// Stops a running [`Demodulator`] (or [`PushDemodulator`](crate::PushDemodulator)) from another thread: `run` returns
/// after delivering the frame in progress. A source blocked in `read` is not interrupted.
#[derive(Clone, Debug, Default)]
pub struct StopHandle(Arc<AtomicBool>);

impl StopHandle {
    /// Stops the demodulator (it finishes the frame in progress).
    pub fn stop(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    /// Whether `stop` was called.
    pub fn is_stopped(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Samples read at a time: the front end's buffers stay in the second level cache.
const READ_CHUNK: usize = 1 << 12;
/// Longest T2 frame (250 ms) plus a P1, at the T2 sample rate (8 MHz).
const SEARCH_LEN: usize = 2_300_000 + P1_LEN;

impl Demodulator {
    /// `fs_in`: input sample rate (Hz), `rf`: RF frequency (Hz; if known, the sample clock
    /// error is derived from the frequency error, which speeds up acquisition).
    pub fn new(fs_in: f64, rf: Option<f64>, config: DemodConfig) -> Result<Demodulator, Error> {
        let fs_t2 = t2_sample_rate(config.bandwidth_hz)
            .ok_or_else(|| Error::InvalidArgument(format!("channel bandwidth {} Hz", config.bandwidth_hz)))?;
        // below half the T2 rate the signal does not fit; far above it the 32 tap filter of the
        // resampler passes the neighbouring channels (decimate first)
        if !(fs_in.is_finite() && fs_in >= 0.5 * fs_t2 && fs_in <= 8.0 * fs_t2) {
            return Err(Error::InvalidArgument(format!("sample rate {fs_in} S/s for a {} Hz channel", config.bandwidth_hz)));
        }
        if rf.is_some_and(|f| !(f.is_finite() && f > 0.0)) {
            return Err(Error::InvalidArgument(format!("RF frequency {rf:?}")));
        }
        Ok(Demodulator {
            fs_in,
            fs_t2,
            rf,
            dc: DcBlocker::new(1e-5),
            nco: Nco::new(),
            rs: Resampler::new(fs_in / fs_t2, Self::band(fs_in, fs_t2)),
            raw: Vec::new(),
            raw_hist: Vec::new(),
            buf: Vec::new(),
            base: 0,
            eof: false,
            p1: P1Detector::new(),
            ffts: HashMap::new(),
            p2_configs: HashMap::new(),
            lock: None,
            cfo: 0.0,
            sco: 0.0,
            search_sco: 0.0,
            new_lock: false,
            frame_no: 0,
            l1: L1Decoder::new(),
            stats: DemodStats::default(),
            config,
            seen: [0, 0],
            stop: StopHandle::default(),
        })
    }

    /// The settings.
    pub fn config(&self) -> &DemodConfig {
        &self.config
    }

    /// Statistics so far (each [`FrameCells`] carries a copy as of that frame).
    pub fn stats(&self) -> &DemodStats {
        &self.stats
    }

    /// A handle that stops [`run`](Self::run) from another thread.
    pub fn stop_handle(&self) -> StopHandle {
        self.stop.clone()
    }

    /// Input sample rate and RF frequency.
    pub(crate) fn input_rate(&self) -> (f64, Option<f64>) {
        (self.fs_in, self.rf)
    }

    /// Half the bandwidth of the signal (27841 of 32768 carriers at most, with a margin for the
    /// frequency offset) relative to the input rate.
    fn band(fs_in: f64, fs_t2: f64) -> f64 {
        0.427 * fs_t2 / fs_in
    }

    fn fft(&mut self, n: usize) -> Arc<SymbolFft> {
        self.ffts.entry(n).or_insert_with(|| Arc::new(SymbolFft::new(n))).clone()
    }

    // ---- front end and sample buffer -------------------------------------------------------

    /// Makes samples up to absolute index `end` (exclusive) available. False at end of input.
    fn ensure(&mut self, src: &mut dyn SampleSource, end: u64) -> io::Result<bool> {
        while self.base + (self.buf.len() as u64) < end {
            if self.eof {
                return Ok(false);
            }
            if self.stop.is_stopped() {
                self.eof = true;
                return Ok(false);
            }
            self.raw.clear();
            if src.read(&mut self.raw, READ_CHUNK)? == 0 {
                self.eof = true;
                return Ok(false);
            }
            self.dc.process(&mut self.raw);
            if self.lock.is_none() {
                self.raw_hist.extend_from_slice(&self.raw);
            }
            self.nco.mix(&mut self.raw);
            self.rs.process(&self.raw, &mut self.buf);
        }
        Ok(true)
    }

    /// Appends `n` input samples to `raw`, without the DC offset. False at the end of the input.
    fn read_raw(&mut self, src: &mut dyn SampleSource, raw: &mut Vec<Complex32>, n: usize) -> io::Result<bool> {
        while raw.len() < n {
            if self.stop.is_stopped() {
                self.eof = true;
            }
            if self.eof {
                return Ok(false);
            }
            self.raw.clear();
            if src.read(&mut self.raw, READ_CHUNK.min(n - raw.len()))? == 0 {
                self.eof = true;
                return Ok(false);
            }
            self.dc.process(&mut self.raw);
            if self.lock.is_none() {
                self.raw_hist.extend_from_slice(&self.raw);
            }
            raw.extend_from_slice(&self.raw);
        }
        Ok(true)
    }

    fn discard_before(&mut self, abs: u64) {
        if abs > self.base {
            let n = ((abs - self.base) as usize).min(self.buf.len());
            self.buf.drain(..n);
            self.base += n as u64;
        }
        // raw history: keep what covers the buffered samples (plus the filter span)
        let keep = (self.buf.len() as f64 * self.rs.step) as usize + 256;
        if self.raw_hist.len() > keep {
            self.raw_hist.drain(..self.raw_hist.len() - keep);
        }
    }

    /// Resamples the buffered input again from `abs - margin` (T2 samples) on, with the current
    /// frequency and clock corrections. The new samples keep (approximately) their indices.
    fn regenerate(&mut self, abs: u64, margin: usize) {
        let old_step = self.fs_in / self.fs_t2 * (1.0 + self.search_sco);
        // raw index (from the end of the history) of T2 sample `abs`
        let from_end = (self.base + self.buf.len() as u64 - abs) as f64 * old_step;
        let start = (self.raw_hist.len() as f64 - from_end - margin as f64 * old_step).max(0.0) as usize;
        let mut raw = self.raw_hist[start..].to_vec();
        self.nco = Nco::new();
        self.nco.freq = self.cfo * self.fs_t2 / self.fs_in;
        self.nco.mix(&mut raw);
        self.rs = Resampler::new(self.rs.step, Self::band(self.fs_in, self.fs_t2));
        self.buf.clear();
        self.base = abs.saturating_sub(margin as u64);
        self.rs.process(&raw, &mut self.buf);
        self.raw_hist.clear();
    }

    fn slice(&self, start: u64, len: usize) -> &[Complex32] {
        let s = (start - self.base) as usize;
        &self.buf[s..s + len]
    }

    /// Applies a frequency correction (cycles per T2 sample) to future samples and to the
    /// buffered samples from absolute index `from` on.
    fn correct_cfo(&mut self, df: f64, from: u64) {
        self.cfo += df;
        self.nco.freq = self.cfo * self.fs_t2 / self.fs_in;
        let s = (from.saturating_sub(self.base) as usize).min(self.buf.len());
        let w = -2.0 * PI * df;
        let buffered = &mut self.buf[s..];
        for (i, x) in buffered.chunks_mut(1024).enumerate() {
            let ph = w * (i * 1024) as f64;
            crate::dsp::rotate(x, Complex32::new(ph.cos() as f32, ph.sin() as f32), Complex32::new(w.cos() as f32, w.sin() as f32));
        }
        // the samples to come continue with the phase the buffered ones end with
        self.nco.advance(w * buffered.len() as f64);
        self.update_stats_offsets();
    }

    fn set_sco(&mut self, sco: f64) {
        self.sco = sco.clamp(-2e-4, 2e-4);
        self.rs.step = self.fs_in / self.fs_t2 * (1.0 + self.sco);
        self.update_stats_offsets();
    }

    fn update_stats_offsets(&mut self) {
        self.stats.cfo_hz = self.cfo * self.fs_t2;
        self.stats.sco_ppm = self.sco * 1e6;
    }

    // ---- acquisition ---------------------------------------------------------------------

    /// Runs the demodulator until the source ends (or [`StopHandle::stop`]), calling `sink`
    /// for every frame.
    ///
    /// Two pipeline stages: synchronisation, L1 and symbol tracking of a frame on the calling
    /// thread, channel estimation and equalisation on a second thread while the next frame is
    /// demodulated.
    ///
    /// Errors: the source's, or [`Error::Internal`] when a stage failed (the demodulator is
    /// then unusable; a new one can take over the source).
    pub fn run(&mut self, src: &mut dyn SampleSource, sink: &mut dyn FnMut(FrameCells)) -> Result<(), Error> {
        if self.stop.is_stopped() {
            return Ok(());
        }
        let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<EqJob>(1);
        let (out_tx, out_rx) = std::sync::mpsc::sync_channel::<(FrameCells, Vec<(f64, f64)>)>(1);
        let pool = self.config.thread_pool.clone();
        let stage_pool = pool.clone();
        std::thread::scope(|scope| {
            let stage = std::thread::Builder::new()
                .name("dvbt2-equaliser".into())
                .spawn_scoped(scope, move || {
                    // relative pilot noise of typical data symbols, over frames
                    let mut symbol_noise: Option<f64> = None;
                    for job in job_rx {
                        let mut sn = symbol_noise;
                        let work = move || {
                            let out = job.equalise(&mut sn);
                            (out, sn)
                        };
                        let (out, sn) = in_pool(stage_pool.as_deref(), move || crate::urgent::install(work));
                        symbol_noise = sn;
                        if out_tx.send(out).is_err() {
                            break;
                        }
                    }
                })
                .map_err(Error::Io)?;
            let mut pending = false;
            let mut deliver = |dm: &mut Self, (frame, snr): (FrameCells, Vec<(f64, f64)>)| {
                dm.stats.snr_db = frame.stats.snr_db;
                if log::log_enabled!(log::Level::Debug) {
                    let db: Vec<String> =
                        snr.iter().map(|(s, n)| if *s > 0.0 { format!("{:.0}", 10.0 * (s / n).log10()) } else { "-".into() }).collect();
                    log::debug!("[debug] pilot SNR per symbol (dB): {}", db.join(" "));
                }
                sink(frame);
            };
            // the equaliser stage ended early: it failed
            let stage_failed = || Error::Internal("equaliser stage stopped".into());
            let res = loop {
                let mut job = None;
                // a failure (bug) must not unwind into the caller; the state is not trusted after it
                let more = catch_unwind(AssertUnwindSafe(|| {
                    let (dm, src, job) = (&mut *self, &mut *src, &mut job);
                    in_pool(pool.as_deref(), move || if dm.lock.is_none() { dm.search(src) } else { dm.frame(src, job) })
                }));
                let more = match more {
                    Ok(Ok(m)) => m,
                    Ok(Err(e)) => break Err(Error::Io(e)),
                    Err(p) => break Err(Error::Internal(format!("demodulator: {}", panic_message(&*p)))),
                };
                if let Some(job) = job {
                    if pending {
                        match out_rx.recv() {
                            Ok(r) => deliver(self, r),
                            Err(_) => break Err(stage_failed()),
                        }
                    }
                    if job_tx.send(job).is_err() {
                        break Err(stage_failed());
                    }
                    pending = true;
                } else if pending && self.lock.is_none() {
                    // the lock is lost: the search can take long on a live source, deliver
                    // the last frame now
                    match out_rx.recv() {
                        Ok(r) => deliver(self, r),
                        Err(_) => break Err(stage_failed()),
                    }
                    pending = false;
                }
                if !more {
                    break Ok(());
                }
            };
            drop(job_tx);
            if pending && let Ok(r) = out_rx.recv() {
                deliver(self, r);
            }
            drop(out_rx);
            match stage.join() {
                Err(p) => Err(Error::Internal(format!("equaliser: {}", panic_message(&*p)))),
                Ok(()) => res,
            }
        })
    }

    /// Looks for a decodable P1; returns false at the end of the input.
    fn search(&mut self, src: &mut dyn SampleSource) -> io::Result<bool> {
        let have = self.ensure(src, self.base + SEARCH_LEN as u64)?;
        if self.buf.len() < P1_LEN * 2 {
            return Ok(false);
        }
        let Some(det) = self.p1.detect_first(&self.buf, 0.4) else {
            let keep = self.buf.len().saturating_sub(P1_LEN) as u64;
            self.discard_before(self.base + keep);
            return Ok(have);
        };
        let decoded = if det.pos + P1_LEN <= self.buf.len() {
            self.p1.decode(&self.buf[det.pos..det.pos + P1_LEN], det.cfo_frac, 20)
        } else {
            None
        };
        let abs = self.base + det.pos as u64;
        match decoded {
            Some((sig, cfo, _)) if self.accept(sig.preamble, det.pos) => {
                log::info!(
                        "P1 at sample {abs}: {:?} {:?}, frequency offset {:+.0} Hz",
                        sig.preamble,
                        sig.fft,
                        (self.cfo + cfo) * self.fs_t2
                    );
                self.search_sco = self.sco;
                self.cfo += cfo;
                if let Some(rf) = self.rf {
                    // LO and sample clock derived from the same reference
                    self.set_sco(-self.cfo * self.fs_t2 / rf);
                }
                self.update_stats_offsets();
                // demodulate this frame again with the corrections, and find its P1 again
                let margin = 1024;
                self.regenerate(abs, margin);
                if !self.ensure(src, abs + (P1_LEN + margin) as u64)? {
                    return Ok(false);
                }
                // (a P1 at the very start of the input has less than the margin before it)
                let from = abs.saturating_sub(margin as u64).max(self.base);
                let len = ((abs + (P1_LEN + margin) as u64).min(self.base + self.buf.len() as u64) - from) as usize;
                let win = self.slice(from, len).to_vec();
                let abs = match self.p1.detect(&win, 0.4) {
                    Some(d) => {
                        let a = from + d.pos as u64;
                        self.correct_cfo(d.cfo_frac, a);
                        a
                    }
                    None => abs,
                };
                self.discard_before(abs);
                self.lock = Some(Lock {
                    sig,
                    p1_pos: abs as f64,
                    gi: None,
                    config: None,
                    pre: None,
                    post: None,
                    post_age: 0,
                    p1_misses: 0,
                    l1_misses: 0,
                    min_p1: 0,
                });
                Ok(true)
            }
            other => {
                if let Some((sig, _, _)) = other {
                    log::info!("P1 at sample {abs}: {:?} {:?} not supported (metric {:.2})", sig.preamble, sig.fft, det.metric);
                }
                self.discard_before(abs + P1_LEN as u64);
                Ok(have || self.buf.len() >= 2 * P1_LEN)
            }
        }
    }

    /// Whether to lock on a P1 with this preamble type found at `pos` in the search buffer
    /// (see `lite`).
    fn accept(&mut self, p: Preamble, pos: usize) -> bool {
        let lite = match p {
            Preamble::T2Siso | Preamble::T2Miso => false,
            Preamble::T2LiteSiso | Preamble::T2LiteMiso => true,
            _ => return false,
        };
        self.seen[lite as usize] += 1;
        match self.config.profile {
            Profile::Base => !lite,
            Profile::Lite => lite,
            Profile::Auto if !lite => true,
            // T2-Lite unless the signal also has T2-base frames (T2-Lite in FEF parts):
            // look for a T2-base P1 in the rest of the buffer
            Profile::Auto => self.seen[0] == 0 && !self.t2_base_follows(pos + P1_LEN),
        }
    }

    /// Whether the search buffer holds a T2-base P1 after `from`.
    fn t2_base_follows(&self, mut from: usize) -> bool {
        while from + P1_LEN <= self.buf.len() {
            let Some(d) = self.p1.detect_first(&self.buf[from..], 0.4) else { return false };
            let s = from + d.pos;
            if s + P1_LEN > self.buf.len() {
                return false;
            }
            if let Some((sig, _, _)) = self.p1.decode(&self.buf[s..s + P1_LEN], d.cfo_frac, 20)
                && matches!(sig.preamble, Preamble::T2Siso | Preamble::T2Miso)
            {
                return true;
            }
            from = s + P1_LEN;
        }
        false
    }

    fn lose_lock(&mut self, why: &str) {
        log::info!("lost lock: {why}");
        self.stats.resyncs += 1;
        if let Some(l) = &self.lock {
            let resume = l.p1_pos as u64 + P1_LEN as u64;
            self.discard_before(resume);
        }
        self.lock = None;
        self.new_lock = true;
    }

    /// Guard interval from the cyclic prefix of the first P2 symbol at `p2`.
    fn estimate_gi(&self, p2: u64, n: usize) -> Option<GuardInterval> {
        let x = self.slice(p2, n + n / 4);
        let mut cands: Vec<(usize, GuardInterval)> = GuardInterval::ALL.iter().map(|&g| (g.samples(n), g)).collect();
        cands.sort_by_key(|c| c.0);
        let mut begin = 0;
        let mut best = None;
        for (end, g) in cands {
            let mut c = Complex32::new(0.0, 0.0);
            let (mut e1, mut e2) = (0.0f32, 0.0f32);
            for i in begin..end {
                c += x[i] * x[i + n].conj();
                e1 += x[i].norm_sqr();
                e2 += x[i + n].norm_sqr();
            }
            let rho = c.norm() / ((e1 * e2).sqrt() + 1e-20);
            if rho > 0.5 {
                best = Some(g);
            }
            begin = end;
        }
        best
    }

    /// FFT of `n` samples starting at absolute index `start`; returns the `k_total` active carriers.
    fn demod_symbol(&self, fft: &SymbolFft, start: u64, n: usize, k_total: usize) -> Vec<Complex32> {
        symbol_spectrum(fft, self.slice(start, n), k_total)
    }

    fn p2_config(&mut self, fft: FftMode, gi: GuardInterval, miso: bool) -> Arc<P2Config> {
        self.p2_configs
            .entry((fft, gi, miso))
            .or_insert_with(|| {
                // the P2 layout does not depend on the pilot pattern; the P2 data cells of the
                // extended carrier mode are the same carriers as in the normal mode
                let p = [PilotPattern::PP2, PilotPattern::PP7, PilotPattern::PP1]
                    .iter()
                    .find_map(|&pp| FrameParams::new(fft, miso, false, gi, pp, Papr::None, 2))
                    .unwrap();
                Arc::new(P2Config::new(Arc::new(p)))
            })
            .clone()
    }

    // ---- frame processing ------------------------------------------------------------------

    /// Demodulates one T2 frame at the locked position. False at the end of the input.
    fn frame(&mut self, src: &mut dyn SampleSource, job: &mut Option<EqJob>) -> io::Result<bool> {
        let sig = self.lock.as_ref().unwrap().sig;
        let n = sig.fft.size();
        let Some(p1_pos) = self.refine_p1(src)? else { return Ok(!self.eof) };
        let p2 = p1_pos.round() as u64 + P1_LEN as u64;
        if !self.ensure(src, p2 + (n + n / 4) as u64)? {
            return Ok(false);
        }

        // guard interval: from the configuration, else estimated from the P2 cyclic prefix
        let config = self.lock.as_ref().unwrap().config.clone();
        let gi = match &config {
            Some(c) => c.params.gi,
            None => self.acquire_gi(p2, n),
        };
        let p2c = match &config {
            Some(_) => None,
            None => Some(self.p2_config(sig.fft, gi, sig.preamble.is_miso())),
        };
        let p2cfg: &P2Config = match (&config, &p2c) {
            (Some(c), _) => &c.p2,
            (None, Some(p)) => p,
            _ => unreachable!(),
        };
        let Some(p2cells) = self.demod_p2(src, p2cfg, p2, gi)? else { return Ok(false) };

        // L1 signalling and the frame configuration
        let Some((config, pre, post, noise)) = self.decode_l1(&sig, &p2cells, p2cfg, config.clone(), gi) else {
            return Ok(true);
        };
        let params = config.params.clone();
        let n_p2 = params.n_p2;
        let c_p2 = params.c_p2;
        let (pre_cells, post_cells) = (L1_PRE_CELLS / n_p2, pre.post_size as usize / n_p2);

        // the P2 cells after the L1 signalling carry data
        let p2_data = pre_cells + post_cells..c_p2;
        let (mut cells, mut csi) = (Vec::new(), Vec::new());
        for l in 0..n_p2 {
            let r = l * c_p2 + p2_data.start..(l + 1) * c_p2;
            cells.extend_from_slice(&p2cells.cells[r.clone()]);
            csi.extend_from_slice(&p2cells.csi[r]);
        }
        let origin = config.origin(&p2_data);

        // data symbols
        let delay = p2cells.delay;
        let Some(early) = self.start_ffts(src, &params, p2)? else { return Ok(false) };
        let gap = self.find_gap(src, &config.params, &post, p1_pos, p2)?;
        let Some((ys, track, erased)) = self.demod_data(src, &config, p2, p2cells.symbols, gap.as_ref(), early)? else {
            return Ok(false);
        };
        if log::log_enabled!(log::Level::Debug) {
            let t: Vec<String> = track.timing.iter().zip(&track.phase).map(|(t, p)| format!("{t:.2}/{p:.2}")).collect();
            log::debug!("[debug] timing/phase per symbol (samples/rad): {}", t.join(" "));
        }
        // the loops follow the tracking; the channel estimation and equalisation of the frame
        // run in the next pipeline stage, while the next frame is demodulated
        self.update_loops(&params, &post, p1_pos, &track, &track.reliable());

        self.stats.frames += 1;
        self.frame_no += 1;
        let frame = FrameCells { frame_no: self.frame_no, params, pre, post, cells: Vec::new(), noise, origin, stats: self.stats.clone() };
        *job = Some(EqJob {
            frame,
            config,
            symbols: ys,
            delay,
            p2_cells: (cells, csi),
            p2_data,
            erased,
            new_lock: std::mem::take(&mut self.new_lock),
            time_smoothing: self.config.time_smoothing,
        });
        Ok(true)
    }

    /// Input samples lost within this frame (receiver overflow, typically one USB buffer): the
    /// next P1 then comes early by the number lost. Looks for it before the data symbols are
    /// demodulated, and locates the gap with the cyclic prefixes of the symbols, read where they
    /// should be and where they are after the gap. None: no samples lost (or end of input).
    fn find_gap(&mut self, src: &mut dyn SampleSource, params: &FrameParams, post: &L1Post, p1_pos: f64, p2: u64) -> io::Result<Option<Gap>> {
        let period = frame_period(params, post);
        let pred = p1_pos + period;
        let win = 512u64;
        let pred_i = pred.round() as u64;
        let end = pred_i + P1_LEN as u64 + win;
        if !self.ensure(src, end)? {
            return Ok(None);
        }
        let from = pred_i - win;
        if self.p1.detect(self.slice(from, (end - from) as usize), 0.3).is_some() {
            return Ok(None);
        }
        let sig = self.lock.as_ref().unwrap().sig;
        // a P1 of this signal in [from, to): its position
        let find = |dm: &Self, from: u64, to: u64| -> Option<u64> {
            let d = dm.p1.detect(dm.slice(from, (to - from) as usize), 0.3)?;
            let at = from + d.pos as u64;
            let same = at + P1_LEN as u64 <= to
                && dm.p1.decode(dm.slice(at, P1_LEN), d.cfo_frac, 2).is_some_and(|(s, _, _)| s.preamble == sig.preamble && s.fft == sig.fft);
            same.then_some(at)
        };
        let min = p1_pos as u64 + P1_LEN as u64;
        let lost = match find(self, min, end) {
            Some(found) => pred - found as f64,
            // the gap took the next P1 with it: the one after tells how many samples were lost
            // (frames of equal length; not across a FEF part)
            None if post.fef.is_none() => {
                let end2 = end + period.round() as u64;
                if !self.ensure(src, end2)? {
                    return Ok(None);
                }
                match find(self, pred_i, end2) {
                    Some(found) => pred + period - found as f64,
                    None => return Ok(None),
                }
            }
            None => return Ok(None),
        };
        // within the frame: the next P1 might else have been missed for a different reason
        if !(32.0..0.5 * period).contains(&lost) {
            return Ok(None);
        }
        let lost = lost.round() as u64;
        // normalised correlation of the cyclic prefix of the symbol starting at `begin`
        let (n, gi) = (params.fft_size, params.gi_len);
        let rho = |begin: u64| -> f32 {
            if begin < self.base {
                return 0.0;
            }
            let x = self.slice(begin, n + gi);
            let (mut c, mut e0, mut e1) = (Complex32::new(0.0, 0.0), 0.0f32, 0.0f32);
            for i in gi / 8..gi {
                c += x[i + n] * x[i].conj();
                e0 += x[i].norm_sqr();
                e1 += x[i + n].norm_sqr();
            }
            c.norm() / (e0 * e1).sqrt().max(1e-30)
        };
        let n_p2 = params.n_p2;
        let (rn, rs): (Vec<f32>, Vec<f32>) = (0..params.symbols())
            .map(|l| {
                let begin = p2 + (l * (n + gi)) as u64;
                (rho(begin), if begin >= lost { rho(begin - lost) } else { 0.0 })
            })
            .unzip();
        // the gap: where the symbols stop matching at their place and start matching shifted
        let m = rn.len();
        let mut score: f32 = rn.iter().zip(&rs).map(|(a, b)| b - a).sum();
        let (mut best, mut b) = (score, 0);
        for i in 0..m {
            score += 2.0 * (rn[i] - rs[i]);
            if score > best {
                (best, b) = (score, i + 1);
            }
        }
        // symbols that straddle the gap or went with it match neither way
        let mut good: Vec<f32> = rn.iter().zip(&rs).map(|(a, b)| a.max(*b)).collect();
        good.sort_by(|a, b| a.total_cmp(b));
        let thr = 0.5 * good[m / 2];
        let mut e0 = b;
        while e0 > 0 && rn[e0 - 1] <= thr {
            e0 -= 1;
        }
        let mut e1 = b;
        while e1 < m && rs[e1] <= thr {
            e1 += 1;
        }
        // the P2 symbols are demodulated already: those after the gap are lost too
        let e1 = if e0 < n_p2 { e1.max(n_p2) } else { e1 };
        log::info!("{lost} samples lost in frame {}: symbols {e0}..{e1} erased (P2 first), {} after them read early", self.frame_no + 1, m - e1);
        self.stats.gaps += 1;
        Ok(Some(Gap { first: e1, erased: e0..e1, lost }))
    }

    /// Finds the P1 of the frame around its predicted position. None: lock lost or no input.
    fn refine_p1(&mut self, src: &mut dyn SampleSource) -> io::Result<Option<f64>> {
        let pred = self.lock.as_ref().unwrap().p1_pos;
        let win = 512u64;
        let pred_i = pred.round() as u64;
        let from = pred_i.saturating_sub(win).max(self.base);
        if !self.ensure(src, pred_i + P1_LEN as u64 + win)? {
            return Ok(None);
        }
        let mut det = self.p1.detect(self.slice(from, (pred_i + P1_LEN as u64 + win - from) as usize), 0.3);
        let mut from = from;
        let min_p1 = self.lock.as_ref().unwrap().min_p1.max(self.base);
        if det.is_none() && min_p1 < from {
            // input samples lost (receiver overflow): the P1 comes early, look back over the
            // buffered end of the previous frame. Only a P1 of this signal counts (not the P1
            // of a FEF part).
            from = min_p1;
            det = self.p1.detect(self.slice(from, (pred_i + P1_LEN as u64 + win - from) as usize), 0.3).filter(|d| {
                let start = from + d.pos as u64;
                start + P1_LEN as u64 <= self.base + self.buf.len() as u64
                    && self.p1.decode(self.slice(start, P1_LEN), d.cfo_frac, 2).is_some_and(|(s, _, _)| {
                        let sig = &self.lock.as_ref().unwrap().sig;
                        s.preamble == sig.preamble && s.fft == sig.fft
                    })
            });
        }
        match det {
            Some(d) => {
                let found = (from + d.pos as u64) as f64;
                // until the pilots track the frequency, pull it with the P1 estimate
                if self.lock.as_ref().unwrap().config.is_none() {
                    self.correct_cfo(0.5 * d.cfo_frac, found as u64);
                }
                let lock = self.lock.as_mut().unwrap();
                lock.p1_misses = 0;
                let err = found - pred;
                if err.abs() > 32.0 {
                    log::info!("P1 off by {err:+.0} samples");
                    lock.p1_pos = found;
                } else {
                    lock.p1_pos += 0.1 * err;
                }
            }
            None => {
                let lock = self.lock.as_mut().unwrap();
                lock.p1_misses += 1;
                if lock.p1_misses > 3 {
                    self.lose_lock("P1 missing");
                    return Ok(None);
                }
            }
        }
        Ok(Some(self.lock.as_ref().unwrap().p1_pos))
    }

    /// Guard interval (and fine frequency offset) of a frame before its L1 is known.
    fn acquire_gi(&mut self, p2: u64, n: usize) -> GuardInterval {
        let g = self.estimate_gi(p2, n).or(self.lock.as_ref().unwrap().gi).unwrap_or(GuardInterval::G1_8);
        self.lock.as_mut().unwrap().gi = Some(g);
        // fine frequency offset from the cyclic prefix (the P1 estimate can be off by tens of
        // Hz in multipath): x[i + N] = x[i] exp(j 2 pi df N)
        let len = g.samples(n);
        let x = self.slice(p2, n + len);
        let c: Complex32 = (len / 8..len).map(|i| x[i + n] * x[i].conj()).sum();
        let df = c.arg() as f64 / (2.0 * PI * n as f64);
        log::info!("guard interval {g:?}, fine frequency offset {:+.1} Hz", df * self.fs_t2);
        self.correct_cfo(df, p2);
        g
    }

    /// FFT position of symbol `l` of the frame whose first P2 symbol starts at `p2`: the
    /// window starts GI/8 into the guard interval (tolerance to pre-echoes and timing errors).
    fn symbol_start(p2: u64, l: usize, n: usize, gi_len: usize) -> u64 {
        let backoff = (gi_len / 8).max(1);
        p2 + (l * (n + gi_len) + gi_len - backoff) as u64
    }

    /// Demodulates and equalises the P2 symbols with their own pilots. None at end of input.
    fn demod_p2(&mut self, src: &mut dyn SampleSource, p2c: &P2Config, p2: u64, gi: GuardInterval) -> io::Result<Option<P2Cells>> {
        let pp = &p2c.params;
        let n = pp.fft_size;
        let gi_len = gi.samples(n);
        let fft = self.fft(n);
        let mut out = P2Cells {
            cells: Vec::with_capacity(pp.n_p2 * pp.c_p2),
            csi: Vec::with_capacity(pp.n_p2 * pp.c_p2),
            origin: Vec::with_capacity(pp.n_p2 * pp.c_p2),
            delay: 0.0,
            symbols: Vec::with_capacity(pp.n_p2),
        };
        let mut h = Vec::new();
        let map = &p2c.pilots.p2;
        for l in 0..pp.n_p2 {
            let start = Self::symbol_start(p2, l, n, gi_len);
            if !self.ensure(src, start + n as u64)? {
                return Ok(None);
            }
            let y = self.demod_symbol(&fft, start, n, pp.k_total);
            let sign = pn_sign(l);
            let grid: Vec<Complex32> = (0..pp.k_total).step_by(p2c.spacing).map(|k| y[k] / (map.pilot[k] * sign)).collect();
            let (c, s) = match &p2c.miso_interp {
                None => {
                    out.delay = mean_delay(&grid, p2c.spacing, n);
                    p2c.interp.run(&grid, out.delay, n, &mut h);
                    equalise(&y, &h, &map.data)
                }
                Some(mi) => {
                    // pilots of transmitter 2 inverted on every second one: H1 + H2 and H1 - H2
                    let sum: Vec<Complex32> = grid.iter().step_by(2).copied().collect();
                    let diff: Vec<Complex32> = grid.iter().skip(1).step_by(2).copied().collect();
                    out.delay = mean_delay(&sum, 2 * p2c.spacing, n);
                    let (mut hs, mut hd) = (Vec::new(), Vec::new());
                    interp_offset(mi, &sum, 0, out.delay, n, pp.k_total, &mut hs);
                    interp_offset(mi, &diff, p2c.spacing, out.delay, n, pp.k_total, &mut hd);
                    equalise_miso(&y, &hs, &hd, &map.data)
                }
            };
            append_deinterleaved(&p2c.deint, l, map, &c, &s, &mut out.cells, &mut out.csi, &mut out.origin);
            out.symbols.push(y);
        }
        Ok(Some(out))
    }

    /// Decodes the L1 signalling of the P2 cells and returns the frame configuration, L1-pre,
    /// L1-post and the noise variance. None when the frame cannot be demodulated.
    fn decode_l1(
        &mut self,
        sig: &P1Signalling,
        p2: &P2Cells,
        p2c: &P2Config,
        config: Option<Arc<FrameConfig>>,
        gi: GuardInterval,
    ) -> Option<FrameL1> {
        let n_p2 = p2c.params.n_p2;
        let c_p2 = p2c.params.c_p2;
        // L1-pre: the first 1840/N_P2 cells of every P2 symbol (BPSK), cell i in P2 symbol
        // i mod N_P2
        let pre_cells: Vec<(Complex32, f32)> =
            (0..L1_PRE_CELLS).map(|i| (i % n_p2) * c_p2 + i / n_p2).map(|i| (p2.cells[i], p2.csi[i])).collect();
        // noise variance from the imaginary part of the BPSK cells
        let noise = (2.0 * pre_cells.iter().map(|(c, s)| c.im * c.im * s).sum::<f32>() / pre_cells.len() as f32).max(1e-9);
        let pre_llr: Vec<f32> = pre_cells.iter().map(|(c, s)| 4.0 * c.re * s / noise).collect();
        // a CRC-valid L1-pre whose L1-post does not fit the P2 symbols is not used (corrupted
        // beyond the CRC, or not a valid signal)
        let decoded = self.l1.pre(&pre_llr);
        let decoded = decoded.filter(|p| L1_PRE_CELLS / n_p2 + p.post_size as usize / n_p2 <= c_p2);
        if log::log_enabled!(log::Level::Debug) {
            let snr = pre_cells.iter().map(|(_, s)| s).sum::<f32>() / pre_cells.len() as f32 / noise;
            log::debug!(
                "[debug] P2: GI {gi:?}, mean delay {:.1}, L1-pre SNR {:.1} dB, L1-pre {}",
                p2.delay,
                10.0 * snr.log10(),
                if decoded.is_some() { "ok" } else { "failed" }
            );
        }
        let pre = match decoded {
            Some(p) => {
                self.lock.as_mut().unwrap().l1_misses = 0;
                Arc::new(p)
            }
            None => {
                self.stats.l1_pre_errors += 1;
                let lock = self.lock.as_mut().unwrap();
                lock.l1_misses += 1;
                match lock.pre.clone() {
                    // the L1-pre is static: carry on with the last one for a few frames
                    Some(p) if lock.l1_misses <= 8 => p,
                    _ => {
                        if lock.pre.is_none() {
                            // retry the guard interval estimate
                            lock.gi = None;
                        }
                        self.lose_lock("L1-pre not decodable");
                        return None;
                    }
                }
            }
        };

        let config = match config {
            Some(c) if same_structure(&c.params, &pre) => c,
            _ => {
                let Some(p) = frame_params(sig, &pre) else {
                    log::warn!("unsupported configuration: {pre:?}");
                    self.lose_lock("unsupported L1-pre");
                    return None;
                };
                log::info!(
                        "T2 frame: {:?} GI {:?} {:?} {} carriers{}, PAPR {:?}, {} data symbols{}",
                        p.fft,
                        p.gi,
                        p.pp,
                        p.k_total,
                        if p.extended { " (extended)" } else { "" },
                        p.papr,
                        p.l_data,
                        if p.fc { " incl. frame closing" } else { "" }
                    );
                let c = Arc::new(FrameConfig::new(p, self.config.effort.interp_half()));
                self.lock.as_mut().unwrap().config = Some(c.clone());
                if gi != c.params.gi || c.params.k_total != p2c.params.k_total {
                    // P2 was demodulated with a wrong guard interval or without the carriers
                    // of the extended mode: do this frame again
                    return None;
                }
                c
            }
        };
        self.lock.as_mut().unwrap().pre = Some(pre.clone());

        // L1-post: the next L1_POST_SIZE/N_P2 cells of every P2 symbol, distributed likewise
        let (pre_n, post_n) = (L1_PRE_CELLS / n_p2, pre.post_size as usize / n_p2);
        let post_cells: Vec<(Complex32, f32)> = (0..post_n * n_p2)
            .map(|i| (i % n_p2) * c_p2 + pre_n + i / n_p2)
            .map(|i| (p2.cells[i], p2.csi[i]))
            .collect();
        let decoded = self.l1.post(&pre, &post_cells, noise);
        let lock = self.lock.as_mut().unwrap();
        let post = match decoded {
            Some(p) => {
                let p = Arc::new(p);
                lock.post = Some(p.clone());
                lock.post_age = 0;
                p
            }
            None => {
                self.stats.l1_post_errors += 1;
                lock.post_age += 1;
                match lock.post.clone() {
                    // the configurable L1-post is static; the dynamic part of this frame came
                    // with the last one when L1 is repeated, else it is predicted (frame index
                    // advanced, PLP positions as before), for a few frames
                    Some(last) if lock.post_age <= 8 => {
                        let mut p = (*last).clone();
                        p.dynamic = match &last.dynamic_next {
                            Some(next) if lock.post_age == 1 => next.clone(),
                            _ => {
                                let mut d = last.dynamic.clone();
                                d.frame_idx = (d.frame_idx + lock.post_age) % pre.num_t2_frames.max(1);
                                d
                            }
                        };
                        p.dynamic_next = None;
                        Arc::new(p)
                    }
                    _ => {
                        // cannot demodulate without the PLP configuration: skip the frame
                        lock.p1_pos += config.params.frame_len() as f64;
                        return None;
                    }
                }
            }
        };
        Some((config, pre, post, noise))
    }

    /// Reads the samples of the data symbols into the buffer and returns the spectra of the
    /// symbols, assuming no samples are lost. None at the end of the input.
    ///
    /// Every symbol is a job for the thread pool (mixing, resampling, FFT) started as soon as its
    /// samples are there: the front end would keep one thread busy.
    fn start_ffts(&mut self, src: &mut dyn SampleSource, params: &FrameParams, p2: u64) -> io::Result<Option<Vec<Option<Vec<Complex32>>>>> {
        let (n, k_total) = (params.fft_size, params.k_total);
        let fft = self.fft(n);
        let (tx, results) = std::sync::mpsc::channel();
        let early = EarlyFfts { results };
        let count = params.symbols() - params.n_p2;
        // samples announced so far (the buffer holds those before)
        let mut have = self.base + self.buf.len() as u64;
        for i in 0..count {
            let start = Self::symbol_start(p2, params.n_p2 + i, n, params.gi_len);
            let end = start + n as u64;
            let mut raw = Vec::new();
            if have < end {
                let need = self.rs.input_for((end - have) as usize);
                // (with room for the history of the resampler)
                raw.reserve_exact(need + 128);
                if !self.read_raw(src, &mut raw, need)? {
                    // the end of the input: what there is, for the buffer
                    drop(tx);
                    for (_, x, _) in early.finish(count) {
                        self.buf.extend(x);
                    }
                    self.nco.mix(&mut raw);
                    self.rs.process(&raw, &mut self.buf);
                    return Ok(None);
                }
            }
            let job = self.rs.defer(&mut self.nco, raw);
            let first = have;
            have += job.outputs as u64;
            // the samples of the symbol the buffer holds already (those at the start of the frame)
            let buffered = self.base + self.buf.len() as u64;
            let head = if start < buffered { self.buf[(start - self.base) as usize..].iter().take(n).copied().collect() } else { Vec::new() };
            let (tx, fft) = (tx.clone(), fft.clone());
            crate::urgent::spawn(move || {
                // (a panic here would abort the process; the caller misses the result)
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    let x = job.run();
                    let y = if head.len() == n {
                        Some(symbol_spectrum(&fft, &head, k_total))
                    } else if !head.is_empty() {
                        let mut all = head;
                        all.extend_from_slice(&x[..n - all.len()]);
                        Some(symbol_spectrum(&fft, &all, k_total))
                    } else {
                        // (guard intervals are longer than the sample or two a job may exceed)
                        start.checked_sub(first).and_then(|s| x.get(s as usize..s as usize + n)).map(|x| symbol_spectrum(&fft, x, k_total))
                    };
                    let _ = tx.send((i, x, y));
                }));
            });
        }
        drop(tx);
        let mut spectra = Vec::with_capacity(count);
        for (done, x, y) in early.finish(count) {
            assert!(done, "a front end job failed");
            self.buf.extend(x);
            spectra.push(y);
        }
        Ok(Some(spectra))
    }

    /// FFTs the data symbols of the frame, referring each one to the P2 symbol: the common
    /// phase and the linear phase (timing offset) against the previous symbol are removed.
    /// Returns all symbols of the frame (P2 first), the phase / timing track and which symbols
    /// are erased (lost with input samples, or destroyed by a disturbance of the receiver).
    #[allow(clippy::type_complexity)]
    fn demod_data(
        &mut self,
        src: &mut dyn SampleSource,
        config: &FrameConfig,
        p2: u64,
        p2_symbols: Vec<Vec<Complex32>>,
        gap: Option<&Gap>,
        early: Vec<Option<Vec<Complex32>>>,
    ) -> io::Result<Option<(Symbols, Track, Vec<bool>)>> {
        let params = &config.params;
        let n = params.fft_size;
        let fft = self.fft(n);
        let symbols = params.symbols();
        let kref = params.k_total as f64 / 2.0;
        let mut ys = p2_symbols;
        let mut track = Track::default();
        let mut erased: Vec<bool> = (0..symbols).map(|l| gap.is_some_and(|g| g.erased.contains(&l))).collect();
        for l in 0..params.n_p2 {
            if erased[l] {
                ys[l].iter_mut().for_each(|v| *v = Complex32::new(0.0, 0.0));
            }
        }
        // destroyed symbols in a row: after a few the disturbance lasts, the next symbol is
        // taken as the reference again
        let mut destroyed = 0;
        // pilot phase coherence of the good symbols of the frame (running average)
        let mut typical_coherence: Option<f32> = None;
        let (mut phase, mut slope) = (0.0f64, 0.0f64);
        // the symbol the next one is referred to (not one lost with input samples; none when
        // the P2 symbol was lost: the first symbol after the gap is the reference)
        let mut reference = Some(params.n_p2 - 1).filter(|&l| !erased[l]);
        // what refers every symbol to the P2 symbol: applied by the equaliser stage. (A symbol and
        // its reference are compared as received: the correction so far is the same for both.)
        let mut corrections = vec![Correction::default(); params.n_p2];
        // the FFTs of the data symbols are done but for those not where they were expected
        let starts: Vec<Option<u64>> = (params.n_p2..symbols)
            .map(|l| {
                (!erased[l]).then(|| {
                    let start = Self::symbol_start(p2, l, n, params.gi_len);
                    match gap {
                        Some(g) if l >= g.first => start - g.lost,
                        _ => start,
                    }
                })
            })
            .collect();
        if let Some(end) = starts.iter().flatten().max()
            && !self.ensure(src, end + n as u64)?
        {
            return Ok(None);
        }
        let (buf, base, k_total) = (&self.buf, self.base, params.k_total);
        let mut spectra: Vec<Option<Vec<Complex32>>> = starts
            .par_iter()
            .zip(early)
            .enumerate()
            .map(|(i, (s, early))| {
                s.map(|s| match early {
                    Some(y) if s == Self::symbol_start(p2, params.n_p2 + i, n, params.gi_len) => y,
                    _ => symbol_spectrum(&fft, &buf[(s - base) as usize..(s - base) as usize + n], k_total),
                })
            })
            .collect();
        for l in params.n_p2..symbols {
            if erased[l] {
                ys.push(vec![Complex32::new(0.0, 0.0); params.k_total]);
                corrections.push(Correction::default());
                track.push(phase, slope, n, 0.0);
                continue;
            }
            let mut y = spectra[l - params.n_p2].take().unwrap();
            // the residual against the correction of the previous symbol is small: it stays
            // within the unambiguous range of the phase slope
            let Some(last) = reference.filter(|_| destroyed < MAX_DESTROYED) else {
                destroyed = 0;
                reference = Some(l);
                track.push(phase, slope, n, 1.0);
                ys.push(y);
                corrections.push(Correction { phase, slope, gain: 1.0 });
                continue;
            };
            let slope_before = slope;
            // part of the slope applied already
            let mut applied = 0.0;
            let common = &config.common[&(config.kind(last), config.kind(l))];
            let (mp, mc) = (config.map(last), config.map(l));
            let (sp, sc) = (pn_sign(last), pn_sign(l));
            let prev = &ys[last];
            if last + 1 != l {
                // after a gap the position of the samples is known only to a few samples: the
                // timing offset may exceed the unambiguous range of the residual, search it
                let ds = search_slope(common, &y, prev, mc, mp, sc, sp, n, kref);
                rotate_linear(&mut y, 0.0, ds, kref);
                slope += ds;
                applied = ds;
            }
            let half = common.len() / 2;
            let mut acc = [Complex32::new(0.0, 0.0); 2];
            let mut kbar = [0.0f64; 2];
            // log amplitude ratio per pilot: sum and sum of squares
            let (mut lr, mut lr2) = (0.0f64, 0.0f64);
            let gain2 = corrections[last].gain * corrections[last].gain;
            for (i, &k) in common.iter().enumerate() {
                let k = k as usize;
                let power = |v: Complex32, p: f32| v.norm_sqr() * p * p + 1e-30;
                let r = 0.5 * (gain2 * power(prev[k], mc.pilot[k]) / power(y[k], mp.pilot[k])).ln() as f64;
                lr += r;
                lr2 += r * r;
                let c = (y[k] * (mc.pilot[k] * sc)) * (prev[k] * (mp.pilot[k] * sp)).conj();
                // unit weight per pilot: a pilot hit by interference cannot dominate
                acc[(i >= half) as usize] += c / (c.norm_sqr().sqrt() + 1e-20);
                kbar[(i >= half) as usize] += k as f64;
            }
            kbar[0] /= half.max(1) as f64;
            kbar[1] /= (common.len() - half).max(1) as f64;
            let ds = wrap_pi(acc[1].arg() as f64 - acc[0].arg() as f64) / (kbar[1] - kbar[0]);
            // pilots that no longer agree in phase with the reference symbol (0.95 and more at
            // any usable SNR): the symbol was destroyed (a glitch of the receiver, which can also
            // step the phase). Erased, and the next one is referred to the last good symbol.
            let coherence = (acc[0] + acc[1]).norm() / common.len().max(1) as f32;
            // relative to the coherence of the good symbols so far: at low SNR with few
            // continual pilots (1K, 2K) the typical value itself can be near MIN_COHERENCE
            let destroyed_now = coherence < MIN_COHERENCE && typical_coherence.is_some_and(|t| coherence < MIN_COHERENCE * t);
            if destroyed_now && !common.is_empty() {
                log::info!("frame {}: symbol {l} destroyed (pilot phase coherence {coherence:.2}), erased", self.frame_no + 1);
                self.stats.destroyed += 1;
                destroyed += 1;
                erased[l] = true;
                slope = slope_before;
                ys.push(vec![Complex32::new(0.0, 0.0); params.k_total]);
                corrections.push(Correction::default());
                track.push(phase, slope, n, 0.0);
                continue;
            }
            destroyed = 0;
            reference = Some(l);
            typical_coherence = Some(typical_coherence.map_or(coherence, |t| 0.8 * t + 0.2 * coherence));
            let dp = (acc[0] + acc[1]).arg() as f64 + ds * (kref - 0.5 * (kbar[0] + kbar[1]));
            // gain steps of the receiver (AGC): the symbols keep the gain of the P2 symbol, so
            // that the pilots can be interpolated in time. Only steps well above the channel's
            // drift (0.5 dB) and the estimation noise are corrected.
            let m = common.len().max(2) as f64;
            let mean = lr / m;
            let stderr = ((lr2 / m - mean * mean).max(0.0) / (m - 1.0)).sqrt();
            let step = mean.abs() > (0.5 / 20.0 * std::f64::consts::LN_10).max(4.0 * stderr);
            phase += dp;
            slope += ds;
            corrections.push(Correction { phase, slope: slope - applied, gain: if step { mean.exp() as f32 } else { 1.0 } });
            track.push(phase, slope, n, coherence);
            ys.push(y);
        }
        Ok(Some((Symbols { ys, corrections }, track, erased)))
    }

    /// Frequency and sample clock loops, and the position of the next frame.
    fn update_loops(&mut self, params: &FrameParams, post: &L1Post, p1_pos: f64, track: &Track, reliable: &[bool]) {
        let sym_len = params.symbol_len() as f64;
        // phase (rad) and timing (samples) advance per symbol, least squares over the reliable
        // symbols; no update when most are not (lost input samples, strong interference)
        let usable = reliable.iter().filter(|&&r| r).count() * 2 >= reliable.len();
        let (dphase, drift) = if usable {
            (ls_slope(&track.phase, reliable), ls_slope(&track.timing, reliable))
        } else {
            (0.0, 0.0)
        };
        let frame_len = frame_period(params, post);
        let next_p1 = p1_pos + frame_len + drift * frame_len / sym_len;
        let df = dphase / (2.0 * PI * sym_len);
        if log::log_enabled!(log::Level::Debug) {
            log::debug!(
                "[debug] frame {}: residual frequency {:+.2} Hz, drift {:+.4} samples/symbol, pilot SNR {:.1} dB, SCO {:+.3} ppm, next P1 {next_p1:.0}",
                self.frame_no + 1,
                df * self.fs_t2,
                drift,
                self.stats.snr_db,
                self.sco * 1e6
            );
        }
        self.correct_cfo(0.5 * df, next_p1.round() as u64);
        self.set_sco(self.sco + 0.5 * drift / sym_len);
        let lock = self.lock.as_mut().unwrap();
        lock.p1_pos = next_p1;
        lock.min_p1 = p1_pos as u64 + P1_LEN as u64;
        // keep half a frame before the next P1: after lost input samples it comes early
        self.discard_before((next_p1 - 0.5 * frame_len) as u64);
    }
}

/// Pilot phase coherence of a symbol with its reference below which it counts as destroyed
/// (and below this fraction of the typical coherence of the frame's good symbols).
const MIN_COHERENCE: f32 = 0.6;
/// Destroyed symbols in a row after which the next is taken as the new reference.
const MAX_DESTROYED: usize = 3;

/// Active carriers of the OFDM symbol `x` (FFT size samples), unitary scaling.
fn symbol_spectrum(fft: &SymbolFft, x: &[Complex32], k_total: usize) -> Vec<Complex32> {
    let n = x.len();
    fft.bins(x, (n - k_total) / 2 + 1 + n / 2, k_total)
}

/// Range of the P2 data cells and the origin of all cells of a frame with it.
type CellOrigin = (std::ops::Range<usize>, Arc<Vec<u32>>);

/// Samples and spectrum of a symbol.
type SymbolJob = (usize, Vec<Complex32>, Option<Vec<Complex32>>);

/// The front end jobs of the data symbols of a frame, under way in the thread pool.
struct EarlyFfts {
    results: std::sync::mpsc::Receiver<SymbolJob>,
}

impl EarlyFfts {
    /// Waits for all jobs: whether the job succeeded, its samples and spectrum, in order.
    fn finish(self, n: usize) -> Vec<(bool, Vec<Complex32>, Option<Vec<Complex32>>)> {
        use std::sync::mpsc::TryRecvError;
        let mut done = vec![(false, Vec::new(), None); n];
        loop {
            let (i, x, y) = match self.results.try_recv() {
                Ok(r) => r,
                Err(TryRecvError::Disconnected) => return done,
                // a thread of the pool takes part in the work (it may be the only one)
                Err(TryRecvError::Empty) if rayon::yield_now() == Some(rayon::Yield::Executed) => continue,
                Err(TryRecvError::Empty) => match self.results.recv() {
                    Ok(r) => r,
                    Err(_) => return done,
                },
            };
            done[i] = (true, x, y);
        }
    }
}

/// Phase, phase slope over the carriers (rad/carrier) and gain that refer a symbol to the P2 symbol.
#[derive(Clone, Copy)]
struct Correction {
    phase: f64,
    slope: f64,
    gain: f32,
}

impl Default for Correction {
    fn default() -> Self {
        Correction { phase: 0.0, slope: 0.0, gain: 1.0 }
    }
}

/// Spectra of all symbols of a frame and the corrections still to be applied to them.
struct Symbols {
    ys: Vec<Vec<Complex32>>,
    corrections: Vec<Correction>,
}

impl Symbols {
    fn corrected(self, kref: f64) -> Vec<Vec<Complex32>> {
        let Symbols { mut ys, corrections } = self;
        ys.par_iter_mut().zip(corrections).for_each(|(y, c)| {
            rotate_linear(y, c.phase, c.slope, kref);
            if c.gain != 1.0 {
                y.iter_mut().for_each(|v| *v *= c.gain);
            }
        });
        ys
    }
}

/// A demodulated frame for the equaliser stage.
struct EqJob {
    /// See `Demodulator::time_smoothing`.
    time_smoothing: bool,
    /// The frame, without its cells.
    frame: FrameCells,
    /// Data cells of the P2 symbols and their channel state, equalised with the P2 pilots.
    p2_cells: (Vec<Complex32>, Vec<f32>),
    config: Arc<FrameConfig>,
    symbols: Symbols,
    /// Mean channel delay from the P2 pilots.
    delay: f32,
    /// P2 cells of every P2 symbol after the L1 signalling.
    p2_data: std::ops::Range<usize>,
    erased: Vec<bool>,
    new_lock: bool,
}

impl EqJob {
    /// Channel estimation and equalisation of the data symbols. `symbol_noise`: relative pilot
    /// noise of typical data symbols over frames. Returns the frame and the pilot signal and
    /// noise power of every data symbol.
    fn equalise(self, symbol_noise: &mut Option<f64>) -> (FrameCells, Vec<(f64, f64)>) {
        let EqJob { mut frame, p2_cells, config, symbols, delay, p2_data, erased, new_lock, time_smoothing } = self;
        let ys = symbols.corrected(config.params.k_total as f64 / 2.0);
        if new_lock {
            *symbol_noise = None;
        }
        let n_p2 = config.params.n_p2;
        let steady = match &config.steady {
            Some(plan) if time_smoothing && erased.iter().all(|e| !e) => plan.equalise(&config, &ys, delay, *symbol_noise, p2_data.clone()),
            _ => None,
        };
        let (cells, snr, quartile) = steady.unwrap_or_else(|| {
            let ((mut cells, mut csi), mut origin) = (p2_cells, Vec::new());
            // (the origin of the P2 cells is in place already)
            origin.extend_from_slice(&frame.origin[..cells.len()]);
            let (mut snr, _, quartile) =
                equalise_frame(&config, &ys, delay, &mut cells, &mut csi, &mut origin, *symbol_noise, p2_data, &erased, time_smoothing);
            debug_assert!(origin == *frame.origin);
            if erased.iter().any(|&e| e) {
                // the cells of erased symbols carry nothing
                for (c, o) in csi.iter_mut().zip(&origin) {
                    if erased[(o >> 16) as usize] {
                        *c = 0.0;
                    }
                }
                for l in (n_p2..erased.len()).filter(|&l| erased[l]) {
                    snr[l - n_p2] = (0.0, 0.0);
                }
            }
            (cells.iter().zip(&csi).map(|(&c, &w)| Cell::new(c, w)).collect(), snr, quartile)
        });
        frame.cells = cells;
        // typical relative pilot noise of the symbols: follows genuine changes within a few
        // frames, a single frame hit by lost samples moves it little
        *symbol_noise = Some(symbol_noise.map_or(quartile, |t| 0.7 * t + 0.3 * quartile.min(4.0 * t)));
        let (sig_p, noise_p) = snr.iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        if noise_p > 0.0 {
            frame.stats.snr_db = (10.0 * (sig_p / noise_p).log10()) as f32;
        }
        (frame, snr)
    }
}

/// Input samples lost within a frame.
struct Gap {
    /// First symbol read `lost` samples early (the first after the gap).
    first: usize,
    /// Symbols lost with the samples or straddling the gap.
    erased: std::ops::Range<usize>,
    lost: u64,
}

/// Samples from the P1 of a frame to the P1 of the next T2 frame.
fn frame_period(params: &FrameParams, post: &L1Post) -> f64 {
    let mut frame_len = params.frame_len() as f64;
    // a FEF part follows every FEF_INTERVAL-th T2 frame (length in elementary periods)
    if let Some((_, len, interval)) = post.fef
        && interval > 0
        && (post.dynamic.frame_idx + 1).is_multiple_of(interval)
    {
        frame_len += ((post.fef_length_msb as u64) << 22 | len as u64) as f64;
    }
    frame_len
}

/// Phase slope (rad per carrier) of symbol `y` against `prev` over their common pilots, searched
/// over timing offsets of up to 32 samples.
#[allow(clippy::too_many_arguments)]
fn search_slope(
    common: &[u32],
    y: &[Complex32],
    prev: &[Complex32],
    mc: &SymbolMap,
    mp: &SymbolMap,
    sc: f32,
    sp: f32,
    n: usize,
    kref: f64,
) -> f64 {
    let c: Vec<(f64, Complex32)> = common
        .iter()
        .map(|&k| {
            let k = k as usize;
            let c = (y[k] * (mc.pilot[k] * sc)) * (prev[k] * (mp.pilot[k] * sp)).conj();
            (k as f64 - kref, c / (c.norm() + 1e-20))
        })
        .collect();
    let mut best = (0.0f32, 0.0f64);
    for i in -128..=128 {
        let ds = 2.0 * PI * (i as f64 * 0.25) / n as f64;
        let acc: Complex32 = c
            .iter()
            .map(|&(k, v)| {
                let ph = -ds * k;
                v * Complex32::new(ph.cos() as f32, ph.sin() as f32)
            })
            .sum();
        if acc.norm() > best.0 {
            best = (acc.norm(), ds);
        }
    }
    best.1
}

/// Per data symbol: pilot signal and noise power, equalised cells, channel state.
type Equalised = ((f64, f64), Vec<Complex32>, Vec<f32>);

/// Frame configuration, L1-pre, L1-post and noise variance of the P2 cells.
type FrameL1 = (Arc<FrameConfig>, Arc<L1Pre>, Arc<L1Post>, f32);

/// Common phase (rad) and timing (samples) of the data symbols relative to the P2 symbol.
#[derive(Default)]
struct Track {
    phase: Vec<f64>,
    timing: Vec<f64>,
    /// Pilot phase coherence with the reference symbol (0: erased, 1: the reference itself).
    coherence: Vec<f32>,
}

impl Track {
    fn push(&mut self, phase: f64, slope: f64, n: usize, coherence: f32) {
        self.phase.push(phase);
        // H(k) ~ exp(-j 2 pi k tau / N): slope = -2 pi tau / N
        self.timing.push(-slope * n as f64 / (2.0 * PI));
        self.coherence.push(coherence);
    }

    /// Symbols whose phase and timing are well measured: not erased, pilot phases coherent
    /// with the reference like those of the typical symbol of the frame.
    fn reliable(&self) -> Vec<bool> {
        let mut c: Vec<f32> = self.coherence.iter().copied().filter(|&c| c > 0.0).collect();
        c.sort_by(|a, b| a.total_cmp(b));
        let typical = c.get(c.len() / 2).copied().unwrap_or(1.0);
        self.coherence.iter().map(|&c| c > 0.0 && c >= 0.9 * typical).collect()
    }
}

/// Channel estimation over the data symbols of a frame and equalisation of their cells
/// (appended to `cells`, `csi`, `origin`). `ys`: all symbols of the frame referred to the P2
/// symbol. Returns the signal and noise power at the continual pilots of every data symbol,
/// which data symbols are reliable and the typical relative noise (see `weight_symbols`).
#[allow(clippy::too_many_arguments)]
fn equalise_frame(
    config: &FrameConfig,
    ys: &[Vec<Complex32>],
    delay: f32,
    cells: &mut Vec<Complex32>,
    csi: &mut Vec<f32>,
    origin: &mut Vec<u32>,
    typical: Option<f64>,
    p2_data: std::ops::Range<usize>,
    erased: &[bool],
    time_smoothing: bool,
) -> (Vec<(f64, f64)>, Vec<bool>, f64) {
    let n_p2 = config.params.n_p2;
    let base = cells.len();
    if let Some(mi) = &config.miso_interp {
        let (snr, csi_start) = equalise_miso_frame(config, ys, mi, delay, cells, csi, origin, erased);
        let (reliable, quartile) = weight_symbols(&snr, &csi_start, csi, typical);
        return (snr, reliable, quartile);
    }
    let mut use_pilots: Vec<bool> = erased.iter().map(|&e| !e).collect();
    let mut first = true;
    let mut fitted = None;
    // noise to signal ratio of the grid estimates: boosted pilots, averaged in time
    let nsr = typical.map_or(0.01, |t| (0.5 * t) as f32).clamp(1e-4, 1.0);
    loop {
        let grid = pilot_grid(config, ys, &use_pilots, erased, time_smoothing);
        // frequency interpolation fitted to the delay spread of the channel
        // (measured on the first pass, with all pilots)
        if first {
            let rows: Vec<&[Complex32]> = grid[n_p2..].iter().step_by(4).map(|r| &r[..]).collect();
            fitted = fit_interpolator(config, &rows, nsr);
        }
        let (interp, delay) = match &fitted {
            Some((i, d)) => (i, *d),
            None => (&config.interp, delay),
        };
        let (snr, csi_start) = equalise_symbols(config, ys, &grid, interp, delay, cells, csi, origin);
        let (reliable, quartile) = weight_symbols(&snr, &csi_start, csi, typical);
        // pilots of unreliable symbols spoil the time interpolation of their neighbours:
        // estimate again without them (once)
        let skip: Vec<usize> = (0..reliable.len()).filter(|&i| !reliable[i]).map(|i| i + n_p2).filter(|&l| use_pilots[l]).collect();
        if skip.is_empty() || skip.len() * 2 > reliable.len() || !first {
            if let Some((interp, delay)) = &fitted {
                reequalise_p2(config, ys, &grid, interp, *delay, p2_data, &mut cells[..], &mut csi[..]);
            }
            return (snr, reliable, quartile);
        }
        first = false;
        for l in skip {
            use_pilots[l] = false;
        }
        cells.truncate(base);
        csi.truncate(base);
        origin.truncate(base);
    }
}

/// MISO channel estimation and equalisation of the data symbols: the grid pilots of each
/// sign of transmitter 2 (H1 + H2, H1 - H2) interpolated in time on their own, then in
/// frequency on every second grid carrier. Returns as `equalise_symbols`.
#[allow(clippy::too_many_arguments)]
fn equalise_miso_frame(
    config: &FrameConfig,
    ys: &[Vec<Complex32>],
    interp: &FreqInterpolator,
    delay: f32,
    cells: &mut Vec<Complex32>,
    csi: &mut Vec<f32>,
    origin: &mut Vec<u32>,
    erased: &[bool],
) -> (Vec<(f64, f64)>, Vec<usize>) {
    let params = &config.params;
    let symbols = params.symbols();
    let (dx, _) = params.pp.dx_dy();
    let n = params.fft_size;
    let grid_len = (params.k_total - 1) / dx + 1;
    let zero = Complex32::new(0.0, 0.0);
    // [sign][symbol][grid carrier], linearly interpolated in time per sign
    let mut grids = [vec![vec![zero; grid_len]; symbols], vec![vec![zero; grid_len]; symbols]];
    for g in 0..grid_len {
        let k = g * dx;
        for (sign, grid) in grids.iter_mut().enumerate() {
            let mut last: Option<(usize, Complex32)> = None;
            let mut pending = Vec::new();
            for (l, y) in ys.iter().enumerate() {
                let p = config.map(l).pilot[k];
                // symbols lost with input samples or destroyed have no pilots
                if p == 0.0 || erased[l] || config.p2.pilots.tx2_inverted(params, l, k) != (sign == 1) {
                    pending.push(l);
                    continue;
                }
                let v = y[k] / (p * pn_sign(l));
                for &m in &pending {
                    grid[m][g] = match last {
                        Some((lp, vp)) => vp + (v - vp) * ((m - lp) as f32 / (l - lp) as f32),
                        None => v,
                    };
                }
                pending.clear();
                grid[l][g] = v;
                last = Some((l, v));
            }
            for &m in &pending {
                grid[m][g] = last.map(|x| x.1).unwrap_or_default();
            }
        }
    }
    let per_symbol: Vec<Equalised> = (params.n_p2..symbols)
        .into_par_iter()
        .map(|l| {
            let sum: Vec<Complex32> = grids[0][l].iter().step_by(2).copied().collect();
            let diff: Vec<Complex32> = grids[1][l].iter().skip(1).step_by(2).copied().collect();
            let (mut hs, mut hd) = (Vec::new(), Vec::new());
            interp_offset(interp, &sum, 0, delay, n, params.k_total, &mut hs);
            interp_offset(interp, &diff, dx, delay, n, params.k_total, &mut hd);
            let map = config.map(l);
            let s = pn_sign(l);
            // continual pilots off the grid (not inverted: H1 + H2)
            let (mut noise_acc, mut sig_acc) = (0.0f64, 0.0f64);
            for (k, &kind) in map.kind.iter().enumerate() {
                if kind == CarrierKind::Continual && k % dx != 0 {
                    let a = map.pilot[k] * s;
                    let e = ys[l][k] / a - hs[k];
                    noise_acc += (e.norm_sqr() * a * a) as f64;
                    sig_acc += hs[k].norm_sqr() as f64;
                }
            }
            let (c, sv) = equalise_miso(&ys[l], &hs, &hd, &map.data);
            ((sig_acc, noise_acc), c, sv)
        })
        .collect();
    let mut snr = Vec::with_capacity(symbols);
    let mut csi_start = Vec::with_capacity(symbols + 1);
    for (i, (sn, c, sv)) in per_symbol.into_iter().enumerate() {
        let l = params.n_p2 + i;
        csi_start.push(csi.len());
        snr.push(sn);
        let map = config.map(l);
        let deint = if config.kind(l) == SymKind::Fc { config.deint_fc.as_ref().unwrap() } else { &config.deint_data };
        append_deinterleaved(deint, l, map, &c, &sv, cells, csi, origin);
    }
    csi_start.push(csi.len());
    (snr, csi_start)
}

/// Pilot estimates on the grid of every Dx-th carrier (scattered, continual, P2 and frame
/// closing pilots of the symbols with `use_pilots`): smoothed in time (`smooth_pilots`), not
/// across `erased` symbols (lost input samples: the channel phase need not continue), then
/// linearly interpolated in time.
fn pilot_grid(config: &FrameConfig, ys: &[Vec<Complex32>], use_pilots: &[bool], erased: &[bool], smoothing: bool) -> Vec<Vec<Complex32>> {
    let params = &config.params;
    let symbols = params.symbols();
    let (dx, _) = params.pp.dx_dy();
    let grid_len = (params.k_total - 1) / dx + 1;
    // segment of every symbol: a new one after erased symbols
    let segment: Vec<usize> = erased
        .iter()
        .scan(0usize, |seg, &e| {
            *seg += e as usize;
            Some(*seg)
        })
        .collect();
    // the pilots (symbol, channel) of every grid carrier
    let seqs: Vec<Vec<(usize, Complex32)>> = (0..grid_len)
        .map(|g| {
            let k = g * dx;
            ys.iter()
                .enumerate()
                .filter(|&(l, _)| use_pilots[l] && config.map(l).pilot[k] != 0.0)
                .map(|(l, y)| (l, y[k] / (config.map(l).pilot[k] * pn_sign(l))))
                .collect()
        })
        .collect();
    // noise of the continual pilots (every symbol) relative to that of the scattered ones
    let map = config.map(params.n_p2.min(symbols - 1));
    let amp = |kind: CarrierKind| map.kind.iter().zip(&map.pilot).find(|(k, _)| **k == kind).map(|(_, p)| p.abs());
    let cp_noise = match (amp(CarrierKind::Scattered), amp(CarrierKind::Continual)) {
        (Some(sp), Some(cp)) if cp > 0.0 => (sp / cp).powi(2) as f64,
        _ => 1.0,
    };
    let (seqs, common) =
        if smoothing { smooth_in_time(seqs, &segment, cp_noise) } else { (seqs, vec![Complex32::new(1.0, 0.0); symbols]) };
    let mut full: Vec<Vec<Complex32>> = vec![vec![Complex32::new(0.0, 0.0); grid_len]; symbols];
    for (g, seq) in seqs.iter().enumerate() {
        let mut last: Option<(usize, Complex32)> = None;
        for &(l, v) in seq {
            match last {
                Some((lp, vp)) => {
                    for (m, row) in full.iter_mut().enumerate().take(l).skip(lp + 1) {
                        row[g] = vp + (v - vp) * ((m - lp) as f32 / (l - lp) as f32);
                    }
                }
                None => {
                    for row in full.iter_mut().take(l) {
                        row[g] = v;
                    }
                }
            }
            full[l][g] = v;
            last = Some((l, v));
        }
        if let Some((lp, vp)) = last {
            for row in full.iter_mut().skip(lp + 1) {
                row[g] = vp;
            }
        }
    }
    for (row, c) in full.iter_mut().zip(&common) {
        row.iter_mut().for_each(|v| *v *= c);
    }
    full
}

/// The pilots of every carrier smoothed in time, with the gain and phase common to all
/// carriers of each symbol divided out (receiver gain steps below what the tracking corrects,
/// residual phase, flat fading): measured per symbol over all its pilots, they are kept out of
/// the smoothing, which only averages the shape of the channel over the carriers, and
/// returned to be applied again. Unchanged pilots (and no common factors) when no smoothing
/// is worth it.
#[allow(clippy::type_complexity)]
fn smooth_in_time(seqs: Vec<Vec<(usize, Complex32)>>, segment: &[usize], cp_noise: f64) -> (Vec<Vec<(usize, Complex32)>>, Vec<Complex32>) {
    let symbols = segment.len();
    let one = Complex32::new(1.0, 0.0);
    let h0 = smoothing_width(&seqs, segment, cp_noise);
    if h0 == 0 {
        return (seqs, vec![one; symbols]);
    }
    let mut common = vec![one; symbols];
    let mut norm = seqs.clone();
    // against the fit the raw pilots allow: what the symbol has in common with its
    // neighbours' trend is the channel, what all its carriers deviate by together is common
    for _ in 0..2 {
        let mut num = vec![Complex32::new(0.0, 0.0); symbols];
        let mut den = vec![0.0f32; symbols];
        for seq in &norm {
            for (&(l, v), sm) in seq.iter().zip(smooth_pilots(seq, h0, segment)) {
                num[l] += v * sm.conj();
                den[l] += sm.norm_sqr();
            }
        }
        let c: Vec<Complex32> = num.iter().zip(&den).map(|(&n, &d)| if d > 0.0 && n.norm() > 0.0 { n / d } else { one }).collect();
        for (cl, c) in common.iter_mut().zip(&c) {
            *cl *= c;
        }
        for p in norm.iter_mut().flatten() {
            p.1 /= c[p.0];
        }
    }
    let h = smoothing_width(&norm, segment, cp_noise);
    if h == 0 {
        return (seqs, vec![one; symbols]);
    }
    let smoothed = norm
        .iter()
        .map(|seq| seq.iter().zip(smooth_pilots(seq, h, segment)).map(|(&(l, _), v)| (l, v)).collect())
        .collect();
    (smoothed, common)
}

/// Half width (pilots on either side) of the time smoothing of the pilots in this frame, from
/// the data, without a model of the channel (Mallows' Cp): a line through the 2h + 1 pilots
/// around pilot i misses the raw pilot by D(h) on average, the channel's change within the
/// window (bias) and the noise alike; its own error is then D(h) - sigma^2 + 2 sigma^2 /
/// (2h + 1) (the pilot's own noise counts with weight 1 / (2h + 1)), sigma^2 for none. A
/// static channel gets wide windows; a fast changing one (a moving receiver, any Doppler
/// spectrum) makes D(h) large and gets none. The noise is the smaller of two estimates from
/// third differences of the pilots, in time and in frequency: a changing channel can only
/// inflate the one, a long echo the other, and a noise too high would favour smoothing.
fn smoothing_width(seqs: &[Vec<(usize, Complex32)>], segment: &[usize], cp_noise: f64) -> usize {
    let noise = pilot_noise(seqs, segment, cp_noise);
    if noise <= 0.0 {
        return 0;
    }
    // D(h) over the scattered pilots (of every second carrier without continual pilots) with a
    // full window in their segment
    let mut dev = [0.0f64; MAX_PILOT_SMOOTHING + 1];
    let mut count = [0usize; MAX_PILOT_SMOOTHING + 1];
    for seq in seqs.iter().filter(|s| !continual(s)).step_by(2) {
        let sums = PilotSums::new(seq);
        for (i, &(l, v)) in seq.iter().enumerate() {
            for h in 1..=MAX_PILOT_SMOOTHING {
                let (lo, hi) = window(seq, segment, i, h);
                if lo + h != i || hi != i + h + 1 {
                    break;
                }
                dev[h] += (sums.fit(lo, hi, l) - v).norm_sqr() as f64;
                count[h] += 1;
            }
        }
    }
    // smoothing only for a clear gain (at least 3 dB at the pilots): between pilots the
    // estimate is interpolated, which adds to the bias of a window
    let mut best = (0usize, 0.5 * noise);
    for h in 1..=MAX_PILOT_SMOOTHING {
        if count[h] < 1000 {
            break;
        }
        let err = dev[h] / count[h] as f64 - noise + 2.0 * noise / (2 * h + 1) as f64;
        if err < best.1 {
            best = (h, err);
        }
    }
    best.0
}

/// Noise variance of the (scattered) pilots: the smallest from third differences (20 sigma^2
/// for noise alone) of equally spaced pilots in time on a carrier, per spacing (the continual
/// pilots on the grid, every symbol, see least of a changing channel; their noise is
/// `cp_noise` times that of the scattered ones), and in frequency in a symbol.
fn pilot_noise(seqs: &[Vec<(usize, Complex32)>], segment: &[usize], cp_noise: f64) -> f64 {
    let d3 = |w: &[Complex32]| (w[3] - 3.0 * w[2] + 3.0 * w[1] - w[0]).norm_sqr() as f64;
    // in time, per spacing: the closest spaced pilots (continual pilots on the grid, every
    // symbol) see the least of a changing channel
    let mut by_spacing = [(0.0f64, 0usize); 17];
    for w in seqs.iter().flat_map(|s| s.windows(4)) {
        let s = w[1].0 - w[0].0;
        if s <= 16 && w[2].0 - w[1].0 == s && w[3].0 - w[2].0 == s && segment[w[0].0] == segment[w[3].0] {
            by_spacing[s].0 += d3(&[w[0].1, w[1].1, w[2].1, w[3].1]);
            by_spacing[s].1 += 1;
        }
    }
    // spacing 1 (continual pilots): scaled to the scattered pilots' noise
    let time = by_spacing
        .iter()
        .enumerate()
        .filter(|(_, x)| x.1 >= 300)
        .map(|(s, x)| x.0 / x.1 as f64 / 20.0 / if s == 1 { cp_noise } else { 1.0 })
        .fold(f64::INFINITY, f64::min);
    // in frequency: the scattered pilots of each symbol over the grid carriers
    let symbols = segment.len();
    let mut by_symbol: Vec<Vec<(usize, Complex32)>> = vec![Vec::new(); symbols];
    for (g, seq) in seqs.iter().enumerate().filter(|(_, s)| !continual(s)) {
        for &(l, v) in seq {
            by_symbol[l].push((g, v));
        }
    }
    let (mut f, mut nf) = (0.0f64, 0usize);
    for w in by_symbol.iter().flat_map(|s| s.windows(4)) {
        let s = w[1].0 - w[0].0;
        if w[2].0 - w[1].0 == s && w[3].0 - w[2].0 == s {
            f += d3(&[w[0].1, w[1].1, w[2].1, w[3].1]);
            nf += 1;
        }
    }
    let freq = if nf > 0 { f / nf as f64 / 20.0 } else { f64::INFINITY };
    let noise = time.min(freq);
    if noise.is_finite() { noise } else { 0.0 }
}

/// A carrier of continual pilots (a pilot in most symbols; boosted more than the scattered ones).
fn continual(seq: &[(usize, Complex32)]) -> bool {
    seq.windows(2).filter(|w| w[1].0 - w[0].0 == 1).count() * 2 > seq.len()
}

/// Longest half width of the time smoothing of the pilots.
const MAX_PILOT_SMOOTHING: usize = 8;

/// Pilots `lo..hi` of a carrier within `h` of pilot `i` and in its segment.
fn window(seq: &[(usize, Complex32)], segment: &[usize], i: usize, h: usize) -> (usize, usize) {
    let seg = segment[seq[i].0];
    let mut lo = i.saturating_sub(h);
    while segment[seq[lo].0] != seg {
        lo += 1;
    }
    let mut hi = (i + h + 1).min(seq.len());
    while segment[seq[hi - 1].0] != seg {
        hi -= 1;
    }
    (lo, hi)
}

/// Prefix sums of the pilots of a carrier for least squares lines over any range of them.
struct PilotSums {
    n: Vec<f64>,
    t: Vec<f64>,
    tt: Vec<f64>,
    v: Vec<Complex32>,
    vt: Vec<Complex32>,
}

impl PilotSums {
    fn new(seq: &[(usize, Complex32)]) -> PilotSums {
        let m = seq.len() + 1;
        let mut s = PilotSums {
            n: Vec::with_capacity(m),
            t: Vec::with_capacity(m),
            tt: Vec::with_capacity(m),
            v: Vec::with_capacity(m),
            vt: Vec::with_capacity(m),
        };
        let (mut n, mut t, mut tt, mut v, mut vt) = (0.0, 0.0, 0.0, Complex32::new(0.0, 0.0), Complex32::new(0.0, 0.0));
        for p in seq {
            s.n.push(n);
            s.t.push(t);
            s.tt.push(tt);
            s.v.push(v);
            s.vt.push(vt);
            let x = p.0 as f64;
            n += 1.0;
            t += x;
            tt += x * x;
            v += p.1;
            vt += p.1 * x as f32;
        }
        s.n.push(n);
        s.t.push(t);
        s.tt.push(tt);
        s.v.push(v);
        s.vt.push(vt);
        s
    }

    /// The least squares line through pilots `lo..hi` at symbol `at`.
    fn fit(&self, lo: usize, hi: usize, at: usize) -> Complex32 {
        let (n, t, tt, v, vt) =
            (self.n[hi] - self.n[lo], self.t[hi] - self.t[lo], self.tt[hi] - self.tt[lo], self.v[hi] - self.v[lo], self.vt[hi] - self.vt[lo]);
        if n <= 0.0 {
            return Complex32::new(0.0, 0.0);
        }
        let tm = t / n;
        let vm = v / n as f32;
        let stt = tt - n * tm * tm;
        if stt <= 1e-9 {
            return vm;
        }
        let stv = vt - vm * t as f32;
        vm + stv * ((at as f64 - tm) / stt) as f32
    }
}

/// The pilots of a carrier, each replaced by a least squares line through it and up to `h`
/// pilots on either side in the same segment, evaluated at its symbol.
fn smooth_pilots(seq: &[(usize, Complex32)], h: usize, segment: &[usize]) -> Vec<Complex32> {
    if h == 0 {
        return seq.iter().map(|p| p.1).collect();
    }
    let sums = PilotSums::new(seq);
    (0..seq.len())
        .map(|i| {
            let (lo, hi) = window(seq, segment, i, h);
            sums.fit(lo, hi, seq[i].0)
        })
        .collect()
}

/// Frequency interpolation and equalisation of the data symbols, appending their cells.
/// Returns the signal and noise power at the continual pilots off the grid of every data
/// symbol, and where the channel state of every symbol starts in `csi` (plus the end).
#[allow(clippy::too_many_arguments)]
fn equalise_symbols(
    config: &FrameConfig,
    ys: &[Vec<Complex32>],
    grid: &[Vec<Complex32>],
    interp: &FreqInterpolator,
    delay: f32,
    cells: &mut Vec<Complex32>,
    csi: &mut Vec<f32>,
    origin: &mut Vec<u32>,
) -> (Vec<(f64, f64)>, Vec<usize>) {
    let params = &config.params;
    let n = params.fft_size;
    let symbols = params.symbols();
    let (dx, _) = params.pp.dx_dy();
    let per_symbol: Vec<Equalised> = (params.n_p2..symbols)
        .into_par_iter()
        .map(|l| {
            let mut h = Vec::new();
            interp.run(&grid[l], delay, n, &mut h);
            let map = config.map(l);
            let s = pn_sign(l);
            let (mut noise_acc, mut sig_acc) = (0.0f64, 0.0f64);
            for (k, &kind) in map.kind.iter().enumerate() {
                if kind == CarrierKind::Continual && k % dx != 0 {
                    let a = map.pilot[k] * s;
                    let e = ys[l][k] / a - h[k];
                    noise_acc += (e.norm_sqr() * a * a) as f64;
                    sig_acc += h[k].norm_sqr() as f64;
                }
            }
            let (c, sv) = equalise(&ys[l], &h, &map.data);
            ((sig_acc, noise_acc), c, sv)
        })
        .collect();
    let mut snr = Vec::with_capacity(symbols);
    let mut csi_start = Vec::with_capacity(symbols + 1);
    for (i, (sn, c, sv)) in per_symbol.into_iter().enumerate() {
        let l = params.n_p2 + i;
        csi_start.push(csi.len());
        snr.push(sn);
        let map = config.map(l);
        let deint = if config.kind(l) == SymKind::Fc { config.deint_fc.as_ref().unwrap() } else { &config.deint_data };
        append_deinterleaved(deint, l, map, &c, &sv, cells, csi, origin);
    }
    csi_start.push(csi.len());
    (snr, csi_start)
}

/// Equalises the P2 symbols again with the frame's channel estimate and overwrites their data
/// cells (P2 cells `p2_data` of every P2 symbol, after the L1 signalling) at the start of
/// `cells` and `csi`: the P2 symbols alone give a noisier estimate.
#[allow(clippy::too_many_arguments)]
fn reequalise_p2(
    config: &FrameConfig,
    ys: &[Vec<Complex32>],
    grid: &[Vec<Complex32>],
    interp: &FreqInterpolator,
    delay: f32,
    p2_data: std::ops::Range<usize>,
    cells: &mut [Complex32],
    csi: &mut [f32],
) {
    let params = &config.params;
    let p2 = &config.p2;
    let mut h = Vec::new();
    let mut off = 0;
    for l in 0..params.n_p2 {
        interp.run(&grid[l], delay, params.fft_size, &mut h);
        let map = &p2.pilots.p2;
        let (c, sv) = equalise(&ys[l], &h, &map.data);
        let (mut pc, mut ps, mut po) = (Vec::new(), Vec::new(), Vec::new());
        append_deinterleaved(&p2.deint, l, map, &c, &sv, &mut pc, &mut ps, &mut po);
        let n = p2_data.len();
        cells[off..off + n].copy_from_slice(&pc[p2_data.clone()]);
        csi[off..off + n].copy_from_slice(&ps[p2_data.clone()]);
        off += n;
    }
}

/// Frequency interpolator matched to the delay spread measured on `rows` of the pilot grid of the
/// frame, and the delay centre. None when the profile is unclear.
fn fit_interpolator(config: &FrameConfig, rows: &[&[Complex32]], nsr: f32) -> Option<(FreqInterpolator, f32)> {
    let params = &config.params;
    let (dx, _) = params.pp.dx_dy();
    let range = params.fft_size as f32 / dx as f32;
    let bins = (rows[0].len() * 2).next_power_of_two();
    let pdp = crate::chanest::delay_profile(rows, bins);
    let (centre, width) = crate::chanest::delay_span(&pdp, range)?;
    // margin for timing drift and taps below the detection threshold
    let margin = (0.01 * range).max(32.0);
    let bw = ((width + 2.0 * margin) / range).clamp(0.02, 0.95);
    let half = config.interp_half;
    Some((FreqInterpolator::wiener(dx, half, bw, nsr), centre))
}

/// Lowers the channel state of symbols whose continual pilots are much noisier than those of
/// the frame (impulsive interference, phase or gain steps of the receiver), so that their
/// cells count as unreliable instead of producing confidently wrong LLRs.
/// `typical`: relative pilot noise of good symbols in earlier frames, which stays the
/// reference when most symbols of this frame are hit. Returns which symbols are reliable and
/// the typical relative noise of this frame (lower quartile).
fn weight_symbols(snr: &[(f64, f64)], csi_start: &[usize], csi: &mut [f32], typical: Option<f64>) -> (Vec<bool>, f64) {
    let mut sorted: Vec<f64> = snr.iter().filter(|p| p.0 > 0.0).map(|&(s, n)| n / s).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let quartile = sorted.get(sorted.len() / 4).copied().unwrap_or(0.0);
    // symbols without continual pilots off the grid (frame closing symbol): typical
    let rel: Vec<f64> = snr.iter().map(|&(s, n)| if s > 0.0 { n / s } else { quartile }).collect();
    // a genuine SNR drop raises the reference within a few frames (see update_loops)
    let reference = typical.map_or(quartile, |t| quartile.min(2.0 * t));
    if reference <= 0.0 {
        return (vec![true; rel.len()], quartile);
    }
    for (l, &r) in rel.iter().enumerate() {
        // below 2.5 times the reference: estimation noise
        if r > 2.5 * reference {
            let w = (reference / r) as f32;
            for c in &mut csi[csi_start[l]..csi_start[l + 1]] {
                *c *= w;
            }
        }
    }
    (rel.iter().map(|&r| r <= 5.0 * reference).collect(), quartile)
}

/// Frequency deinterleaves the data cells of symbol `l` and appends them with their channel
/// state and origin.
#[allow(clippy::too_many_arguments)]
fn append_deinterleaved(
    deint: &FreqDeinterleaver,
    l: usize,
    map: &SymbolMap,
    c: &[Complex32],
    s: &[f32],
    cells: &mut Vec<Complex32>,
    csi: &mut Vec<f32>,
    origin: &mut Vec<u32>,
) {
    let base = cells.len();
    cells.resize(base + c.len(), Complex32::new(0.0, 0.0));
    csi.resize(base + c.len(), 0.0);
    origin.resize(base + c.len(), 0);
    deint.apply(l, c, &mut cells[base..]);
    deint.apply(l, s, &mut csi[base..]);
    let o: Vec<u32> = map.data.iter().map(|&k| ((l as u32) << 16) | k).collect();
    deint.apply(l, &o, &mut origin[base..]);
}

/// Multiplies y[k] by exp(-j (phase + slope (k - kref))).
fn rotate_linear(y: &mut [Complex32], phase: f64, slope: f64, kref: f64) {
    if phase == 0.0 && slope == 0.0 {
        return;
    }
    let step = Complex32::from_polar(1.0, -slope as f32);
    for (c, y) in y.chunks_mut(512).enumerate() {
        let ph = -(phase + slope * ((c * 512) as f64 - kref));
        crate::dsp::rotate(y, Complex32::new(ph.cos() as f32, ph.sin() as f32), step);
    }
}

fn wrap_pi(x: f64) -> f64 {
    x - (x / (2.0 * PI)).round() * 2.0 * PI
}

/// Least squares slope of `v` against its index, over the entries selected by `mask`.
fn ls_slope(v: &[f64], mask: &[bool]) -> f64 {
    let pts: Vec<(f64, f64)> = v.iter().zip(mask).enumerate().filter(|(_, (_, m))| **m).map(|(i, (&y, _))| (i as f64, y)).collect();
    if pts.len() < 2 {
        return 0.0;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for &(x, y) in &pts {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx) * (x - mx);
    }
    sxy / sxx
}

fn pn_sign(l: usize) -> f32 {
    if pn_chip(l) {
        -1.0
    } else {
        1.0
    }
}

/// Equalised data cells and |H|^2 of the data carriers `data` of symbol `y`.
fn equalise(y: &[Complex32], h: &[Complex32], data: &[u32]) -> (Vec<Complex32>, Vec<f32>) {
    let mut c = Vec::with_capacity(data.len());
    let mut s = Vec::with_capacity(data.len());
    for &k in data {
        let k = k as usize;
        let hk = h[k];
        let p = hk.norm_sqr().max(1e-12);
        c.push(y[k] * hk.conj() / p);
        s.push(p);
    }
    (c, s)
}

/// Interpolates `grid` (channel at carriers `offset + i * spacing` of `interp`) to all
/// `k_total` carriers; carriers outside the grid take the nearest grid value.
fn interp_offset(interp: &FreqInterpolator, grid: &[Complex32], offset: usize, delay: f32, n: usize, k_total: usize, out: &mut Vec<Complex32>) {
    let mut t = Vec::new();
    interp.run(grid, delay, n, &mut t);
    out.clear();
    out.extend((0..k_total).map(|k| t[k.saturating_sub(offset).min(t.len() - 1)]));
}

/// MISO (modified Alamouti over pairs of data carriers, EN 302 755 9.1): transmitter 2 sends
/// (-e1*, e0*) where transmitter 1 sends (e0, e1). `hs` / `hd`: H1 + H2 and H1 - H2. The pair
/// is solved exactly with the channels of both carriers:
/// [r0, r1*] = [[H1a, -H2a], [H2b*, H1b*]] [e0, e1*]
fn equalise_miso(y: &[Complex32], hs: &[Complex32], hd: &[Complex32], data: &[u32]) -> (Vec<Complex32>, Vec<f32>) {
    let mut c = Vec::with_capacity(data.len());
    let mut s = Vec::with_capacity(data.len());
    for pair in data.chunks(2) {
        let [ka, kb] = [pair[0] as usize, pair[pair.len() - 1] as usize];
        let (h1a, h2a) = (0.5 * (hs[ka] + hd[ka]), 0.5 * (hs[ka] - hd[ka]));
        let (h1b, h2b) = (0.5 * (hs[kb] + hd[kb]), 0.5 * (hs[kb] - hd[kb]));
        let det = h1a * h1b.conj() + h2a * h2b.conj();
        let d2 = det.norm_sqr().max(1e-12);
        let (r0, r1c) = (y[ka], y[kb].conj());
        let inv = det.conj() / d2;
        c.push((h1b.conj() * r0 + h2a * r1c) * inv);
        // channel state: |det|^2 over the noise gain of each output
        s.push(d2 / (h1b.norm_sqr() + h2a.norm_sqr()).max(1e-12));
        if pair.len() == 2 {
            c.push(((-h2b.conj() * r0 + h1a * r1c) * inv).conj());
            s.push(d2 / (h2b.norm_sqr() + h1a.norm_sqr()).max(1e-12));
        }
    }
    (c, s)
}

/// True when the frame structure of `p` matches the L1-pre.
fn same_structure(p: &FrameParams, pre: &L1Pre) -> bool {
    Some(p.gi) == GuardInterval::from_l1(pre.guard_interval)
        && Some(p.pp) == PilotPattern::from_l1(pre.pilot_pattern)
        && p.extended == (pre.bwt_ext != 0)
        && p.papr == Papr::from_l1(pre.papr)
        && p.l_data == pre.num_data_symbols as usize
}

/// Longest T2 frame (EN 302 755, 8.3.1: 250 ms) in samples of the fastest elementary rate
/// (10 MHz channels), with a margin.
const MAX_FRAME_LEN: usize = 2_900_000;

pub(crate) fn frame_params(sig: &P1Signalling, pre: &L1Pre) -> Option<FrameParams> {
    let p = FrameParams::new(
        sig.fft,
        sig.preamble.is_miso(),
        pre.bwt_ext != 0,
        GuardInterval::from_l1(pre.guard_interval)?,
        PilotPattern::from_l1(pre.pilot_pattern)?,
        Papr::from_l1(pre.papr),
        pre.num_data_symbols as usize,
    )?;
    (p.l_data >= 1 && p.frame_len() <= MAX_FRAME_LEN).then_some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn gauss(rnd: &mut impl FnMut() -> f64) -> f64 {
        let (u, v) = (rnd().max(1e-12), rnd());
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }

    /// Pilots of `carriers` grid carriers every `dy` symbols over `symbols` symbols through a
    /// multipath channel whose paths (delay in cycles per grid carrier, power) fade with
    /// maximum Doppler `fd` (cycles per symbol, sums of sinusoids), plus noise of relative power
    /// `nsr`. Returns the pilots and the true channel.
    #[allow(clippy::type_complexity)]
    fn fading_pilots(
        fd: f64,
        nsr: f64,
        dy: usize,
        symbols: usize,
        carriers: usize,
        paths: &[(f64, f64)],
        seed: u64,
    ) -> (Vec<Vec<(usize, Complex32)>>, Vec<Vec<Complex32>>) {
        let mut r = Lcg(seed);
        let mut rnd = || r.uniform();
        let total: f64 = paths.iter().map(|p| p.1).sum();
        // per path: scatterers (Doppler, phase)
        let scat: Vec<Vec<(f64, f64)>> =
            paths.iter().map(|_| (0..16).map(|_| ((2.0 * PI * rnd()).cos() * fd, 2.0 * PI * rnd())).collect()).collect();
        let gains: Vec<Vec<Complex32>> = paths
            .iter()
            .zip(&scat)
            .map(|(&(_, pw), sc)| {
                let a = (pw / total / sc.len() as f64).sqrt() as f32;
                (0..symbols).map(|l| sc.iter().map(|&(f, p)| Complex32::from_polar(a, (2.0 * PI * f * l as f64 + p) as f32)).sum()).collect()
            })
            .collect();
        let sd = (nsr / 2.0).sqrt();
        let (mut seqs, mut truth) = (Vec::new(), Vec::new());
        for g in 0..carriers {
            let h: Vec<Complex32> = (0..symbols)
                .map(|l| paths.iter().zip(&gains).map(|(&(tau, _), gl)| gl[l] * Complex32::from_polar(1.0, (-2.0 * PI * tau * g as f64) as f32)).sum())
                .collect();
            // scattered pilots: on this carrier every dy-th symbol, shifted from carrier to
            // carrier; continual pilots (every symbol, twice the amplitude: a quarter of the
            // noise) on every 8th
            let (first, step, sd) = if g % 8 == 3 { (0, 1, sd / 2.0) } else { (g % dy, dy, sd) };
            let seq = (first..symbols)
                .step_by(step)
                .map(|l| (l, h[l] + Complex32::new((sd * gauss(&mut rnd)) as f32, (sd * gauss(&mut rnd)) as f32)))
                .collect();
            seqs.push(seq);
            truth.push(h);
        }
        (seqs, truth)
    }

    /// Mean squared error over all symbols of the estimate from pilots `est` (common factors
    /// per symbol `common`) interpolated linearly in time, relative to the channel power.
    fn estimate_error(est: &[Vec<(usize, Complex32)>], common: &[Complex32], truth: &[Vec<Complex32>]) -> f64 {
        let (mut e, mut p, mut n) = (0.0f64, 0.0f64, 0usize);
        for (seq, h_true) in est.iter().zip(truth) {
            for w in seq.windows(2) {
                let ((l0, v0), (l1, v1)) = (w[0], w[1]);
                for (l, ht) in h_true.iter().enumerate().take(l1).skip(l0) {
                    let est = (v0 + (v1 - v0) * ((l - l0) as f32 / (l1 - l0) as f32)) * common[l];
                    e += (est - ht).norm_sqr() as f64;
                    p += ht.norm_sqr() as f64;
                    n += 1;
                }
            }
        }
        assert!(n > 0);
        e / p
    }

    /// The chosen time smoothing of the pilots never estimates the channel worse than none, from
    /// a static channel to fast fading near the limit of the pilots' sampling in time (a moving
    /// receiver), with short and long echoes, and gains at least 3 dB on a static channel.
    #[test]
    fn pilot_smoothing_follows_the_channel() {
        // (delay in cycles per grid carrier, power): short echoes, and a long one
        let channels: [&[(f64, f64)]; 3] = [&[(0.0, 1.0)], &[(0.0, 1.0), (0.004, 0.5), (0.01, 0.25)], &[(0.0, 1.0), (0.2, 0.5)]];
        for (c, paths) in channels.iter().enumerate() {
            for dy in [2usize, 4] {
                for nsr in [0.003, 0.03, 0.1] {
                    for (i, fd) in [0.0, 0.002, 0.01, 0.03, 0.05, 0.07, 0.09, 0.11].into_iter().enumerate() {
                        if fd * dy as f64 >= 0.45 {
                            continue;
                        }
                        let (seqs, truth) = fading_pilots(fd, nsr, dy, 60, 400, paths, 17 + i as u64);
                        let segment = vec![0; 60];
                        let none = vec![Complex32::new(1.0, 0.0); 60];
                        let (est, common) = smooth_in_time(seqs.clone(), &segment, 0.25);
                        let h = smoothing_width(&seqs, &segment, 0.25);
                        let (e0, eh) = (estimate_error(&seqs, &none, &truth), estimate_error(&est, &common, &truth));
                        eprintln!(
                            "channel {c} dy {dy} nsr {nsr:5} fd {fd:5}: h (raw) {h}, error {:6.1} dB (none {:6.1} dB)",
                            10.0 * eh.log10(),
                            10.0 * e0.log10()
                        );
                        assert!(eh <= 1.05 * e0, "channel {c} dy {dy} nsr {nsr} fd {fd}: h {h} error {eh:.2e} > {e0:.2e} without smoothing");
                        if fd == 0.0 {
                            assert!(eh < 0.5 * e0, "static, channel {c} dy {dy} nsr {nsr}: h {h} error {eh:.2e} vs {e0:.2e}");
                        }
                    }
                }
            }
        }
    }
}
