//! The receiver: input, demodulator and FEC threads, publishing a telemetry snapshot per T2
//! frame and the transport stream to any number of subscribers.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use dvbt2::bbframe::TsStats;
use dvbt2::l1::{L1Post, L1Pre};
use dvbt2::params::{Constellation, FrameParams};
use dvbt2::{DemodConfig, DemodStats, Demodulator, Effort, FecConfig, FecStats, FrameCells, PlpDecoder, Profile};
use num_complex::Complex32;

use crate::source::{ChunkSource, Input, InputHandle, InputShared, Tuner};

/// Decoder settings (a change restarts the part of the chain it affects).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecoderSettings {
    pub bandwidth_mhz: f64,
    /// PLP to decode (None: the first data PLP).
    pub plp: Option<u32>,
    pub effort: Effort,
    pub profile: Profile,
}

/// Values of one T2 frame for the history plots.
#[derive(Clone, Copy, Debug)]
pub struct HistoryPoint {
    /// Seconds since the receiver started.
    pub t: f64,
    pub snr_db: f32,
    pub mer_db: f32,
    pub blocks: u64,
    pub failed: u64,
    pub iterations: f32,
}

/// Everything the user interface shows about the signal, updated per T2 frame.
#[derive(Clone, Default)]
pub struct Telemetry {
    pub last_frame: Option<Instant>,
    pub frames: u64,
    pub demod: DemodStats,
    pub fec: FecStats,
    pub ts: TsStats,
    pub params: Option<Arc<FrameParams>>,
    pub pre: Option<Arc<L1Pre>>,
    pub post: Option<Arc<L1Post>>,
    /// PLP being decoded and its constellation.
    pub plp_id: Option<u32>,
    pub modulation: Option<Constellation>,
    /// Derotated cells of the PLP (last interleaving frame).
    pub points: Vec<Complex32>,
    /// |H|^2 per carrier (dB, binned), and the carrier MER (dB, binned; NaN where unknown).
    pub channel_db: Vec<f32>,
    pub carrier_mer_db: Vec<f32>,
    pub history: VecDeque<HistoryPoint>,
    /// Transport stream bit rate (bit/s) over the last frames.
    pub ts_bitrate: f64,
    pub programs: Vec<mpegts::Program>,
    pub network_name: String,
    pub psi_version: u64,
    /// (PID, packets, CC errors) of the busiest PIDs.
    pub pids: Vec<(u16, u64, u64)>,
    /// PIDs whose packets are scrambled.
    pub scrambled_pids: Vec<u16>,
    pub log: VecDeque<String>,
}

const HISTORY: usize = 1200;
const CARRIER_BINS: usize = 1024;
const POINTS: usize = 6000;

struct Shared {
    telemetry: Mutex<Telemetry>,
    settings: Mutex<DecoderSettings>,
    /// Incremented when the decoder settings change.
    settings_gen: AtomicU64,
    subscribers: Mutex<Vec<Sender<Arc<Vec<u8>>>>>,
    stop: AtomicBool,
    t0: Instant,
}

pub struct Radio {
    pub input: InputHandle,
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    pub source: Input,
}


impl Radio {
    pub fn start(source: Input, tuner: Tuner, settings: DecoderSettings) -> Radio {
        let input = InputHandle::start(source.clone(), tuner);
        let shared = Arc::new(Shared {
            telemetry: Mutex::new(Telemetry::default()),
            settings: Mutex::new(settings),
            settings_gen: AtomicU64::new(0),
            subscribers: Mutex::new(Vec::new()),
            stop: AtomicBool::new(false),
            t0: Instant::now(),
        });
        *LOG_SINK.lock().unwrap() = Arc::downgrade(&shared);
        let (ftx, frx) = crossbeam_channel::bounded::<(u64, FrameCells)>(2);
        let sh = shared.clone();
        let ish = input.shared.clone();
        let chunks = input.chunks.clone();
        let demod = std::thread::Builder::new()
            .name("demod".into())
            .spawn(move || demod_thread(sh, ish, chunks, ftx))
            .expect("spawn demod");
        let sh = shared.clone();
        let fec = std::thread::Builder::new().name("fec".into()).spawn(move || fec_thread(sh, frx)).expect("spawn fec");
        Radio { input, shared, threads: vec![demod, fec], source }
    }

    pub fn telemetry(&self) -> Telemetry {
        self.shared.telemetry.lock().unwrap().clone()
    }

    pub fn settings(&self) -> DecoderSettings {
        *self.shared.settings.lock().unwrap()
    }

    pub fn set_settings(&self, s: DecoderSettings) {
        let mut cur = self.shared.settings.lock().unwrap();
        if *cur != s {
            let restart_demod = cur.bandwidth_mhz != s.bandwidth_mhz || cur.profile != s.profile;
            *cur = s;
            self.shared.settings_gen.fetch_add(1, Ordering::SeqCst);
            if restart_demod {
                self.input.shared.generation.fetch_add(1, Ordering::SeqCst);
            }
            log(&self.shared, format!("decoder settings: {s:?}"));
        }
    }

    pub fn tuner(&self) -> Tuner {
        *self.input.shared.tuner.lock().unwrap()
    }

    pub fn set_tuner(&self, t: Tuner) {
        let old = self.tuner();
        match self.input.set_tuner(t) {
            Ok(()) => {
                if old.frequency != t.frequency {
                    log(&self.shared, format!("tuned to {:.3} MHz", t.frequency / 1e6));
                }
                if old.gain != t.gain {
                    log(&self.shared, format!("gain {:?}", t.gain));
                }
            }
            Err(e) => log(&self.shared, format!("tuning failed: {e}")),
        }
    }

    /// Transport stream packets as they are decoded. Slow subscribers lose data (the
    /// receiver never waits for them); dropping the receiver unsubscribes.
    pub fn subscribe_ts(&self, capacity: usize) -> Receiver<Arc<Vec<u8>>> {
        let (tx, rx) = crossbeam_channel::bounded(capacity);
        self.shared.subscribers.lock().unwrap().push(tx);
        rx
    }

    pub fn log(&self, msg: impl Into<String>) {
        log(&self.shared, msg.into());
    }
}

impl Drop for Radio {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.input.shared.stop.store(true, Ordering::SeqCst);
        for t in self.threads.drain(..) {
            t.join().ok();
        }
    }
}

/// The receiver whose log shows the decoder library's messages.
static LOG_SINK: Mutex<Weak<Shared>> = Mutex::new(Weak::new());

/// Shows the decoder library's messages (acquisition, configuration, lost lock) in the log
/// of the running receiver.
struct LibraryLog;

impl log::Log for LibraryLog {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Info && m.target().starts_with("dvbt2")
    }
    fn log(&self, r: &log::Record) {
        if !self.enabled(r.metadata()) {
            return;
        }
        let sink = LOG_SINK.lock().unwrap().upgrade();
        if let Some(sh) = sink {
            log(&sh, r.args().to_string());
        }
    }
    fn flush(&self) {}
}

pub fn install_logger() {
    if log::set_logger(&LibraryLog).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }
}

fn log(sh: &Shared, msg: String) {
    let t = sh.t0.elapsed().as_secs_f64();
    let mut tel = sh.telemetry.lock().unwrap();
    tel.log.push_back(format!("[{t:8.1}] {msg}"));
    while tel.log.len() > 500 {
        tel.log.pop_front();
    }
}

fn demod_thread(sh: Arc<Shared>, ish: Arc<InputShared>, chunks: Receiver<crate::source::Chunk>, out: Sender<(u64, FrameCells)>) {
    while !sh.stop.load(Ordering::SeqCst) {
        let generation = ish.generation.load(Ordering::SeqCst);
        let (rate, freq, connected) = {
            let st = ish.stats.lock().unwrap();
            (st.sample_rate, st.frequency, st.connected)
        };
        if !connected || rate <= 0.0 {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        }
        let s = *sh.settings.lock().unwrap();
        let mut cfg = DemodConfig::with_bandwidth(s.bandwidth_mhz * 1e6);
        cfg.profile = s.profile;
        cfg.effort = s.effort;
        let mut demod = match Demodulator::new(rate, freq, cfg) {
            Ok(d) => d,
            Err(e) => {
                log(&sh, format!("demodulator: {e}"));
                // until the input or the settings change
                while !sh.stop.load(Ordering::SeqCst)
                    && ish.generation.load(Ordering::SeqCst) == generation
                    && *sh.settings.lock().unwrap() == s
                {
                    std::thread::sleep(Duration::from_millis(200));
                }
                continue;
            }
        };
        let mut src = ChunkSource::new(chunks.clone(), ish.clone(), generation, rate, freq);
        log(
            &sh,
            format!(
                "demodulator started: {:.2} MS/s, {} , {} MHz channel",
                rate / 1e6,
                freq.map(|f| format!("{:.3} MHz", f / 1e6)).unwrap_or("RF unknown".into()),
                s.bandwidth_mhz
            ),
        );
        let mut sink = |f: FrameCells| {
            out.send((generation, f)).ok();
        };
        if let Err(e) = demod.run(&mut src, &mut sink) {
            log(&sh, format!("demodulator: {e}"));
        }
    }
}

fn fec_thread(sh: Arc<Shared>, frames: Receiver<(u64, FrameCells)>) {
    let mut dec: Option<PlpDecoder> = None;
    let mut key = (u64::MAX, u64::MAX);
    let mut psi = mpegts::Demux::new();
    let mut ts = Vec::new();
    let mut rate_win: VecDeque<(Instant, usize)> = VecDeque::new();
    let mut last_post: Option<Arc<L1Post>> = None;
    loop {
        let (generation, frame) = match frames.recv_timeout(Duration::from_millis(200)) {
            Ok(f) => f,
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                if sh.stop.load(Ordering::SeqCst) {
                    return;
                }
                continue;
            }
            Err(_) => return,
        };
        let settings_gen = sh.settings_gen.load(Ordering::SeqCst);
        let s = *sh.settings.lock().unwrap();
        if key != (generation, settings_gen) || dec.is_none() {
            let mut cfg = FecConfig::with_effort(s.effort);
            cfg.plp = s.plp;
            cfg.monitor_points = POINTS;
            let d = PlpDecoder::new(cfg);
            if key.0 != generation {
                psi = mpegts::Demux::new();
                let mut tel = sh.telemetry.lock().unwrap();
                let (log, history) = (std::mem::take(&mut tel.log), std::mem::take(&mut tel.history));
                *tel = Telemetry { log, history, ..Default::default() };
                last_post = None;
            }
            dec = Some(d);
            key = (generation, settings_gen);
        }
        let d = dec.as_mut().unwrap();
        let before = d.stats().clone();
        ts.clear();
        if let Err(e) = d.frame(&frame, &mut ts) {
            log(&sh, format!("frame {}: {e}", frame.frame_no));
        }
        if !ts.is_empty() {
            psi.push(&ts);
            let chunk = Arc::new(ts.clone());
            sh.subscribers.lock().unwrap().retain(|s| match s.try_send(chunk.clone()) {
                Ok(()) | Err(crossbeam_channel::TrySendError::Full(_)) => true,
                Err(crossbeam_channel::TrySendError::Disconnected(_)) => false,
            });
        }
        let now = Instant::now();
        rate_win.push_back((now, ts.len()));
        while rate_win.len() > 2 && now.duration_since(rate_win[0].0) > Duration::from_secs(3) {
            rate_win.pop_front();
        }
        let span = now.duration_since(rate_win[0].0).as_secs_f64();
        let bytes: usize = rate_win.iter().skip(1).map(|r| r.1).sum();

        let (channel_db, carrier_mer_db) = carrier_views(&frame, d.carrier_noise());
        let plp_cfg = frame.post.plps.iter().find(|p| Some(p.id) == s.plp).or_else(|| frame.post.plps.iter().find(|p| p.typ == 1 || p.typ == 2));
        let st = d.stats();
        let blocks = st.fec_blocks - before.fec_blocks;
        let failed = st.bch_failed - before.bch_failed;
        let converged = blocks - (st.ldpc_failed - before.ldpc_failed);
        let its = (st.ldpc_iterations - before.ldpc_iterations) as f32 / converged.max(1) as f32;
        let t = sh.t0.elapsed().as_secs_f64();
        let changed_post = last_post.as_ref().is_none_or(|p| p.plps != frame.post.plps);
        let mut tel = sh.telemetry.lock().unwrap();
        if changed_post {
            let plps: Vec<String> = frame.post.plps.iter().map(|p| format!("{} (type {})", p.id, p.typ)).collect();
            tel.log.push_back(format!("[{t:8.1}] locked: {:?} {:?} {:?}, PLPs {}", frame.params.fft, frame.params.gi, frame.params.pp, plps.join(", ")));
            last_post = Some(frame.post.clone());
        }
        tel.last_frame = Some(now);
        tel.frames += 1;
        tel.demod = frame.stats.clone();
        tel.fec = d.stats().clone();
        tel.ts = d.ts_stats().clone();
        tel.params = Some(frame.params.clone());
        tel.pre = Some(frame.pre.clone());
        tel.post = Some(frame.post.clone());
        tel.plp_id = plp_cfg.map(|p| p.id);
        tel.modulation = plp_cfg.and_then(|p| Constellation::from_l1(p.modulation));
        if !d.points().is_empty() && blocks > 0 {
            tel.points = d.take_points();
        }
        tel.channel_db = channel_db;
        tel.carrier_mer_db = carrier_mer_db;
        if blocks > 0 || tel.history.back().is_none_or(|h| t - h.t > 0.5) {
            tel.history.push_back(HistoryPoint { t, snr_db: frame.stats.snr_db, mer_db: d.stats().mer_db, blocks, failed, iterations: its });
            while tel.history.len() > HISTORY {
                tel.history.pop_front();
            }
        }
        tel.ts_bitrate = if span > 0.5 { bytes as f64 * 8.0 / span } else { 0.0 };
        if psi.version() != tel.psi_version {
            tel.psi_version = psi.version();
            tel.programs = psi.programs();
            tel.network_name = psi.network_name.clone();
        }
        let mut pids: Vec<(u16, u64, u64)> = psi.pids.iter().map(|(&p, s)| (p, s.packets, s.cc_errors)).collect();
        pids.sort_by_key(|p| std::cmp::Reverse(p.1));
        pids.truncate(24);
        tel.pids = pids;
        tel.scrambled_pids = psi.pids.iter().filter(|(_, s)| s.scrambled > 0).map(|(&p, _)| p).collect();
    }
}

/// Channel magnitude per carrier from the cell CSI, and the carrier MER from the decoder's
/// per-carrier noise, both binned for display.
fn carrier_views(frame: &FrameCells, carrier_noise: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let k = frame.params.k_total;
    if k == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut sum = vec![0.0f64; k];
    let mut cnt = vec![0u32; k];
    for (c, &o) in frame.cells.iter().zip(frame.origin.iter()) {
        let kk = (o & 0xffff) as usize;
        if kk < k {
            sum[kk] += c.csi() as f64;
            cnt[kk] += 1;
        }
    }
    let bins = CARRIER_BINS.min(k);
    let mut ch = Vec::with_capacity(bins);
    let mut mer = Vec::with_capacity(bins);
    for b in 0..bins {
        let (lo, hi) = (b * k / bins, ((b + 1) * k / bins).max(b * k / bins + 1));
        let (s, n) = (lo..hi).fold((0.0, 0u32), |a, i| (a.0 + sum[i], a.1 + cnt[i]));
        ch.push(if n > 0 { 10.0 * ((s / n as f64) as f32 + 1e-12).log10() } else { f32::NAN });
        // the decoder's carrier noise is measured before equalisation (error x |H|^2): relative
        // to the carrier's channel power it is the MER
        let (sig, noise) = (lo..hi)
            .filter(|&i| cnt[i] > 0 && carrier_noise.get(i).is_some_and(|&v| v > 0.0))
            .fold((0.0f64, 0.0f64), |a, i| (a.0 + sum[i] / cnt[i] as f64, a.1 + carrier_noise[i] as f64));
        mer.push(if noise > 0.0 { 10.0 * (sig / (2.0 * noise)).log10() as f32 } else { f32::NAN });
    }
    (ch, mer)
}
