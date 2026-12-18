//! Per PLP decoding: FEC blocks of a T2 frame -> LLRs -> LDPC -> BCH -> BB frames -> TS.

use num_complex::Complex32;
use rayon::prelude::*;
use std::borrow::Cow;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use crate::bbframe::{bb_scrambler, BbHeader, TsAssembler, TsStats};
use crate::bch::{Bch, BchResult};
use crate::cell::Cell;
use crate::demap8::{DemapScratch, Demapper8};
use crate::demap::{n_parity, BitDeinterleaver, Demapper};
use crate::demod::FrameCells;
use crate::error::{panic_message, Error};
use crate::ldpc::{self, LdpcCode};
use crate::ldpc8::{Ldpc8, Scratch8, STRIDE};
use crate::ldpc_qc::{QcLdpc, QcScratch, QcScratch16};
use crate::params::Effort;
use crate::plp::{BlockPos, FecBlockCells, PlpCells, PlpCoding, PlpDeinterleaver};

/// PLP decoder statistics.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct FecStats {
    /// Interleaving frames of the PLP decoded.
    pub frames: u64,
    /// FEC blocks decoded (or tried).
    pub fec_blocks: u64,
    /// FEC blocks the LDPC decoder did not converge on.
    pub ldpc_failed: u64,
    /// LDPC iterations of the converged blocks (sum).
    pub ldpc_iterations: u64,
    /// Blocks the BCH decoder corrected.
    pub bch_corrected_blocks: u64,
    /// Bits the BCH decoder corrected.
    pub bch_corrected_bits: u64,
    /// Blocks lost (BCH failed): their packets carry the transport error indicator.
    pub bch_failed: u64,
    /// Failed blocks decoded again (see [`FecConfig::retry`]).
    pub retried: u64,
    /// Retried blocks that decoded.
    pub retried_ok: u64,
    /// Blocks not decoded while probing a signal that decodes nothing (see `PROBE_BLOCKS`).
    pub skipped: u64,
    /// Decision directed MER of the last frame (dB).
    pub mer_db: f32,
    /// Frames lost to an internal failure (see [`Error::Internal`]).
    pub internal_errors: u64,
}

/// PLP decoder settings.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FecConfig {
    /// PLP id to decode (None: the first data PLP).
    pub plp: Option<u32>,
    /// LDPC iteration limit.
    pub max_iterations: usize,
    /// Decode failed blocks again: with the carrier noise the frame has updated, then with the
    /// slower 16 bit LDPC decoder.
    pub retry: bool,
    /// Weight the LLRs with the noise measured on every carrier (narrowband interference).
    pub carrier_weighting: bool,
    /// Cells per interleaving frame to keep for display (see [`PlpDecoder::points`]; 0: none).
    pub monitor_points: usize,
    /// Reinsert the null packets deleted by the modulator.
    pub reinsert_nulls: bool,
    /// Thread pool for decoding the FEC blocks of a frame in parallel; None: the global rayon
    /// pool.
    pub thread_pool: Option<Arc<rayon::ThreadPool>>,
}

impl Default for FecConfig {
    fn default() -> Self {
        FecConfig::with_effort(Effort::High)
    }
}

impl FecConfig {
    /// Default settings with the LDPC iterations and retries of `effort`.
    pub fn with_effort(effort: Effort) -> Self {
        FecConfig {
            plp: None,
            max_iterations: effort.ldpc_iterations(),
            retry: effort.retry(),
            carrier_weighting: true,
            monitor_points: 0,
            reinsert_nulls: true,
            thread_pool: None,
        }
    }
}

struct Chain {
    coding: PlpCoding,
    demapper: Demapper,
    bitdeint: BitDeinterleaver,
    ldpc: QcLdpc,
    /// The fast path: cells to 8 bit LLRs to the 8 bit decoder.
    demapper8: Option<Demapper8>,
    ldpc8: Ldpc8,
    /// Encoder, to rebuild codewords that only BCH could correct.
    encoder: LdpcCode,
    bch: Bch,
    scrambler: Vec<u8>,
    k_bch: usize,
}

/// Decodes one PLP into a transport stream.
pub struct PlpDecoder {
    config: FecConfig,
    chain: Option<Arc<Chain>>,
    deint: Option<PlpDeinterleaver>,
    ts: TsAssembler,
    stats: FecStats,
    /// Normalisation of the min-sum LDPC decoder (1: 16 bit fixed point decoder).
    alpha: f32,
    /// Noise variance per axis of every carrier, averaged over frames.
    carrier_noise: Vec<f32>,
    /// Decision directed error of every carrier relative to the average carrier, over frames.
    carrier_noise_dd: Vec<f32>,
    /// Derotated cells of the last interleaving frame, spread over its FEC blocks.
    points: Vec<Complex32>,
    /// Frames in a row in which no block decoded.
    hopeless_frames: u32,
}

/// Frames in a row without a decoded block after which only PROBE_BLOCKS blocks of a frame
/// are tried until one decodes: a signal below threshold costs a fraction of the CPU, and the
/// first block that decodes brings full decoding back within the frame.
const PROBE_AFTER: u32 = 2;
const PROBE_BLOCKS: usize = 12;

/// The noise of a frame and of its carriers is measured on every this many-th FEC block (the
/// cells of a block reach the carriers pseudo-randomly), on at least `NOISE_BLOCKS` if it has them.
const NOISE_STEP: usize = 16;
const NOISE_BLOCKS: usize = 11;

struct BlockResult {
    bb: Vec<u8>,
    ok: bool,
    iterations: Option<usize>,
    bch: BchResult,
    /// (origin, squared error x |H|^2) per axis, measured against the decoded codeword.
    errors: Vec<(u32, f32)>,
}

impl PlpDecoder {
    /// A decoder with the given settings.
    pub fn new(config: FecConfig) -> PlpDecoder {
        let mut ts = TsAssembler::new();
        ts.reinsert_nulls = config.reinsert_nulls;
        PlpDecoder {
            config,
            chain: None,
            deint: None,
            ts,
            stats: FecStats::default(),
            alpha: 1.0,
            carrier_noise: Vec::new(),
            carrier_noise_dd: Vec::new(),
            points: Vec::new(),
            hopeless_frames: 0,
        }
    }

    /// The settings.
    pub fn config(&self) -> &FecConfig {
        &self.config
    }

    /// Statistics so far.
    pub fn stats(&self) -> &FecStats {
        &self.stats
    }

    /// Transport stream reassembly statistics.
    pub fn ts_stats(&self) -> &TsStats {
        &self.ts.stats
    }

    /// The last BBFRAME header received.
    pub fn bb_header(&self) -> Option<&BbHeader> {
        self.ts.header.as_ref()
    }

    /// PLP being decoded (once the L1-post has been seen).
    pub fn plp_id(&self) -> Option<u32> {
        self.chain.as_ref().map(|c| c.coding.id)
    }

    /// Noise variance per axis of every carrier (index: carrier of the frame, 0 where not
    /// measured), relative to the cells' unit power, averaged over frames.
    pub fn carrier_noise(&self) -> &[f32] {
        &self.carrier_noise
    }

    /// Derotated cells of the last interleaving frame, spread over its FEC blocks
    /// (`monitor_points` of them; for a constellation display).
    pub fn points(&self) -> &[Complex32] {
        &self.points
    }

    /// Takes the cells of [`points`](Self::points) (they are kept until the next interleaving frame).
    pub fn take_points(&mut self) -> Vec<Complex32> {
        std::mem::take(&mut self.points)
    }

    /// Sets the min-sum normalisation of the LDPC decoder (1: 16 bit fixed point decoder,
    /// otherwise floating point; for experiments).
    #[doc(hidden)]
    pub fn set_alpha(&mut self, alpha: f32) {
        self.alpha = alpha;
    }

    fn setup(&mut self, frame: &FrameCells) -> Option<Arc<Chain>> {
        let post = &frame.post;
        let cfg = match self.config.plp {
            Some(id) => post.plps.iter().find(|p| p.id == id)?,
            // first data PLP (type 1 or 2)
            None => post.plps.iter().find(|p| p.typ == 1 || p.typ == 2)?,
        };
        let coding = PlpCoding::new(cfg)?;
        if let Some(c) = &self.chain
            && c.coding == coding {
                return Some(c.clone());
            }
        let table = ldpc::table(coding.fec, coding.rate)?;
        let k_ldpc = coding.fec.n_ldpc() - n_parity(coding.fec, coding.rate);
        let normal = coding.fec == crate::params::FecType::Normal;
        let t = if normal && (k_ldpc == 43200 || k_ldpc == 54000) { 10 } else { 12 };
        let bch = Bch::new(normal, t);
        let k_bch = k_ldpc - bch.parity;
        self.deint = Some(PlpDeinterleaver::new(coding.clone(), cfg.num_blocks_max as usize));
        let demapper = Demapper::new(coding.constellation, coding.rotation);
        let bitdeint = BitDeinterleaver::new(coding.constellation, coding.fec, coding.rate);
        let qc = QcLdpc::new(table);
        let chain = Chain {
            demapper8: Demapper8::new(&demapper, &bitdeint, coding.constellation, coding.rotation, coding.fec, coding.rate),
            ldpc8: Ldpc8::new(&qc),
            demapper,
            bitdeint,
            ldpc: qc,
            encoder: LdpcCode::new(table),
            bch,
            scrambler: bb_scrambler(k_bch / 8),
            k_bch,
            coding,
        };
        let c = Arc::new(chain);
        self.chain = Some(c.clone());
        Some(c)
    }

    /// Decodes the PLP cells of one frame, appending TS packets to `out` (none when the PLP is
    /// not in this frame or its interleaving frame continues in the next ones).
    ///
    /// [`Error::Internal`]: the frame was lost to a failure (a bug); the decoder starts over
    /// with the next frame.
    pub fn frame(&mut self, frame: &FrameCells, out: &mut Vec<u8>) -> Result<(), Error> {
        let len = out.len();
        let pool = self.config.thread_pool.clone();
        match catch_unwind(AssertUnwindSafe(|| crate::demod::in_pool(pool.as_deref(), || self.decode_frame(frame, out)))) {
            Ok(()) => Ok(()),
            Err(p) => {
                out.truncate(len);
                self.chain = None;
                self.deint = None;
                self.ts.lost();
                self.stats.internal_errors += 1;
                Err(Error::Internal(format!("PLP decoder: {}", panic_message(&*p))))
            }
        }
    }

    fn decode_frame(&mut self, frame: &FrameCells, out: &mut Vec<u8>) {
        let Some(chain) = self.setup(frame) else { return };
        let Some(deint) = self.deint.as_mut() else { return };
        let Some(rx) = deint.collect(&frame.post, &frame.cells, &frame.origin) else { return };
        let deint = &*deint;
        let k_total = frame.params.k_total;
        if self.carrier_noise.len() != k_total {
            self.carrier_noise = vec![0.0; k_total];
            self.carrier_noise_dd = vec![0.0; k_total];
        }
        // LLR calibration and confidently wrong bits of every decoded block (slow)
        let diag = log::log_enabled!(target: "dvbt2::ldpc", log::Level::Trace);
        let reference = self.alpha != 1.0 || diag || chain.demapper8.is_none();
        // the blocks the noise is measured on: all until the carriers are known
        let n_blocks = rx.blocks.len();
        let step = if reference || self.carrier_noise.iter().all(|&v| v == 0.0) { 1 } else { (n_blocks / NOISE_BLOCKS).clamp(1, NOISE_STEP) };
        let first = self.stats.frames as usize % step;
        let blocks: Vec<FecBlockCells> =
            (first..n_blocks).into_par_iter().step_by(step).map(|i| deint.block(&rx, rx.blocks[i])).collect();
        let sampled = |i: usize| (i % step == first).then(|| &blocks[i / step]);
        self.stats.frames += 1;
        if self.config.monitor_points > 0 {
            let total: usize = blocks.iter().map(|b| b.cells.len()).sum();
            let step = total.div_ceil(self.config.monitor_points).max(1);
            self.points.clear();
            self.points.extend(blocks.iter().flat_map(|b| &b.cells).step_by(step).map(|&c| chain.demapper.derotate(c)));
        }
        // decision directed error of every carrier: finds strong narrowband interference
        // even when no codeword can be decoded (near threshold)
        let (noise, mer, dd) = chain.demapper.noise(&blocks, k_total);
        self.stats.mer_db = mer;
        // noise of every carrier (narrowband interference, DC leakage), measured with the
        // codewords of the previous frames
        let (sum, cnt) = dd.iter().fold((0.0, 0u32), |a, b| (a.0 + b.0, a.1 + b.1));
        let mean = sum / cnt.max(1) as f64;
        for (v, &(e, n)) in self.carrier_noise_dd.iter_mut().zip(&dd) {
            if n > 0 && mean > 0.0 {
                // relative to the average carrier (decision errors saturate: a lower bound)
                let r = (e / n as f64 / mean) as f32;
                *v = if *v == 0.0 { r } else { 0.8 * *v + 0.2 * r };
            }
        }
        // weights: measured with codewords where available, else clear outliers of the
        // decision directed measurement
        let weights_now: Vec<f32> = self
            .carrier_noise
            .iter()
            .zip(&self.carrier_noise_dd)
            .map(|(&cw, &r)| if cw > 0.0 { cw } else if r > 2.0 { r * noise } else { 0.0 })
            .collect();
        let max_iter = self.config.max_iterations;
        let alpha = self.alpha;
        let weighting = self.config.carrier_weighting;
        // decodes the blocks `which` with the noise `cn` of the carriers
        let decode = |which: &[usize], cn: &[f32]| -> Vec<BlockResult> {
            let weights = if weighting { Some(cn) } else { None };
            match &chain.demapper8 {
                Some(dm) if !reference => {
                    let cells = weighted(&rx, noise, weights);
                    which
                        .par_iter()
                        .map(|&i| {
                            crate::urgent::run_all();
                            decode_block8(&chain, dm, deint, &cells, rx.blocks[i], sampled(i), noise, max_iter)
                        })
                        .collect()
                }
                _ => which.par_iter().map(|&i| decode_block(&chain, &blocks[i], noise, weights, max_iter, alpha, diag)).collect(),
            }
        };
        let all: Vec<usize> = (0..n_blocks).collect();
        let mut results: Vec<BlockResult> = if self.hopeless_frames >= PROBE_AFTER {
            // nothing decoded for a while: a few blocks spread over the frame (every TI block)
            // first, the others only if one of them decodes
            let stride = n_blocks.div_ceil(PROBE_BLOCKS).max(1);
            let probes: Vec<usize> = (0..n_blocks).step_by(stride).collect();
            let mut res: Vec<Option<BlockResult>> = (0..n_blocks).map(|_| None).collect();
            let tried = decode(&probes, &weights_now);
            let any = tried.iter().any(|r| r.ok);
            for (&i, r) in probes.iter().zip(tried) {
                res[i] = Some(r);
            }
            if any {
                let rest: Vec<usize> = (0..n_blocks).filter(|&i| res[i].is_none()).collect();
                for (&i, r) in rest.iter().zip(decode(&rest, &weights_now)) {
                    res[i] = Some(r);
                }
            }
            res.into_iter()
                .map(|r| r.unwrap_or(BlockResult { bb: Vec::new(), ok: false, iterations: None, bch: BchResult::Failed, errors: Vec::new() }))
                .collect()
        } else {
            decode(&all, &weights_now)
        };
        let changed = update_carrier_noise(&mut self.carrier_noise, &results, noise);
        // Blocks that failed with the carrier noise known from earlier frames are decoded again
        // with this frame's measurement: spurs are learnt within the first frame, and a frame
        // is not lost when they move (retuning, gain steps).
        let mut failed: Vec<usize> = (0..results.len()).filter(|&i| !results[i].ok).collect();
        let mut retried = Vec::new();
        if self.config.retry && weighting && changed && !failed.is_empty() && failed.len() < results.len() {
            let cn = self.carrier_noise.clone();
            let retry = decode(&failed, &cn);
            for (&i, r) in failed.iter().zip(retry) {
                results[i] = r;
            }
            retried = failed.clone();
        }
        // The 8 bit decoder now and then gets stuck on a block that the 16 bit one decodes, even
        // far above threshold, and needs 0.1 dB more: what it still fails on is decoded by the latter,
        // unless a whole frame (of more than a few blocks) is lost.
        if self.config.retry && !reference {
            failed.retain(|&i| !results[i].ok && !results[i].bb.is_empty());
            if !failed.is_empty() && (results.iter().any(|r| r.ok) || results.len() <= PROBE_BLOCKS) {
                let weights = weighting.then_some(&self.carrier_noise[..]);
                let retry: Vec<BlockResult> = failed
                    .par_iter()
                    .map(|&i| {
                        crate::urgent::run_all();
                        decode_block(&chain, &deint.block(&rx, rx.blocks[i]), noise, weights, max_iter, 1.0, false)
                    })
                    .collect();
                for (&i, r) in failed.iter().zip(retry) {
                    results[i] = r;
                }
                if retried.is_empty() {
                    retried = failed;
                }
            }
        }
        if results.iter().any(|r| r.ok) {
            self.hopeless_frames = 0;
        } else {
            self.hopeless_frames += 1;
        }
        self.stats.retried += retried.len() as u64;
        self.stats.retried_ok += retried.iter().filter(|&&i| results[i].ok).count() as u64;
        for r in results {
            self.stats.fec_blocks += 1;
            match r.iterations {
                Some(it) => self.stats.ldpc_iterations += it as u64,
                None => self.stats.ldpc_failed += 1,
            }
            match r.bch {
                BchResult::Corrected(n) => {
                    self.stats.bch_corrected_blocks += 1;
                    self.stats.bch_corrected_bits += n as u64;
                }
                BchResult::Failed => self.stats.bch_failed += 1,
                BchResult::Clean => {}
            }
            if r.bb.is_empty() {
                self.stats.skipped += 1;
                self.ts.lost();
            } else {
                self.ts.push(&r.bb, r.ok, out);
            }
        }
    }
}

/// Folds the per carrier errors measured with the decoded codewords into `known`.
/// Returns true when some carrier became clearly noisier than known before.
fn update_carrier_noise(known: &mut [f32], results: &[BlockResult], noise: f32) -> bool {
    let k_total = known.len();
    let mut acc = vec![(0.0f64, 0u32); k_total];
    for r in results {
        for (i, &(o, e)) in r.errors.iter().enumerate() {
            // the carriers of a block's cells come in pseudo-random order
            if let Some(&(next, _)) = r.errors.get(i + 16) {
                crate::prefetch::write(&acc, (next & 0xffff) as usize);
            }
            let k = (o & 0xffff) as usize;
            if k < k_total {
                acc[k].0 += e as f64;
                acc[k].1 += 1;
            }
        }
    }
    let mut changed = false;
    for (v, &(sum, n)) in known.iter_mut().zip(&acc) {
        if n > 0 {
            let m = (sum / n as f64) as f32;
            let old = *v;
            *v = if old == 0.0 { m } else { 0.8 * old + 0.2 * m };
            changed |= *v > 2.0 * old.max(noise);
        }
    }
    changed
}

/// Noise of a carrier relative to the average above which its cells count less.
const NOISY_CARRIER: f32 = 1.25;

/// The cells of an interleaving frame weighted with the noise of their carriers; as they are when
/// no carrier is noisier than the others.
fn weighted<'a>(rx: &'a PlpCells, noise: f32, carrier_noise: Option<&[f32]>) -> Cow<'a, [Cell]> {
    const CHUNK: usize = 1 << 14;
    let penalty: Vec<f32> =
        carrier_noise.unwrap_or_default().iter().map(|&v| if v > NOISY_CARRIER * noise { v / noise } else { 1.0 }).collect();
    if rx.origin.is_empty() || penalty.iter().all(|&p| p == 1.0) {
        return Cow::Borrowed(&rx.cells);
    }
    let mut out = vec![Cell::default(); rx.cells.len()];
    out.par_chunks_mut(CHUNK).enumerate().for_each(|(c, out)| {
        let from = c * CHUNK;
        for ((o, &x), &k) in out.iter_mut().zip(&rx.cells[from..]).zip(&rx.origin[from..]) {
            *o = x.with_var(x.var() * penalty.get((k & 0xffff) as usize).copied().unwrap_or(1.0));
        }
    });
    Cow::Owned(out)
}

/// Working memory of the fast path.
#[derive(Default)]
struct BlockScratch {
    cells: Vec<Cell>,
    demap: DemapScratch,
    app: Vec<i8>,
    ldpc: Scratch8,
}

/// Decodes a FEC block in 8 bit fixed point. `sample`: its cells, when the noise of their
/// carriers is to be measured.
#[allow(clippy::too_many_arguments)]
fn decode_block8(
    chain: &Chain,
    dm: &Demapper8,
    deint: &PlpDeinterleaver,
    rx: &[Cell],
    pos: BlockPos,
    sample: Option<&FecBlockCells>,
    noise: f32,
    max_iter: usize,
) -> BlockResult {
    SCRATCH8.with(|sc| {
        let sc = &mut *sc.borrow_mut();
        sc.cells.resize(dm.cells_len(), Cell::default());
        sc.app.resize(chain.ldpc8.len(), 0);
        let cells = &mut sc.cells[..];
        deint.for_cells(rx, pos, |q, i| cells[q] = rx[i]);
        dm.llr(&chain.demapper, cells, noise, &mut sc.demap, &mut sc.app);
        let iterations = chain.ldpc8.decode(&mut sc.app, &mut sc.ldpc, max_iter);
        let mut bytes = chain.ldpc8.hard_bytes(&sc.app, chain.ldpc.k / 8);
        let bch = chain.bch.decode(&mut bytes);
        let errors = match sample {
            Some(blk) if iterations.is_some() && bch == BchResult::Clean => {
                carrier_errors(chain, blk, |a| (sc.app[a / 360 * STRIDE + a % 360] < 0) as u8)
            }
            _ => Vec::new(),
        };
        bytes.truncate(chain.k_bch / 8);
        for (b, s) in bytes.iter_mut().zip(&chain.scrambler) {
            *b ^= s;
        }
        BlockResult { bb: bytes, ok: bch != BchResult::Failed, iterations, bch, errors }
    })
}

/// (origin, squared error x |H|^2) per axis of the cells of a block whose transmitted codeword
/// is known (`bit`).
fn carrier_errors(chain: &Chain, blk: &FecBlockCells, bit: impl Fn(usize) -> u8) -> Vec<(u32, f32)> {
    let bits = chain.coding.constellation.bits();
    let mut y = [0u8; 8];
    let mut errors = Vec::with_capacity(2 * blk.origin.len());
    for (q, (o, addr)) in blk.origin.iter().zip(chain.bitdeint.addr.chunks_exact(bits)).enumerate() {
        for (y, &a) in y.iter_mut().zip(addr) {
            *y = bit(a as usize);
        }
        let e = blk.cells[q] - chain.demapper.point(&y[..bits]);
        errors.push((o[0], e.re * e.re * blk.csi_re[q]));
        errors.push((o[1], e.im * e.im * blk.csi_im[q]));
    }
    errors
}

/// Decodes a FEC block with floating point LLRs and the 16 bit decoder (blocks the fast path
/// failed on, experiments and diagnostics).
fn decode_block(
    chain: &Chain,
    blk: &FecBlockCells,
    noise: f32,
    carrier_noise: Option<&[f32]>,
    max_iter: usize,
    alpha: f32,
    diag: bool,
) -> BlockResult {
    let mut llr_dm = Vec::new();
    match carrier_noise {
        Some(cn) if !blk.origin.is_empty() => {
            // cells on carriers noisier than average get proportionally lower weights
            let factor = |o: u32| -> f32 {
                let v = cn.get((o & 0xffff) as usize).copied().unwrap_or(0.0);
                if v > noise { noise / v } else { 1.0 }
            };
            let csi_re: Vec<f32> = blk.csi_re.iter().zip(&blk.origin).map(|(c, o)| c * factor(o[0])).collect();
            let csi_im: Vec<f32> = blk.csi_im.iter().zip(&blk.origin).map(|(c, o)| c * factor(o[1])).collect();
            chain.demapper.llr_parts(&blk.cells, &csi_re, &csi_im, noise, &mut llr_dm);
        }
        _ => chain.demapper.llr(blk, noise, &mut llr_dm),
    }
    let n = llr_dm.len();
    let mut llr = vec![0.0f32; n];
    for (i, &a) in chain.bitdeint.addr.iter().enumerate() {
        llr[a as usize] = llr_dm[i].clamp(-LLR_CLIP, LLR_CLIP);
    }
    let channel = if diag { Some(llr.clone()) } else { None };
    // 16 bit fixed point unless a normalisation factor is set (same performance, twice as fast)
    let iterations = if alpha == 1.0 {
        SCRATCH16.with(|sc| chain.ldpc.decode_fixed(&mut llr, &mut sc.borrow_mut(), max_iter))
    } else {
        SCRATCH.with(|sc| chain.ldpc.decode(&mut llr, &mut sc.borrow_mut(), max_iter, alpha))
    };
    let k_ldpc = chain.ldpc.k;
    let mut bytes: Vec<u8> = llr[..k_ldpc]
        .chunks(8)
        .map(|c| c.iter().enumerate().fold(0u8, |a, (i, &l)| a | (((l < 0.0) as u8) << (7 - i))))
        .collect();
    let bch = chain.bch.decode(&mut bytes);
    let ok = bch != BchResult::Failed;
    // the transmitted codeword, when known: exact per carrier noise measurement
    let mut errors = Vec::new();
    if ok && !blk.origin.is_empty() {
        let cw: Vec<u8> = if iterations.is_some() && bch == BchResult::Clean {
            llr.iter().map(|&l| (l < 0.0) as u8).collect()
        } else {
            let mut cw: Vec<u8> = bytes.iter().flat_map(|&b| (0..8).map(move |i| (b >> (7 - i)) & 1)).collect();
            cw.resize(chain.ldpc.n, 0);
            chain.encoder.encode(&mut cw);
            chain.ldpc.natural_to_tx(&cw)
        };
        let bits = chain.coding.constellation.bits();
        errors = carrier_errors(chain, blk, |a| cw[a]);
        if let Some(ch) = channel {
            // LLR calibration: error rate per |LLR| bin against 1/(1+e^|L|)
            let mut bins = [(0usize, 0usize); 12];
            for i in 0..cw.len() {
                let b = (ch[i].abs() as usize).min(11);
                bins[b].0 += 1;
                bins[b].1 += ((ch[i] < 0.0) as u8 != cw[i]) as usize;
            }
            let cal: Vec<String> =
                bins.iter().enumerate().map(|(b, &(n, e))| format!("{b}:{:.3}({n})", e as f64 / n.max(1) as f64)).collect();
            let bad: Vec<(u32, u32, i32)> = (0..n)
                .filter_map(|i| {
                    let a = chain.bitdeint.addr[i] as usize;
                    let l = ch[a];
                    let o = blk.origin[i / bits][(i % bits) % 2];
                    (l.abs() > 10.0 && (l < 0.0) as u8 != cw[a]).then_some((o >> 16, o & 0xffff, l as i32))
                })
                .collect();
            log::trace!(target: "dvbt2::ldpc", "[ldpc] iterations {iterations:?} {bch:?} calibration {}", cal.join(" "));
            log::trace!(target: "dvbt2::ldpc", "[ldpc]   confident errors (symbol, carrier, llr): {bad:?}");
        }
    }
    let mut bb = bytes[..chain.k_bch / 8].to_vec();
    for (b, s) in bb.iter_mut().zip(&chain.scrambler) {
        *b ^= s;
    }
    BlockResult { bb, ok, iterations, bch, errors }
}

thread_local! {
    static SCRATCH8: std::cell::RefCell<BlockScratch> = std::cell::RefCell::new(BlockScratch::default());
    static SCRATCH: std::cell::RefCell<QcScratch> = std::cell::RefCell::new(QcScratch::default());
    static SCRATCH16: std::cell::RefCell<QcScratch16> = std::cell::RefCell::new(QcScratch16::default());
}

/// LLR magnitude limit: bounds the damage of cells hit by unmodelled interference.
const LLR_CLIP: f32 = 12.0;
