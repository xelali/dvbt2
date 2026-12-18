//! Front end DSP: frequency shift, DC removal and arbitrary ratio resampling.

use num_complex::Complex32;
use std::f64::consts::PI;
use std::sync::Arc;

use crate::simd::{pairs, pairs_mut};

/// Polyphase windowed-sinc resampler with an adjustable ratio.
///
/// `step` is the number of input samples per output sample. The filter is tabulated at PHASES
/// fractional delays and the nearest is used: the timing error of half a phase at most leaves
/// an error about 67 dB below the signal.
///
/// The number of taps follows the transition band between the edge of the wanted signal and
/// the first frequency that must be rejected: few taps for an input sampled well above the T2 rate.
pub struct Resampler {
    /// Taps (a multiple of 8) of every phase, every tap twice (real and imaginary part).
    taps: Arc<Vec<f32>>,
    n_taps: usize,
    hist: Vec<Complex32>,
    /// Position of the next output sample, relative to hist[0] (in input samples).
    t: f64,
    pub step: f64,
}

/// Prime: an input rate at a simple ratio to the T2 rate (10 MS/s: 35/32) uses phases at equal
/// distances, whose taps must not share the sets of the first level cache.
const PHASES: usize = 1009;
/// Stop band attenuation (dB).
const ATTENUATION: f64 = 50.0;

impl Resampler {
    /// `step`: input samples per output sample, `band`: half the bandwidth of the wanted
    /// signal relative to the input sample rate.
    pub fn new(step: f64, band: f64) -> Resampler {
        // rejected: the images of the interpolation (from 1 - band on), and what the output rate
        // folds into the band, if the input holds such frequencies
        let out_rate = 1.0 / step;
        let stop = if out_rate - band < 0.5 { out_rate - band } else { 1.0 - band };
        let width = (stop - band).max(0.02);
        // Kaiser window design
        let n_taps = (((ATTENUATION - 8.0) / (2.285 * 2.0 * PI * width)).ceil() as usize + 1).next_multiple_of(8).clamp(16, 40);
        let cutoff = 0.5 * (band + stop);
        let beta = 0.1102 * (ATTENUATION - 8.7);
        let i0 = |x: f64| {
            let mut s = 1.0;
            let mut term = 1.0;
            for k in 1..50 {
                term *= (x / 2.0) / k as f64;
                s += term * term;
            }
            s
        };
        let half = n_taps as f64 / 2.0;
        let mut taps = Vec::with_capacity((PHASES + 1) * 2 * n_taps);
        for p in 0..=PHASES {
            // output at fractional delay mu after input sample j = n_taps / 2 - 1
            let mu = p as f64 / PHASES as f64;
            let h: Vec<f64> = (0..n_taps)
                .map(|j| {
                    let x = j as f64 - (half - 1.0) - mu;
                    let sinc = if x.abs() < 1e-12 { 2.0 * cutoff } else { (2.0 * PI * cutoff * x).sin() / (PI * x) };
                    let r = x / half;
                    sinc * if r.abs() >= 1.0 { 0.0 } else { i0(beta * (1.0 - r * r).sqrt()) / i0(beta) }
                })
                .collect();
            let sum: f64 = h.iter().sum();
            taps.extend(h.iter().flat_map(|v| [(v / sum) as f32; 2]));
        }
        // output m is the input interpolated at time m * step (input sample 0 sits at hist[n_taps/2 - 1])
        Resampler { taps: Arc::new(taps), n_taps, hist: vec![Complex32::new(0.0, 0.0); n_taps / 2 - 1], t: (n_taps / 2 - 1) as f64, step }
    }

    /// The input interpolated at times `t0 + m step` (input samples, into `hist`).
    #[inline(always)]
    fn run<const T: usize>(hist: &[Complex32], taps: &[f32], t0: f64, step: f64, out: &mut [Complex32]) {
        // 32.32 fixed point time, from an exact start every block
        for (b, out) in out.chunks_mut(1024).enumerate() {
            let t = t0 + (b * 1024) as f64 * step + 0.5 / PHASES as f64;
            let mut fx = (t * 4294967296.0) as u64;
            let dfx = (step * 4294967296.0).round() as u64;
            for o in out {
                let (i, p) = ((fx >> 32) as usize, ((fx as u32 as u64 * PHASES as u64) >> 32) as usize);
                fx += dfx;
                let x: &[[f32; 2]; T] = pairs(&hist[i + 1 - T / 2..][..T]).try_into().unwrap();
                let h = &taps[p * 2 * T..][..2 * T];
                *o = Self::dot(x.as_flattened(), h);
            }
        }
    }

    /// Sum of interleaved complex samples times taps.
    #[inline(always)]
    fn dot(x: &[f32], h: &[f32]) -> Complex32 {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of the baseline; whole blocks of 16 floats of equally long slices
        unsafe {
            use std::arch::aarch64::*;
            assert_eq!(x.len(), h.len());
            let mut a = [vdupq_n_f32(0.0); 4];
            for c in 0..x.len() / 16 {
                let (x, h) = (vld1q_f32_x4(x.as_ptr().add(16 * c)), vld1q_f32_x4(h.as_ptr().add(16 * c)));
                a[0] = vfmaq_f32(a[0], x.0, h.0);
                a[1] = vfmaq_f32(a[1], x.1, h.1);
                a[2] = vfmaq_f32(a[2], x.2, h.2);
                a[3] = vfmaq_f32(a[3], x.3, h.3);
            }
            let s = vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3]));
            Complex32::new(vgetq_lane_f32::<0>(s) + vgetq_lane_f32::<2>(s), vgetq_lane_f32::<1>(s) + vgetq_lane_f32::<3>(s))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut a = [0.0f32; 8];
            for (x, h) in x.as_chunks::<8>().0.iter().zip(h.as_chunks::<8>().0) {
                for l in 0..8 {
                    a[l] += x[l] * h[l];
                }
            }
            Complex32::new(a[0] + a[2] + a[4] + a[6], a[1] + a[3] + a[5] + a[7])
        }
    }

    /// Number of outputs the history yields.
    fn ready(&self) -> usize {
        let limit = self.hist.len().saturating_sub(self.n_taps / 2 + 1) as f64;
        if self.t >= limit {
            return 0;
        }
        let n = ((limit - self.t) / self.step).ceil() as usize;
        if self.t + (n as f64 - 1.0) * self.step >= limit { n - 1 } else { n }
    }

    /// Input samples still to come for `n` outputs.
    pub(crate) fn input_for(&self, n: usize) -> usize {
        let last = self.t + (n as f64 - 1.0) * self.step;
        (last.floor() as usize + self.n_taps / 2 + 2).saturating_sub(self.hist.len())
    }

    /// The outputs at `t0 + m step` in `hist`.
    fn fill(taps: &[f32], n_taps: usize, hist: &[Complex32], t0: f64, step: f64, out: &mut [Complex32]) {
        match n_taps {
            16 => Self::run::<16>(hist, taps, t0, step, out),
            24 => Self::run::<24>(hist, taps, t0, step, out),
            32 => Self::run::<32>(hist, taps, t0, step, out),
            _ => Self::run::<40>(hist, taps, t0, step, out),
        }
    }

    /// Moves on by `n` outputs, keeping the history needed for the next one.
    fn advance(&mut self, n: usize) {
        self.t += n as f64 * self.step;
        let keep_from = (self.t.floor() as usize + 1).saturating_sub(self.n_taps / 2);
        let keep_from = keep_from.min(self.hist.len());
        self.hist.drain(..keep_from);
        self.t -= keep_from as f64;
    }

    /// Resample `input`, appending to `out`.
    pub fn process(&mut self, input: &[Complex32], out: &mut Vec<Complex32>) {
        self.hist.extend_from_slice(input);
        let (n, start) = (self.ready(), out.len());
        out.resize(start + n, Complex32::new(0.0, 0.0));
        Self::fill(&self.taps, self.n_taps, &self.hist, self.t, self.step, &mut out[start..]);
        self.advance(n);
    }

    /// What `nco.mix` and `process` do with `input`, as a job for another thread: the states
    /// of both move on at once.
    pub(crate) fn defer(&mut self, nco: &mut Nco, mut input: Vec<Complex32>) -> FrontEndJob {
        // (the history the next outputs need: mixed here as well)
        let keep = (2 * self.n_taps + 2 * self.step.ceil() as usize).min(input.len());
        let start = nco.clone();
        nco.advance(-2.0 * PI * nco.freq * (input.len() - keep) as f64);
        let mut tail = input[input.len() - keep..].to_vec();
        nco.mix(&mut tail);
        let mixed = self.hist.len();
        let (t, step, n_taps, taps) = (self.t, self.step, self.n_taps, self.taps.clone());
        input.splice(0..0, self.hist.iter().copied());
        self.hist.resize(input.len() - keep, Complex32::new(0.0, 0.0));
        self.hist.extend_from_slice(&tail);
        let outputs = self.ready();
        self.advance(outputs);
        FrontEndJob { input, mixed, nco: start, taps, n_taps, t, step, outputs }
    }
}

/// Mixing and resampling of a run of samples (`Resampler::defer`).
pub(crate) struct FrontEndJob {
    /// Samples, the first `mixed` of them mixed already.
    input: Vec<Complex32>,
    mixed: usize,
    nco: Nco,
    taps: Arc<Vec<f32>>,
    n_taps: usize,
    t: f64,
    step: f64,
    /// Number of output samples.
    pub(crate) outputs: usize,
}

impl FrontEndJob {
    pub(crate) fn run(mut self) -> Vec<Complex32> {
        self.nco.mix(&mut self.input[self.mixed..]);
        let mut out = vec![Complex32::new(0.0, 0.0); self.outputs];
        Resampler::fill(&self.taps, self.n_taps, &self.input, self.t, self.step, &mut out);
        out
    }
}

/// Multiplies x[i] by start step^i (a recurrence: for blocks of up to about 1000).
pub(crate) fn rotate(x: &mut [Complex32], start: Complex32, step: Complex32) {
    // eight phasors, every one advancing by eight samples
    const L: usize = 8;
    let mut rot = [start; L];
    for i in 1..L {
        rot[i] = rot[i - 1] * step;
    }
    let mut step8 = step;
    for _ in 0..3 {
        step8 *= step8;
    }
    let (mut re, mut im) = (rot.map(|r| r.re), rot.map(|r| r.im));
    let (sr, si) = (step8.re, step8.im);
    let (blocks, tail) = pairs_mut(x).as_chunks_mut::<L>();
    for b in blocks {
        for i in 0..L {
            let [xr, xi] = b[i];
            b[i] = [xr * re[i] - xi * im[i], xr * im[i] + xi * re[i]];
        }
        for i in 0..L {
            (re[i], im[i]) = (re[i] * sr - im[i] * si, re[i] * si + im[i] * sr);
        }
    }
    for (i, v) in tail.iter_mut().enumerate() {
        *v = [v[0] * re[i] - v[1] * im[i], v[0] * im[i] + v[1] * re[i]];
    }
}

/// Numerically controlled oscillator mixing the input down by `freq` (cycles per sample).
#[derive(Clone)]
pub struct Nco {
    phase: f64,
    pub freq: f64,
}

impl Nco {
    pub fn new() -> Nco {
        Nco { phase: 0.0, freq: 0.0 }
    }

    /// Turns the phase of the samples to come by `angle` (rad).
    pub fn advance(&mut self, angle: f64) {
        self.phase = (self.phase + angle).rem_euclid(2.0 * PI);
    }

    pub fn mix(&mut self, x: &mut [Complex32]) {
        if self.freq == 0.0 {
            return;
        }
        // exact rotator every 1024 samples, recursive in between
        let w = -2.0 * PI * self.freq;
        let dw = Complex32::new(w.cos() as f32, w.sin() as f32);
        for chunk in x.chunks_mut(1024) {
            rotate(chunk, Complex32::new(self.phase.cos() as f32, self.phase.sin() as f32), dw);
            self.phase = (self.phase + w * chunk.len() as f64).rem_euclid(2.0 * PI);
        }
    }
}

impl Default for Nco {
    fn default() -> Self {
        Self::new()
    }
}

/// Slow DC offset remover (first order IIR).
pub struct DcBlocker {
    dc: Complex32,
    alpha: f32,
}

impl DcBlocker {
    pub fn new(alpha: f32) -> DcBlocker {
        DcBlocker { dc: Complex32::new(0.0, 0.0), alpha }
    }
    pub fn process(&mut self, x: &mut [Complex32]) {
        // block-wise estimate: cheap and good enough for a slowly varying offset
        for chunk in x.chunks_mut(4096) {
            let mean = chunk.iter().sum::<Complex32>() / chunk.len() as f32;
            let a = 1.0 - (1.0 - self.alpha).powi(chunk.len() as i32);
            self.dc += (mean - self.dc) * a;
            for s in chunk.iter_mut() {
                *s -= self.dc;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The deferred front end gives the samples of the direct one, in any division of the input.
    #[test]
    fn deferred_is_the_same() {
        let x: Vec<Complex32> = (0..60_000).map(|i| Complex32::from_polar(1.0, (i as f32 * 0.37).sin() * 3.0 + i as f32 * 0.2)).collect();
        for step in [1.09375, 1.0 + 1e-5, 0.8, 2.3] {
            let (mut n1, mut r1) = (Nco::new(), Resampler::new(step, 0.427 / step.max(1.0)));
            let (mut n2, mut r2) = (Nco::new(), Resampler::new(step, 0.427 / step.max(1.0)));
            (n1.freq, n2.freq) = (0.0123, 0.0123);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let mut all = x.clone();
            n1.mix(&mut all);
            r1.process(&all, &mut a);
            let mut at = 0;
            for len in [1000, 40_000, 3, 60, 17, 5000, 0, 13_920] {
                let job = r2.defer(&mut n2, x[at..at + len].to_vec());
                let n = job.outputs;
                let out = job.run();
                assert_eq!(out.len(), n);
                b.extend(out);
                at += len;
            }
            assert_eq!(a.len(), b.len(), "step {step}");
            let err = a.iter().zip(&b).map(|(a, b)| (a - b).norm()).fold(0.0f32, f32::max);
            assert!(err < 2e-3, "step {step}: {err}");
            // the input asked for is what it takes
            let need = r2.input_for(500);
            assert!(r2.defer(&mut n2, vec![Complex32::new(0.0, 0.0); need]).outputs >= 500);
        }
    }

    #[test]
    fn resampler_tone() {
        // a tone at 3 MHz of a 9.2 MHz stream, resampled to 64/7 MHz, keeps its frequency and level
        let fs_in = 9.2e6;
        let fs_out = 64.0e6 / 7.0;
        let f = 3.0e6;
        let n = 200_000;
        let input: Vec<Complex32> = (0..n)
            .map(|i| {
                let ph = 2.0 * PI * f * i as f64 / fs_in;
                Complex32::new(ph.cos() as f32, ph.sin() as f32)
            })
            .collect();
        let mut r = Resampler::new(fs_in / fs_out, 3.9e6 / fs_in);
        let mut out = Vec::new();
        for c in input.chunks(7777) {
            r.process(c, &mut out);
        }
        let delay = 0.0;
        let mut err = 0.0f64;
        let mut cnt = 0;
        for (m, y) in out.iter().enumerate().skip(100) {
            let t_in = m as f64 * fs_in / fs_out - delay;
            let ph = 2.0 * PI * f * t_in / fs_in;
            let ideal = Complex32::new(ph.cos() as f32, ph.sin() as f32);
            err += (*y - ideal).norm_sqr() as f64;
            cnt += 1;
        }
        let mer = -10.0 * (err / cnt as f64).log10();
        assert!(mer > 50.0, "resampler error {mer} dB");
        assert!((out.len() as f64 - n as f64 * fs_out / fs_in).abs() < 40.0);
    }
}
