//! Front end DSP: frequency shift, DC removal and arbitrary ratio resampling.

use num_complex::Complex32;
use std::f64::consts::PI;

/// Polyphase windowed-sinc resampler with an adjustable ratio.
///
/// `step` is the number of input samples per output sample. The filter passes the
/// DVB-T2 band (+-3.9 MHz) of an input sampled a little faster than 64/7 MHz and rejects the
/// images of the interpolation. The filter is tabulated at PHASES fractional delays and
/// interpolated linearly between them (about -90 dB error against the exact filter, with a
/// table that stays in the L1 cache).
pub struct Resampler {
    taps: Vec<[f32; 2 * TAPS]>,
    hist: Vec<Complex32>,
    /// Position of the next output sample, relative to hist[0] (in input samples).
    t: f64,
    pub step: f64,
}

const TAPS: usize = 32;
const PHASES: usize = 64;

impl Resampler {
    /// `cutoff`: -6 dB point relative to the input sample rate (0..0.5).
    pub fn new(step: f64, cutoff: f64) -> Resampler {
        let beta = 8.0; // Kaiser window, ~80 dB side lobes
        let i0 = |x: f64| {
            let mut s = 1.0;
            let mut term = 1.0;
            for k in 1..50 {
                term *= (x / 2.0) / k as f64;
                s += term * term;
            }
            s
        };
        let half = TAPS as f64 / 2.0;
        let mut taps = Vec::with_capacity(PHASES + 1);
        for p in 0..=PHASES {
            // output at fractional delay mu after input sample j = TAPS/2 - 1
            let mu = p as f64 / PHASES as f64;
            let mut h = [0.0f64; TAPS];
            for (j, hj) in h.iter_mut().enumerate() {
                let x = j as f64 - (half - 1.0) - mu;
                let sinc = if x.abs() < 1e-12 { 1.0 } else { (2.0 * PI * cutoff * x).sin() / (PI * x) };
                let sinc = if x.abs() < 1e-12 { 2.0 * cutoff } else { sinc };
                let r = x / half;
                let w = if r.abs() >= 1.0 { 0.0 } else { i0(beta * (1.0 - r * r).sqrt()) / i0(beta) };
                *hj = sinc * w;
            }
            let sum: f64 = h.iter().sum();
            let mut hc = [0.0f32; 2 * TAPS];
            for j in 0..TAPS {
                hc[2 * j] = (h[j] / sum) as f32;
                hc[2 * j + 1] = (h[j] / sum) as f32;
            }
            taps.push(hc);
        }
        // output m is the input interpolated at time m * step (input sample 0 sits at hist[TAPS/2 - 1])
        Resampler { taps, hist: vec![Complex32::new(0.0, 0.0); TAPS / 2 - 1], t: (TAPS / 2 - 1) as f64, step }
    }

    /// The input interpolated at time `t` (input samples, into `hist`).
    #[inline]
    fn point(hist: &[Complex32], taps: &[[f32; 2 * TAPS]], t: f64) -> Complex32 {
        let i = t.floor();
        let pf = (t - i) * PHASES as f64;
        let p = pf.floor();
        let frac = (pf - p) as f32;
        let (i, p) = (i as usize, p as usize);
        let start = i + 1 - TAPS / 2;
        let x: &[Complex32] = &hist[start..start + TAPS];
        // reinterpretation of the complex slice as interleaved floats
        let xf: &[f32] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const f32, 2 * TAPS) };
        let (h0, h1) = (&taps[p], &taps[p + 1]);
        let mut a0 = [0.0f32; 8];
        let mut a1 = [0.0f32; 8];
        for c in 0..(2 * TAPS / 8) {
            for l in 0..8 {
                a0[l] += xf[c * 8 + l] * h0[c * 8 + l];
                a1[l] += xf[c * 8 + l] * h1[c * 8 + l];
            }
        }
        let y0 = Complex32::new(a0[0] + a0[2] + a0[4] + a0[6], a0[1] + a0[3] + a0[5] + a0[7]);
        let y1 = Complex32::new(a1[0] + a1[2] + a1[4] + a1[6], a1[1] + a1[3] + a1[5] + a1[7]);
        y0 + (y1 - y0) * frac
    }

    fn run(hist: &[Complex32], taps: &[[f32; 2 * TAPS]], t0: f64, step: f64, out: &mut [Complex32]) {
        for (m, o) in out.iter_mut().enumerate() {
            *o = Self::point(hist, taps, t0 + m as f64 * step);
        }
    }

    /// `run` with explicit AVX2 / FMA: the two dot products (neighbouring phases) on interleaved
    /// complex samples, 8 floats per register.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_avx2(hist: &[Complex32], taps: &[[f32; 2 * TAPS]], t0: f64, step: f64, out: &mut [Complex32]) {
        use std::arch::x86_64::*;
        for (m, o) in out.iter_mut().enumerate() {
            let t = t0 + m as f64 * step;
            let i = t.floor();
            let pf = (t - i) * PHASES as f64;
            let p = pf.floor();
            let frac = (pf - p) as f32;
            let (i, p) = (i as usize, p as usize);
            let start = i + 1 - TAPS / 2;
            let x = &hist[start..start + TAPS];
            let (h0, h1) = (&taps[p], &taps[p + 1]);
            // SAFETY: x holds TAPS complex = 2 TAPS floats, h0 and h1 2 TAPS floats each
            unsafe {
                let xp = x.as_ptr() as *const f32;
                let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                for c in 0..(2 * TAPS / 8) {
                    let v = _mm256_loadu_ps(xp.add(8 * c));
                    a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(h0.as_ptr().add(8 * c)), a0);
                    a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(h1.as_ptr().add(8 * c)), a1);
                }
                // y0 + frac (y1 - y0), then the four complex lanes summed
                let a = _mm256_fmadd_ps(_mm256_set1_ps(frac), _mm256_sub_ps(a1, a0), a0);
                let s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let mut r = [0.0f32; 4];
                _mm_storeu_ps(r.as_mut_ptr(), s);
                *o = Complex32::new(r[0], r[1]);
            }
        }
    }

    /// Resample `input`, appending to `out`.
    pub fn process(&mut self, input: &[Complex32], out: &mut Vec<Complex32>) {
        self.hist.extend_from_slice(input);
        let limit = self.hist.len().saturating_sub(TAPS / 2) as f64;
        if self.t < limit {
            let n = ((limit - self.t) / self.step).ceil() as usize;
            let n = if self.t + (n as f64 - 1.0) * self.step >= limit { n - 1 } else { n };
            let (t0, step, hist, taps) = (self.t, self.step, &self.hist, &self.taps);
            // single threaded: fast enough, and never waits behind the decoder's jobs
            let start = out.len();
            out.resize(start + n, Complex32::new(0.0, 0.0));
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: the CPU supports AVX2 and FMA (checked above)
                unsafe { Self::run_avx2(hist, taps, t0, step, &mut out[start..]) };
            } else {
                Self::run(hist, taps, t0, step, &mut out[start..]);
            }
            #[cfg(not(target_arch = "x86_64"))]
            Self::run(hist, taps, t0, step, &mut out[start..]);
            self.t = t0 + n as f64 * step;
        }
        // keep the history needed for the next output
        let keep_from = (self.t.floor() as usize + 1).saturating_sub(TAPS / 2);
        let keep_from = keep_from.min(self.hist.len());
        self.hist.drain(..keep_from);
        self.t -= keep_from as f64;
    }
}

/// Numerically controlled oscillator mixing the input down by `freq` (cycles per sample).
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
            let mut rot = Complex32::new(self.phase.cos() as f32, self.phase.sin() as f32);
            for s in chunk.iter_mut() {
                *s *= rot;
                rot *= dw;
            }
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
        let mut r = Resampler::new(fs_in / fs_out, 0.5);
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

    /// The AVX2 path computes what the portable one does.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn resampler_avx2_matches_portable() {
        if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
            return;
        }
        let rs = Resampler::new(10.0 / 9.142857, 0.45);
        let hist: Vec<Complex32> = (0..5000).map(|i| Complex32::new((i as f32 * 0.37).sin(), (i as f32 * 0.11).cos())).collect();
        let (mut a, mut b) = (vec![Complex32::new(0.0, 0.0); 4000], vec![Complex32::new(0.0, 0.0); 4000]);
        Resampler::run(&hist, &rs.taps, 20.3, rs.step, &mut a);
        // SAFETY: checked above
        unsafe { Resampler::run_avx2(&hist, &rs.taps, 20.3, rs.step, &mut b) };
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).norm() < 1e-5, "{x} {y}");
        }
    }
}
