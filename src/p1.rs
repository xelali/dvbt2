//! P1 preamble: detection (C-A-B correlation), fractional/integer frequency offset and
//! S1/S2 signalling (EN 302 755, 5.2.2). Works on samples at the T2 elementary rate.

use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

use crate::params::{FftMode, Preamble, P1_LEN};
use crate::tables::p1_tables::*;

const C_LEN: usize = 542;
const B_LEN: usize = 482;
const A_LEN: usize = 1024;
/// FFT bin of the first active P1 carrier (carrier k=0 of 853).
const FIRST_BIN: usize = 86;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P1Signalling {
    pub s1: u8,
    pub s2: u8,
    pub preamble: Preamble,
    pub fft: FftMode,
    /// S2 field 2: mixed preamble types (FEFs) in the transmission.
    pub mixed: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct P1Detection {
    /// Index of the first sample of P1 in the analysed slice.
    pub pos: usize,
    /// Normalised correlation (1 = noiseless).
    pub metric: f32,
    /// Fractional frequency offset in cycles/sample, within +-1/2048.
    pub cfo_frac: f64,
}

/// Correlation based P1 detector.
pub struct P1Detector {
    fft: Arc<dyn Fft<f32>>,
    mss_scramble: [f32; 384],
    rot: Vec<Complex32>,
}

impl P1Detector {
    pub fn new() -> P1Detector {
        let fft = FftPlanner::new().plan_fft_forward(A_LEN);
        let mut mss_scramble = [0.0; 384];
        let mut sr: u32 = 0x4e46;
        for m in mss_scramble.iter_mut() {
            let b = (sr ^ (sr >> 1)) & 1;
            *m = if b == 0 { 1.0 } else { -1.0 };
            sr >>= 1;
            if b != 0 {
                sr |= 0x4000;
            }
        }
        let rot = (0..A_LEN)
            .map(|n| {
                let ph = -2.0 * PI * n as f64 / A_LEN as f64;
                Complex32::new(ph.cos() as f32, ph.sin() as f32)
            })
            .collect();
        P1Detector { fft, mss_scramble, rot }
    }

    /// Correlation metric for every candidate start `s` with `s + P1_LEN <= x.len()`.
    /// Returns (R_C, R_B, energy) per candidate, phases referred to the candidate start.
    fn correlate(&self, x: &[Complex32]) -> Vec<(Complex32, Complex32, f32)> {
        let n = x.len();
        if n < P1_LEN + 1 {
            return Vec::new();
        }
        let cands = n - P1_LEN + 1;
        // p_C[m] = x[m] conj(x[m+542]) e^{-j 2 pi m/1024}, m in [s, s+542)
        // p_B[m] = x[m] conj(x[m-482]) e^{-j 2 pi m/1024}, m in [s+1566, s+2048)
        // running sums in f64: after a strong P1 the residue of f32 sums would dominate the
        // correlation of a weak or silent section (e.g. an empty FEF part)
        let c64 = |c: Complex32| Complex64::new(c.re as f64, c.im as f64);
        let pc = |m: usize| c64(x[m] * x[m + C_LEN].conj() * self.rot[m % A_LEN]);
        let pb = |m: usize| c64(x[m] * x[m - B_LEN].conj() * self.rot[m % A_LEN]);
        let e = |m: usize| x[m].norm_sqr();
        let mut rc = Complex64::new(0.0, 0.0);
        let mut rb = Complex64::new(0.0, 0.0);
        let mut en = 0.0f64;
        for m in 0..C_LEN {
            rc += pc(m);
            en += (e(m) + e(m + C_LEN)) as f64;
        }
        for m in (C_LEN + A_LEN)..P1_LEN {
            rb += pb(m);
            en += (e(m) + e(m - B_LEN)) as f64;
        }
        let mut out = Vec::with_capacity(cands);
        // running sums in f32 drift; recompute exactly every 4096 candidates
        for s in 0..cands {
            if s > 0 {
                if s % 4096 == 0 {
                    rc = (s..s + C_LEN).map(pc).sum();
                    rb = (s + C_LEN + A_LEN..s + P1_LEN).map(pb).sum();
                    en = (s..s + C_LEN).map(|m| (e(m) + e(m + C_LEN)) as f64).sum::<f64>()
                        + (s + C_LEN + A_LEN..s + P1_LEN).map(|m| (e(m) + e(m - B_LEN)) as f64).sum::<f64>();
                } else {
                    rc += pc(s + C_LEN - 1) - pc(s - 1);
                    rb += pb(s + P1_LEN - 1) - pb(s + C_LEN + A_LEN - 1);
                    en += (e(s + C_LEN - 1) + e(s + 2 * C_LEN - 1) + e(s + P1_LEN - 1) + e(s + P1_LEN - 1 - B_LEN)
                        - e(s - 1)
                        - e(s - 1 + C_LEN)
                        - e(s + C_LEN + A_LEN - 1)
                        - e(s + C_LEN + A_LEN - 1 - B_LEN)) as f64;
                }
            }
            // refer the modulation phase to the candidate start
            let r = self.rot[s % A_LEN].conj();
            let f32c = |c: Complex64| Complex32::new(c.re as f32, c.im as f32);
            out.push((f32c(rc) * r, f32c(rb) * r, (en.max(1e-30) * 0.5) as f32));
        }
        out
    }

    /// Strongest P1 candidate of `x` with a normalised metric above `threshold`.
    pub fn detect(&self, x: &[Complex32], threshold: f32) -> Option<P1Detection> {
        let c = self.correlate(x);
        let mut best: Option<(usize, f32)> = None;
        for (s, &(rc, rb, en)) in c.iter().enumerate() {
            let m = (rc.norm() + rb.norm()) / en;
            if m > threshold && best.is_none_or(|(_, bm)| m > bm) {
                best = Some((s, m));
            }
        }
        let (pos, metric) = best?;
        let (rc, rb, _) = c[pos];
        Some(P1Detection { pos, metric, cfo_frac: frac_cfo(rc, rb) })
    }

    /// Earliest P1 candidate of `x` with a metric above `threshold`: the strongest position
    /// within one P1 length of the first one above it. Short frames and FEF parts put
    /// several P1 (not all of this signal) into a search window.
    pub fn detect_first(&self, x: &[Complex32], threshold: f32) -> Option<P1Detection> {
        let c = self.correlate(x);
        let metric = |s: usize| (c[s].0.norm() + c[s].1.norm()) / c[s].2;
        let mut from = 0;
        loop {
            let first = (from..c.len()).find(|&s| metric(s) > threshold)?;
            let pos = (first..(first + P1_LEN).min(c.len())).max_by(|&a, &b| metric(a).total_cmp(&metric(b)))?;
            let (rc, rb, en) = c[pos];
            if self.frequency_shifted(x, pos, rc.norm() + rb.norm(), en) {
                return Some(P1Detection { pos, metric: metric(pos), cfo_frac: frac_cfo(rc, rb) });
            }
            from = first + P1_LEN;
        }
    }

    /// Whether the correlation at `s` stems from the frequency shifted copies of a P1 rather
    /// than from a narrowband signal (a tone correlates at the P1 lags without the shift:
    /// ~1 unshifted against ~0.6 shifted; a P1 the other way round).
    fn frequency_shifted(&self, x: &[Complex32], s: usize, shifted: f32, en: f32) -> bool {
        let rc: Complex32 = (s..s + C_LEN).map(|m| x[m] * x[m + C_LEN].conj()).sum();
        let rb: Complex32 = (s + C_LEN + A_LEN..s + P1_LEN).map(|m| x[m] * x[m - B_LEN].conj()).sum();
        let plain = (rc.norm() + rb.norm()) / en;
        shifted / en > plain
    }

    /// Fine P1 position: centroid of the correlation plateau above half its maximum around the peak.
    pub fn detect_all(&self, x: &[Complex32], threshold: f32) -> Vec<(usize, f32)> {
        self.correlate(x)
            .iter()
            .enumerate()
            .map(|(s, &(rc, rb, en))| (s, (rc.norm() + rb.norm()) / en))
            .filter(|&(_, m)| m > threshold)
            .collect()
    }

    /// Demodulate the P1 at `x[0..P1_LEN]` after removing `cfo_frac`; searches integer carrier
    /// offsets of up to `max_bins` P1 carriers (8.9 kHz each). Returns the signalling and the
    /// total frequency offset in cycles/sample.
    pub fn decode(&self, x: &[Complex32], cfo_frac: f64, max_bins: i32) -> Option<(P1Signalling, f64, f32)> {
        let mut a: Vec<Complex32> = (0..A_LEN)
            .map(|i| {
                let n = C_LEN + i;
                let ph = -2.0 * PI * cfo_frac * n as f64;
                x[n] * Complex32::new(ph.cos() as f32, ph.sin() as f32)
            })
            .collect();
        self.fft.process(&mut a);
        // k: frequency index relative to DC
        let bin = |k: i32| a[k.rem_euclid(A_LEN as i32) as usize];
        let mut best: Option<(f32, u8, u8, i32, f32)> = None;
        for off in -max_bins..=max_bins {
            let first = FIRST_BIN as i32 - A_LEN as i32 / 2 + off;
            let cells: Vec<Complex32> = P1_ACTIVE_CARRIERS.iter().map(|&k| bin(first + k as i32)).collect();
            let mut diff = [0.0f32; 384];
            let mut total = 0.0;
            for i in 1..384 {
                let d = cells[i] * cells[i - 1].conj();
                diff[i] = d.re * self.mss_scramble[i] * self.mss_scramble[i - 1];
                total += d.norm();
            }
            if total <= 0.0 {
                continue;
            }
            let (m, s1, s2) = ml_s1_s2(&diff);
            let q = m / total;
            if best.is_none_or(|b| q > b.0) {
                best = Some((q, s1, s2, off, q));
            }
        }
        let (q, s1, s2, off, quality) = best?;
        if q < 0.5 {
            return None;
        }
        let preamble = match s1 {
            0 => Preamble::T2Siso,
            1 => Preamble::T2Miso,
            2 => Preamble::NonT2,
            3 => Preamble::T2LiteSiso,
            4 => Preamble::T2LiteMiso,
            _ => return None,
        };
        let sig = P1Signalling {
            s1,
            s2,
            preamble,
            // T2-Lite has no 1K mode: its code (011) signals 16K with GI 1/128, 19/256 or 19/128
            fft: if matches!(preamble, Preamble::T2LiteSiso | Preamble::T2LiteMiso) && s2 >> 1 == 3 {
                FftMode::K16
            } else {
                FftMode::from_s2_field1(s2 >> 1)
            },
            mixed: s2 & 1 != 0,
        };
        Some((sig, cfo_frac + off as f64 / A_LEN as f64, quality))
    }
}

impl Default for P1Detector {
    fn default() -> Self {
        Self::new()
    }
}

/// Fractional CFO from the two correlations: arg(conj(R_C) R_B) = 2 pi cfo 1024.
fn frac_cfo(rc: Complex32, rb: Complex32) -> f64 {
    let p = rc.conj() * rb;
    (p.im as f64).atan2(p.re as f64) / (2.0 * PI * A_LEN as f64)
}

/// Soft maximum likelihood choice of S1 (3 bits) and S2 (4 bits) from the differential products.
fn ml_s1_s2(diff: &[f32; 384]) -> (f32, u8, u8) {
    let bit = |bytes: &[u8], i: usize| (bytes[i >> 3] >> (7 - (i & 7))) & 1;
    let mut best = (f32::MIN, 0u8, 0u8);
    for (c1, p1) in S1_PATTERNS.iter().enumerate() {
        let mut m1 = 0.0;
        for i in 1..64 {
            m1 += if bit(p1, i) != 0 { -diff[i] } else { diff[i] };
        }
        for i in 0..64 {
            m1 += if bit(p1, i) != 0 { -diff[320 + i] } else { diff[320 + i] };
        }
        for (c2, p2) in S2_PATTERNS.iter().enumerate() {
            let mut m = m1;
            for i in 0..256 {
                m += if bit(p2, i) != 0 { -diff[64 + i] } else { diff[64 + i] };
            }
            if m > best.0 {
                best = (m, c1 as u8, c2 as u8);
            }
        }
    }
    best
}
