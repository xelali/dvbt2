//! FFT of an OFDM symbol.
//!
//! [`SymbolFft`] is rustfft on x86_64, where its AVX code is several times faster, and [`FourStepFft`] on other processors.
//!
//! [`FourStepFft`] is arranged for small caches: a transform of N = N1 N2 points in two steps (Bailey): N2 transforms of N1 points down the
//! columns of the input seen as an N1 x N2 matrix, twiddle factors, and N1 transforms of N2 points
//! along the rows. Four columns (or rows) are copied to a small buffer and transformed
//! together, one per vector lane, so everything but the three passes over the data itself
//! stays in the first level cache, and no shuffles are needed within the transforms.

use num_complex::Complex32;
use std::f64::consts::PI;

use crate::prefetch;
use crate::simd::{pairs, pairs_mut, F32x4};

/// Columns (rows) transformed together.
const W: usize = 4;
/// Twiddle factors follow a recurrence over this many groups of columns, then start from exact values.
const RESEED: usize = 16;

/// Groups of W columns (rows) copied together: a whole cache line of every row.
const G: usize = 2;

/// W complex numbers.
#[derive(Clone, Copy)]
struct Cv {
    re: F32x4,
    im: F32x4,
}

impl Cv {
    #[inline(always)]
    fn splat(c: Complex32) -> Cv {
        Cv { re: F32x4::splat(c.re), im: F32x4::splat(c.im) }
    }
}

#[inline(always)]
fn add(a: Cv, b: Cv) -> Cv {
    Cv { re: a.re.add(b.re), im: a.im.add(b.im) }
}
#[inline(always)]
fn sub(a: Cv, b: Cv) -> Cv {
    Cv { re: a.re.sub(b.re), im: a.im.sub(b.im) }
}
/// a - j b
#[inline(always)]
fn sub_j(a: Cv, b: Cv) -> Cv {
    Cv { re: a.re.add(b.im), im: a.im.sub(b.re) }
}
/// a + j b
#[inline(always)]
fn add_j(a: Cv, b: Cv) -> Cv {
    Cv { re: a.re.sub(b.im), im: a.im.add(b.re) }
}
#[inline(always)]
fn scale(a: Cv, w: Complex32) -> Cv {
    mul(a, Cv::splat(w))
}
#[inline(always)]
fn mul(a: Cv, b: Cv) -> Cv {
    Cv { re: a.re.mul(b.re).sub_mul(a.im, b.im), im: a.re.mul(b.im).add_mul(a.im, b.re) }
}

/// W transforms of `n` points (a power of two), radix 4 Stockham.
struct Small {
    n: usize,
    /// w^p, w^2p, w^3p for every pass but the last (n / 4 for the first, then n / 16 ...).
    tw: Vec<[Complex32; 3]>,
}

impl Small {
    fn new(n: usize) -> Small {
        let mut tw = Vec::new();
        let mut m = n;
        while m > 4 {
            for p in 0..m / 4 {
                tw.push(std::array::from_fn(|i| unit(((i + 1) * p) as f64 / m as f64)));
            }
            m /= 4;
        }
        Small { n, tw }
    }

    /// Transforms `x`, using `y`; returns whether the result is in `y`.
    #[inline(always)]
    fn run(&self, x: &mut [Cv], y: &mut [Cv]) -> bool {
        let (mut a, mut b) = (&mut x[..self.n], &mut y[..self.n]);
        let (mut m, mut s, mut in_y) = (self.n, 1, false);
        let mut tw = &self.tw[..];
        while m > 4 {
            let (now, rest) = tw.split_at(m / 4);
            pass4(a, b, s, now);
            tw = rest;
            (a, b) = (b, a);
            m /= 4;
            s *= 4;
            in_y = !in_y;
        }
        if m == 4 {
            let (x0, r) = a.split_at(s);
            let (x1, r) = r.split_at(s);
            let (x2, x3) = r.split_at(s);
            let (y0, r) = b.split_at_mut(s);
            let (y1, r) = r.split_at_mut(s);
            let (y2, y3) = r.split_at_mut(s);
            for q in 0..s {
                let (s02, d02) = (add(x0[q], x2[q]), sub(x0[q], x2[q]));
                let (s13, d13) = (add(x1[q], x3[q]), sub(x1[q], x3[q]));
                y0[q] = add(s02, s13);
                y1[q] = sub_j(d02, d13);
                y2[q] = sub(s02, s13);
                y3[q] = add_j(d02, d13);
            }
            in_y = !in_y;
        } else if m == 2 {
            let (x0, x1) = a.split_at(s);
            let (y0, y1) = b.split_at_mut(s);
            for q in 0..s {
                y0[q] = add(x0[q], x1[q]);
                y1[q] = sub(x0[q], x1[q]);
            }
            in_y = !in_y;
        }
        in_y
    }
}

/// A radix 4 pass with stride `s`.
#[inline(always)]
fn pass4(x: &[Cv], y: &mut [Cv], s: usize, tw: &[[Complex32; 3]]) {
    let quarter = x.len() / 4;
    let (x0, r) = x.split_at(quarter);
    let (x1, r) = r.split_at(quarter);
    let (x2, x3) = r.split_at(quarter);
    for (p, (w, y)) in tw.iter().zip(y.chunks_exact_mut(4 * s)).enumerate() {
        let (y0, r) = y.split_at_mut(s);
        let (y1, r) = r.split_at_mut(s);
        let (y2, y3) = r.split_at_mut(s);
        let at = p * s..(p + 1) * s;
        let (x0, x1, x2, x3) = (&x0[at.clone()], &x1[at.clone()], &x2[at.clone()], &x3[at]);
        for q in 0..s {
            let (s02, d02) = (add(x0[q], x2[q]), sub(x0[q], x2[q]));
            let (s13, d13) = (add(x1[q], x3[q]), sub(x1[q], x3[q]));
            y0[q] = add(s02, s13);
            y1[q] = scale(sub_j(d02, d13), w[0]);
            y2[q] = scale(sub(s02, s13), w[1]);
            y3[q] = scale(add_j(d02, d13), w[2]);
        }
    }
}

/// exp(-j 2 pi x)
fn unit(x: f64) -> Complex32 {
    let a = -2.0 * PI * x;
    Complex32::new(a.cos() as f32, a.sin() as f32)
}

/// The FFT of the receiver: the fastest one for the processor.
#[cfg(not(target_arch = "x86_64"))]
pub type SymbolFft = FourStepFft;
/// The FFT of the receiver: the fastest one for the processor.
#[cfg(target_arch = "x86_64")]
pub type SymbolFft = LibraryFft;

/// Forward FFT of `n` points with unitary scaling, by rustfft.
#[cfg(target_arch = "x86_64")]
pub struct LibraryFft {
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    gain: f32,
}

#[cfg(target_arch = "x86_64")]
impl LibraryFft {
    /// `n`: any size.
    pub fn new(n: usize) -> LibraryFft {
        LibraryFft { fft: rustfft::FftPlanner::new().plan_fft_forward(n), gain: 1.0 / (n as f32).sqrt() }
    }

    /// Transform size.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.fft.len()
    }

    /// `count` bins of the spectrum of `x` from bin `first` on (cyclic), scaled by 1 / sqrt(n).
    pub fn bins(&self, x: &[Complex32], first: usize, count: usize) -> Vec<Complex32> {
        thread_local! {
            static WORK: std::cell::RefCell<Vec<Complex32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (n, scratch) = (self.len(), self.fft.get_inplace_scratch_len());
        assert!(x.len() == n && count <= n);
        WORK.with(|w| {
            let w = &mut *w.borrow_mut();
            if w.len() < n + scratch {
                w.resize(n + scratch, Complex32::default());
            }
            let (y, scratch) = w[..n + scratch].split_at_mut(n);
            y.copy_from_slice(x);
            self.fft.process_with_scratch(y, scratch);
            let (wrapped, from_first) = y.split_at(first % n);
            from_first.iter().chain(wrapped).take(count).map(|v| v * self.gain).collect()
        })
    }
}

/// Forward FFT of `n` points with unitary scaling, in four steps.
pub struct FourStepFft {
    n1: usize,
    n2: usize,
    col: Small,
    row: Small,
    /// Twiddle factors of every RESEED-th group of columns, by row (scaling included).
    seed: Vec<Cv>,
    /// Twiddle step of every row from a group of columns to the next.
    step: Vec<Complex32>,
}

impl FourStepFft {
    /// `n`: a power of two, 1024 at least.
    pub fn new(n: usize) -> FourStepFft {
        assert!(n.is_power_of_two() && n >= 1024);
        let n1 = 1 << (n.ilog2() / 2);
        let n2 = n / n1;
        let gain = 1.0 / (n as f32).sqrt();
        let w = |row: usize, col: usize| unit((row * col % n) as f64 / n as f64);
        let mut seed = Vec::new();
        for g in (0..n2 / W).step_by(RESEED) {
            for r in 0..n1 {
                let t: [Complex32; W] = std::array::from_fn(|l| w(r, g * W + l) * gain);
                let (re, im) = F32x4::load2(&t.map(|t| [t.re, t.im]));
                seed.push(Cv { re, im });
            }
        }
        FourStepFft { n1, n2, col: Small::new(n1), row: Small::new(n2), seed, step: (0..n1).map(|r| w(r, W)).collect() }
    }

    /// Transform size.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.n1 * self.n2
    }

    /// `count` bins of the spectrum of `x` from bin `first` on (cyclic), scaled by 1 / sqrt(n).
    pub fn bins(&self, x: &[Complex32], first: usize, count: usize) -> Vec<Complex32> {
        thread_local! {
            static WORK: std::cell::RefCell<Vec<Cv>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        WORK.with(|w| self.bins_with(x, first, count, &mut w.borrow_mut()))
    }

    fn bins_with(&self, x: &[Complex32], first: usize, count: usize, mid: &mut Vec<Cv>) -> Vec<Complex32> {
        let (n, n1, n2) = (self.len(), self.n1, self.n2);
        let x = pairs(x);
        assert!(x.len() == n && count <= n && n2 <= 256);
        let zero = Cv::splat(Complex32::new(0.0, 0.0));
        mid.resize(n / W, zero);
        let mut a = [[zero; 256]; G];
        let (mut b, mut tw) = ([zero; 256], [zero; 256]);
        // columns; the result of a group of columns stays together in every row of `mid`
        for g in (0..n2 / W).step_by(G) {
            if g % RESEED == 0 {
                tw[..n1].copy_from_slice(&self.seed[g / RESEED * n1..][..n1]);
            }
            for (r, row) in x.chunks_exact(n2).enumerate() {
                // the stride defeats the hardware prefetcher: announce the rows ahead
                prefetch::write(x, (r + 4) * n2 + g * W);
                for (a, v) in a.iter_mut().zip(row[g * W..][..G * W].as_chunks::<W>().0) {
                    let (re, im) = F32x4::load2(v);
                    a[r] = Cv { re, im };
                }
            }
            for (i, a) in a.iter_mut().enumerate() {
                if !self.col.run(a, &mut b) {
                    b[..n1].copy_from_slice(&a[..n1]);
                }
                for (((a, b), t), &st) in a.iter_mut().zip(&b[..n1]).zip(&mut tw).zip(&self.step) {
                    *a = mul(*b, *t);
                    if g + i + 1 < n2 / W {
                        *t = scale(*t, st);
                    }
                }
            }
            for r in 0..n1 {
                prefetch::write(mid, (r + 4) * (n2 / W) + g);
                let row = &mut mid[r * (n2 / W)..][..n2 / W];
                for (i, a) in a.iter().enumerate() {
                    row[g + i] = a[r];
                }
            }
        }
        // rows, G W at a time: bin k1 + N1 k2 from row k1
        let mut out = vec![Complex32::new(0.0, 0.0); n + G * W];
        for (k1, rows) in mid.chunks_exact(G * n2).enumerate() {
            let k1 = k1 * G * W;
            for (a, rows) in a.iter_mut().zip(rows.chunks_exact(n2)) {
                // transposed: lane = row
                let (r0, r) = rows.split_at(n2 / W);
                let (r1, r) = r.split_at(n2 / W);
                let (r2, r3) = r.split_at(n2 / W);
                for (g, o) in a[..n2].as_chunks_mut::<W>().0.iter_mut().enumerate() {
                    let v = [r0[g], r1[g], r2[g], r3[g]];
                    let (re, im) = (F32x4::transpose(v.map(|v| v.re)), F32x4::transpose(v.map(|v| v.im)));
                    *o = std::array::from_fn(|i| Cv { re: re[i], im: im[i] });
                }
                if self.row.run(a, &mut b) {
                    a[..n2].copy_from_slice(&b[..n2]);
                }
            }
            let res: [&[Cv]; G] = std::array::from_fn(|i| &a[i][..n2]);
            let start = (k1 + n - first % n) % n;
            let mut at = start;
            for k2 in 0..n2 {
                if at < count || at + G * W > n {
                    prefetch::write(&out, at + 4 * n1);
                    for (o, r) in pairs_mut(&mut out[at..at + G * W]).as_chunks_mut::<W>().0.iter_mut().zip(&res) {
                        F32x4::store2(r[k2].re, r[k2].im, o);
                    }
                }
                at += n1;
                if at >= n {
                    at -= n;
                }
            }
            // a group across the end wraps around
            let last = start % n1 + n - n1;
            for k in n..last + G * W {
                out[k - n] = out[k];
            }
        }
        out.truncate(count);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bins rustfft computes, for every symbol size and for windows across the end.
    #[test]
    fn matches_rustfft() {
        for log in 10..=15 {
            let n = 1usize << log;
            let mut seed = 3u64;
            let mut rnd = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            };
            let x: Vec<Complex32> = (0..n).map(|_| Complex32::new(rnd(), rnd())).collect();
            let mut want = x.clone();
            rustfft::FftPlanner::new().plan_fft_forward(n).process(&mut want);
            let (four, used) = (FourStepFft::new(n), SymbolFft::new(n));
            for (first, count) in [(0, n), (n / 2 + 87, n * 5 / 6 + 1), (n - 3, 11), (1, n)] {
                for got in [four.bins(&x, first, count), used.bins(&x, first, count)] {
                    assert_eq!(got.len(), count);
                    for (i, g) in got.iter().enumerate() {
                        let w = want[(first + i) % n] / (n as f32).sqrt();
                        assert!((g - w).norm() < 3e-6, "n {n} first {first} bin {i}: {g} {w}");
                    }
                }
            }
        }
    }
}
