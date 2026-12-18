//! Channel estimation helpers: pilot grid interpolation in frequency.

use num_complex::Complex32;
use std::f32::consts::PI;

/// Interpolates channel samples given on a regular carrier grid (every `spacing` carriers,
/// starting at carrier 0) to all carriers `0..k_total`, with a windowed sinc filter applied
/// after removing the mean delay of the channel.
pub struct FreqInterpolator {
    spacing: usize,
    /// Half length of the interpolation filter (taps on each side).
    half: usize,
    /// weights[j][m]: fractional position j/spacing, tap m (grid offset m - half + 1).
    weights: Vec<Vec<f32>>,
    /// Filter the grid points too (else they are taken as they are).
    smooth_grid: bool,
}

impl FreqInterpolator {
    /// `bandwidth`: fraction (0..1] of the delay range N/spacing the filter passes.
    pub fn new(spacing: usize, half: usize, bandwidth: f32) -> FreqInterpolator {
        let weights = (0..spacing)
            .map(|j| {
                let f = j as f32 / spacing as f32;
                let mut w: Vec<f32> = (0..2 * half)
                    .map(|m| {
                        let x = m as f32 - (half as f32 - 1.0) - f;
                        let s = if x.abs() < 1e-6 { 1.0 } else { (PI * bandwidth * x).sin() / (PI * bandwidth * x) };
                        // Blackman window over the filter span
                        let r = (x / (half as f32 + 0.5)).clamp(-1.0, 1.0);
                        let win = 0.42 + 0.5 * (PI * r).cos() + 0.08 * (2.0 * PI * r).cos();
                        s * win
                    })
                    .collect();
                let sum: f32 = w.iter().sum();
                w.iter_mut().for_each(|v| *v /= sum);
                w
            })
            .collect();
        FreqInterpolator::with(spacing, half, weights, false)
    }

    /// Wiener interpolator for a channel whose delay profile is flat over `bandwidth` (fraction
    /// of the delay range N/spacing, centred once the delay is removed) and pilot estimates with
    /// noise to signal ratio `nsr`: minimum mean square error weights of the 2 `half` nearest
    /// grid points. Grid points are smoothed as well.
    pub fn wiener(spacing: usize, half: usize, bandwidth: f32, nsr: f32) -> FreqInterpolator {
        let bw = bandwidth as f64;
        // correlation of the channel at a distance of x grid points
        let corr = |x: f64| if x.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * bw * x).sin() / (std::f64::consts::PI * bw * x) };
        let n = 2 * half;
        let weights = (0..spacing)
            .map(|j| {
                let f = j as f64 / spacing as f64;
                // taps m at grid offsets m - half + 1 from the grid point at or below k
                let off = |m: usize| m as f64 - (half as f64 - 1.0);
                let mut a = vec![vec![0.0f64; n + 1]; n];
                for r in 0..n {
                    for c in 0..n {
                        a[r][c] = corr(off(r) - off(c)) + if r == c { nsr as f64 } else { 0.0 };
                    }
                    a[r][n] = corr(off(r) - f);
                }
                solve(&mut a).into_iter().map(|v| v as f32).collect()
            })
            .collect();
        FreqInterpolator::with(spacing, half, weights, true)
    }

    fn with(spacing: usize, half: usize, weights: Vec<Vec<f32>>, smooth_grid: bool) -> FreqInterpolator {
        FreqInterpolator { spacing, half, weights, smooth_grid }
    }

    /// `grid[i]` is the channel at carrier `i * spacing`; `out` receives `k_total` values.
    /// `delay` is the mean channel delay in samples of an FFT of size `fft_size`.
    pub fn run(&self, grid: &[Complex32], delay: f32, fft_size: usize, out: &mut Vec<Complex32>) {
        let g = grid.len();
        let k_total = (g - 1) * self.spacing + 1;
        let w = 2.0 * PI * delay / fft_size as f32;
        // derotate: remove the mean delay so that the grid is a low pass sequence
        let step = Complex32::from_polar(1.0, w * self.spacing as f32);
        let mut rot = Complex32::new(1.0, 0.0);
        let pad = self.half + 1;
        let mut ext = vec![Complex32::new(0.0, 0.0); g + 2 * pad];
        for (i, &v) in grid.iter().enumerate() {
            ext[pad + i] = v * rot;
            if i % 64 == 63 {
                rot = Complex32::from_polar(1.0, w * ((i + 1) * self.spacing) as f32);
            } else {
                rot *= step;
            }
        }
        // extrapolate beyond the band edges with a least squares line through the edge points
        let fit = (8usize).min(g);
        let line = |pts: &[Complex32]| {
            let n = pts.len() as f32;
            let mx = (n - 1.0) / 2.0;
            let my: Complex32 = pts.iter().sum::<Complex32>() / n;
            let mut sxy = Complex32::new(0.0, 0.0);
            let mut sxx = 0.0;
            for (i, &p) in pts.iter().enumerate() {
                let dx = i as f32 - mx;
                sxy += (p - my) * dx;
                sxx += dx * dx;
            }
            let b = if sxx > 0.0 { sxy / sxx } else { Complex32::new(0.0, 0.0) };
            (my - b * mx, b)
        };
        let (a0, b0) = line(&ext[pad..pad + fit]);
        for i in 0..pad {
            ext[i] = a0 + b0 * (i as f32 - pad as f32);
        }
        let (a1, b1) = line(&ext[pad + g - fit..pad + g]);
        for i in 0..pad {
            ext[pad + g + i] = a1 + b1 * ((fit + i) as f32);
        }
        out.clear();
        out.resize(k_total, Complex32::new(0.0, 0.0));
        // per phase j the filter is a convolution along the grid: accumulate tap by tap over
        // all outputs (contiguous, vectorises)
        let xf = bytemuck_f32(&ext);
        let mut acc: Vec<f32> = Vec::with_capacity(2 * g);
        for j in 0..self.spacing {
            let n_out = (k_total - j).div_ceil(self.spacing);
            if j == 0 && !self.smooth_grid {
                for i in 0..n_out {
                    out[i * self.spacing] = ext[pad + i];
                }
                continue;
            }
            acc.clear();
            acc.resize(2 * n_out, 0.0);
            // output i takes ext[pad + i + 1 - half + m] with tap m. A few outputs at a time,
            // tap by tap: their sums stay in registers over the taps (the sums of every output
            // in the order of the taps, as tap by tap over all outputs)
            const BLOCK: usize = 16;
            let wj = &self.weights[j];
            let first = 2 * (pad + 1 - self.half);
            let (blocks, tail) = acc.as_chunks_mut::<BLOCK>();
            for (b, ab) in blocks.iter_mut().enumerate() {
                let mut s = [0.0f32; BLOCK];
                for (m, &w) in wj.iter().enumerate() {
                    let x: &[f32; BLOCK] = xf[first + 2 * m + b * BLOCK..][..BLOCK].try_into().unwrap();
                    for (a, &x) in s.iter_mut().zip(x) {
                        *a += w * x;
                    }
                }
                *ab = s;
            }
            let done = blocks.len() * BLOCK;
            for (m, &w) in wj.iter().enumerate() {
                let from = first + 2 * m + done;
                for (a, &x) in tail.iter_mut().zip(&xf[from..]) {
                    *a += w * x;
                }
            }
            for (i, v) in acc.as_chunks::<2>().0.iter().enumerate() {
                out[i * self.spacing + j] = Complex32::new(v[0], v[1]);
            }
        }
        // restore the delay
        let mut rot = Complex32::new(1.0, 0.0);
        let step1 = Complex32::from_polar(1.0, -w);
        for (k, o) in out.iter_mut().enumerate() {
            if k % 256 == 0 {
                rot = Complex32::from_polar(1.0, -w * k as f32);
            }
            *o *= rot;
            rot *= step1;
        }
    }
}

/// Solves the linear system in the augmented matrix `a` (n rows, n + 1 columns) by Gaussian
/// elimination with partial pivoting.
fn solve(a: &mut [Vec<f64>]) -> Vec<f64> {
    let n = a.len();
    for c in 0..n {
        let p = (c..n).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs())).unwrap();
        a.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..=n {
                a[r][k] -= f * a[c][k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (a[r][n] - s) / a[r][r];
    }
    x
}

/// Mean delay (in samples) of a channel sampled every `spacing` carriers: from the average
/// phase rotation between neighbouring grid points.
pub fn mean_delay(grid: &[Complex32], spacing: usize, fft_size: usize) -> f32 {
    let acc: Complex32 = grid.windows(2).map(|w| w[1] * w[0].conj()).sum();
    // H(k) ~ exp(-j 2 pi k tau / N)
    -acc.arg() * fft_size as f32 / (2.0 * PI * spacing as f32)
}


/// Power delay profile of a channel sampled every `spacing` carriers, averaged over the rows
/// of `grids`: |IFFT|^2 of the Hann windowed grid, `bins` delay bins covering the delay range
/// N / spacing samples. Bin b is the delay b * (N / spacing) / bins (circular).
pub fn delay_profile(grids: &[&[Complex32]], bins: usize) -> Vec<f32> {
    let mut planner = rustfft::FftPlanner::<f32>::new();
    let fft = planner.plan_fft_inverse(bins);
    let mut acc = vec![0.0f32; bins];
    let mut buf = vec![Complex32::new(0.0, 0.0); bins];
    for g in grids {
        let len = g.len().min(bins);
        buf.iter_mut().for_each(|v| *v = Complex32::new(0.0, 0.0));
        for (i, &v) in g[..len].iter().enumerate() {
            let w = 0.5 - 0.5 * (2.0 * PI * (i as f32 + 0.5) / len as f32).cos();
            buf[i] = v * w;
        }
        fft.process(&mut buf);
        for (a, v) in acc.iter_mut().zip(&buf) {
            *a += v.norm_sqr();
        }
    }
    acc
}

/// Delay centre and width (samples) of the significant part of a power delay profile from
/// `delay_profile` over the delay range `range`: the taps within 30 dB of the strongest and
/// clearly above the noise floor, around the strongest (circularly).
pub fn delay_span(pdp: &[f32], range: f32) -> Option<(f32, f32)> {
    let bins = pdp.len();
    let (peak_bin, &peak) = pdp.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    let mut sorted = pdp.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let floor = sorted[bins / 2];
    if peak <= 0.0 || peak < 30.0 * floor {
        return None;
    }
    let threshold = (peak * 1e-3).max(8.0 * floor);
    let half = bins as i64 / 2;
    let (mut lo, mut hi) = (0i64, 0i64);
    for (b, &p) in pdp.iter().enumerate() {
        if p > threshold {
            let r = (b as i64 - peak_bin as i64 + half).rem_euclid(bins as i64) - half;
            lo = lo.min(r);
            hi = hi.max(r);
        }
    }
    let scale = range / bins as f32;
    let mut centre = (peak_bin as f32 + 0.5 * (lo + hi) as f32) * scale;
    if centre > range / 2.0 {
        centre -= range;
    }
    Some((centre, (hi - lo) as f32 * scale))
}

/// Complex samples as interleaved re/im floats.
fn bytemuck_f32(x: &[Complex32]) -> &[f32] {
    // SAFETY: Complex32 is repr(C) { re: f32, im: f32 }
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const f32, 2 * x.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolate_two_path_channel() {
        let n = 32768usize;
        let k_total = 27265usize;
        let spacing = 6;
        // two paths at 200 and 1500 samples
        let h = |k: usize| {
            let a = Complex32::from_polar(1.0, -2.0 * PI * k as f32 * 200.0 / n as f32);
            let b = Complex32::from_polar(0.5, -2.0 * PI * k as f32 * 1500.0 / n as f32 + 1.0);
            a + b
        };
        let grid: Vec<Complex32> = (0..k_total).step_by(spacing).map(h).collect();
        let d = mean_delay(&grid, spacing, n);
        let it = FreqInterpolator::new(spacing, 12, 0.9);
        let mut out = Vec::new();
        it.run(&grid, d, n, &mut out);
        let mut err = 0.0;
        let mut pw = 0.0;
        for k in 200..k_total - 200 {
            err += (out[k] - h(k)).norm_sqr();
            pw += h(k).norm_sqr();
        }
        let snr = 10.0 * (pw / err).log10();
        assert!(snr > 40.0, "interpolation SNR {snr} dB, delay {d}");
    }
}
