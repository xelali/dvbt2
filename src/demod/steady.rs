//! Channel estimation and equalisation of a frame received without disturbances (the usual
//! case), with the same estimators as the general path in `demod` in a form that costs a
//! fraction of it:
//!
//! - all pilots of a grid carrier class (the grid carriers with the same symbols' pilots) are
//!   smoothed in time by the same weights: a sum of arrays instead of a fit per carrier
//! - the channel is interpolated in frequency only at key symbols, as far apart as the time
//!   smoothing the channel itself allows (every symbol when it changes too fast for any),
//!   and linearly in time between them
//! - a symbol is equalised in carrier order into packed cells, then picked in cell order
//!
//! Frames with lost samples, destroyed or unreliable symbols and MISO take the general path.

use std::collections::HashMap;

use num_complex::Complex32;
use rayon::prelude::*;

use super::{fit_interpolator, pn_sign, weight_symbols, FrameConfig, SymKind, MAX_PILOT_SMOOTHING};
use crate::cell::Cell;
use crate::pilots::CarrierKind;
use crate::prefetch;
use crate::simd::{pairs, recip};

/// Longest distance of the key symbols.
const MAX_KEY_STEP: usize = 8;
/// The smoothing width is decided on about this many pilots of a frame.
const WIDTH_PILOTS: usize = 8192;

/// Grid carriers that are pilots in the same symbols.
struct Class {
    symbols: Vec<usize>,
    carriers: Vec<u32>,
    /// 1 / pilot value without the PN sign, per symbol kind.
    inv: HashMap<SymKind, Vec<f32>>,
}

/// Tables of a frame configuration.
pub(super) struct Plan {
    classes: Vec<Class>,
    grid_len: usize,
    /// Carrier of every data cell, per symbol kind and parity of the symbol number.
    carriers: HashMap<(SymKind, usize), Vec<u16>>,
    /// Continual pilots off the grid: carrier and value without the PN sign.
    continual: HashMap<SymKind, Vec<(usize, f32)>>,
}

/// Equalised cells of a frame, signal and noise power at the continual pilots of every data
/// symbol, typical relative noise (as `equalise_frame`).
pub(super) type Steady = (Vec<Cell>, Vec<(f64, f64)>, f64);

impl Plan {
    /// None: not a configuration for this path.
    pub(super) fn new(config: &FrameConfig) -> Option<Plan> {
        let params = &config.params;
        if params.miso || params.k_total > u16::MAX as usize {
            return None;
        }
        let symbols = params.symbols();
        let (dx, dy) = params.pp.dx_dy();
        let grid_len = (params.k_total - 1) / dx + 1;
        let mut classes = Vec::new();
        for r in 0..dy {
            let carriers: Vec<u32> = (r..grid_len).step_by(dy).map(|g| (g * dx) as u32).collect();
            let symbols: Vec<usize> =
                (0..symbols).filter(|&l| carriers.iter().all(|&k| config.map(l).pilot[k as usize] != 0.0)).collect();
            if symbols.len() < 4 || carriers.len() < 16 {
                return None;
            }
            let inv = symbols
                .iter()
                .map(|&l| (config.kind(l), carriers.iter().map(|&k| 1.0 / config.map(l).pilot[k as usize]).collect()))
                .collect();
            classes.push(Class { symbols, carriers, inv });
        }
        let (mut carriers, mut continual) = (HashMap::new(), HashMap::new());
        for l in 0..symbols {
            let (kind, map) = (config.kind(l), config.map(l));
            carriers.entry((kind, l % 2)).or_insert_with(|| config.cell_carriers(l).map(|k| k as u16).collect());
            continual.entry(kind).or_insert_with(|| {
                let on = |&k: &usize| map.kind[k] == CarrierKind::Continual && k % dx != 0;
                (0..params.k_total).filter(on).map(|k| (k, map.pilot[k])).collect()
            });
        }
        Some(Plan { classes, grid_len, carriers, continual })
    }

    /// Equalises the data cells of the frame `ys` (all symbols referred to the P2 symbol): cells
    /// `p2_data` of every P2 symbol, then the data symbols. None: the frame is not a steady one.
    pub(super) fn equalise(
        &self,
        config: &FrameConfig,
        ys: &[Vec<Complex32>],
        delay: f32,
        typical: Option<f64>,
        p2_data: std::ops::Range<usize>,
    ) -> Option<Steady> {
        let params = &config.params;
        let (symbols, dy) = (params.symbols(), self.classes.len());
        // pilots: [class][symbol of the class][carrier of the class]
        let mut pilots: Vec<Vec<Vec<Complex32>>> = self
            .classes
            .iter()
            .map(|c| {
                c.symbols
                    .par_iter()
                    .map(|&l| {
                        let s = pn_sign(l);
                        c.carriers.iter().zip(&c.inv[&config.kind(l)]).map(|(&k, &i)| ys[l][k as usize] * (i * s)).collect()
                    })
                    .collect()
            })
            .collect();
        // gain and phase common to all carriers of a symbol, against the smoothed pilots
        let mut common = vec![Complex32::new(1.0, 0.0); symbols];
        let mut h = self.smoothing(&pilots);
        if h > 0 {
            for _ in 0..2 {
                let factors = self.common_factors(&pilots, h, symbols);
                for (c, f) in common.iter_mut().zip(&factors) {
                    *c *= f;
                }
                for (class, pilots) in self.classes.iter().zip(&mut pilots) {
                    pilots.par_iter_mut().zip(&class.symbols).for_each(|(p, &l)| {
                        let i = factors[l].inv();
                        p.iter_mut().for_each(|v| *v *= i);
                    });
                }
            }
            h = self.smoothing(&pilots);
        }
        // the channel at the key symbols
        let step = (h * dy / 2).clamp(1, MAX_KEY_STEP);
        let keys: Vec<usize> = (0..symbols - 1).step_by(step).chain([symbols - 1]).collect();
        let grids: Vec<Vec<Complex32>> = keys
            .par_iter()
            .map(|&l| {
                let mut grid = vec![Complex32::new(0.0, 0.0); self.grid_len];
                for (r, (class, pilots)) in self.classes.iter().zip(&pilots).enumerate() {
                    let mut v = vec![Complex32::new(0.0, 0.0); class.carriers.len()];
                    weighted_sum(pilots, &at_symbol(&class.symbols, h, l), &mut v);
                    grid[r..].iter_mut().step_by(dy).zip(&v).for_each(|(g, &v)| *g = v);
                }
                grid
            })
            .collect();
        let nsr = typical.map_or(0.01, |t| (0.5 * t) as f32).clamp(1e-4, 1.0);
        // (not at the P2 symbols: their pilots are weaker, and noise passes for echoes)
        let rows: Vec<&[Complex32]> =
            grids.iter().skip(params.n_p2.div_ceil(step)).step_by(4usize.div_ceil(step)).map(|g| &g[..]).collect();
        let fitted = fit_interpolator(config, &rows, nsr);
        let (interp, delay) = fitted.as_ref().map_or((&config.interp, delay), |(i, d)| (i, *d));
        let channel: Vec<Vec<Complex32>> = grids
            .par_iter()
            .map(|g| {
                let mut h = Vec::new();
                interp.run(g, delay, params.fft_size, &mut h);
                h
            })
            .collect();

        // the cells of every symbol
        let tables: Vec<&[u16]> = (0..symbols)
            .map(|l| {
                let t = &self.carriers[&(config.kind(l), l % 2)][..];
                if l < params.n_p2 { &t[p2_data.clone()] } else { t }
            })
            .collect();
        let mut cells = vec![Cell::default(); tables.iter().map(|t| t.len()).sum()];
        let mut rest = &mut cells[..];
        let mut outs = Vec::with_capacity(symbols);
        for t in &tables {
            let (now, later) = std::mem::take(&mut rest).split_at_mut(t.len());
            outs.push(now);
            rest = later;
        }
        let mut power: Vec<(f64, f64)> = outs
            .par_iter_mut()
            .enumerate()
            .map(|(l, out)| {
                crate::urgent::run_all();
                let i = l / step;
                // (the last key is the last symbol, maybe closer)
                let (a, b) = (i.min(keys.len() - 2), i.min(keys.len() - 2) + 1);
                let f = (l - keys[a]) as f32 / (keys[b] - keys[a]) as f32;
                let between = Between { a: &channel[a], b: &channel[b], f, gain: common[l] };
                equalise_symbol(&ys[l], &between, tables[l], out);
                let s = pn_sign(l);
                let (mut sig, mut noise) = (0.0f64, 0.0f64);
                for &(k, p) in &self.continual[&config.kind(l)] {
                    let h = between.at(k);
                    sig += h.norm_sqr() as f64;
                    noise += (ys[l][k] - h * (p * s)).norm_sqr() as f64;
                }
                (sig, noise)
            })
            .collect();
        let power = power.split_off(params.n_p2);
        // one weight per symbol
        let mut weight = vec![1.0f32; power.len()];
        let (reliable, quartile) = weight_symbols(&power, &(0..=power.len()).collect::<Vec<_>>(), &mut weight, typical);
        if reliable.iter().any(|r| !r) {
            return None;
        }
        for (out, w) in outs.iter_mut().skip(params.n_p2).zip(weight).filter(|(_, w)| *w < 1.0) {
            out.iter_mut().for_each(|c| *c = c.with_var(c.var() / w));
        }
        Some((cells, power, quartile))
    }

    /// Common factor of every symbol: its pilots against their smoothed values.
    fn common_factors(&self, pilots: &[Vec<Vec<Complex32>>], h: usize, symbols: usize) -> Vec<Complex32> {
        let mut sums = vec![(Complex32::new(0.0, 0.0), 0.0f32); symbols];
        for (class, pilots) in self.classes.iter().zip(pilots) {
            let per_symbol: Vec<(Complex32, f32)> = class
                .symbols
                .par_iter()
                .zip(pilots)
                .map(|(&l, raw)| {
                    let mut smooth = vec![Complex32::new(0.0, 0.0); raw.len()];
                    weighted_sum(pilots, &at_symbol(&class.symbols, h, l), &mut smooth);
                    let mut s = [[0.0f32; 3]; 8];
                    for (r, m) in pairs(raw).as_chunks::<8>().0.iter().zip(pairs(&smooth).as_chunks::<8>().0) {
                        for i in 0..8 {
                            s[i][0] += r[i][0] * m[i][0] + r[i][1] * m[i][1];
                            s[i][1] += r[i][1] * m[i][0] - r[i][0] * m[i][1];
                            s[i][2] += m[i][0] * m[i][0] + m[i][1] * m[i][1];
                        }
                    }
                    let t = s.iter().fold([0.0f32; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
                    (Complex32::new(t[0], t[1]), t[2])
                })
                .collect();
            for (&l, (n, d)) in class.symbols.iter().zip(per_symbol) {
                sums[l].0 += n;
                sums[l].1 += d;
            }
        }
        sums.iter().map(|&(n, d)| if d > 0.0 && n.norm() > 0.0 { n / d } else { Complex32::new(1.0, 0.0) }).collect()
    }

    /// Half width of the time smoothing (as `smoothing_width`, on a subset of the pilots, with
    /// windows of equally spaced ones: their fit at the centre is the mean).
    fn smoothing(&self, pilots: &[Vec<Vec<Complex32>>]) -> usize {
        let pilots_total: usize = self.classes.iter().map(|c| c.symbols.len() * c.carriers.len()).sum();
        let subset = (pilots_total / WIDTH_PILOTS).max(1);
        let d3 = |w: [Complex32; 4]| (w[3] - (w[2] - w[1]) * 3.0 - w[0]).norm_sqr() as f64;
        let (mut time, mut freq) = ((0.0, 0usize), (0.0, 0usize));
        let mut dev = [(0.0f64, 0usize); MAX_PILOT_SMOOTHING + 1];
        for (class, p) in self.classes.iter().zip(pilots) {
            let s = &class.symbols;
            let even = |lo: usize, hi: usize| (lo + 1..hi).all(|i| s[i + 1] - s[i] == s[i] - s[i - 1]);
            for i in 3..s.len() {
                if even(i - 3, i) {
                    for m in (0..p[i].len()).step_by(subset) {
                        time.0 += d3([p[i - 3][m], p[i - 2][m], p[i - 1][m], p[i][m]]);
                        time.1 += 1;
                    }
                }
            }
            for row in p {
                for w in row.windows(4).step_by(subset) {
                    freq.0 += d3([w[0], w[1], w[2], w[3]]);
                    freq.1 += 1;
                }
            }
            for i in 1..s.len() - 1 {
                let widest = MAX_PILOT_SMOOTHING.min(i).min(s.len() - 1 - i);
                let hmax = (1..=widest).take_while(|&h| even(i - h, i + h)).last().unwrap_or(0);
                for m in (0..p[i].len()).step_by(subset) {
                    let mut sum = p[i][m];
                    for (h, d) in dev.iter_mut().enumerate().take(hmax + 1).skip(1) {
                        sum += p[i - h][m] + p[i + h][m];
                        d.0 += (sum / (2 * h + 1) as f32 - p[i][m]).norm_sqr() as f64;
                        d.1 += 1;
                    }
                }
            }
        }
        // third differences of noise alone: 20 sigma^2
        let mean = |(s, n): (f64, usize)| if n > 0 { s / n as f64 / 20.0 } else { f64::INFINITY };
        let noise = mean(time).min(mean(freq));
        if !noise.is_finite() || noise <= 0.0 {
            return 0;
        }
        let mut best = (0, 0.5 * noise);
        for (h, &(d, n)) in dev.iter().enumerate().skip(1) {
            if n < 1000 {
                break;
            }
            let err = d / n as f64 - noise + 2.0 * noise / (2 * h + 1) as f64;
            if err < best.1 {
                best = (h, err);
            }
        }
        best.0
    }
}

/// Weights of the pilots of a carrier (sent in `symbols`) for its channel at symbol `l`:
/// least squares lines over `h` pilots on either side of a pilot give the smoothed pilots,
/// interpolated linearly between them and held beyond the first and last.
fn at_symbol(symbols: &[usize], h: usize, l: usize) -> Vec<(usize, f32)> {
    let smoothed = |i: usize, scale: f32, out: &mut Vec<(usize, f32)>| {
        let (lo, hi) = (i.saturating_sub(h), (i + h + 1).min(symbols.len()));
        let n = (hi - lo) as f32;
        let mean = symbols[lo..hi].iter().sum::<usize>() as f32 / n;
        let spread: f32 = symbols[lo..hi].iter().map(|&s| (s as f32 - mean) * (s as f32 - mean)).sum();
        let lever = if spread > 0.0 { (symbols[i] as f32 - mean) / spread } else { 0.0 };
        for j in lo..hi {
            let w = scale * (1.0 / n + (symbols[j] as f32 - mean) * lever);
            match out.iter_mut().find(|o| o.0 == j) {
                Some(o) => o.1 += w,
                None => out.push((j, w)),
            }
        }
    };
    let mut out = Vec::new();
    let next = symbols.partition_point(|&s| s < l);
    if next == symbols.len() {
        smoothed(next - 1, 1.0, &mut out);
    } else if next == 0 || symbols[next] == l {
        smoothed(next, 1.0, &mut out);
    } else {
        let (a, b) = (symbols[next - 1], symbols[next]);
        let f = (l - a) as f32 / (b - a) as f32;
        smoothed(next - 1, 1.0 - f, &mut out);
        smoothed(next, f, &mut out);
    }
    out
}

/// out = sum of w x[i] over (i, w) in `weights`.
fn weighted_sum(x: &[Vec<Complex32>], weights: &[(usize, f32)], out: &mut [Complex32]) {
    const L: usize = 8;
    let whole = out.len() / L * L;
    for (b, o) in crate::simd::pairs_mut(out).as_chunks_mut::<L>().0.iter_mut().enumerate() {
        let mut s = [[0.0f32; 2]; L];
        for &(i, w) in weights {
            let v: &[[f32; 2]; L] = pairs(&x[i][b * L..][..L]).try_into().unwrap();
            for (s, v) in s.iter_mut().zip(v) {
                s[0] += w * v[0];
                s[1] += w * v[1];
            }
        }
        *o = s;
    }
    for k in whole..out.len() {
        out[k] = weights.iter().map(|&(i, w)| x[i][k] * w).sum();
    }
}

/// The channel of a symbol between two key symbols.
struct Between<'a> {
    a: &'a [Complex32],
    b: &'a [Complex32],
    f: f32,
    gain: Complex32,
}

impl Between<'_> {
    #[inline(always)]
    fn at(&self, k: usize) -> Complex32 {
        (self.a[k] + (self.b[k] - self.a[k]) * self.f) * self.gain
    }
}

/// Equalises all carriers of symbol `y` and picks the cells on `carriers`.
#[allow(clippy::manual_clamp)] // (`clamp` would let a NaN through to the unchecked conversion)
fn equalise_symbol(y: &[Complex32], h: &Between, carriers: &[u16], out: &mut [Cell]) {
    const L: usize = 16;
    thread_local! {
        static ALL: std::cell::RefCell<Vec<Cell>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    ALL.with(|all| {
        let all = &mut *all.borrow_mut();
        all.resize(y.len().next_multiple_of(L), Cell::default());
        let (f, gr, gi) = (h.f, h.gain.re, h.gain.im);
        let whole = y.len() / L * L;
        let chunks = pairs(y).as_chunks::<L>().0.iter().zip(pairs(h.a).as_chunks::<L>().0).zip(pairs(h.b).as_chunks::<L>().0);
        for (((y, a), b), out) in chunks.zip(all.as_chunks_mut::<L>().0) {
            let (mut re, mut im, mut p) = ([0.0f32; L], [0.0f32; L], [0.0f32; L]);
            for i in 0..L {
                let (r, j) = (a[i][0] + (b[i][0] - a[i][0]) * f, a[i][1] + (b[i][1] - a[i][1]) * f);
                let (r, j) = (r * gr - j * gi, r * gi + j * gr);
                re[i] = y[i][0] * r + y[i][1] * j;
                im[i] = y[i][1] * r - y[i][0] * j;
                p[i] = (r * r + j * j).max(1e-6);
            }
            recip(&mut p, 1.0);
            let (mut ri, mut ii) = ([0i32; L], [0i32; L]);
            for i in 0..L {
                let s = p[i] * Cell::SCALE;
                // SAFETY: limited to a small range (`max` and `min` drop a NaN)
                unsafe {
                    ri[i] = (re[i] * s).max(-Cell::LIMIT).min(Cell::LIMIT).to_int_unchecked();
                    ii[i] = (im[i] * s).max(-Cell::LIMIT).min(Cell::LIMIT).to_int_unchecked();
                }
            }
            for i in 0..L {
                out[i] = Cell::pack(ri[i], ii[i], p[i]);
            }
        }
        for k in whole..y.len() {
            let v = h.at(k);
            let p = v.norm_sqr().max(1e-6);
            all[k] = Cell::new(y[k] * v.conj() / p, p);
        }
        const AHEAD: usize = 24;
        for (i, (o, &k)) in out.iter_mut().zip(carriers).enumerate() {
            if let Some(&k) = carriers.get(i + AHEAD) {
                prefetch::read(all, k as usize);
            }
            *o = all[k as usize];
        }
    })
}
