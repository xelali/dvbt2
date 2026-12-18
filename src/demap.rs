//! Soft demapping of (rotated) QAM cells and bit deinterleaving (EN 302 755, 6.2-6.3).

use num_complex::Complex32;

use crate::params::{CodeRate, Constellation, FecType};
use crate::plp::FecBlockCells;

/// Maps the demapper output order (cell by cell, bit y_0 first) to the LDPC codeword in
/// transmitted order (information bits, then the parity interleaved parity bits).
pub struct BitDeinterleaver {
    /// codeword index of demapper output bit i
    pub addr: Vec<u32>,
}

impl BitDeinterleaver {
    pub fn new(c: Constellation, fec: FecType, rate: CodeRate) -> BitDeinterleaver {
        let n = fec.n_ldpc();
        let (twist, demux) = tables(c, fec, rate);
        let addr = match twist {
            // T2-Lite rates 1/3 and 2/5 with QPSK: parity interleaving only (as transmitted)
            None if matches!(rate, CodeRate::R1_3 | CodeRate::R2_5) => (0..n as u32).collect(),
            // QPSK: no bit interleaving, not even parity interleaving: the codeword arrives in
            // natural order, parity bit m = Q s + t goes to transmitted position K + 360 t + s
            None => {
                let m_par = n_parity(fec, rate);
                let (k, q) = (n - m_par, m_par / 360);
                (0..n)
                    .map(|i| if i < k { i as u32 } else { (k + 360 * ((i - k) % q) + (i - k) / q) as u32 })
                    .collect()
            }
            Some(tc) => {
                let nc = tc.len();
                let nr = n / nc;
                let s = demux.len();
                (0..n)
                    .map(|i| {
                        // demultiplexer: output bit y_i of the group is interleaver output v_demux[i]
                        let j = demux[i % s] + s * (i / s);
                        // column twist interleaver: output j = row * Nc + column
                        let (row, col) = (j / nc, j % nc);
                        (col * nr + (row + nr - tc[col]) % nr) as u32
                    })
                    .collect()
            }
        };
        BitDeinterleaver { addr }
    }
}

pub fn n_parity(fec: FecType, rate: CodeRate) -> usize {
    let n = fec.n_ldpc();
    let k = match (fec, rate) {
        (FecType::Normal, CodeRate::R1_2) => 32400,
        (FecType::Normal, CodeRate::R3_5) => 38880,
        (FecType::Normal, CodeRate::R2_3) => 43200,
        (FecType::Normal, CodeRate::R3_4) => 48600,
        (FecType::Normal, CodeRate::R4_5) => 51840,
        (FecType::Normal, CodeRate::R5_6) => 54000,
        (FecType::Short, CodeRate::R1_2) => 7200,
        (FecType::Short, CodeRate::R3_5) => 9720,
        (FecType::Short, CodeRate::R2_3) => 10800,
        (FecType::Short, CodeRate::R3_4) => 11880,
        (FecType::Short, CodeRate::R4_5) => 12600,
        (FecType::Short, CodeRate::R5_6) => 13320,
        (FecType::Short, CodeRate::R1_3) => 5400,
        (FecType::Short, CodeRate::R2_5) => 6480,
        _ => 0,
    };
    n - k
}

/// Column twist parameters and demultiplexer of a constellation / FEC combination.
pub(crate) fn tables(c: Constellation, fec: FecType, rate: CodeRate) -> (Option<&'static [usize]>, &'static [usize]) {
    use CodeRate::*;
    use Constellation::*;
    use FecType::*;
    const TC16_S: [usize; 8] = [0, 0, 0, 1, 7, 20, 20, 21];
    const TC16_N: [usize; 8] = [0, 0, 2, 4, 4, 5, 7, 7];
    const TC64_S: [usize; 12] = [0, 0, 0, 2, 2, 2, 3, 3, 3, 6, 7, 7];
    const TC64_N: [usize; 12] = [0, 0, 2, 2, 3, 4, 4, 5, 5, 7, 8, 9];
    const TC256_S: [usize; 8] = [0, 0, 0, 1, 7, 20, 20, 21];
    const TC256_N: [usize; 16] = [0, 2, 2, 2, 2, 3, 7, 15, 16, 20, 22, 22, 27, 27, 28, 32];
    const DEMUX16: [usize; 8] = [7, 1, 3, 5, 2, 4, 6, 0];
    const DEMUX16_N35: [usize; 8] = [0, 2, 3, 6, 4, 1, 7, 5];
    const DEMUX64: [usize; 12] = [11, 8, 5, 2, 10, 7, 4, 1, 9, 6, 3, 0];
    const DEMUX64_N35: [usize; 12] = [4, 6, 0, 5, 8, 10, 2, 1, 7, 3, 11, 9];
    const DEMUX256_S: [usize; 8] = [7, 2, 4, 1, 6, 3, 5, 0];
    const DEMUX256_N: [usize; 16] = [15, 1, 13, 3, 10, 7, 9, 11, 4, 6, 8, 5, 12, 2, 14, 0];
    const DEMUX256_N35: [usize; 16] = [4, 6, 0, 2, 3, 14, 12, 10, 7, 5, 8, 1, 15, 9, 11, 13];
    const DEMUX256_N23: [usize; 16] = [3, 15, 1, 7, 4, 11, 5, 0, 12, 2, 9, 14, 13, 6, 8, 10];
    const DEMUX_QPSK: [usize; 2] = [0, 1];
    // T2-Lite rates 1/3 and 2/5 (derived from the DVB V&V reference streams)
    const DEMUX16_S13: [usize; 8] = [1, 6, 5, 2, 3, 4, 0, 7];
    const DEMUX16_S25: [usize; 8] = [3, 5, 6, 4, 2, 1, 7, 0];
    const DEMUX64_S13: [usize; 12] = [2, 5, 1, 6, 0, 3, 4, 7, 8, 9, 10, 11];
    const DEMUX64_S25: [usize; 12] = [1, 2, 4, 5, 0, 6, 3, 8, 7, 10, 9, 11];
    const DEMUX256_S13: [usize; 8] = [1, 2, 3, 5, 0, 4, 6, 7];
    const DEMUX256_S25: [usize; 8] = [1, 3, 4, 5, 0, 2, 6, 7];
    match (c, fec, rate) {
        (Qpsk, _, _) => (None, &DEMUX_QPSK),
        (Qam16, Short, R1_3) => (Some(&TC16_S), &DEMUX16_S13),
        (Qam16, Short, R2_5) => (Some(&TC16_S), &DEMUX16_S25),
        (Qam64, Short, R1_3) => (Some(&TC64_S), &DEMUX64_S13),
        (Qam64, Short, R2_5) => (Some(&TC64_S), &DEMUX64_S25),
        (Qam256, Short, R1_3) => (Some(&TC256_S), &DEMUX256_S13),
        (Qam256, Short, R2_5) => (Some(&TC256_S), &DEMUX256_S25),
        (Qam16, Short, _) => (Some(&TC16_S), &DEMUX16),
        (Qam16, Normal, R3_5) => (Some(&TC16_N), &DEMUX16_N35),
        (Qam16, Normal, _) => (Some(&TC16_N), &DEMUX16),
        (Qam64, Short, _) => (Some(&TC64_S), &DEMUX64),
        (Qam64, Normal, R3_5) => (Some(&TC64_N), &DEMUX64_N35),
        (Qam64, Normal, _) => (Some(&TC64_N), &DEMUX64),
        (Qam256, Short, _) => (Some(&TC256_S), &DEMUX256_S),
        (Qam256, Normal, R3_5) => (Some(&TC256_N), &DEMUX256_N35),
        (Qam256, Normal, R2_3) => (Some(&TC256_N), &DEMUX256_N23),
        (Qam256, Normal, _) => (Some(&TC256_N), &DEMUX256_N),
    }
}

/// Soft demapper for one PLP constellation.
pub struct Demapper {
    c: Constellation,
    rotation: bool,
    bits: usize,
    pub(crate) per_axis: usize,
    /// PAM levels of one axis in units of the normalised constellation, with their Gray bits.
    levels: Vec<(f32, u8)>,
    pub(crate) rot: Complex32,
    /// Level spacing / 2 (normalised constellation units).
    pub(crate) step: f32,
    /// Level of every Gray label.
    by_label: Vec<f32>,
    /// For level i and bit b: the nearest levels below and above i whose bit b differs
    /// (usize::MAX: none).
    opposite: Vec<[[usize; 2]; 4]>,
    /// (noise variance per axis, expected decision directed error) on a logarithmic grid:
    /// decisions hide part of the noise, increasingly so towards low SNR.
    dd_curve: Vec<(f32, f32)>,
    /// Gray labelling as folds of the axis (see `axis_llr`): for every fold depth the label
    /// bit it decides and its polarity. None: a labelling that does not fold (not DVB-T2).
    pub(crate) fold: Option<[(usize, u8); 4]>,
}

/// Rotated constellations: weight ratio of the I and Q components of a cell above which the
/// cell is demapped in two dimensions. With very different weights (one component in a
/// fade, or lost with input samples) the per axis demapping after derotation leaves both
/// axes almost without information, while the reliable component alone still tells most bits.
pub(crate) const UNEQUAL_WEIGHTS: f32 = 32.0;

/// The decision directed noise measurement uses every this many-th cell of a FEC block: cells
/// reach the carriers pseudo-randomly through the interleavers, so every carrier is still
/// measured, at a fraction of the cost. (The per carrier errors measured with the decoded
/// codewords in `fec` use every cell: fewer cost sensitivity near threshold.)
pub const NOISE_SUBSAMPLE: usize = 4;

impl Demapper {
    pub fn new(c: Constellation, rotation: bool) -> Demapper {
        let bits = c.bits();
        let per_axis = bits / 2;
        let m = 1 << per_axis;
        let norm = c.norm();
        let levels: Vec<(f32, u8)> = (0..m)
            .map(|l| {
                let x = 2.0 * l as f32 - (m as f32 - 1.0);
                let mut label = 0u8;
                for b in 0..per_axis {
                    if crate::l1::gray_axis_bit(x, per_axis, b) {
                        label |= 1 << b;
                    }
                }
                (x * norm, label)
            })
            .collect();
        let dd_curve = dd_curve(&levels.iter().map(|l| l.0).collect::<Vec<_>>());
        let opposite = (0..m)
            .map(|i| {
                let mut o = [[usize::MAX; 2]; 4];
                for (b, ob) in o.iter_mut().enumerate().take(per_axis) {
                    let bit = |j: usize| levels[j].1 >> b & 1;
                    ob[0] = (0..i).rev().find(|&j| bit(j) != bit(i)).unwrap_or(usize::MAX);
                    ob[1] = (i + 1..m).find(|&j| bit(j) != bit(i)).unwrap_or(usize::MAX);
                }
                o
            })
            .collect();
        let mut by_label = vec![0.0; m];
        for &(x, l) in &levels {
            by_label[l as usize] = x;
        }
        let fold = Self::find_fold(&levels, per_axis, norm);
        Demapper { c, rotation, bits, per_axis, step: norm, by_label, levels, opposite, rot: Complex32::from_polar(1.0, c.rotation()), dd_curve, fold }
    }

    /// Folded coordinates of `y` (in units of the half level spacing): u0 = y, then
    /// u(d) = |u(d-1)| - M / 2^d. The boundaries of the bit decided at depth d lie where u(d)
    /// is 0, its value is the sign of u(d), and the nearest level is ||u(pa-1)| - 1| away.
    #[inline(always)]
    fn folds(y: f32, pa: usize) -> [f32; 4] {
        let mut u = [0.0f32; 4];
        u[0] = y;
        let mut t = (1 << pa) as f32 / 2.0;
        for d in 1..pa {
            u[d] = u[d - 1].abs() - t;
            t *= 0.5;
        }
        u
    }

    /// The label bit and polarity of every fold depth, when the labelling is the reflected
    /// Gray code the folds describe (checked on every level).
    fn find_fold(levels: &[(f32, u8)], pa: usize, step: f32) -> Option<[(usize, u8); 4]> {
        let mut fold = [(0usize, 0u8); 4];
        let mut used = [false; 4];
        for d in 0..pa {
            let found = (0..pa).filter(|&b| !used[b]).find_map(|b| {
                let pol = |&(x, l): &(f32, u8)| (Self::folds(x / step, pa)[d] > 0.0) as u8 ^ (l >> b & 1);
                let p = pol(&levels[0]);
                levels.iter().all(|lv| pol(lv) == p).then_some((b, p))
            })?;
            used[found.0] = true;
            fold[d] = found;
        }
        Some(fold)
    }

    /// Max-log LLRs of a block of cells (derotated `z`, axis weights `w`) in demapper output
    /// order, from the folds: the nearest level has the bits it has, and for every bit the
    /// nearest level with the other value lies just across the nearest boundary of that bit,
    /// |u| + 1 half spacings away. Exact max-log without searching; arranged in blocks of
    /// cells so that the arithmetic vectorises.
    fn llr_folded<const PA: usize>(&self, fold: &[(usize, u8); 4], z: &[Complex32], w: &[[f32; 2]], noise: f32, out: &mut [f32]) {
        const B: usize = 64;
        let inv = 1.0 / self.step;
        let k = self.step * self.step / (2.0 * noise);
        let mut l = [[[0.0f32; B]; PA]; 2];
        for (c, (zc, wc)) in z.chunks(B).zip(w.chunks(B)).enumerate() {
            let m = zc.len();
            for (a, la) in l.iter_mut().enumerate() {
                for i in 0..m {
                    let y = if a == 0 { zc[i].re } else { zc[i].im } * inv;
                    let s = wc[i][a] * k;
                    let u = Self::folds(y, PA);
                    let dmin = (u[PA - 1].abs() - 1.0).abs();
                    for d in 0..PA {
                        let o = u[d].abs() + 1.0;
                        let v = (o * o - dmin * dmin) * s;
                        la[d][i] = if (u[d] > 0.0) != (fold[d].1 != 0) { -v } else { v };
                    }
                }
            }
            let block = &mut out[c * B * 2 * PA..(c * B + m) * 2 * PA];
            for (i, o) in block.chunks_exact_mut(2 * PA).enumerate() {
                for d in 0..PA {
                    let b = fold[d].0;
                    o[2 * b] = l[0][d][i];
                    o[2 * b + 1] = l[1][d][i];
                }
            }
        }
    }

    /// Max-log LLRs of one rotated cell `y` with the weights (1 / relative noise variance)
    /// `wi`, `wq` of its components, over all constellation points. Per I level the weighted
    /// distance is a convex quadratic in the Q level: its nearest level and, for every bit, the
    /// nearest levels with the other bit value give the minima, as in `llr`.
    pub(crate) fn llr_2d(&self, y: Complex32, wi: f32, wq: f32, noise: f32, out: &mut Vec<f32>) {
        let (c, s) = (self.rot.re, self.rot.im);
        let m = self.levels.len();
        let pa = self.per_axis;
        // point (a + j b)(c + j s): D(b) = wi (ui + s b)^2 + wq (uq - c b)^2
        let curv = wi * s * s + wq * c * c;
        let (mut da, mut db) = ([[f32::MAX; 4]; 2], [[f32::MAX; 4]; 2]);
        for &(a, la) in &self.levels {
            let (ui, uq) = (y.re - c * a, y.im - s * a);
            let d = |j: usize| {
                if j == usize::MAX {
                    return f32::MAX;
                }
                let b = self.levels[j].0;
                wi * (ui + s * b) * (ui + s * b) + wq * (uq - c * b) * (uq - c * b)
            };
            let bstar = (wq * c * uq - wi * s * ui) / curv;
            let i = (((bstar / self.step + (m as f32 - 1.0)) * 0.5 + 0.5).max(0.0) as usize).min(m - 1);
            let di = d(i);
            let lb = self.levels[i].1;
            for bit in 0..pa {
                let [lo, hi] = self.opposite[i][bit];
                let v = (lb >> bit & 1) as usize;
                db[v][bit] = db[v][bit].min(di);
                db[1 - v][bit] = db[1 - v][bit].min(d(lo).min(d(hi)));
                let u = (la >> bit & 1) as usize;
                da[u][bit] = da[u][bit].min(di);
            }
        }
        let scale = 1.0 / (2.0 * noise);
        for bit in 0..pa {
            out.push((da[1][bit] - da[0][bit]) * scale);
            out.push((db[1][bit] - db[0][bit]) * scale);
        }
    }

    /// Mean power per axis of the PAM levels.
    fn power(&self) -> f32 {
        self.levels.iter().map(|l| l.0 * l.0).sum::<f32>() / self.levels.len() as f32
    }

    /// Noise variance per axis whose expected decision directed error is `dd`.
    fn unbias(&self, dd: f32) -> f32 {
        let c = &self.dd_curve;
        if dd <= c[0].1 {
            return dd;
        }
        for w in c.windows(2) {
            if dd <= w[1].1 {
                let t = (dd - w[0].1) / (w[1].1 - w[0].1);
                return w[0].0 + t * (w[1].0 - w[0].0);
            }
        }
        c[c.len() - 1].0
    }

    pub fn constellation(&self) -> Constellation {
        self.c
    }

    /// Cell without the constellation rotation (for display).
    pub fn derotate(&self, c: Complex32) -> Complex32 {
        if self.rotation { c * self.rot.conj() } else { c }
    }

    /// Per axis weights (1 / relative noise variance) after derotation, and derotated cells.
    #[cfg(test)]
    fn prepare(&self, blk: &FecBlockCells) -> (Vec<Complex32>, Vec<[f32; 2]>) {
        self.prepare_parts(&blk.cells, &blk.csi_re, &blk.csi_im)
    }

    fn prepare_parts(&self, cells: &[Complex32], csi_re: &[f32], csi_im: &[f32]) -> (Vec<Complex32>, Vec<[f32; 2]>) {
        (0..cells.len()).map(|q| self.prepare_cell(cells[q], csi_re[q], csi_im[q])).unzip()
    }

    /// One cell derotated, and the weights of its axes.
    #[inline(always)]
    fn prepare_cell(&self, cell: Complex32, csi_re: f32, csi_im: f32) -> (Complex32, [f32; 2]) {
        let wi = csi_re.max(1e-6);
        let wq = csi_im.max(1e-6);
        if self.rotation {
            let (c2, s2) = (self.rot.re * self.rot.re, self.rot.im * self.rot.im);
            let (vi, vq) = (1.0 / wi, 1.0 / wq);
            (cell * self.rot.conj(), [1.0 / (c2 * vi + s2 * vq), 1.0 / (s2 * vi + c2 * vq)])
        } else {
            (cell, [wi, wq])
        }
    }

    /// Decision directed noise per axis (for unit channel gain) and MER in dB. With
    /// `k_total` > 0 also the weighted squared error and count of every carrier (origin as in
    /// `FecBlockCells::origin`).
    pub fn noise(&self, blocks: &[FecBlockCells], k_total: usize) -> (f32, f32, Vec<(f64, u32)>) {
        use rayon::prelude::*;
        type Acc = (f64, f64, usize, Vec<(f64, u32)>);
        // fixed groups of blocks summed in parallel, then in order: independent of the
        // number of threads
        let groups: Vec<Acc> = blocks
            .par_chunks(16)
            .map(|group| {
                let mut acc: Acc = (0.0, 0.0, 0, vec![(0.0, 0); k_total]);
                for blk in group {
                    // every NOISE_SUBSAMPLE-th cell: plenty for the statistics
                    for q in (0..blk.cells.len()).step_by(NOISE_SUBSAMPLE) {
                        // the per carrier sums are reached in pseudo-random order
                        if let Some(o) = blk.origin.get(q + 8 * NOISE_SUBSAMPLE) {
                            crate::prefetch::write(&acc.3, (o[0] & 0xffff) as usize);
                            crate::prefetch::write(&acc.3, (o[1] & 0xffff) as usize);
                        }
                        let (zq, wq) = self.prepare_cell(blk.cells[q], blk.csi_re[q], blk.csi_im[q]);
                        for (a, y) in [zq.re, zq.im].into_iter().enumerate() {
                            let (x, _) = self.nearest(y);
                            let d = (y - x) * (y - x);
                            acc.0 += (d * wq[a]) as f64;
                            acc.1 += (x * x * wq[a]) as f64;
                            acc.2 += 1;
                            if let Some(o) = blk.origin.get(q)
                                && let Some(c) = acc.3.get_mut((o[a] & 0xffff) as usize)
                            {
                                c.0 += (d * wq[a]) as f64;
                                c.1 += 1;
                            }
                        }
                    }
                }
                acc
            })
            .collect();
        let (e, sw, cnt, per_carrier) = groups.into_iter().fold((0.0, 0.0, 0, vec![(0.0, 0); k_total]), |mut a, b| {
            a.0 += b.0;
            a.1 += b.1;
            a.2 += b.2;
            for (x, y) in a.3.iter_mut().zip(&b.3) {
                x.0 += y.0;
                x.1 += y.1;
            }
            a
        });
        // decision directed error in constellation units (cells of average channel state),
        // corrected for the noise hidden by wrong decisions, and back to the channel state scale
        let wsum: f64 = sw / (self.power() as f64).max(1e-30);
        let mean_w = (wsum / cnt.max(1) as f64).max(1e-30);
        let noise = self.unbias((e / wsum.max(1e-30)) as f32) * mean_w as f32;
        // modulation error ratio with every cell weighted by its channel gain
        let mer = (10.0 * (sw / (noise as f64 * cnt as f64).max(1e-30)).log10()) as f32;
        (noise.max(1e-12), mer, per_carrier)
    }

    fn nearest(&self, y: f32) -> (f32, u8) {
        let m = self.levels.len();
        let i = (((y / self.step + (m as f32 - 1.0)) * 0.5 + 0.5).max(0.0) as usize).min(m - 1);
        self.levels[i]
    }


    /// Transmitted cell (rotated, before the Q delay) of the bits y_0.. y_(m-1).
    pub fn point(&self, bits: &[u8]) -> Complex32 {
        let mut lab = [0u8; 2];
        for b in 0..self.per_axis {
            lab[0] |= (bits[2 * b] & 1) << b;
            lab[1] |= (bits[2 * b + 1] & 1) << b;
        }
        let x = Complex32::new(self.by_label[lab[0] as usize], self.by_label[lab[1] as usize]);
        if self.rotation { x * self.rot } else { x }
    }

    /// LLRs (positive = 0) of a FEC block in demapper output order; `noise`: per axis variance.
    pub fn llr(&self, blk: &FecBlockCells, noise: f32, out: &mut Vec<f32>) {
        self.llr_parts(&blk.cells, &blk.csi_re, &blk.csi_im, noise, out);
    }

    /// `llr` of cells with the channel state of their real and imaginary parts.
    pub fn llr_parts(&self, cells: &[Complex32], csi_re: &[f32], csi_im: &[f32], noise: f32, out: &mut Vec<f32>) {
        let (z, w) = self.prepare_parts(cells, csi_re, csi_im);
        out.clear();
        if let Some(fold) = &self.fold {
            out.resize(z.len() * self.bits, 0.0);
            match self.per_axis {
                1 => self.llr_folded::<1>(fold, &z, &w, noise, out),
                2 => self.llr_folded::<2>(fold, &z, &w, noise, out),
                3 => self.llr_folded::<3>(fold, &z, &w, noise, out),
                _ => self.llr_folded::<4>(fold, &z, &w, noise, out),
            }
            if self.rotation {
                let mut two = Vec::with_capacity(8);
                for q in 0..z.len() {
                    let (wi, wq) = (csi_re[q].max(1e-6), csi_im[q].max(1e-6));
                    if wi > UNEQUAL_WEIGHTS * wq || wq > UNEQUAL_WEIGHTS * wi {
                        two.clear();
                        self.llr_2d(cells[q], wi, wq, noise, &mut two);
                        out[q * self.bits..(q + 1) * self.bits].copy_from_slice(&two);
                    }
                }
            }
            return;
        }
        out.reserve(z.len() * self.bits);
        let pa = self.per_axis;
        let mut ax = [[0.0f32; 4]; 2];
        for (q, (zq, wq)) in z.iter().zip(&w).enumerate() {
            if self.rotation {
                let (wi, wqq) = (csi_re[q].max(1e-6), csi_im[q].max(1e-6));
                if wi > UNEQUAL_WEIGHTS * wqq || wqq > UNEQUAL_WEIGHTS * wi {
                    self.llr_2d(cells[q], wi, wqq, noise, out);
                    continue;
                }
            }
            for (a, y) in [zq.re, zq.im].into_iter().enumerate() {
                let scale = wq[a] / (2.0 * noise);
                // max-log: the nearest level has the bits it has; for every bit the nearest
                // level with the other value is the closest opposite neighbour on either side
                let m = self.levels.len();
                let i = (((y / self.step + (m as f32 - 1.0)) * 0.5 + 0.5).max(0.0) as usize).min(m - 1);
                let di = (y - self.levels[i].0) * (y - self.levels[i].0);
                let li = self.levels[i].1;
                let mut d0 = [0.0f32; 4];
                let mut d1 = [0.0f32; 4];
                for b in 0..pa {
                    let [lo, hi] = self.opposite[i][b];
                    let dist = |j: usize| if j == usize::MAX { f32::MAX } else { (y - self.levels[j].0) * (y - self.levels[j].0) };
                    let dopp = dist(lo).min(dist(hi));
                    if li >> b & 1 != 0 {
                        (d1[b], d0[b]) = (di, dopp);
                    } else {
                        (d0[b], d1[b]) = (di, dopp);
                    }
                }
                for b in 0..pa {
                    ax[a][b] = (d1[b] - d0[b]) * scale;
                }
            }
            for b in 0..pa {
                out.push(ax[0][b]);
                out.push(ax[1][b]);
            }
        }
    }
}

/// Expected decision directed error per axis against the true noise variance, for PAM
/// `levels` in equal use: sigma^2 on a logarithmic grid from 50 dB to -10 dB below the
/// signal, error by numerical integration over the Gaussian noise.
fn dd_curve(levels: &[f32]) -> Vec<(f32, f32)> {
    let power = levels.iter().map(|x| x * x).sum::<f32>() / levels.len() as f32;
    (0..=120)
        .map(|i| {
            let var = power * 10f32.powf(-5.0 + i as f32 * 0.05);
            let sd = var.sqrt();
            let steps = 400;
            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            for s in 0..=steps {
                let u = -6.0 + 12.0 * s as f32 / steps as f32;
                let w = (-0.5 * u * u).exp() as f64;
                for &x in levels {
                    let y = x + u * sd;
                    let d = levels.iter().fold(f32::MAX, |m, &l| m.min((y - l).abs()));
                    acc += w * (d * d) as f64;
                }
                wsum += w * levels.len() as f64;
            }
            (var, (acc / wsum) as f32)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The neighbour search gives the exhaustive max-log LLRs.
    #[test]
    fn llr_matches_exhaustive_search() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        for c in [Constellation::Qpsk, Constellation::Qam16, Constellation::Qam64, Constellation::Qam256] {
            for rotation in [false, true] {
                let dm = Demapper::new(c, rotation);
                // the DVB-T2 labelling folds: the closed form is what is tested
                assert!(dm.fold.is_some(), "{c:?}");
                let n = 64;
                let blk = FecBlockCells {
                    cells: (0..n).map(|_| Complex32::new(3.0 * rnd() - 1.5, 3.0 * rnd() - 1.5)).collect(),
                    csi_re: (0..n).map(|_| 0.2 + rnd()).collect(),
                    csi_im: (0..n).map(|_| 0.2 + rnd()).collect(),
                    origin: Vec::new(),
                };
                let mut fast = Vec::new();
                dm.llr(&blk, 0.05, &mut fast);
                // exhaustive per axis search
                let (z, w) = dm.prepare(&blk);
                let mut slow = Vec::new();
                for (zq, wq) in z.iter().zip(&w) {
                    let mut ax = [[0.0f32; 4]; 2];
                    for (a, y) in [zq.re, zq.im].into_iter().enumerate() {
                        for b in 0..dm.per_axis {
                            let (mut d0, mut d1) = (f32::MAX, f32::MAX);
                            for &(x, label) in &dm.levels {
                                let d = (y - x) * (y - x);
                                if label >> b & 1 != 0 { d1 = d1.min(d) } else { d0 = d0.min(d) }
                            }
                            ax[a][b] = (d1 - d0) * wq[a] / (2.0 * 0.05);
                        }
                    }
                    for b in 0..dm.per_axis {
                        slow.push(ax[0][b]);
                        slow.push(ax[1][b]);
                    }
                }
                for (f, s) in fast.iter().zip(&slow) {
                    assert!((f - s).abs() <= 1e-3 * s.abs().max(1.0), "{c:?} {f} {s}");
                }
            }
        }
    }

    /// Reference for `llr_2d`: max-log LLRs of one rotated cell `y` with the weights
    /// (1 / relative noise variance) `wi`, `wq` of its components, over all constellation points.
    fn llr_2d_exhaustive(dm: &Demapper, y: Complex32, wi: f32, wq: f32, noise: f32, out: &mut Vec<f32>) {
        let mut d0 = [f32::MAX; 8];
        let mut d1 = [f32::MAX; 8];
        for l in 0..1usize << dm.bits {
            let bits: Vec<u8> = (0..dm.bits).map(|j| (l >> j & 1) as u8).collect();
            let x = dm.point(&bits);
            let d = wi * (y.re - x.re) * (y.re - x.re) + wq * (y.im - x.im) * (y.im - x.im);
            for j in 0..dm.bits {
                if l >> j & 1 != 0 {
                    d1[j] = d1[j].min(d);
                } else {
                    d0[j] = d0[j].min(d);
                }
            }
        }
        let scale = 1.0 / (2.0 * noise);
        out.extend((0..dm.bits).map(|j| (d1[j] - d0[j]) * scale));
    }

    /// The row search of `llr_2d` gives the exhaustive two dimensional max-log LLRs.
    #[test]
    fn llr_2d_matches_exhaustive_search() {
        let mut seed = 5u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        for c in [Constellation::Qpsk, Constellation::Qam16, Constellation::Qam64, Constellation::Qam256] {
            let dm = Demapper::new(c, true);
            for t in 0..200 {
                let y = Complex32::new(3.0 * rnd() - 1.5, 3.0 * rnd() - 1.5);
                let (wi, wq) = match t % 3 {
                    0 => (1e-6, 0.2 + rnd()),
                    1 => (0.2 + rnd(), 1e-6),
                    _ => (0.01 + rnd(), 0.01 + rnd()),
                };
                let (mut fast, mut slow) = (Vec::new(), Vec::new());
                dm.llr_2d(y, wi, wq, 0.05, &mut fast);
                llr_2d_exhaustive(&dm, y, wi, wq, 0.05, &mut slow);
                for (f, s) in fast.iter().zip(&slow) {
                    assert!((f - s).abs() <= 1e-3 * s.abs().max(1.0), "{c:?} {f} {s}");
                }
            }
        }
    }

    /// Rotated cells with equal weights: the two dimensional search gives the per axis LLRs
    /// (derotation preserves distances); with one component lost, the other still tells bits.
    #[test]
    fn llr_2d_matches_per_axis() {
        let mut seed = 11u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        for c in [Constellation::Qpsk, Constellation::Qam16, Constellation::Qam64, Constellation::Qam256] {
            let dm = Demapper::new(c, true);
            for _ in 0..64 {
                let y = Complex32::new(3.0 * rnd() - 1.5, 3.0 * rnd() - 1.5);
                let w = 0.2 + rnd();
                let blk = FecBlockCells { cells: vec![y], csi_re: vec![w], csi_im: vec![w], origin: Vec::new() };
                let (mut axis, mut two) = (Vec::new(), Vec::new());
                dm.llr(&blk, 0.05, &mut axis);
                dm.llr_2d(y, w, w, 0.05, &mut two);
                for (a, b) in axis.iter().zip(&two) {
                    assert!((a - b).abs() <= 1e-3 * b.abs().max(1.0), "{c:?} {a} {b}");
                }
            }
            // Q lost: a noiseless I component still decides the bits of the I axis label
            let bits: Vec<u8> = (0..c.bits()).map(|j| (j % 3 == 0) as u8).collect();
            let x = dm.point(&bits);
            let blk = FecBlockCells { cells: vec![Complex32::new(x.re, 0.0)], csi_re: vec![1.0], csi_im: vec![0.0], origin: Vec::new() };
            let mut l = Vec::new();
            dm.llr(&blk, 1e-4, &mut l);
            assert!(l.iter().any(|v| v.abs() > 1.0), "{c:?} {l:?}");
            for (j, v) in l.iter().enumerate() {
                assert!(v.abs() <= 1.0 || (*v < 0.0) == (bits[j] == 1), "{c:?} bit {j}: {v}");
            }
        }
    }
}
