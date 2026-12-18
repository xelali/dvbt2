//! Soft demapping of a FEC block straight to the 8 bit LLRs of the LDPC decoder.
//!
//! The same max-log LLRs as `Demapper::llr` (from the folds of the Gray labelling), computed for
//! blocks of cells bit plane by bit plane. The bit deinterleaver is contiguous along a bit
//! plane: bit i of consecutive groups of cells goes to consecutive rows of one interleaver
//! column, and a column (after its twist) is a contiguous part of the codeword. So the LLRs
//! are written as runs and never addressed one by one.

use num_complex::Complex32;

use crate::cell::Cell;
use crate::demap::{BitDeinterleaver, Demapper, UNEQUAL_WEIGHTS};
use crate::ldpc8::{SCALE, STRIDE};
use crate::params::{CodeRate, Constellation, FecType};
use crate::simd::recip;

/// Cells per block of the vectorised loops.
const B: usize = 32;
/// Largest LLR magnitude, in LDPC decoder units.
const CLIP: f32 = 12.0 * SCALE;
const Z: usize = 360;

/// Demapper and bit deinterleaver of one PLP configuration.
pub struct Demapper8 {
    bits: usize,
    rotation: bool,
    /// Codeword length, interleaver rows.
    n: usize,
    rows: usize,
    /// Interleaver column of every bit of a group of cells, and the twist of every column;
    /// empty: no column twist interleaver (QPSK), `addr` is used.
    demux: Vec<usize>,
    twist: Vec<usize>,
    addr: Vec<u32>,
}

/// Working memory.
#[derive(Default)]
pub struct DemapScratch {
    /// LLRs by interleaver column (or in demapper output order).
    cols: Vec<i8>,
}

impl Demapper8 {
    /// None: a constellation without folds (not DVB-T2).
    pub fn new(dm: &Demapper, bd: &BitDeinterleaver, c: Constellation, rotation: bool, fec: FecType, rate: CodeRate) -> Option<Demapper8> {
        dm.fold.as_ref()?;
        let n = fec.n_ldpc();
        let bits = c.bits();
        let (twist, demux) = match crate::demap::tables(c, fec, rate) {
            (Some(t), d) if t.len() == d.len() && d.len().is_multiple_of(bits) && d.len() <= 2 * bits => (t.to_vec(), d.to_vec()),
            _ => (Vec::new(), Vec::new()),
        };
        let rows = if demux.is_empty() { 0 } else { n / demux.len() };
        let addr = if demux.is_empty() { bd.addr.clone() } else { Vec::new() };
        Some(Demapper8 { bits, rotation, n, rows, demux, twist, addr })
    }

    /// Entries of the cell array of a block: whole blocks of B cells and one more.
    pub fn cells_len(&self) -> usize {
        (self.n / self.bits).next_multiple_of(B) + 1
    }

    /// LLRs of the cells of a block into the LDPC decoder's layout (bit b of group g at
    /// g STRIDE + b). `cells` (`cells_len` entries, the block's first): as sent, the imaginary
    /// part belonging to the cell before when the constellation is rotated.
    pub fn llr(&self, dm: &Demapper, cells: &mut [Cell], noise: f32, sc: &mut DemapScratch, app: &mut [i8]) {
        let nc = self.n / self.bits;
        assert!(cells.len() == self.cells_len() && app.len() == self.n / Z * STRIDE);
        cells[nc] = cells[0];
        match dm.per_axis {
            1 => self.planes::<1>(dm, cells, noise, sc),
            2 => self.planes::<2>(dm, cells, noise, sc),
            3 => self.planes::<3>(dm, cells, noise, sc),
            _ => self.planes::<4>(dm, cells, noise, sc),
        }
        if self.demux.is_empty() {
            for (&a, &l) in self.addr.iter().zip(&sc.cols) {
                app[a as usize / Z * STRIDE + a as usize % Z] = l;
            }
            return;
        }
        let (stride, rows) = (self.col_stride(), self.rows);
        for (c, &t) in self.twist.iter().enumerate() {
            // row r of the column is bit (r - t) mod rows of its part of the codeword
            let col = &sc.cols[c * stride..][..rows];
            put_run(app, c * rows, &col[t..]);
            put_run(app, (c + 1) * rows - t, &col[..t]);
        }
    }

    fn col_stride(&self) -> usize {
        (self.rows + B).next_multiple_of(64)
    }

    /// The LLRs of all cells by interleaver column into `sc.cols`.
    fn planes<const PA: usize>(&self, dm: &Demapper, cells: &[Cell], noise: f32, sc: &mut DemapScratch) {
        let nc = self.n / self.bits;
        let stride = self.col_stride();
        let len = if self.demux.is_empty() { nc.next_multiple_of(B) * self.bits } else { stride * self.demux.len() };
        sc.cols.resize(len, 0);
        let fold = dm.fold.as_ref().expect("checked in new");
        let per_group = self.demux.len() / self.bits;
        let k = dm.step * dm.step / (2.0 * noise) * SCALE;
        let mut two = Vec::new();
        for q0 in (0..nc).step_by(B) {
            let own: &[Cell; B] = cells[q0..q0 + B].try_into().unwrap();
            let next: &[Cell; B] = cells[q0 + 1..q0 + 1 + B].try_into().unwrap();
            // [axis][fold depth][cell]
            let mut l = [[[0i8; B]; PA]; 2];
            let unequal = if self.rotation { llr_rotated(dm, own, next, k, fold, &mut l) } else { llr_plain(dm, own, k, fold, &mut l) };
            if unequal {
                // one component in a deep fade: demapped in two dimensions
                for i in 0..B {
                    let (vi, vq) = (own[i].var(), next[i].var());
                    if vi > UNEQUAL_WEIGHTS * vq || vq > UNEQUAL_WEIGHTS * vi {
                        let y = Complex32::new(own[i].value().re, next[i].value().im);
                        two.clear();
                        dm.llr_2d(y, 1.0 / vi, 1.0 / vq, noise, &mut two);
                        for d in 0..PA {
                            for a in 0..2 {
                                l[a][d][i] = (two[2 * fold[d].0 + a] * SCALE).clamp(-CLIP, CLIP) as i8;
                            }
                        }
                    }
                }
            }
            for d in 0..PA {
                for a in 0..2 {
                    let (bit, x) = (2 * fold[d].0 + a, &l[a][d]);
                    match per_group {
                        0 => x.iter().enumerate().for_each(|(i, &v)| sc.cols[(q0 + i) * self.bits + bit] = v),
                        1 => sc.cols[self.demux[bit] * stride + q0..][..B].copy_from_slice(x),
                        _ => {
                            // the even cells and the odd ones feed different columns
                            let (mut e, mut o) = ([0i8; B / 2], [0i8; B / 2]);
                            for i in 0..B / 2 {
                                e[i] = x[2 * i];
                                o[i] = x[2 * i + 1];
                            }
                            sc.cols[self.demux[bit] * stride + q0 / 2..][..B / 2].copy_from_slice(&e);
                            sc.cols[self.demux[self.bits + bit] * stride + q0 / 2..][..B / 2].copy_from_slice(&o);
                        }
                    }
                }
            }
        }
    }
}

/// Copies codeword bits from `bit` on into the layout of the LDPC decoder.
fn put_run(app: &mut [i8], mut bit: usize, mut x: &[i8]) {
    while !x.is_empty() {
        let n = (Z - bit % Z).min(x.len());
        let (now, rest) = x.split_at(n);
        app[bit / Z * STRIDE + bit % Z..][..n].copy_from_slice(now);
        bit += n;
        x = rest;
    }
}

/// LLRs of B cells of a rotated constellation: derotated, then per axis. True when some cell has
/// components of very different reliability.
#[inline(always)]
fn llr_rotated<const PA: usize>(
    dm: &Demapper,
    own: &[Cell; B],
    next: &[Cell; B],
    k: f32,
    fold: &[(usize, u8); 4],
    l: &mut [[[i8; B]; PA]; 2],
) -> bool {
    let unit = 1.0 / (Cell::SCALE * dm.step);
    let (c, s) = (dm.rot.re * unit, dm.rot.im * unit);
    let (c2, s2) = (dm.rot.re * dm.rot.re, dm.rot.im * dm.rot.im);
    let (mut y, mut w) = ([[0.0f32; B]; 2], [[0.0f32; B]; 2]);
    let mut unequal = 0u32;
    for i in 0..B {
        let (re, im) = (own[i].parts().0, next[i].parts().1);
        y[0][i] = re * c + im * s;
        y[1][i] = im * c - re * s;
        let (vi, vq) = (own[i].var(), next[i].var());
        w[0][i] = c2 * vi + s2 * vq;
        w[1][i] = s2 * vi + c2 * vq;
        unequal |= (vi > UNEQUAL_WEIGHTS * vq) as u32 | (vq > UNEQUAL_WEIGHTS * vi) as u32;
    }
    for a in 0..2 {
        recip(&mut w[a], k);
        llr_axis(&y[a], &w[a], fold, &mut l[a]);
    }
    unequal != 0
}

/// LLRs of B cells of a constellation that is not rotated.
#[inline(always)]
fn llr_plain<const PA: usize>(dm: &Demapper, own: &[Cell; B], k: f32, fold: &[(usize, u8); 4], l: &mut [[[i8; B]; PA]; 2]) -> bool {
    let unit = 1.0 / (Cell::SCALE * dm.step);
    let (mut y, mut w) = ([[0.0f32; B]; 2], [0.0f32; B]);
    for i in 0..B {
        let (re, im) = own[i].parts();
        y[0][i] = re * unit;
        y[1][i] = im * unit;
        w[i] = own[i].var();
    }
    recip(&mut w, k);
    for a in 0..2 {
        llr_axis(&y[a], &w, fold, &mut l[a]);
    }
    false
}

/// LLRs of the bits of one axis: `y` in units of half the level spacing, `w` the LLR of a squared
/// distance of one unit.
#[inline(always)]
fn llr_axis<const PA: usize>(y: &[f32; B], w: &[f32; B], fold: &[(usize, u8); 4], l: &mut [[i8; B]; PA]) {
    // magnitude and sign of the folded coordinates
    let mut u = [[0.0f32; B]; PA];
    u[0] = *y;
    let mut t = (1 << PA) as f32 / 2.0;
    for d in 1..PA {
        for i in 0..B {
            u[d][i] = u[d - 1][i].abs() - t;
        }
        t *= 0.5;
    }
    let mut dmin2 = [0.0f32; B];
    for i in 0..B {
        let e = u[PA - 1][i].abs() - 1.0;
        dmin2[i] = e * e;
    }
    for d in 0..PA {
        let flip = if fold[d].1 != 0 { 0 } else { -1i32 };
        let mut m = [0i32; B];
        for i in 0..B {
            let o = u[d][i].abs() + 1.0;
            let v = ((o * o - dmin2[i]) * w[i] + 0.5).min(CLIP);
            // SAFETY: within -1..=CLIP, and not NaN (`min` returns the other operand)
            let v: i32 = unsafe { v.max(0.0).to_int_unchecked() };
            // negative (bit 1) for a positive coordinate, unless the polarity is inverted
            let neg = ((u[d][i].to_bits() as i32) >> 31) ^ flip;
            m[i] = (v ^ neg) - neg;
        }
        for i in 0..B {
            l[d][i] = m[i] as i8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plp::FecBlockCells;

    /// The LLRs of `Demapper::llr` and `BitDeinterleaver`, rounded.
    #[test]
    fn matches_demapper() {
        let mut seed = 5u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        for c in [Constellation::Qpsk, Constellation::Qam16, Constellation::Qam64, Constellation::Qam256] {
            for (fec, rate) in [(FecType::Normal, CodeRate::R3_5), (FecType::Short, CodeRate::R2_3)] {
                for rotation in [false, true] {
                    let (dm, bd) = (Demapper::new(c, rotation), BitDeinterleaver::new(c, fec, rate));
                    let d8 = Demapper8::new(&dm, &bd, c, rotation, fec, rate).unwrap();
                    let nc = fec.n_ldpc() / c.bits();
                    let rx: Vec<(Complex32, f32)> =
                        (0..nc)
                        .map(|_| Cell::new(Complex32::new(3.0 * rnd() - 1.5, 3.0 * rnd() - 1.5), 0.02 + rnd()))
                        .map(|c| (c.value(), c.csi()))
                        .collect();
                    let shift = rotation as usize;
                    let imag = |q: usize| rx[(q + shift) % nc];
                    let blk = FecBlockCells {
                        cells: (0..nc).map(|q| Complex32::new(rx[q].0.re, imag(q).0.im)).collect(),
                        csi_re: rx.iter().map(|r| r.1).collect(),
                        csi_im: (0..nc).map(|q| imag(q).1).collect(),
                        origin: Vec::new(),
                    };
                    let noise = 0.01;
                    let mut want = Vec::new();
                    dm.llr(&blk, noise, &mut want);
                    let mut cells = vec![Cell::default(); d8.cells_len()];
                    for (o, r) in cells.iter_mut().zip(&rx) {
                        *o = Cell::new(r.0, r.1);
                    }
                    let mut app = vec![0i8; fec.n_ldpc() / Z * STRIDE];
                    d8.llr(&dm, &mut cells, noise, &mut DemapScratch::default(), &mut app);
                    for (i, &a) in bd.addr.iter().enumerate() {
                        let (w, g) = ((want[i] * SCALE).clamp(-CLIP, CLIP), app[a as usize / Z * STRIDE + a as usize % Z] as f32);
                        assert!((w - g).abs() < 1.2, "{c:?} {fec:?} rotation {rotation} bit {i}: {w} {g}");
                    }
                }
            }
        }
    }
}
