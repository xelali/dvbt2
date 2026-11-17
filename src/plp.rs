//! Physical layer pipe extraction: cells of a PLP within the T2 frame, time deinterleaving,
//! cell deinterleaving and removal of the cyclic Q delay (EN 302 755, 6.4-6.5, 8.2).

use num_complex::Complex32;

use crate::l1::{L1Post, PlpConfig};
use crate::params::{CodeRate, Constellation, FecType};

/// Static coding parameters of a data PLP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlpCoding {
    pub id: u32,
    /// PLP_TYPE: 0 common, 1 data type 1, 2 data type 2 (sub-sliced)
    pub typ: u32,
    /// T2 frames an interleaving frame is mapped to (P_I)
    pub p_i: usize,
    pub constellation: Constellation,
    pub rotation: bool,
    pub fec: FecType,
    pub rate: CodeRate,
    /// Cells per FEC block.
    pub cells: usize,
    pub n_ti: usize,
    /// TIME_IL_LENGTH 0: no time interleaving
    pub ti_bypass: bool,
    pub frame_interval: u32,
    pub first_frame_idx: u32,
}

impl PlpCoding {
    pub fn new(p: &PlpConfig) -> Option<PlpCoding> {
        let constellation = Constellation::from_l1(p.modulation)?;
        let fec = match p.fec_type {
            0 => FecType::Short,
            1 => FecType::Normal,
            _ => return None,
        };
        let rate = CodeRate::from_l1(p.cod)?;
        // TIME_IL_TYPE 1: one TI block per interleaving frame, spread over P_I = TIME_IL_LENGTH
        // T2 frames
        let (n_ti, p_i) = if p.time_il_type == 0 { ((p.time_il_length as usize).max(1), 1) } else { (1, (p.time_il_length as usize).max(1)) };
        Some(PlpCoding {
            id: p.id,
            typ: p.typ,
            p_i,
            constellation,
            rotation: p.rotation != 0,
            fec,
            rate,
            cells: fec.n_ldpc() / constellation.bits(),
            n_ti,
            ti_bypass: p.time_il_length == 0,
            frame_interval: p.frame_interval.max(1),
            first_frame_idx: p.first_frame_idx,
        })
    }
}

/// One FEC block worth of cells in codeword order: `cells[q]` with the channel state of its
/// real and imaginary part (they were sent on different carriers).
pub struct FecBlockCells {
    pub cells: Vec<Complex32>,
    pub csi_re: Vec<f32>,
    pub csi_im: Vec<f32>,
    /// Origin (symbol << 16 | carrier) of the real and imaginary part (empty if unknown).
    pub origin: Vec<[u32; 2]>,
}

/// Deinterleaves the cells of one PLP into FEC blocks.
pub struct PlpDeinterleaver {
    coding: PlpCoding,
    /// Cell interleaver permutation for each FEC block index of a TI block, as the position
    /// of every received cell: deinterleaved[inv[r][a]] = received[a]
    inv: Vec<Vec<u32>>,
    /// Cells of the interleaving frame so far (P_I > 1), and the next expected part.
    acc: PlpCells,
    acc_part: usize,
}

/// Cells of a PLP with their channel state and origin (empty if unknown).
#[derive(Default)]
struct PlpCells {
    cells: Vec<Complex32>,
    csi: Vec<f32>,
    origin: Vec<u32>,
}

impl PlpDeinterleaver {
    pub fn new(coding: PlpCoding, num_blocks_max: usize) -> PlpDeinterleaver {
        let inv = cell_permutations(coding.cells, num_blocks_max.max(1))
            .into_iter()
            .map(|p| {
                let mut inv = vec![0u32; p.len()];
                for (q, &a) in p.iter().enumerate() {
                    inv[a as usize] = q as u32;
                }
                inv
            })
            .collect();
        PlpDeinterleaver { coding, inv, acc: PlpCells::default(), acc_part: 0 }
    }

    pub fn coding(&self) -> &PlpCoding {
        &self.coding
    }

    /// Takes the cells of this PLP from the data cells of a T2 frame and returns the FEC blocks
    /// of the interleaving frame completed by it (`None`: the PLP is not in this frame, or the
    /// interleaving frame continues in the next ones).
    pub fn frame(&mut self, post: &L1Post, cells: &[Complex32], csi: &[f32], origin: &[u32]) -> Option<Vec<FecBlockCells>> {
        let dynp = post.dynamic.plps.iter().find(|d| d.id == self.coding.id)?;
        let fi = post.dynamic.frame_idx;
        if fi < self.coding.first_frame_idx || !(fi - self.coding.first_frame_idx).is_multiple_of(self.coding.frame_interval) {
            return None;
        }
        let n_blocks = dynp.num_blocks as usize;
        let p_i = self.coding.p_i;
        let total = n_blocks * self.coding.cells;
        if n_blocks == 0 || !total.is_multiple_of(p_i) {
            return None;
        }
        let per_frame = total / p_i;
        // cell addresses of the PLP in this frame
        let start = dynp.start as usize;
        // (first cell, cells, spacing) of the sub-slices
        let (n_ss, len, step) = if self.coding.typ == 2 && post.sub_slices_per_frame > 1 {
            let n_ss = post.sub_slices_per_frame as usize;
            if !per_frame.is_multiple_of(n_ss) {
                return None;
            }
            (n_ss, per_frame / n_ss, post.dynamic.sub_slice_interval as usize)
        } else {
            (1, per_frame, 0)
        };
        let ranges = (0..n_ss).map(|j| start + j * step..start + j * step + len);
        if start + (n_ss - 1) * step + len > cells.len() {
            return None;
        }
        let part = ((fi - self.coding.first_frame_idx) / self.coding.frame_interval) as usize % p_i;
        if part == 0 {
            self.acc = PlpCells::default();
            self.acc_part = 0;
        }
        if part != self.acc_part {
            // the start of this interleaving frame was missed
            return None;
        }
        for r in ranges {
            self.acc.cells.extend_from_slice(&cells[r.clone()]);
            self.acc.csi.extend_from_slice(&csi[r.clone()]);
            if !origin.is_empty() {
                self.acc.origin.extend_from_slice(&origin[r]);
            }
        }
        self.acc_part += 1;
        if self.acc_part < p_i {
            return None;
        }
        let acc = std::mem::take(&mut self.acc);
        self.acc_part = 0;
        Some(self.deinterleave(&acc.cells, &acc.csi, &acc.origin, n_blocks))
    }

    /// Time and cell deinterleaving of the cells of an interleaving frame.
    fn deinterleave(&self, cells: &[Complex32], csi: &[f32], origin: &[u32], n_blocks: usize) -> Vec<FecBlockCells> {
        use rayon::prelude::*;
        let nc = self.coding.cells;
        let n_ti = self.coding.n_ti;
        // (first cell of the TI block, columns, index of the FEC block in the TI block)
        let mut jobs = Vec::with_capacity(n_blocks);
        let mut pos = 0;
        for ti in 0..n_ti {
            // FEC blocks of this TI block: the last NUM_BLOCKS mod N_TI blocks get one more
            let mut nf = n_blocks / n_ti;
            if ti >= n_ti - n_blocks % n_ti {
                nf += 1;
            }
            for r in 0..nf {
                jobs.push((pos, 5 * nf, r));
            }
            pos += nc * nf;
        }
        jobs.par_iter().map(|&(pos, cols, r)| self.block(cells, csi, origin, pos, cols, r)).collect()
    }

    /// FEC block `r` of the TI block at `pos` (time interleaver of `cols` columns): time and
    /// cell deinterleaving, Q delay. The received cells are read in their order in the frame
    /// (row by row of the time interleaver: a stride the prefetcher follows) and placed with the
    /// inverse cell permutation into the block, which stays in the cache.
    fn block(&self, cells: &[Complex32], csi: &[f32], origin: &[u32], pos: usize, cols: usize, r: usize) -> FecBlockCells {
        let nc = self.coding.cells;
        // without time interleaving every FEC block is interleaved as the first of a TI block
        let inv = if self.coding.ti_bypass { &self.inv[0] } else { &self.inv[r.min(self.inv.len() - 1)] };
        let mut c = vec![Complex32::new(0.0, 0.0); nc];
        let mut cre = vec![0.0f32; nc];
        let mut cim = vec![0.0f32; nc];
        let with_origin = !origin.is_empty();
        let mut org: Vec<[u32; 2]> = if with_origin { vec![[0, 0]; nc] } else { Vec::new() };
        let rotation = self.coding.rotation;
        // received cell `a` of the block, at `i` in the frame
        let mut put = |a: usize, i: usize| {
            let q = inv[a] as usize;
            let (x, w) = (cells[i], csi[i]);
            if rotation {
                // the imaginary part of cell q was sent in cell q+1 (cyclic within the block)
                let qm = if q == 0 { nc - 1 } else { q - 1 };
                c[q].re = x.re;
                c[qm].im = x.im;
                cre[q] = w;
                cim[qm] = w;
                if with_origin {
                    org[q][0] = origin[i];
                    org[qm][1] = origin[i];
                }
            } else {
                c[q] = x;
                cre[q] = w;
                cim[q] = w;
                if with_origin {
                    org[q] = [origin[i], origin[i]];
                }
            }
        };
        if self.coding.ti_bypass {
            for a in 0..nc {
                put(a, pos + r * nc + a);
            }
        } else {
            // cell r nc + a of the TI block (written column-wise into `rows` rows, read row-wise)
            // was sent at (a mod rows) cols + a / rows + 5 r; the block's 5 columns of each row
            // are adjacent
            let rows = nc / 5;
            for row in 0..rows {
                for col in 0..5 {
                    put(col * rows + row, pos + 5 * r + row * cols + col);
                }
            }
        }
        FecBlockCells { cells: c, csi_re: cre, csi_im: cim, origin: org }
    }
}

/// Cell interleaver permutations L_r(q) = (L_0(q) + P(r)) mod N_cells (EN 302 755, 6.4), inverted:
/// result[r][q] is the received position of original cell q of FEC block r.
pub(crate) fn cell_permutations(n_cells: usize, blocks: usize) -> Vec<Vec<u32>> {
    let nd = (n_cells as f64).log2().ceil() as usize;
    let max_states = 1usize << nd;
    let (taps, mask): (&[usize], u32) = match nd {
        11 => (&[0, 3], 0x3ff),
        12 => (&[0, 2], 0x7ff),
        13 => (&[0, 1, 4, 6], 0xfff),
        14 => (&[0, 1, 4, 5, 9, 11], 0x1fff),
        15 => (&[0, 1, 2, 12], 0x3fff),
        _ => (&[0, 1, 4, 5, 9, 11], 0x1fff),
    };
    let mut first = Vec::with_capacity(n_cells);
    let mut lfsr: u32 = 0;
    for i in 0..max_states {
        if i < 2 {
            lfsr = 0;
        } else if i == 2 {
            lfsr = 1;
        } else {
            let mut r = 0;
            for &t in taps {
                r ^= (lfsr >> t) & 1;
            }
            lfsr &= mask;
            lfsr >>= 1;
            lfsr |= r << (nd - 2);
        }
        lfsr |= ((i % 2) as u32) << (nd - 1);
        if (lfsr as usize) < n_cells {
            first.push(lfsr);
        }
    }
    assert_eq!(first.len(), n_cells);
    let mut out = Vec::with_capacity(blocks);
    let mut n = 0u32;
    for _ in 0..blocks {
        // P(r): bit reversed counter, skipping values >= N_cells
        let shift = loop {
            let mut s = 0u32;
            let mut t = n;
            for _ in 0..nd {
                s = (s << 1) | (t & 1);
                t >>= 1;
            }
            n += 1;
            if (s as usize) < n_cells {
                break s;
            }
        };
        let mut inv = vec![0u32; n_cells];
        for (w, &f) in first.iter().enumerate() {
            let a = (f + shift) as usize % n_cells;
            inv[w] = a as u32;
        }
        out.push(inv);
    }
    out
}
