//! Physical layer pipe extraction: cells of a PLP within the T2 frame, time deinterleaving,
//! cell deinterleaving and removal of the cyclic Q delay (EN 302 755, 6.4-6.5, 8.2).

use num_complex::Complex32;
use std::borrow::Cow;

use crate::cell::Cell;
use crate::l1::{L1Post, PlpConfig};
use crate::params::{CodeRate, Constellation, FecType};
use crate::prefetch;

/// Time interleaver rows announced ahead.
const ROWS_AHEAD: usize = 8;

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
    acc: PlpCells<'static>,
    acc_part: usize,
}

/// Cells of a PLP in an interleaving frame, as received, with their channel state and origin
/// (empty if unknown).
#[derive(Default)]
pub(crate) struct PlpCells<'a> {
    pub cells: Cow<'a, [Cell]>,
    pub origin: Cow<'a, [u32]>,
    pub blocks: Vec<BlockPos>,
}

/// Where the cells of a FEC block are.
#[derive(Clone, Copy)]
pub(crate) struct BlockPos {
    /// First cell and columns of the TI block, index of the FEC block in it.
    ti_start: usize,
    cols: usize,
    r: usize,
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
    pub fn frame(&mut self, post: &L1Post, cells: &[Cell], origin: &[u32]) -> Option<Vec<FecBlockCells>> {
        use rayon::prelude::*;
        let c = self.collect(post, cells, origin)?;
        Some(c.blocks.par_iter().map(|&b| self.block(&c, b)).collect())
    }

    /// As `frame`: the cells of the interleaving frame as received, and where its FEC blocks are.
    pub(crate) fn collect<'a>(&mut self, post: &L1Post, cells: &'a [Cell], origin: &'a [u32]) -> Option<PlpCells<'a>> {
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
        if start + (n_ss - 1) * step + len > cells.len() {
            return None;
        }
        let part = ((fi - self.coding.first_frame_idx) / self.coding.frame_interval) as usize % p_i;
        let blocks = self.positions(n_blocks);
        if p_i == 1 && n_ss == 1 {
            let r = start..start + len;
            let origin = if origin.is_empty() { &[] } else { &origin[r.clone()] };
            return Some(PlpCells { cells: cells[r].into(), origin: origin.into(), blocks });
        }
        if part == 0 {
            self.acc = PlpCells::default();
            self.acc_part = 0;
        }
        if part != self.acc_part {
            // the start of this interleaving frame was missed
            return None;
        }
        for r in (0..n_ss).map(|j| start + j * step..start + j * step + len) {
            self.acc.cells.to_mut().extend_from_slice(&cells[r.clone()]);
            if !origin.is_empty() {
                self.acc.origin.to_mut().extend_from_slice(&origin[r]);
            }
        }
        self.acc_part += 1;
        if self.acc_part < p_i {
            return None;
        }
        self.acc_part = 0;
        Some(PlpCells { blocks, ..std::mem::take(&mut self.acc) })
    }

    /// The FEC blocks of an interleaving frame.
    fn positions(&self, n_blocks: usize) -> Vec<BlockPos> {
        let n_ti = self.coding.n_ti;
        let mut blocks = Vec::with_capacity(n_blocks);
        let mut ti_start = 0;
        for ti in 0..n_ti {
            // FEC blocks of this TI block: the last NUM_BLOCKS mod N_TI blocks get one more
            let mut nf = n_blocks / n_ti;
            if ti >= n_ti - n_blocks % n_ti {
                nf += 1;
            }
            blocks.extend((0..nf).map(|r| BlockPos { ti_start, cols: 5 * nf, r }));
            ti_start += self.coding.cells * nf;
        }
        blocks
    }

    /// Calls `put(q, i)` for every cell of a FEC block: received cell `i` of the interleaving
    /// frame carries cell `q` (its imaginary part that of cell q - 1 when the constellation is
    /// rotated). In the order of the cells in the frame (row by row of the time interleaver: a
    /// constant stride, announced ahead), with the inverse cell permutation.
    #[inline(always)]
    pub(crate) fn for_cells(&self, rx: &[Cell], b: BlockPos, mut put: impl FnMut(usize, usize)) {
        let nc = self.coding.cells;
        // without time interleaving every FEC block is interleaved as the first of a TI block
        let inv = if self.coding.ti_bypass { &self.inv[0] } else { &self.inv[b.r.min(self.inv.len() - 1)] };
        let inv = &inv[..nc];
        if self.coding.ti_bypass {
            for (a, &q) in inv.iter().enumerate() {
                put(q as usize, b.ti_start + b.r * nc + a);
            }
            return;
        }
        // cell r nc + a of the TI block (written column-wise into `rows` rows, read row-wise)
        // was sent at (a mod rows) cols + a / rows + 5 r; the block's 5 columns of each row
        // are adjacent
        let rows = nc / 5;
        let (c0, rest) = inv.split_at(rows);
        let (c1, rest) = rest.split_at(rows);
        let (c2, rest) = rest.split_at(rows);
        let (c3, c4) = rest.split_at(rows);
        let first = b.ti_start + 5 * b.r;
        for row in 0..rows {
            let i = first + row * b.cols;
            // (every row is another cache line, one or two on the way to the next)
            prefetch::read(rx, i + ROWS_AHEAD * b.cols);
            put(c0[row] as usize, i);
            put(c1[row] as usize, i + 1);
            put(c2[row] as usize, i + 2);
            put(c3[row] as usize, i + 3);
            put(c4[row] as usize, i + 4);
        }
    }

    /// A FEC block: time and cell deinterleaving, Q delay.
    pub(crate) fn block(&self, rx: &PlpCells, b: BlockPos) -> FecBlockCells {
        let nc = self.coding.cells;
        let mut c = vec![Complex32::new(0.0, 0.0); nc];
        let mut cre = vec![0.0f32; nc];
        let mut cim = vec![0.0f32; nc];
        let (cells, origin) = (&rx.cells[..], &rx.origin[..]);
        let with_origin = !origin.is_empty();
        let mut org: Vec<[u32; 2]> = if with_origin { vec![[0, 0]; nc] } else { Vec::new() };
        let rotation = self.coding.rotation;
        self.for_cells(cells, b, |q, i| {
            prefetch::read(origin, i + ROWS_AHEAD * b.cols);
            let (x, w) = (cells[i].value(), cells[i].csi());
            // the imaginary part of cell q was sent in cell q+1 (cyclic within the block)
            let qm = match (rotation, q) {
                (false, _) => q,
                (true, 0) => nc - 1,
                (true, _) => q - 1,
            };
            c[q].re = x.re;
            c[qm].im = x.im;
            cre[q] = w;
            cim[qm] = w;
            if with_origin {
                org[q][0] = origin[i];
                org[qm][1] = origin[i];
            }
        });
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
