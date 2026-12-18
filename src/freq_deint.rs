//! Frequency (de)interleaver address generation (EN 302 755, 6.5).

use crate::params::FftMode;

/// Permutations of the frequency interleaver for one number of cells per symbol.
#[derive(Clone, Debug)]
pub struct FreqDeinterleaver {
    /// out[q] = in[perm[l % 2][q]] for OFDM symbol l of the frame (P2 = symbol 0).
    perm: [Vec<u32>; 2],
}

impl FreqDeinterleaver {
    pub fn new(fft: FftMode, cells: usize) -> FreqDeinterleaver {
        let (h0, h1) = sequences(fft);
        let valid = |h: &[u32]| h.iter().copied().filter(|&a| (a as usize) < cells).collect::<Vec<u32>>();
        let inverse = |h: &[u32]| {
            let mut inv = vec![0u32; h.len()];
            for (j, &a) in h.iter().enumerate() {
                inv[a as usize] = j as u32;
            }
            inv
        };
        let (even, odd) = if fft == FftMode::K32 {
            // 32K uses a single sequence H: cell q on carrier H(q) in even symbols, carrier q
            // carries cell H(q) in odd symbols
            let h = valid(&h0);
            let inv = inverse(&h);
            (h, inv)
        } else {
            // carrier q carries cell H0(q) in even symbols (P2 is symbol 0), H1(q) in odd ones
            (inverse(&valid(&h0)), inverse(&valid(&h1)))
        };
        assert_eq!(odd.len(), cells);
        assert_eq!(even.len(), cells);
        FreqDeinterleaver { perm: [even, odd] }
    }

    /// Interleave the data cells of symbol `l` (`cells` in cell order) into carrier order
    /// (the transmitter side, for the test signal).
    #[allow(dead_code)]
    pub(crate) fn interleave<T: Copy>(&self, l: usize, cells: &[T], out: &mut [T]) {
        for (&c, &a) in cells.iter().zip(self.perm[l % 2].iter()) {
            out[a as usize] = c;
        }
    }

    /// Data carrier (index among them) of every cell of symbol `l`.
    pub(crate) fn positions(&self, l: usize) -> &[u32] {
        &self.perm[l % 2]
    }

    /// De-interleave the data cells of symbol `l` (`cells` in carrier order) into `out`.
    pub fn apply<T: Copy>(&self, l: usize, cells: &[T], out: &mut [T]) {
        let p = &self.perm[l % 2];
        for (o, &a) in out.iter_mut().zip(p.iter()) {
            *o = cells[a as usize];
        }
    }
}

/// Address sequences H0 (even) and H1 (odd) over all 2^Nr states (including invalid addresses).
fn sequences(fft: FftMode) -> (Vec<u32>, Vec<u32>) {
    let (nr, taps, perm_even, perm_odd): (usize, &[usize], &[usize], &[usize]) = match fft {
        FftMode::K1 => (9, &[0, 4], &[8, 7, 6, 5, 0, 1, 2, 3, 4], &[6, 8, 7, 4, 1, 0, 5, 2, 3]),
        FftMode::K2 => (10, &[0, 3], &[4, 3, 9, 6, 2, 8, 1, 5, 7, 0], &[6, 9, 4, 8, 5, 1, 0, 7, 2, 3]),
        FftMode::K4 => (11, &[0, 2], &[6, 3, 0, 9, 4, 2, 1, 8, 5, 10, 7], &[5, 9, 1, 4, 3, 0, 8, 10, 7, 2, 6]),
        FftMode::K8 => (
            12,
            &[0, 1, 4, 6],
            &[7, 1, 4, 2, 9, 6, 8, 10, 0, 3, 11, 5],
            &[11, 4, 9, 3, 1, 2, 5, 0, 6, 7, 10, 8],
        ),
        FftMode::K16 => (
            13,
            &[0, 1, 4, 5, 9, 11],
            &[9, 7, 6, 10, 12, 5, 1, 11, 0, 2, 3, 4, 8],
            &[6, 8, 10, 12, 2, 0, 4, 1, 11, 3, 5, 9, 7],
        ),
        FftMode::K32 => (
            14,
            &[0, 1, 2, 12],
            &[7, 13, 3, 4, 9, 2, 12, 11, 1, 8, 10, 0, 5, 6],
            &[7, 13, 3, 4, 9, 2, 12, 11, 1, 8, 10, 0, 5, 6],
        ),
    };
    let max_states = 1usize << (nr + 1);
    let mask = (1u32 << nr) - 1;
    let mut lfsr: u32 = 0;
    let mut h0 = Vec::with_capacity(max_states);
    let mut h1 = Vec::with_capacity(max_states);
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
            lfsr |= r << (nr - 1);
        }
        let mut e = 0;
        let mut o = 0;
        for n in 0..nr {
            e |= ((lfsr >> n) & 1) << perm_even[n];
            o |= ((lfsr >> n) & 1) << perm_odd[n];
        }
        let top = ((i % 2) * (max_states / 2)) as u32;
        h0.push(e + top);
        h1.push(o + top);
    }
    (h0, h1)
}
