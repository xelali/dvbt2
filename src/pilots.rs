//! Carrier maps (data / pilot / reserved) and pilot reference values of P2, data and
//! frame closing symbols (EN 302 755, 9.2). SISO only.

use crate::params::{FftMode, FrameParams, PilotPattern};
use crate::tables::pilot_tables::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CarrierKind {
    Data = 0,
    Scattered = 1,
    Continual = 2,
    /// P2 pilots and frame closing pilots.
    Pilot = 3,
    /// Reserved for PAPR tone reservation, carries no data.
    Reserved = 4,
}

/// Layout of one OFDM symbol type.
#[derive(Clone, Debug)]
pub struct SymbolMap {
    pub kind: Vec<CarrierKind>,
    /// Pilot value (real, BPSK with boost) without the per-symbol PN sign; 0 for non pilots.
    pub pilot: Vec<f32>,
    /// Indices of the data carriers in increasing frequency order.
    pub data: Vec<u32>,
}

impl SymbolMap {
    fn build(kind: Vec<CarrierKind>, amp: &[f32; 5], prbs: &[bool]) -> SymbolMap {
        let mut pilot = vec![0.0; kind.len()];
        let mut data = Vec::new();
        for (k, &c) in kind.iter().enumerate() {
            match c {
                CarrierKind::Data => data.push(k as u32),
                CarrierKind::Reserved => {}
                _ => {
                    let a = amp[c as usize];
                    pilot[k] = if prbs[k] { -a } else { a };
                }
            }
        }
        SymbolMap { kind, pilot, data }
    }
}

/// Reference sequence w_k (1 + x^2 + x^11, all ones), indexed by the carrier number in extended
/// carrier numbering: normal carrier mode starts at the offset K_ext of the extended mode.
pub fn pilot_prbs(len: usize) -> Vec<bool> {
    let mut sr: u32 = 0x7ff;
    (0..len)
        .map(|_| {
            let out = sr & 1 != 0;
            let b = (sr ^ (sr >> 2)) & 1;
            sr >>= 1;
            if b != 0 {
                sr |= 0x400;
            }
            out
        })
        .collect()
}

/// Frame level PN sequence chip of OFDM symbol `l` (P2 is symbol 0).
pub fn pn_chip(l: usize) -> bool {
    (PN_SEQUENCE_TABLE[l / 8] >> (7 - (l % 8))) & 1 != 0
}

/// Carrier maps of a whole T2 frame.
#[derive(Clone, Debug)]
pub struct FramePilots {
    pub p2: SymbolMap,
    /// Data symbol maps indexed by `l % Dy` (l = symbol index within the frame).
    pub data: Vec<SymbolMap>,
    pub fc: Option<SymbolMap>,
    pub dy: usize,
    pub dx: usize,
}

impl FramePilots {
    pub fn new(p: &FrameParams) -> FramePilots {
        let k_total = p.k_total;
        // PRBS offset: normal carrier mode starts K_ext(extended) into the sequence
        let (_, k_ext_max) = p.fft.carriers(true);
        let off = k_ext_max - p.k_ext;
        let prbs: Vec<bool> = pilot_prbs(k_total + off)[off..].to_vec();
        let (dx, dy) = p.pp.dx_dy();

        let a_sp = p.pp.sp_amplitude();
        let a_cp = match p.fft {
            FftMode::K1 | FftMode::K2 => 4.0 / 3.0,
            FftMode::K4 => 4.0 * 2f32.sqrt() / 3.0,
            _ => 8.0 / 3.0,
        };
        let a_p2 = if p.fft == FftMode::K32 && !p.miso { 37f32.sqrt() / 5.0 } else { 31f32.sqrt() / 5.0 };
        let amp = [0.0, a_sp, a_cp, a_p2, 0.0];
        let amp_fc = [0.0, a_sp, a_cp, a_sp, 0.0];

        // P2
        let mut kind = vec![CarrierKind::Data; k_total];
        let step = if p.fft == FftMode::K32 && !p.miso { 6 } else { 3 };
        for k in (0..k_total).step_by(step) {
            kind[k] = CarrierKind::Pilot;
        }
        for k in 0..p.k_ext {
            kind[k] = CarrierKind::Pilot;
            kind[k_total - p.k_ext + k] = CarrierKind::Pilot;
        }
        let reserved = p2_papr_map(p.fft);
        for &k in reserved {
            kind[k as usize + p.k_ext] = CarrierKind::Reserved;
        }
        if p.miso {
            // the data carriers between two P2 pilots form the Alamouti pairs: the partner of a
            // reserved carrier, and the first and last pair of the normal carriers, carry
            // pilots instead (gives C_P2 of all FFT sizes, V&V reference streams)
            let k_norm = k_total - 2 * p.k_ext;
            let mut extra = vec![1, 2, k_norm - 3, k_norm - 2];
            for &r in reserved {
                let r = r as usize;
                let partner = if r % 3 == 1 { r + 1 } else { r - 1 };
                if !reserved.contains(&(partner as u16)) {
                    extra.push(partner);
                }
            }
            for k in extra {
                if kind[k + p.k_ext] == CarrierKind::Data {
                    kind[k + p.k_ext] = CarrierKind::Pilot;
                }
            }
        }
        let p2 = SymbolMap::build(kind, &amp, &prbs);

        // continual pilots
        let mut cp = vec![false; k_total];
        let (k_mod, max_group) = p.fft.cp_mod_groups();
        for (group, table) in cp_groups(p.pp) {
            if group <= max_group {
                for &k in table {
                    cp[k as usize % k_mod] = true;
                }
            }
        }
        if p.extended {
            for &k in cp_extended(p.fft, p.pp) {
                cp[k as usize] = true;
            }
        }

        let tr = tr_papr_map(p.fft);
        let data = (0..dy)
            .map(|phase| {
                let mut kind = vec![CarrierKind::Data; k_total];
                for k in 0..k_total {
                    if cp[k] {
                        kind[k] = CarrierKind::Continual;
                    }
                }
                for k in 0..k_total {
                    let r = (k as isize - p.k_ext as isize).rem_euclid((dx * dy) as isize) as usize;
                    if r == dx * phase {
                        kind[k] = CarrierKind::Scattered;
                    }
                }
                kind[0] = CarrierKind::Scattered;
                kind[k_total - 1] = CarrierKind::Scattered;
                if p.papr.tr() {
                    let shift = if p.extended {
                        dx * ((phase + p.k_ext / dx) % dy)
                    } else {
                        dx * phase
                    };
                    for &k in tr {
                        kind[k as usize + shift] = CarrierKind::Reserved;
                    }
                }
                SymbolMap::build(kind, &amp, &prbs)
            })
            .collect::<Vec<_>>();

        let fc = if p.fc {
            let mut kind = vec![CarrierKind::Data; k_total];
            for k in (0..k_total).step_by(dx) {
                kind[k] = CarrierKind::Pilot;
            }
            if (p.fft == FftMode::K1 && matches!(p.pp, PilotPattern::PP4 | PilotPattern::PP5))
                || (p.fft == FftMode::K2 && p.pp == PilotPattern::PP7)
            {
                kind[k_total - 2] = CarrierKind::Pilot;
            }
            kind[0] = CarrierKind::Pilot;
            kind[k_total - 1] = CarrierKind::Pilot;
            if p.papr.tr() {
                for &k in p2_papr_map(p.fft) {
                    kind[k as usize + p.k_ext] = CarrierKind::Reserved;
                }
            }
            Some(SymbolMap::build(kind, &amp_fc, &prbs))
        } else {
            None
        };

        let fp = FramePilots { p2, data, fc, dy, dx };
        debug_assert_eq!(fp.p2.data.len(), p.c_p2);
        fp
    }

    /// MISO: whether transmitter 2 sends the pilot on carrier `k` of symbol `l` inverted
    /// (verified against the DVB V&V reference streams): P2 pilots where k mod 6 = 3, the
    /// edge pilots of odd symbols, other pilots where k mod 2 Dx = Dx.
    pub fn tx2_inverted(&self, p: &FrameParams, l: usize, k: usize) -> bool {
        if l < p.n_p2 {
            k % 6 == 3
        } else if k == 0 || k == p.k_total - 1 {
            l % 2 == 1
        } else {
            k % (2 * self.dx) == self.dx
        }
    }

    /// Map of symbol `l` of the frame (0 = first P2 symbol).
    pub fn map(&self, p: &FrameParams, l: usize) -> &SymbolMap {
        if l < p.n_p2 {
            &self.p2
        } else if p.fc && l == p.symbols() - 1 {
            self.fc.as_ref().unwrap()
        } else {
            &self.data[l % self.dy]
        }
    }
}

fn p2_papr_map(fft: FftMode) -> &'static [u16] {
    match fft {
        FftMode::K1 => &P2_PAPR_MAP_1K,
        FftMode::K2 => &P2_PAPR_MAP_2K,
        FftMode::K4 => &P2_PAPR_MAP_4K,
        FftMode::K8 => &P2_PAPR_MAP_8K,
        FftMode::K16 => &P2_PAPR_MAP_16K,
        FftMode::K32 => &P2_PAPR_MAP_32K,
    }
}

fn tr_papr_map(fft: FftMode) -> &'static [u16] {
    match fft {
        FftMode::K1 => &TR_PAPR_MAP_1K,
        FftMode::K2 => &TR_PAPR_MAP_2K,
        FftMode::K4 => &TR_PAPR_MAP_4K,
        FftMode::K8 => &TR_PAPR_MAP_8K,
        FftMode::K16 => &TR_PAPR_MAP_16K,
        FftMode::K32 => &TR_PAPR_MAP_32K,
    }
}

/// Continual pilot groups (group number, carrier table) of a pilot pattern.
fn cp_groups(pp: PilotPattern) -> Vec<(usize, &'static [u16])> {
    use PilotPattern::*;
    match pp {
        PP1 => vec![(1, &PP1_CP1[..]), (2, &PP1_CP2[..]), (5, &PP1_CP5[..])],
        PP2 => vec![
            (1, &PP2_CP1[..]),
            (2, &PP2_CP2[..]),
            (3, &PP2_CP3[..]),
            (4, &PP2_CP4[..]),
            (5, &PP2_CP5[..]),
            (6, &PP2_CP6[..]),
        ],
        PP3 => vec![
            (1, &PP3_CP1[..]),
            (2, &PP3_CP2[..]),
            (3, &PP3_CP3[..]),
            (5, &PP3_CP5[..]),
        ],
        PP4 => vec![
            (1, &PP4_CP1[..]),
            (2, &PP4_CP2[..]),
            (3, &PP4_CP3[..]),
            (4, &PP4_CP4[..]),
            (5, &PP4_CP5[..]),
            (6, &PP4_CP6[..]),
        ],
        PP5 => vec![
            (1, &PP5_CP1[..]),
            (2, &PP5_CP2[..]),
            (3, &PP5_CP3[..]),
            (4, &PP5_CP4[..]),
            (5, &PP5_CP5[..]),
        ],
        PP6 => vec![(5, &PP6_CP5[..]), (6, &PP6_CP6[..])],
        PP7 => vec![
            (1, &PP7_CP1[..]),
            (2, &PP7_CP2[..]),
            (3, &PP7_CP3[..]),
            (4, &PP7_CP4[..]),
            (5, &PP7_CP5[..]),
            (6, &PP7_CP6[..]),
        ],
        PP8 => vec![(4, &PP8_CP4[..]), (5, &PP8_CP5[..]), (6, &PP8_CP6[..])],
    }
}

/// Additional continual pilots of the extended carrier mode.
fn cp_extended(fft: FftMode, pp: PilotPattern) -> &'static [u16] {
    use PilotPattern::*;
    match (fft, pp) {
        (FftMode::K8, PP2) => &PP2_8K,
        (FftMode::K8, PP3) => &PP3_8K,
        (FftMode::K8, PP4) => &PP4_8K,
        (FftMode::K8, PP7) => &PP7_8K,
        (FftMode::K8, PP8) => &PP8_8K,
        (FftMode::K16, PP1) => &PP1_16K,
        (FftMode::K16, PP2) => &PP2_16K,
        (FftMode::K16, PP3) => &PP3_16K,
        (FftMode::K16, PP4) => &PP4_16K,
        (FftMode::K16, PP5) => &PP5_16K,
        (FftMode::K16, PP6) => &PP6_16K,
        (FftMode::K16, PP7) => &PP7_16K,
        (FftMode::K16, PP8) => &PP8_16K,
        (FftMode::K32, PP2) => &PP2_32K,
        (FftMode::K32, PP4) => &PP4_32K,
        (FftMode::K32, PP6) => &PP6_32K,
        (FftMode::K32, PP7) => &PP7_32K,
        (FftMode::K32, PP8) => &PP8_32K,
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::*;

    /// The number of data carriers of every symbol type must match the cell counts of the standard.
    #[test]
    fn data_cell_counts() {
        for fft in [FftMode::K1, FftMode::K2, FftMode::K4, FftMode::K8, FftMode::K16, FftMode::K32] {
            for pp in [
                PilotPattern::PP1,
                PilotPattern::PP2,
                PilotPattern::PP3,
                PilotPattern::PP4,
                PilotPattern::PP5,
                PilotPattern::PP6,
                PilotPattern::PP7,
                PilotPattern::PP8,
            ] {
                for ext in [false, true] {
                    if !matches!(fft, FftMode::K8 | FftMode::K16 | FftMode::K32) && ext {
                        continue;
                    }
                    for papr in [Papr::None, Papr::Tr] {
                        let Some(p) = FrameParams::new(fft, false, ext, GuardInterval::G1_8, pp, papr, 10)
                        else {
                            continue;
                        };
                        let fp = FramePilots::new(&p);
                        assert_eq!(fp.p2.data.len(), p.c_p2, "P2 {fft:?} {pp:?} ext {ext}");
                        for (i, m) in fp.data.iter().enumerate() {
                            assert_eq!(m.data.len(), p.c_data, "data {fft:?} {pp:?} ext {ext} {papr:?} phase {i}");
                        }
                        if let Some(fc) = &fp.fc {
                            assert_eq!(fc.data.len(), p.n_fc, "FC {fft:?} {pp:?} ext {ext} {papr:?}");
                        }
                    }
                }
            }
        }
    }
}
