//! DVB-T2 system parameters (ETSI EN 302 755) for the 8 MHz channel raster.

/// Elementary period T for 8 MHz channels: 7/64 us, i.e. 64/7 MHz sample rate.
pub const T2_SAMPLE_RATE: f64 = 64.0e6 / 7.0;

/// Sample rate 1/T of the elementary period for a channel bandwidth in Hz
/// (EN 302 755, table 66): 1.7, 5, 6, 7, 8 or 10 MHz.
pub fn t2_sample_rate(bandwidth_hz: f64) -> Option<f64> {
    let mhz = (bandwidth_hz / 1e5).round() as u32;
    Some(match mhz {
        17 => 131.0e6 / 71.0,
        50 => 40.0e6 / 7.0,
        60 => 48.0e6 / 7.0,
        70 => 8.0e6,
        80 => T2_SAMPLE_RATE,
        100 => 80.0e6 / 7.0,
        _ => return None,
    })
}

/// P1 symbol: 1K FFT part A plus the frequency shifted C and B parts.
pub(crate) const P1_LEN: usize = 2048;
/// Number of L1-pre cells (BPSK) in the P2 symbol(s).
pub(crate) const L1_PRE_CELLS: usize = 1840;

/// Preamble type, from the P1 S1 field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preamble {
    /// T2-base SISO.
    T2Siso,
    /// T2-base MISO.
    T2Miso,
    /// Not T2 (FEF parts of other systems).
    NonT2,
    /// T2-Lite SISO.
    T2LiteSiso,
    /// T2-Lite MISO.
    T2LiteMiso,
}

/// Decoding effort: trades sensitivity near threshold against processing time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Effort {
    /// 20 LDPC iterations, 24 tap channel interpolation
    Low,
    /// 30 LDPC iterations
    Medium,
    /// 50 LDPC iterations, failed blocks decoded again with the updated carrier noise and by the
    /// 16 bit LDPC decoder
    #[default]
    High,
}

impl Effort {
    /// From its name: `low`, `medium`, `high`.
    pub fn parse(s: &str) -> Option<Effort> {
        match s {
            "low" => Some(Effort::Low),
            "medium" => Some(Effort::Medium),
            "high" => Some(Effort::High),
            _ => None,
        }
    }

    /// LDPC iteration limit.
    pub fn ldpc_iterations(self) -> usize {
        match self {
            Effort::Low => 20,
            Effort::Medium => 30,
            Effort::High => 50,
        }
    }

    /// Decode blocks that failed again (see [`FecConfig::retry`](crate::FecConfig::retry)).
    pub fn retry(self) -> bool {
        self == Effort::High
    }

    /// Taps on each side of the Wiener frequency interpolator (16: best over the captures,
    /// 24 was slightly worse near threshold).
    pub fn interp_half(self) -> usize {
        if self == Effort::Low { 12 } else { 16 }
    }
}

impl Preamble {
    /// MISO (two transmitters, Alamouti coded).
    pub fn is_miso(self) -> bool {
        matches!(self, Preamble::T2Miso | Preamble::T2LiteMiso)
    }
}

/// FFT size of the OFDM symbols.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FftMode {
    /// 1K
    K1,
    /// 2K
    K2,
    /// 4K
    K4,
    /// 8K
    K8,
    /// 16K
    K16,
    /// 32K
    K32,
}

impl FftMode {
    /// FFT size from the P1 S2 field 1 (S2 bits 1..3), the "T2GI" variants map to the same size.
    pub fn from_s2_field1(v: u8) -> FftMode {
        match v {
            0 => FftMode::K2,
            1 | 6 => FftMode::K8,
            2 => FftMode::K4,
            3 => FftMode::K1,
            4 => FftMode::K16,
            _ => FftMode::K32,
        }
    }

    /// FFT size (samples).
    pub fn size(self) -> usize {
        match self {
            FftMode::K1 => 1024,
            FftMode::K2 => 2048,
            FftMode::K4 => 4096,
            FftMode::K8 => 8192,
            FftMode::K16 => 16384,
            FftMode::K32 => 32768,
        }
    }

    /// Number of active carriers K_total and K_ext (carriers added on each side in extended mode).
    pub fn carriers(self, extended: bool) -> (usize, usize) {
        match (self, extended) {
            (FftMode::K1, _) => (853, 0),
            (FftMode::K2, _) => (1705, 0),
            (FftMode::K4, _) => (3409, 0),
            (FftMode::K8, false) => (6817, 0),
            (FftMode::K8, true) => (6913, 48),
            (FftMode::K16, false) => (13633, 0),
            (FftMode::K16, true) => (13921, 144),
            (FftMode::K32, false) => (27265, 0),
            (FftMode::K32, true) => (27841, 288),
        }
    }

    /// Number of P2 symbols and data cells per P2 symbol (SISO / MISO).
    pub fn p2(self, miso: bool) -> (usize, usize) {
        match (self, miso) {
            (FftMode::K1, false) => (16, 558),
            (FftMode::K2, false) => (8, 1118),
            (FftMode::K4, false) => (4, 2236),
            (FftMode::K8, false) => (2, 4472),
            (FftMode::K16, false) => (1, 8944),
            (FftMode::K32, false) => (1, 22432),
            (FftMode::K1, true) => (16, 546),
            (FftMode::K2, true) => (8, 1098),
            (FftMode::K4, true) => (4, 2198),
            (FftMode::K8, true) => (2, 4398),
            (FftMode::K16, true) => (1, 8814),
            (FftMode::K32, true) => (1, 17612),
        }
    }

    /// Modulus K_mod of the continual pilot tables and the highest CP group used (EN 302 755, 9.2.5.1).
    pub fn cp_mod_groups(self) -> (usize, usize) {
        match self {
            FftMode::K1 => (1632, 1),
            FftMode::K2 => (1632, 2),
            FftMode::K4 => (3264, 3),
            FftMode::K8 => (6528, 4),
            FftMode::K16 => (13056, 5),
            FftMode::K32 => (27264, 6),
        }
    }

    /// Number of carriers reserved for tone reservation PAPR reduction.
    pub fn tr_carriers(self) -> usize {
        match self {
            FftMode::K1 => 10,
            FftMode::K2 => 18,
            FftMode::K4 => 36,
            FftMode::K8 => 72,
            FftMode::K16 => 144,
            FftMode::K32 => 288,
        }
    }
}

/// Guard interval fraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GuardInterval {
    /// 1/32
    G1_32,
    /// 1/16
    G1_16,
    /// 1/8
    G1_8,
    /// 1/4
    G1_4,
    /// 1/128
    G1_128,
    /// 19/128
    G19_128,
    /// 19/256
    G19_256,
}

impl GuardInterval {
    /// From the L1-pre GUARD_INTERVAL field.
    pub fn from_l1(v: u32) -> Option<GuardInterval> {
        Some(match v {
            0 => GuardInterval::G1_32,
            1 => GuardInterval::G1_16,
            2 => GuardInterval::G1_8,
            3 => GuardInterval::G1_4,
            4 => GuardInterval::G1_128,
            5 => GuardInterval::G19_128,
            6 => GuardInterval::G19_256,
            _ => return None,
        })
    }

    /// Guard interval length (samples) for an FFT size.
    pub fn samples(self, fft_size: usize) -> usize {
        match self {
            GuardInterval::G1_32 => fft_size / 32,
            GuardInterval::G1_16 => fft_size / 16,
            GuardInterval::G1_8 => fft_size / 8,
            GuardInterval::G1_4 => fft_size / 4,
            GuardInterval::G1_128 => fft_size / 128,
            GuardInterval::G19_128 => fft_size / 128 * 19,
            GuardInterval::G19_256 => fft_size / 256 * 19,
        }
    }

    /// All guard intervals, shortest first.
    pub const ALL: [GuardInterval; 7] = [
        GuardInterval::G1_128,
        GuardInterval::G1_32,
        GuardInterval::G1_16,
        GuardInterval::G19_256,
        GuardInterval::G1_8,
        GuardInterval::G19_128,
        GuardInterval::G1_4,
    ];
}

/// Scattered pilot pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PilotPattern {
    /// PP1
    PP1,
    /// PP2
    PP2,
    /// PP3
    PP3,
    /// PP4
    PP4,
    /// PP5
    PP5,
    /// PP6
    PP6,
    /// PP7
    PP7,
    /// PP8
    PP8,
}

impl PilotPattern {
    /// From the L1-pre PILOT_PATTERN field.
    pub fn from_l1(v: u32) -> Option<PilotPattern> {
        use PilotPattern::*;
        [PP1, PP2, PP3, PP4, PP5, PP6, PP7, PP8].get(v as usize).copied()
    }

    /// Scattered pilot separation (Dx carriers, Dy symbols).
    pub fn dx_dy(self) -> (usize, usize) {
        match self {
            PilotPattern::PP1 => (3, 4),
            PilotPattern::PP2 => (6, 2),
            PilotPattern::PP3 => (6, 4),
            PilotPattern::PP4 => (12, 2),
            PilotPattern::PP5 => (12, 4),
            PilotPattern::PP6 => (24, 2),
            PilotPattern::PP7 => (24, 4),
            PilotPattern::PP8 => (6, 16),
        }
    }

    /// Scattered pilot amplitude.
    pub fn sp_amplitude(self) -> f32 {
        match self {
            PilotPattern::PP1 | PilotPattern::PP2 => 4.0 / 3.0,
            PilotPattern::PP3 | PilotPattern::PP4 => 7.0 / 4.0,
            _ => 7.0 / 3.0,
        }
    }
}

/// PAPR reduction technique.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Papr {
    /// None.
    None,
    /// Active constellation extension.
    Ace,
    /// Tone reservation.
    Tr,
    /// Both.
    AceTr,
}

impl Papr {
    /// From the L1-pre PAPR field.
    pub fn from_l1(v: u32) -> Papr {
        match v {
            1 => Papr::Ace,
            2 => Papr::Tr,
            3 => Papr::AceTr,
            _ => Papr::None,
        }
    }
    /// Tone reservation in use (reserved carriers).
    pub fn tr(self) -> bool {
        matches!(self, Papr::Tr | Papr::AceTr)
    }
}

/// OFDM structure of a T2 frame, as far as the demodulator needs it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FrameParams {
    /// FFT mode.
    pub fft: FftMode,
    /// FFT size (samples).
    pub fft_size: usize,
    /// MISO.
    pub miso: bool,
    /// Extended carrier mode.
    pub extended: bool,
    /// Active carriers.
    pub k_total: usize,
    /// Extra carriers on each side in the extended carrier mode.
    pub k_ext: usize,
    /// Guard interval.
    pub gi: GuardInterval,
    /// Guard interval length (samples).
    pub gi_len: usize,
    /// Scattered pilot pattern.
    pub pp: PilotPattern,
    /// PAPR reduction.
    pub papr: Papr,
    /// P2 symbols (N_P2).
    pub n_p2: usize,
    /// Data cells per P2 symbol (C_P2).
    pub c_p2: usize,
    /// Number of data symbols L_data (excluding P2, including the frame closing symbol).
    pub l_data: usize,
    /// Data cells per data symbol (C_data).
    pub c_data: usize,
    /// Frame closing symbol present.
    pub fc: bool,
    /// Data cells in the frame closing symbol (N_FC) and active cells (C_FC, when P2/FC unmodulated).
    pub n_fc: usize,
    /// Active cells of the frame closing symbol (C_FC).
    pub c_fc: usize,
}

impl FrameParams {
    /// Frame structure of a configuration; None when it does not exist (no data cells).
    pub fn new(
        fft: FftMode,
        miso: bool,
        extended: bool,
        gi: GuardInterval,
        pp: PilotPattern,
        papr: Papr,
        l_data: usize,
    ) -> Option<FrameParams> {
        let fft_size = fft.size();
        let (k_total, k_ext) = fft.carriers(extended);
        let (n_p2, c_p2) = fft.p2(miso);
        let (mut c_data, mut n_fc, mut c_fc) = data_cells(fft, pp, extended)?;
        if papr.tr() {
            let r = fft.tr_carriers();
            c_data -= r;
            if n_fc != 0 {
                n_fc -= r;
                c_fc -= r;
            }
        }
        // no frame closing symbol for these SISO combinations (EN 302 755, 8.3.1/table 60 note)
        if !miso
            && matches!(
                (gi, pp),
                (GuardInterval::G1_128, PilotPattern::PP7)
                    | (GuardInterval::G1_32, PilotPattern::PP4)
                    | (GuardInterval::G1_16, PilotPattern::PP2)
                    | (GuardInterval::G19_256, PilotPattern::PP2)
            )
        {
            n_fc = 0;
            c_fc = 0;
        }
        if c_data == 0 {
            return None;
        }
        Some(FrameParams {
            fft,
            fft_size,
            miso,
            extended,
            k_total,
            k_ext,
            gi,
            gi_len: gi.samples(fft_size),
            pp,
            papr,
            n_p2,
            c_p2,
            l_data,
            c_data,
            fc: n_fc != 0,
            n_fc,
            c_fc,
        })
    }

    /// OFDM symbol length with guard interval (samples).
    pub fn symbol_len(&self) -> usize {
        self.fft_size + self.gi_len
    }

    /// Number of OFDM symbols after P1 (P2 + data).
    pub fn symbols(&self) -> usize {
        self.n_p2 + self.l_data
    }

    /// Frame length in samples including P1.
    pub fn frame_len(&self) -> usize {
        P1_LEN + self.symbols() * self.symbol_len()
    }

    /// Index of the first active carrier in the FFT output (natural order, DC at fft_size/2).
    pub fn first_carrier(&self) -> usize {
        (self.fft_size - self.k_total) / 2 + 1
    }

    /// Data cells of symbol `l` of the frame (0 = first P2 symbol).
    pub fn cells_in_symbol(&self, l: usize) -> usize {
        if l < self.n_p2 {
            self.c_p2
        } else if self.fc && l == self.symbols() - 1 {
            self.n_fc
        } else {
            self.c_data
        }
    }

    /// Total number of data cells of the frame (P2 cells incl. L1 plus data symbols).
    pub fn frame_cells(&self) -> usize {
        (0..self.symbols()).map(|l| self.cells_in_symbol(l)).sum()
    }
}

/// C_data, N_FC, C_FC (EN 302 755, table 42) for normal / extended carrier mode, without TR.
fn data_cells(fft: FftMode, pp: PilotPattern, ext: bool) -> Option<(usize, usize, usize)> {
    use FftMode::*;
    use PilotPattern::*;
    let v = match (fft, pp, ext) {
        (K1, PP1, _) => (764, 568, 402),
        (K1, PP2, _) => (768, 710, 654),
        (K1, PP3, _) => (798, 710, 490),
        (K1, PP4, _) => (804, 780, 707),
        (K1, PP5, _) => (818, 780, 544),
        (K2, PP1, _) => (1522, 1136, 804),
        (K2, PP2, _) => (1532, 1420, 1309),
        (K2, PP3, _) => (1596, 1420, 980),
        (K2, PP4, _) => (1602, 1562, 1415),
        (K2, PP5, _) => (1632, 1562, 1088),
        (K2, PP7, _) => (1646, 1632, 1396),
        (K4, PP1, _) => (3084, 2272, 1609),
        (K4, PP2, _) => (3092, 2840, 2619),
        (K4, PP3, _) => (3228, 2840, 1961),
        (K4, PP4, _) => (3234, 3124, 2831),
        (K4, PP5, _) => (3298, 3124, 2177),
        (K4, PP7, _) => (3328, 3266, 2792),
        (K8, PP1, false) => (6208, 4544, 3218),
        (K8, PP2, false) => (6214, 5680, 5238),
        (K8, PP3, false) => (6494, 5680, 3922),
        (K8, PP4, false) => (6498, 6248, 5662),
        (K8, PP5, false) => (6634, 6248, 4354),
        (K8, PP7, false) => (6698, 6532, 5585),
        (K8, PP8, false) => (6698, 0, 0),
        (K8, PP1, true) => (6296, 4608, 3264),
        (K8, PP2, true) => (6298, 5760, 5312),
        (K8, PP3, true) => (6584, 5760, 3978),
        (K8, PP4, true) => (6588, 6336, 5742),
        (K8, PP5, true) => (6728, 6336, 4416),
        (K8, PP7, true) => (6788, 6624, 5664),
        (K8, PP8, true) => (6788, 0, 0),
        (K16, PP1, false) => (12418, 9088, 6437),
        (K16, PP2, false) => (12436, 11360, 10476),
        (K16, PP3, false) => (12988, 11360, 7845),
        (K16, PP4, false) => (13002, 12496, 11324),
        (K16, PP5, false) => (13272, 12496, 8709),
        (K16, PP6, false) => (13288, 13064, 11801),
        (K16, PP7, false) => (13416, 13064, 11170),
        (K16, PP8, false) => (13406, 0, 0),
        (K16, PP1, true) => (12678, 9280, 6573),
        (K16, PP2, true) => (12698, 11600, 10697),
        (K16, PP3, true) => (13262, 11600, 8011),
        (K16, PP4, true) => (13276, 12760, 11563),
        (K16, PP5, true) => (13552, 12760, 8893),
        (K16, PP6, true) => (13568, 13340, 12051),
        (K16, PP7, true) => (13698, 13340, 11406),
        (K16, PP8, true) => (13688, 0, 0),
        (K32, PP2, false) => (24886, 22720, 20952),
        (K32, PP4, false) => (26022, 24992, 22649),
        (K32, PP6, false) => (26592, 26128, 23603),
        (K32, PP7, false) => (26836, 0, 0),
        (K32, PP8, false) => (26812, 0, 0),
        (K32, PP2, true) => (25412, 23200, 21395),
        (K32, PP4, true) => (26572, 25520, 23127),
        (K32, PP6, true) => (27152, 26680, 24102),
        (K32, PP7, true) => (27404, 0, 0),
        (K32, PP8, true) => (27376, 0, 0),
        _ => return None,
    };
    Some(v)
}

/// Constellation of a PLP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constellation {
    /// QPSK
    Qpsk,
    /// 16QAM
    Qam16,
    /// 64QAM
    Qam64,
    /// 256QAM
    Qam256,
}

impl Constellation {
    /// From the L1-post PLP_MOD field.
    pub fn from_l1(v: u32) -> Option<Constellation> {
        [Constellation::Qpsk, Constellation::Qam16, Constellation::Qam64, Constellation::Qam256]
            .get(v as usize)
            .copied()
    }
    /// Bits per cell.
    pub fn bits(self) -> usize {
        match self {
            Constellation::Qpsk => 2,
            Constellation::Qam16 => 4,
            Constellation::Qam64 => 6,
            Constellation::Qam256 => 8,
        }
    }
    /// Rotation angle of the rotated constellation (radians).
    pub fn rotation(self) -> f32 {
        let deg: f32 = match self {
            Constellation::Qpsk => 29.0,
            Constellation::Qam16 => 16.8,
            Constellation::Qam64 => 8.6,
            Constellation::Qam256 => 3.576_334_5,
        };
        deg.to_radians()
    }
    /// Normalisation factor of the square constellation (1/sqrt(2), 1/sqrt(10), ...).
    pub fn norm(self) -> f32 {
        match self {
            Constellation::Qpsk => (0.5f32).sqrt(),
            Constellation::Qam16 => (0.1f32).sqrt(),
            Constellation::Qam64 => (1.0f32 / 42.0).sqrt(),
            Constellation::Qam256 => (1.0f32 / 170.0).sqrt(),
        }
    }
}

/// LDPC code rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CodeRate {
    /// 1/2
    R1_2,
    /// 3/5
    R3_5,
    /// 2/3
    R2_3,
    /// 3/4
    R3_4,
    /// 4/5
    R4_5,
    /// 5/6
    R5_6,
    /// T2-Lite rates (FEC 16K only)
    R1_3,
    /// 2/5 (T2-Lite)
    R2_5,
}

impl CodeRate {
    /// From the L1-post PLP_COD field.
    pub fn from_l1(v: u32) -> Option<CodeRate> {
        use CodeRate::*;
        [R1_2, R3_5, R2_3, R3_4, R4_5, R5_6, R1_3, R2_5].get(v as usize).copied()
    }
}

/// LDPC codeword length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FecType {
    /// 16K (16200 bits).
    Short,
    /// 64K (64800 bits).
    Normal,
}

impl FecType {
    /// Codeword length (bits).
    pub fn n_ldpc(self) -> usize {
        match self {
            FecType::Short => 16200,
            FecType::Normal => 64800,
        }
    }
}
