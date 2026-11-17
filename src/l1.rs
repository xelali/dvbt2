//! L1 signalling (EN 302 755, 7.2): L1-pre and L1-post fields, their FEC (shortened BCH +
//! punctured 16K LDPC, 7.3.1) and bit (de)interleaving/mapping of the L1-post (7.3.3).

use num_complex::Complex32;

use crate::bch::{Bch, BchResult};
use crate::ldpc::{self, CheckRule, LdpcCode};
use crate::params::{CodeRate, FecType};

pub(crate) fn crc32(bits: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in bits {
        let fb = (b as u32 & 1) ^ (crc >> 31);
        crc <<= 1;
        if fb != 0 {
            crc ^= 0x04c1_1db7;
        }
    }
    crc
}

/// MSB first bit field reader over unpacked bits.
pub(crate) struct BitReader<'a> {
    bits: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(bits: &'a [u8]) -> Self {
        BitReader { bits, pos: 0 }
    }
    pub fn read(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bits.get(self.pos).copied().unwrap_or(0) as u32;
            self.pos += 1;
        }
        v
    }
    pub fn skip(&mut self, n: usize) {
        self.pos += n;
    }
    #[allow(dead_code)]
    pub fn pos(&self) -> usize {
        self.pos
    }
}

/// L1-pre signalling (EN 302 755, 7.2.2): raw field values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct L1Pre {
    /// TYPE: stream types carried (0 TS, 1 GS, 2 both).
    pub typ: u32,
    /// BWT_EXT: extended carrier mode.
    pub bwt_ext: u32,
    /// S1 of the P1 symbol.
    pub s1: u32,
    /// S2 of the P1 symbol.
    pub s2: u32,
    /// L1_REPETITION_FLAG: the dynamic L1-post of the next frame is repeated in this one.
    pub repetition: u32,
    /// GUARD_INTERVAL (see [`GuardInterval::from_l1`](crate::params::GuardInterval::from_l1)).
    pub guard_interval: u32,
    /// PAPR: reduction technique (see [`Papr::from_l1`](crate::params::Papr::from_l1)).
    pub papr: u32,
    /// L1_MOD: L1-post constellation (0 BPSK, 1 QPSK, 2 16QAM, 3 64QAM).
    pub post_mod: u32,
    /// L1_COD: L1-post code rate (0: 1/2).
    pub post_cod: u32,
    /// L1_FEC_TYPE: L1-post FEC (0: 16K LDPC).
    pub post_fec_type: u32,
    /// L1_POST_SIZE: L1-post size in OFDM cells.
    pub post_size: u32,
    /// L1_POST_INFO_SIZE: L1-post information bits (without CRC and padding).
    pub post_info_size: u32,
    /// PILOT_PATTERN (see [`PilotPattern::from_l1`](crate::params::PilotPattern::from_l1)).
    pub pilot_pattern: u32,
    /// TX_ID_AVAILABILITY.
    pub tx_id_availability: u32,
    /// CELL_ID.
    pub cell_id: u32,
    /// NETWORK_ID.
    pub network_id: u32,
    /// T2_SYSTEM_ID.
    pub t2_system_id: u32,
    /// NUM_T2_FRAMES: T2 frames per super-frame.
    pub num_t2_frames: u32,
    /// NUM_DATA_SYMBOLS: data symbols per T2 frame (L_data).
    pub num_data_symbols: u32,
    /// REGEN_FLAG: regenerations of the signal.
    pub regen_flag: u32,
    /// L1_POST_EXTENSION: L1-post extension field present.
    pub post_extension: u32,
    /// NUM_RF: RF channels (TFS).
    pub num_rf: u32,
    /// CURRENT_RF_IDX.
    pub current_rf_idx: u32,
    /// T2_VERSION: version of the standard.
    pub t2_version: u32,
    /// L1_POST_SCRAMBLED (version 1.3.1 on).
    pub post_scrambled: u32,
    /// T2_BASE_LITE: T2-base signal also carries T2-Lite (version 1.3.1 on).
    pub t2_base_lite: u32,
}

impl L1Pre {
    /// Parses the 200 L1-pre bits (one bit per byte, CRC included).
    pub fn parse(bits: &[u8]) -> L1Pre {
        let mut r = BitReader::new(bits);
        L1Pre {
            typ: r.read(8),
            bwt_ext: r.read(1),
            s1: r.read(3),
            s2: r.read(4),
            repetition: r.read(1),
            guard_interval: r.read(3),
            papr: r.read(4),
            post_mod: r.read(4),
            post_cod: r.read(2),
            post_fec_type: r.read(2),
            post_size: r.read(18),
            post_info_size: r.read(18),
            pilot_pattern: r.read(4),
            tx_id_availability: r.read(8),
            cell_id: r.read(16),
            network_id: r.read(16),
            t2_system_id: r.read(16),
            num_t2_frames: r.read(8),
            num_data_symbols: r.read(12),
            regen_flag: r.read(3),
            post_extension: r.read(1),
            num_rf: r.read(3),
            current_rf_idx: r.read(3),
            t2_version: r.read(4),
            post_scrambled: r.read(1),
            t2_base_lite: r.read(1),
        }
    }
}

/// Configurable L1-post fields of a PLP (EN 302 755, 7.2.3.1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlpConfig {
    /// PLP_ID.
    pub id: u32,
    /// PLP_TYPE: 0 common, 1 data type 1, 2 data type 2 (sub-sliced).
    pub typ: u32,
    /// PLP_PAYLOAD_TYPE: 0 GFPS, 1 GCS, 2 GSE, 3 TS.
    pub payload_type: u32,
    /// FF_FLAG: TFS fixed frequency.
    pub ff_flag: u32,
    /// FIRST_RF_IDX.
    pub first_rf_idx: u32,
    /// FIRST_FRAME_IDX: first frame of the super-frame carrying the PLP.
    pub first_frame_idx: u32,
    /// PLP_GROUP_ID.
    pub group_id: u32,
    /// PLP_COD: code rate (see [`CodeRate::from_l1`](crate::params::CodeRate::from_l1)).
    pub cod: u32,
    /// PLP_MOD: constellation (see [`Constellation::from_l1`](crate::params::Constellation::from_l1)).
    pub modulation: u32,
    /// PLP_ROTATION: rotated constellation.
    pub rotation: u32,
    /// PLP_FEC_TYPE: 0 16K LDPC, 1 64K LDPC.
    pub fec_type: u32,
    /// PLP_NUM_BLOCKS_MAX: largest number of FEC blocks per interleaving frame.
    pub num_blocks_max: u32,
    /// FRAME_INTERVAL: T2 frames between the frames carrying the PLP.
    pub frame_interval: u32,
    /// TIME_IL_LENGTH: TI blocks per interleaving frame, or T2 frames per one (see `time_il_type`).
    pub time_il_length: u32,
    /// TIME_IL_TYPE: 0 one interleaving frame per T2 frame, 1 spread over several.
    pub time_il_type: u32,
    /// IN-BAND_A_FLAG.
    pub in_band_a: u32,
    /// IN-BAND_B_FLAG (version 1.2.1 on).
    pub in_band_b: u32,
    /// PLP_MODE: 1 normal, 2 high efficiency (version 1.2.1 on; 0 not specified).
    pub mode: u32,
    /// STATIC_FLAG (version 1.2.1 on).
    pub static_flag: u32,
    /// STATIC_PADDING_FLAG (version 1.2.1 on).
    pub static_padding: u32,
}

/// Dynamic L1-post fields of a PLP (EN 302 755, 7.2.3.2).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlpDynamic {
    /// PLP_ID.
    pub id: u32,
    /// PLP_START: first data cell of the PLP in the frame.
    pub start: u32,
    /// PLP_NUM_BLOCKS: FEC blocks of the current interleaving frame.
    pub num_blocks: u32,
}

/// Dynamic L1-post signalling of a frame (EN 302 755, 7.2.3.2).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct L1Dynamic {
    /// FRAME_IDX: index of the frame in the super-frame.
    pub frame_idx: u32,
    /// SUB_SLICE_INTERVAL: cells between sub-slices of a type 2 PLP.
    pub sub_slice_interval: u32,
    /// TYPE_2_START: first cell of the type 2 PLPs.
    pub type2_start: u32,
    /// L1_CHANGE_COUNTER: super-frames until the configuration changes.
    pub change_counter: u32,
    /// START_RF_IDX.
    pub start_rf_idx: u32,
    /// The PLPs.
    pub plps: Vec<PlpDynamic>,
}

/// L1-post signalling (EN 302 755, 7.2.3).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct L1Post {
    /// SUB_SLICES_PER_FRAME.
    pub sub_slices_per_frame: u32,
    /// NUM_AUX: auxiliary streams.
    pub num_aux: u32,
    /// AUX_CONFIG_RFU.
    pub aux_config_rfu: u32,
    /// (RF_IDX, FREQUENCY) of the RF channels.
    pub rf: Vec<(u32, u32)>,
    /// (FEF_TYPE, FEF_LENGTH, FEF_INTERVAL) when the signal has FEF parts.
    pub fef: Option<(u32, u32, u32)>,
    /// Configuration of the PLPs.
    pub plps: Vec<PlpConfig>,
    /// FEF_LENGTH_MSB (version 1.3.1 on): upper bits of the FEF length.
    pub fef_length_msb: u32,
    /// Dynamic signalling of this frame.
    pub dynamic: L1Dynamic,
    /// Dynamic signalling of the next frame (L1 repetition).
    pub dynamic_next: Option<L1Dynamic>,
}

impl L1Post {
    /// Parses the L1-post information bits (one bit per byte) of a frame with L1-pre `pre`.
    pub fn parse(bits: &[u8], pre: &L1Pre) -> L1Post {
        let mut r = BitReader::new(bits);
        let sub_slices_per_frame = r.read(15);
        let num_plp = r.read(8);
        let num_aux = r.read(4);
        let aux_config_rfu = r.read(8);
        let rf = (0..pre.num_rf).map(|_| (r.read(3), r.read(32))).collect();
        let fef = if pre.s2 & 1 != 0 { Some((r.read(4), r.read(22), r.read(8))) } else { None };
        let plps = (0..num_plp)
            .map(|_| {
                
                PlpConfig {
                    id: r.read(8),
                    typ: r.read(3),
                    payload_type: r.read(5),
                    ff_flag: r.read(1),
                    first_rf_idx: r.read(3),
                    first_frame_idx: r.read(8),
                    group_id: r.read(8),
                    cod: r.read(3),
                    modulation: r.read(3),
                    rotation: r.read(1),
                    fec_type: r.read(2),
                    num_blocks_max: r.read(10),
                    frame_interval: r.read(8),
                    time_il_length: r.read(8),
                    time_il_type: r.read(1),
                    in_band_a: r.read(1),
                    in_band_b: r.read(1),
                    mode: {
                        r.skip(11);
                        r.read(2)
                    },
                    static_flag: r.read(1),
                    static_padding: r.read(1),
                }
            })
            .collect::<Vec<_>>();
        // reserved before version 1.3.1 (T2_VERSION 2)
        let fef_length_msb = if pre.t2_version >= 2 { r.read(2) } else { r.skip(2); 0 };
        r.skip(30);
        r.skip(32 * num_aux as usize);
        let dynamic = Self::parse_dynamic(&mut r, num_plp, num_aux);
        let dynamic_next = if pre.repetition != 0 { Some(Self::parse_dynamic(&mut r, num_plp, num_aux)) } else { None };
        L1Post {
            sub_slices_per_frame,
            num_aux,
            aux_config_rfu,
            rf,
            fef,
            plps,
            fef_length_msb,
            dynamic,
            dynamic_next,
        }
    }

    fn parse_dynamic(r: &mut BitReader, num_plp: u32, num_aux: u32) -> L1Dynamic {
        let frame_idx = r.read(8);
        let sub_slice_interval = r.read(22);
        let type2_start = r.read(22);
        let change_counter = r.read(8);
        let start_rf_idx = r.read(3);
        r.skip(8);
        let plps = (0..num_plp)
            .map(|_| {
                let d = PlpDynamic { id: r.read(8), start: r.read(22), num_blocks: r.read(10) };
                r.skip(8);
                d
            })
            .collect();
        r.skip(8);
        r.skip(48 * num_aux as usize);
        L1Dynamic { frame_idx, sub_slice_interval, type2_start, change_counter, start_rf_idx, plps }
    }
}

/// L1 FEC: shortened BCH(K_bch + 168) and punctured 16K LDPC (EN 302 755, 7.3.1).
pub(crate) struct L1Fec {
    code: LdpcCode,
    bch: Bch,
    k_bch: usize,
    q: usize,
    padding: &'static [usize],
    puncture: &'static [usize],
    /// Scratch space of the LDPC decoder.
    msg: std::sync::Mutex<Vec<f32>>,
}

/// L1-pre shortening order. K_sig is always 200 (<= 360), so only the last entry matters:
/// all information bits sit at the start of BCH group 0 (verified against the BCH parity of
/// received frames).
const PRE_PADDING: [usize; 9] = [1, 5, 2, 8, 6, 4, 7, 3, 0];
/// L1-pre puncturing order of the 36 parity groups (the 4 unpunctured groups 1, 6, 30, 15 and
/// the partial group 23 were verified against received frames).
const PRE_PUNCTURE: [usize; 36] =
    [27, 13, 29, 32, 5, 0, 11, 21, 33, 20, 25, 28, 18, 35, 8, 3, 9, 31, 22, 24, 7, 14, 17, 4, 2, 26, 16, 34, 19, 10, 12, 23, 1, 6, 30, 15];
const POST_PADDING_BQPSK: [usize; 20] = [18, 17, 16, 15, 14, 13, 12, 11, 4, 10, 9, 8, 3, 2, 7, 6, 5, 1, 19, 0];
const POST_PADDING_16QAM: [usize; 20] = [18, 17, 16, 15, 14, 13, 12, 11, 4, 10, 9, 8, 7, 3, 2, 1, 6, 5, 19, 0];
const POST_PADDING_64QAM: [usize; 20] = [18, 17, 16, 4, 15, 14, 13, 12, 3, 11, 10, 9, 2, 8, 7, 1, 6, 5, 19, 0];
const POST_PUNCTURE_BQPSK: [usize; 25] =
    [6, 4, 18, 9, 13, 8, 15, 20, 5, 17, 2, 24, 10, 22, 12, 3, 16, 23, 1, 14, 0, 21, 19, 7, 11];
const POST_PUNCTURE_16QAM: [usize; 25] =
    [6, 4, 13, 9, 18, 8, 15, 20, 5, 17, 2, 22, 24, 7, 12, 1, 16, 23, 14, 0, 21, 10, 19, 11, 3];
const POST_PUNCTURE_64QAM: [usize; 25] =
    [6, 15, 13, 10, 3, 17, 21, 8, 5, 19, 2, 23, 16, 24, 7, 18, 1, 12, 20, 0, 4, 14, 9, 11, 22];

/// Layout of one shortened/punctured L1 codeword.
struct Layout {
    /// Padded (known zero) information bit positions of the K_bch part.
    pad: Vec<bool>,
    /// Punctured parity bits (natural parity index).
    punct: Vec<bool>,
}

impl L1Fec {
    pub fn l1_pre() -> L1Fec {
        let code = LdpcCode::new(&crate::tables::ldpc_tables::SHORT_C1_4);
        L1Fec::with(code, 3072, &PRE_PADDING, &PRE_PUNCTURE)
    }

    /// L1-post FEC for the L1-post constellation (0 BPSK, 1 QPSK, 2 16QAM, 3 64QAM).
    pub fn l1_post(post_mod: u32) -> L1Fec {
        let code = LdpcCode::new(ldpc::table(FecType::Short, CodeRate::R1_2).unwrap());
        let (pad, punc): (&'static [usize], &'static [usize]) = match post_mod {
            2 => (&POST_PADDING_16QAM, &POST_PUNCTURE_16QAM),
            3 => (&POST_PADDING_64QAM, &POST_PUNCTURE_64QAM),
            _ => (&POST_PADDING_BQPSK, &POST_PUNCTURE_BQPSK),
        };
        L1Fec::with(code, 7032, pad, punc)
    }

    fn with(code: LdpcCode, k_bch: usize, padding: &'static [usize], puncture: &'static [usize]) -> L1Fec {
        let q = (code.n - code.k) / 360;
        L1Fec { code, bch: Bch::new(false, 12), k_bch, q, padding, puncture, msg: std::sync::Mutex::new(Vec::new()) }
    }

    fn n_groups(&self) -> usize {
        self.k_bch.div_ceil(360)
    }

    fn layout(&self, k_sig: usize, n_punc: usize) -> Layout {
        let ng = self.n_groups();
        let group_size = |g: usize| if g == ng - 1 { self.k_bch - 360 * (ng - 1) } else { 360 };
        let mut pad = vec![false; self.k_bch];
        let n_pad = self.k_bch - k_sig;
        // K_sig <= 360: all information bits in the last group of the shortening order
        let (m, rest) = if k_sig <= 360 { (ng - 1, 360 - k_sig) } else { (n_pad / 360, n_pad % 360) };
        for &g in &self.padding[..m] {
            for b in 0..group_size(g) {
                pad[g * 360 + b] = true;
            }
        }
        if rest > 0 {
            let g = self.padding[m];
            let size = group_size(g);
            for b in size - rest..size {
                pad[g * 360 + b] = true;
            }
        }
        let n_par = self.code.n - self.code.k;
        let mut punct = vec![false; n_par];
        let full = n_punc / 360;
        for &g in &self.puncture[..full] {
            for s in 0..360 {
                punct[g + self.q * s] = true;
            }
        }
        if full < self.q {
            for s in 0..n_punc - 360 * full {
                punct[self.puncture[full] + self.q * s] = true;
            }
        }
        Layout { pad, punct }
    }

    /// Number of transmitted bits for `k_sig` information bits and `n_punc` punctured bits.
    #[allow(dead_code)] // the encoder: tests
    pub fn n_tx(&self, k_sig: usize, n_punc: usize) -> usize {
        k_sig + self.bch.parity + (self.code.n - self.code.k) - n_punc
    }

    /// Encodes `info` (k_sig bits) into the transmitted bit sequence.
    #[allow(dead_code)] // tests
    pub fn encode(&self, info: &[u8], n_punc: usize) -> Vec<u8> {
        let lay = self.layout(info.len(), n_punc);
        let mut cw = vec![0u8; self.code.n];
        let mut it = info.iter();
        for (i, &p) in lay.pad.iter().enumerate() {
            if !p {
                cw[i] = *it.next().unwrap();
            }
        }
        let packed = pack(&cw[..self.k_bch]);
        let par = self.bch.encode(&packed);
        let par_bits = unpack(&par);
        cw[self.k_bch..self.k_bch + self.bch.parity].copy_from_slice(&par_bits);
        self.code.encode(&mut cw);
        let mut out = info.to_vec();
        out.extend_from_slice(&par_bits);
        for (i, &p) in lay.punct.iter().enumerate() {
            if !p {
                out.push(cw[self.code.k + i]);
            }
        }
        out
    }

    /// Decodes transmitted-order LLRs (positive = 0) into `k_sig` information bits.
    pub fn decode(&self, llr_tx: &[f32], k_sig: usize) -> Option<Vec<u8>> {
        let n_par = self.code.n - self.code.k;
        let n_punc = (k_sig + self.bch.parity + n_par).checked_sub(llr_tx.len())?;
        if n_punc > n_par {
            return None;
        }
        let lay = self.layout(k_sig, n_punc);
        let mut llr = vec![0.0f32; self.code.n];
        // large LLRs (high SNR) saturate the tanh rule of the sum-product decoder
        let clipped: Vec<f32> = llr_tx.iter().map(|l| l.clamp(-15.0, 15.0)).collect();
        let mut src = clipped.iter();
        let mut info_pos = Vec::with_capacity(k_sig);
        for (i, &p) in lay.pad.iter().enumerate() {
            if p {
                llr[i] = 30.0;
            } else {
                info_pos.push(i);
                llr[i] = *src.next()?;
            }
        }
        for l in llr[self.k_bch..self.code.k].iter_mut() {
            *l = *src.next()?;
        }
        for (i, &p) in lay.punct.iter().enumerate() {
            llr[self.code.k + i] = if p { 0.0 } else { *src.next()? };
        }
        let mut msg = self.msg.lock().unwrap();
        self.code.decode(&mut llr, &mut msg, 50, CheckRule::SumProduct)?;
        let hard: Vec<u8> = llr[..self.code.k].iter().map(|&l| (l < 0.0) as u8).collect();
        let mut packed = pack(&hard);
        if self.bch.decode(&mut packed) == BchResult::Failed {
            return None;
        }
        let bits = unpack(&packed);
        Some(info_pos.iter().map(|&i| bits[i]).collect())
    }
}

pub(crate) fn pack(bits: &[u8]) -> Vec<u8> {
    bits.chunks(8).map(|c| c.iter().enumerate().fold(0u8, |a, (i, &b)| a | ((b & 1) << (7 - i)))).collect()
}

pub(crate) fn unpack(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().flat_map(|&b| (0..8).map(move |i| (b >> (7 - i)) & 1)).collect()
}

/// Max-log LLRs of the bits of a Gray mapped square QAM cell (DVB-T2 bit order: even bits on
/// the real axis, odd bits on the imaginary axis, MSB first). `bits` per cell, cell values in
/// units of the normalised constellation, `w` = 1/(noise variance) of the cell.
pub(crate) fn qam_llr(cell: Complex32, bits: usize, w: f32, out: &mut Vec<f32>) {
    if bits == 1 {
        out.push(4.0 * cell.re * w);
        return;
    }
    let per_axis = bits / 2;
    let levels = 1usize << per_axis;
    let norm = match bits {
        2 => (0.5f32).sqrt(),
        4 => (0.1f32).sqrt(),
        6 => (1.0f32 / 42.0).sqrt(),
        _ => (1.0f32 / 170.0).sqrt(),
    };
    let mut axis = [[0.0f32; 4]; 2];
    for (a, y) in [cell.re, cell.im].into_iter().enumerate() {
        let y = y / norm;
        let w = w * norm * norm;
        for b in 0..per_axis {
            let mut d0 = f32::MAX;
            let mut d1 = f32::MAX;
            for l in 0..levels {
                let x = 2.0 * l as f32 - (levels as f32 - 1.0);
                let bit = gray_axis_bit(x, per_axis, b);
                let d = (y - x) * (y - x);
                if bit {
                    d1 = d1.min(d);
                } else {
                    d0 = d0.min(d);
                }
            }
            axis[a][b] = (d1 - d0) * w;
        }
    }
    for b in 0..per_axis {
        out.push(axis[0][b]);
        out.push(axis[1][b]);
    }
}

/// Bit `b` (0 = MSB) of the Gray label of PAM level `x` (odd integer) on one axis:
/// b = 0 is the sign (x > 0 -> 0), then |x| against 2^(per_axis-1), recursively.
pub(crate) fn gray_axis_bit(x: f32, per_axis: usize, b: usize) -> bool {
    if b == 0 {
        return x < 0.0;
    }
    let mut u = x.abs();
    let mut t = (1 << (per_axis - 1)) as f32;
    for i in 1..per_axis {
        if i == b {
            return u < t;
        }
        u = (u - t).abs();
        t /= 2.0;
    }
    unreachable!()
}

/// Decodes the L1-pre and L1-post signalling from equalised P2 cells.
pub(crate) struct L1Decoder {
    pre: L1Fec,
    post: std::collections::HashMap<u32, L1Fec>,
}

impl Default for L1Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl L1Decoder {
    pub fn new() -> L1Decoder {
        L1Decoder { pre: L1Fec::l1_pre(), post: std::collections::HashMap::new() }
    }

    /// L1-pre from its 1840 BPSK LLRs.
    pub fn pre(&self, llr: &[f32]) -> Option<L1Pre> {
        let bits = self.pre.decode(llr, 200)?;
        if crc32(&bits[..168]) != bits_to_u32(&bits[168..200]) {
            return None;
        }
        Some(L1Pre::parse(&bits))
    }

    /// L1-post from its cells (equalised cell, |H|^2) and the noise variance.
    pub fn post(&mut self, pre: &L1Pre, cells: &[(Complex32, f32)], noise: f32) -> Option<L1Post> {
        let eta = match pre.post_mod {
            0 => 1,
            1 => 2,
            2 => 4,
            3 => 6,
            _ => return None,
        };
        let mut llr_cells = Vec::with_capacity(cells.len() * eta);
        for &(c, s) in cells {
            qam_llr(c, eta, s / noise, &mut llr_cells);
        }
        // several FEC blocks for a long L1-post (7.3.1.2): the signalling, its CRC and padding
        // split evenly
        let info = pre.post_info_size as usize;
        let k_ex_pad = info + 32;
        let n_blocks = k_ex_pad.div_ceil(7032);
        let k_sig = k_ex_pad.div_ceil(n_blocks);
        if llr_cells.is_empty() || !llr_cells.len().is_multiple_of(n_blocks) {
            return None;
        }
        let n_post = llr_cells.len() / n_blocks;
        // 16/64QAM bit interleaver: whole rows of 8 / 12 columns
        if (pre.post_mod == 2 && !n_post.is_multiple_of(8)) || (pre.post_mod == 3 && !n_post.is_multiple_of(12)) {
            return None;
        }
        let fec = self.post.entry(pre.post_mod).or_insert_with(|| L1Fec::l1_post(pre.post_mod));
        let mut bits = Vec::with_capacity(k_sig * n_blocks);
        for blk in llr_cells.chunks(n_post) {
            // bit interleaving of 16/64QAM (7.3.3): demultiplexing and a column/row interleaver
            let llr: Vec<f32> = match pre.post_mod {
                2 | 3 => {
                    let (cols, mux): (usize, Vec<usize>) = if pre.post_mod == 2 {
                        (8, crate::tables::pilot_tables::MUX16.iter().map(|&v| v as usize).collect())
                    } else {
                        (12, crate::tables::pilot_tables::MUX64.iter().map(|&v| v as usize).collect())
                    };
                    let rows = n_post / cols;
                    let mut inter = vec![0.0f32; n_post];
                    for (i, &v) in blk.iter().enumerate() {
                        inter[i / cols * cols + mux[i % cols]] = v;
                    }
                    let mut out = vec![0.0f32; n_post];
                    for (i, &v) in inter.iter().enumerate() {
                        out[(i % cols) * rows + i / cols] = v;
                    }
                    out
                }
                _ => blk.to_vec(),
            };
            let mut b = fec.decode(&llr, k_sig)?;
            if pre.t2_version > 1 && pre.post_scrambled != 0 {
                // L1-post scrambling (version 1.3.1): BB scrambler sequence over the
                // information bits of every block
                let mut sr: u32 = 0x4a80;
                for v in b.iter_mut() {
                    let x = (sr ^ (sr >> 1)) & 1;
                    sr >>= 1;
                    if x != 0 {
                        sr |= 0x4000;
                    }
                    *v ^= x as u8;
                }
            }
            bits.extend(b);
        }
        if crc32(&bits[..info]) != bits_to_u32(&bits[info..info + 32]) {
            return None;
        }
        Some(L1Post::parse(&bits[..info], pre))
    }
}

fn bits_to_u32(b: &[u8]) -> u32 {
    b.iter().fold(0u32, |a, &v| (a << 1) | v as u32)
}
