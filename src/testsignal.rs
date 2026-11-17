//! A DVB-T2 test signal: a single PLP transport stream modulated per EN 302 755 (T2-base,
//! SISO, one PLP of type 1), sent through a channel (echo, noise, frequency and sample clock
//! offsets, sample rate). For tests and demonstrations that need a signal without a
//! recording; the decoder is verified against the DVB V&V reference streams, this generator
//! against the decoder.
//!
//! The transmitter reuses the receiver's tables (pilots, interleavers, codes), so it does not
//! check them; it checks everything that processes a signal.

use num_complex::Complex32;
use rustfft::FftPlanner;
use std::f64::consts::PI;

use crate::bbframe::{bb_scrambler, crc8};
use crate::bch::Bch;
use crate::demap::{n_parity, BitDeinterleaver, Demapper};
use crate::freq_deint::FreqDeinterleaver;
use crate::l1::{crc32, L1Fec};
use crate::ldpc::{self, LdpcCode};
use crate::ldpc_qc::QcLdpc;
use crate::params::*;
use crate::pilots::{pn_chip, CarrierKind, FramePilots};
use crate::plp::cell_permutations;
use crate::tables::p1_tables::{P1_ACTIVE_CARRIERS, S1_PATTERNS, S2_PATTERNS};

/// Transmission and channel of a test signal.
#[derive(Clone, Debug)]
pub struct TestSignal {
    /// FFT mode, guard interval and pilot pattern (a combination without frame closing
    /// symbol).
    pub fft: FftMode,
    pub gi: GuardInterval,
    pub pp: PilotPattern,
    /// Data symbols per T2 frame.
    pub l_data: usize,
    pub constellation: Constellation,
    pub rotation: bool,
    pub fec: FecType,
    pub rate: CodeRate,
    /// FEC blocks per T2 frame.
    pub blocks: usize,
    /// T2 frames.
    pub frames: usize,
    /// Channel bandwidth (Hz).
    pub bandwidth_hz: f64,
    /// Output sample rate (Hz).
    pub fs_out: f64,
    /// RF frequency (Hz): the sample clock error is the frequency error relative to it, as
    /// with a receiver whose LO and sample clock share a reference (`sco_ppm` None).
    pub rf_hz: f64,
    /// Frequency offset (Hz).
    pub cfo_hz: f64,
    /// Sample clock offset (ppm); None: -cfo / rf.
    pub sco_ppm: Option<f64>,
    /// Echo (delay in seconds, complex gain).
    pub echo: Option<(f64, Complex32)>,
    /// Signal to noise ratio (dB, in the signal bandwidth); None: no noise.
    pub snr_db: Option<f64>,
    pub seed: u64,
}

impl Default for TestSignal {
    /// 8K, GI 1/32, PP4, 16QAM 3/5 rotated, 64K LDPC, 2 FEC blocks per frame, 6 frames, at
    /// 10 MS/s with 3 kHz frequency offset, an echo at 2 us and 25 dB SNR.
    fn default() -> Self {
        TestSignal {
            fft: FftMode::K8,
            gi: GuardInterval::G1_32,
            pp: PilotPattern::PP4,
            l_data: 6,
            constellation: Constellation::Qam16,
            rotation: true,
            fec: FecType::Normal,
            rate: CodeRate::R3_5,
            blocks: 2,
            frames: 6,
            bandwidth_hz: 8e6,
            fs_out: 10e6,
            rf_hz: 570e6,
            cfo_hz: 3000.0,
            sco_ppm: None,
            echo: Some((2e-6, Complex32::new(0.3, -0.2))),
            snr_db: Some(25.0),
            seed: 1,
        }
    }
}

/// A generated signal.
pub struct Generated {
    /// Samples at `fs_out`.
    pub samples: Vec<Complex32>,
    /// The transport stream sent (188 byte packets).
    pub ts: Vec<u8>,
    /// Packets that lie completely within each T2 frame's BB frames, cumulated: a receiver
    /// that decodes frames 1..=n outputs at least `packets_by_frame[n - 1]` packets.
    pub packets_by_frame: Vec<usize>,
}

/// xorshift64*
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

/// MSB first bit writer.
#[derive(Default)]
struct Bits(Vec<u8>);

impl Bits {
    fn put(&mut self, n: usize, v: u64) {
        for i in (0..n).rev() {
            self.0.push(((v >> i) & 1) as u8);
        }
    }
}

const TS_PID: u16 = 0x100;

/// Transport stream packet `n`: PID 0x100, continuity counter, pseudo random payload.
fn ts_packet(n: usize) -> [u8; 188] {
    let mut p = [0u8; 188];
    p[0] = 0x47;
    p[1] = (TS_PID >> 8) as u8;
    p[2] = TS_PID as u8;
    p[3] = 0x10 | (n % 16) as u8;
    let mut rng = Rng((n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    for b in p[4..].iter_mut() {
        *b = rng.next() as u8;
    }
    p
}

fn gi_code(gi: GuardInterval) -> u64 {
    (0..8).find(|&v| GuardInterval::from_l1(v) == Some(gi)).unwrap() as u64
}

fn pp_code(pp: PilotPattern) -> u64 {
    (0..8).find(|&v| PilotPattern::from_l1(v) == Some(pp)).unwrap() as u64
}

fn s2_field1(fft: FftMode) -> u8 {
    (0..8).find(|&v| FftMode::from_s2_field1(v) == fft).unwrap()
}

/// P1 symbol (2048 samples, unit power) of a T2-base SISO signal.
fn p1_symbol(fft: FftMode) -> Vec<Complex32> {
    let (s1, s2) = (0usize, (s2_field1(fft) << 1) as usize);
    let bit = |bytes: &[u8], i: usize| (bytes[i >> 3] >> (7 - (i & 7))) & 1;
    let seq: Vec<u8> = (0..64)
        .map(|i| bit(&S1_PATTERNS[s1], i))
        .chain((0..256).map(|i| bit(&S2_PATTERNS[s2], i)))
        .chain((0..64).map(|i| bit(&S1_PATTERNS[s1], i)))
        .collect();
    // DBPSK, then the modulation signalling scrambling
    let mut sr: u32 = 0x4e46;
    let mut diff = 1.0f32;
    let mut a = vec![Complex32::new(0.0, 0.0); 1024];
    for (i, &b) in seq.iter().enumerate() {
        if b != 0 {
            diff = -diff;
        }
        let s = (sr ^ (sr >> 1)) & 1;
        sr >>= 1;
        if s != 0 {
            sr |= 0x4000;
        }
        let v = if s == 0 { diff } else { -diff };
        // carrier k at frequency k - 426 (bins of the 1K FFT)
        let f = P1_ACTIVE_CARRIERS[i] as i32 - 426;
        a[f.rem_euclid(1024) as usize] = Complex32::new(v, 0.0);
    }
    FftPlanner::new().plan_fft_inverse(1024).process(&mut a);
    let scale = 1.0 / 384f32.sqrt();
    let shift = |n: usize| Complex32::from_polar(scale, (2.0 * PI * n as f64 / 1024.0) as f32);
    let mut p1 = Vec::with_capacity(2048);
    // C: the first 542 samples of A, frequency shifted; A; B: the last 482 of A, shifted
    p1.extend((0..542).map(|n| a[n] * shift(n)));
    p1.extend(a.iter().map(|&x| x * scale));
    p1.extend((1566..2048).map(|n| a[n - 1024] * shift(n)));
    p1
}

impl TestSignal {
    /// The signal and the transport stream it carries.
    pub fn generate(&self) -> Generated {
        let fs_t2 = t2_sample_rate(self.bandwidth_hz).expect("bandwidth");
        let params = FrameParams::new(self.fft, false, false, self.gi, self.pp, Papr::None, self.l_data).expect("configuration");
        assert!(!params.fc, "a configuration without frame closing symbol");
        let pilots = FramePilots::new(&params);
        let mut rng = Rng(self.seed);

        // ---- FEC chain ----
        let n_ldpc = self.fec.n_ldpc();
        let k_ldpc = n_ldpc - n_parity(self.fec, self.rate);
        let normal = self.fec == FecType::Normal;
        let bch = Bch::new(normal, if normal && (k_ldpc == 43200 || k_ldpc == 54000) { 10 } else { 12 });
        let k_bch = k_ldpc - bch.parity;
        let table = ldpc::table(self.fec, self.rate).expect("code rate");
        let ldpc = LdpcCode::new(table);
        let qc = QcLdpc::new(table);
        let bitint = BitDeinterleaver::new(self.constellation, self.fec, self.rate);
        let mapper = Demapper::new(self.constellation, self.rotation);
        let bits = self.constellation.bits();
        let nc = n_ldpc / bits;
        let scrambler = bb_scrambler(k_bch / 8);
        let inv: Vec<Vec<u32>> = cell_permutations(nc, self.blocks)
            .into_iter()
            .map(|p| {
                let mut inv = vec![0u32; p.len()];
                for (q, &a) in p.iter().enumerate() {
                    inv[a as usize] = q as u32;
                }
                inv
            })
            .collect();

        // ---- L1 ----
        let l1_post_info = |frame_idx: u64| {
            let mut b = Bits::default();
            b.put(15, 1); // SUB_SLICES_PER_FRAME
            b.put(8, 1); // NUM_PLP
            b.put(4, 0); // NUM_AUX
            b.put(8, 0); // AUX_CONFIG_RFU
            b.put(3, 0); // RF_IDX
            b.put(32, self.rf_hz as u64); // FREQUENCY
            b.put(8, 1); // PLP_ID
            b.put(3, 1); // PLP_TYPE: data type 1
            b.put(5, 3); // PLP_PAYLOAD_TYPE: TS
            b.put(1, 0); // FF_FLAG
            b.put(3, 0); // FIRST_RF_IDX
            b.put(8, 0); // FIRST_FRAME_IDX
            b.put(8, 1); // PLP_GROUP_ID
            b.put(3, (0..8).find(|&v| CodeRate::from_l1(v) == Some(self.rate)).unwrap() as u64);
            b.put(3, (0..4).find(|&v| Constellation::from_l1(v) == Some(self.constellation)).unwrap() as u64);
            b.put(1, self.rotation as u64);
            b.put(2, normal as u64);
            b.put(10, self.blocks as u64); // PLP_NUM_BLOCKS_MAX
            b.put(8, 1); // FRAME_INTERVAL
            b.put(8, 1); // TIME_IL_LENGTH
            b.put(1, 0); // TIME_IL_TYPE
            b.put(1, 0); // IN_BAND_A_FLAG
            b.put(1, 0); // IN_BAND_B_FLAG
            b.put(11, 0); // reserved
            b.put(2, 2); // PLP_MODE: high efficiency
            b.put(1, 0); // STATIC_FLAG
            b.put(1, 0); // STATIC_PADDING_FLAG
            b.put(2, 0); // FEF_LENGTH_MSB
            b.put(30, 0); // reserved
            // dynamic
            b.put(8, frame_idx);
            b.put(22, 0); // SUB_SLICE_INTERVAL
            b.put(22, 0); // TYPE_2_START
            b.put(8, 0); // L1_CHANGE_COUNTER
            b.put(3, 0); // START_RF_IDX
            b.put(8, 0); // reserved
            b.put(8, 1); // PLP_ID
            b.put(22, 0); // PLP_START
            b.put(10, self.blocks as u64); // PLP_NUM_BLOCKS
            b.put(8, 0); // reserved
            b.put(8, 0); // reserved
            b.0
        };
        let post_info_size = l1_post_info(0).len();
        let k_sig = post_info_size + 32;
        let post_fec = L1Fec::l1_post(1);
        // QPSK L1-post: as many cells as information plus BCH bits (rate ~1/2), split evenly
        // over the P2 symbols
        let n_post = (2 * (k_sig + 168)).div_ceil(2 * params.n_p2) * 2 * params.n_p2;
        let post_punc = k_sig + 168 + 9000 - n_post;
        let post_size = n_post / 2;
        let num_t2_frames = 4u64;
        let l1_pre = {
            let mut b = Bits::default();
            b.put(8, 0); // TYPE: TS
            b.put(1, 0); // BWT_EXT
            b.put(3, 0); // S1
            b.put(4, (s2_field1(self.fft) << 1) as u64); // S2
            b.put(1, 0); // L1_REPETITION_FLAG
            b.put(3, gi_code(self.gi));
            b.put(4, 0); // PAPR
            b.put(4, 1); // L1_MOD: QPSK
            b.put(2, 0); // L1_COD
            b.put(2, 0); // L1_FEC_TYPE
            b.put(18, post_size as u64);
            b.put(18, post_info_size as u64);
            b.put(4, pp_code(self.pp));
            b.put(8, 0); // TX_ID_AVAILABILITY
            b.put(16, 0x1234); // CELL_ID
            b.put(16, 0x3001); // NETWORK_ID
            b.put(16, 0x8001); // T2_SYSTEM_ID
            b.put(8, num_t2_frames);
            b.put(12, self.l_data as u64);
            b.put(3, 0); // REGEN_FLAG
            b.put(1, 0); // L1_POST_EXTENSION
            b.put(3, 1); // NUM_RF
            b.put(3, 0); // CURRENT_RF_IDX
            b.put(4, 0); // T2_VERSION 1.1.1
            b.put(1, 0); // L1_POST_SCRAMBLED
            b.put(1, 0); // T2_BASE_LITE
            let n = b.0.len();
            b.put(168 - n, 0); // reserved
            let crc = crc32(&b.0);
            b.put(32, crc as u64);
            L1Fec::l1_pre().encode(&b.0, 11488)
        };
        assert_eq!(l1_pre.len(), 1840);

        // ---- frame cells ----
        let (pre_n, post_n) = (1840 / params.n_p2, post_size / params.n_p2);
        let p2_data = params.c_p2 - pre_n - post_n;
        let capacity = params.n_p2 * p2_data + params.l_data * params.c_data;
        assert!(self.blocks * nc <= capacity, "{} cells of FEC blocks, {capacity} in the frame", self.blocks * nc);

        let symbol_len = params.fft_size + params.gi_len;
        let fft = FftPlanner::new().plan_fft_inverse(params.fft_size);
        let first = (params.fft_size - params.k_total) / 2 + 1;
        let deint_p2 = FreqDeinterleaver::new(self.fft, params.c_p2);
        let deint_data = FreqDeinterleaver::new(self.fft, params.c_data);
        let p1 = p1_symbol(self.fft);

        let mut ts = Vec::new();
        let mut packets_by_frame = Vec::new();
        // transport stream bytes after the sync byte, continuous over the BB frames
        let mut stream: Vec<u8> = Vec::new();
        let (mut next_packet, mut stream_pos, mut complete) = (0usize, 0usize, 0usize);
        let mut tx: Vec<Complex32> = Vec::new();
        for f in 0..self.frames {
            let frame_idx = f as u64 % num_t2_frames;
            // BB frames -> FEC blocks -> cells of the PLP, time interleaved
            let mut plp_cells = vec![Complex32::new(0.0, 0.0); self.blocks * nc];
            let rows = nc / 5;
            let cols = 5 * self.blocks;
            for r in 0..self.blocks {
                let dfl = k_bch - 80;
                while stream.len() < stream_pos + dfl / 8 + 187 {
                    let p = ts_packet(next_packet);
                    ts.extend_from_slice(&p);
                    stream.extend_from_slice(&p[1..]);
                    next_packet += 1;
                }
                // bits from the data field start to the next packet start
                let syncd = (187 - stream_pos % 187) % 187 * 8;
                let mut bb = vec![0u8; k_bch / 8];
                bb[0] = 0xf0; // TS, single stream, CCM, no ISSY, no null packet deletion
                bb[4..6].copy_from_slice(&(dfl as u16).to_be_bytes());
                bb[7..9].copy_from_slice(&(syncd as u16).to_be_bytes());
                // CRC-8 of the high efficiency mode
                bb[9] = (0..=255u8)
                    .find(|&c| {
                        let mut h = [0u8; 10];
                        h.copy_from_slice(&bb[..10]);
                        h[9] = c;
                        crc8(&h) == 0xab
                    })
                    .unwrap();
                bb[10..].copy_from_slice(&stream[stream_pos..stream_pos + dfl / 8]);
                stream_pos += dfl / 8;
                complete = stream_pos / 187;
                for (b, s) in bb.iter_mut().zip(&scrambler) {
                    *b ^= s;
                }
                let mut msg = bb.clone();
                msg.extend(bch.encode(&bb));
                let mut cw: Vec<u8> = msg.iter().flat_map(|&b| (0..8).map(move |i| (b >> (7 - i)) & 1)).collect();
                cw.resize(n_ldpc, 0);
                ldpc.encode(&mut cw);
                let cw = qc.natural_to_tx(&cw);
                // bit interleaving and mapping
                let x: Vec<Complex32> = (0..nc)
                    .map(|q| {
                        let y: Vec<u8> = (0..bits).map(|b| cw[bitint.addr[q * bits + b] as usize]).collect();
                        mapper.point(&y)
                    })
                    .collect();
                // cell interleaving, Q delay (rotation), time interleaving (one TI block)
                let inv = &inv[r];
                for row in 0..rows {
                    for col in 0..5 {
                        let a = col * rows + row;
                        let q = inv[a] as usize;
                        let c = if self.rotation { Complex32::new(x[q].re, x[(q + nc - 1) % nc].im) } else { x[q] };
                        plp_cells[5 * r + row * cols + col] = c;
                    }
                }
            }
            packets_by_frame.push(complete);

            // frame cells: the PLP from the first data cell, dummy cells after it
            let mut cells = plp_cells;
            while cells.len() < capacity {
                let b = rng.next();
                cells.push(qpsk((b & 1) as u8, (b >> 1 & 1) as u8));
            }
            // P2 symbols: L1-pre (BPSK), L1-post (QPSK), data
            let post_bits = post_fec.encode(&{
                let mut info = l1_post_info(frame_idx);
                let crc = crc32(&info);
                Bits(std::mem::take(&mut info)).put_crc(crc)
            }, post_punc);
            assert_eq!(post_bits.len(), n_post);
            let mut symbols: Vec<Vec<Complex32>> = vec![vec![Complex32::new(0.0, 0.0); params.c_p2]; params.n_p2];
            for (i, &b) in l1_pre.iter().enumerate() {
                symbols[i % params.n_p2][i / params.n_p2] = Complex32::new(if b == 0 { 1.0 } else { -1.0 }, 0.0);
            }
            for i in 0..post_size {
                symbols[i % params.n_p2][pre_n + i / params.n_p2] = qpsk(post_bits[2 * i], post_bits[2 * i + 1]);
            }
            let mut it = cells.into_iter();
            for s in symbols.iter_mut() {
                for c in s[pre_n + post_n..].iter_mut() {
                    *c = it.next().unwrap();
                }
            }
            for _ in 0..params.l_data {
                symbols.push(it.by_ref().take(params.c_data).collect());
            }

            // OFDM
            tx.extend_from_slice(&p1);
            for (l, s) in symbols.iter().enumerate() {
                let map = pilots.map(&params, l);
                let mut carrier_cells = vec![Complex32::new(0.0, 0.0); s.len()];
                (if l < params.n_p2 { &deint_p2 } else { &deint_data }).interleave(l, s, &mut carrier_cells);
                let mut carriers = vec![Complex32::new(0.0, 0.0); params.k_total];
                for (&k, &c) in map.data.iter().zip(&carrier_cells) {
                    carriers[k as usize] = c;
                }
                let pn = if pn_chip(l) { -1.0 } else { 1.0 };
                for k in 0..params.k_total {
                    if map.kind[k] != CarrierKind::Data && map.kind[k] != CarrierKind::Reserved {
                        carriers[k] = Complex32::new(map.pilot[k] * pn, 0.0);
                    }
                }
                let n = params.fft_size;
                let mut a = vec![Complex32::new(0.0, 0.0); n];
                for (k, &c) in carriers.iter().enumerate() {
                    a[(k + first + n / 2) % n] = c;
                }
                fft.process(&mut a);
                let scale = 1.0 / (n as f32).sqrt();
                tx.extend(a[n - params.gi_len..].iter().map(|&x| x * scale));
                tx.extend(a.iter().map(|&x| x * scale));
            }
            debug_assert_eq!(tx.len() % (2048 + symbols.len() * symbol_len), 0);
        }

        // ---- channel ----
        let mut x = tx;
        if let Some((delay, gain)) = self.echo {
            let d = (delay * fs_t2).round() as usize;
            for n in (d..x.len()).rev() {
                let e = x[n - d] * gain;
                x[n] += e;
            }
        }
        let power = x.iter().map(|c| c.norm_sqr() as f64).sum::<f64>() / x.len() as f64;
        if let Some(snr) = self.snr_db {
            // noise in the signal bandwidth (k_total of fft_size bins)
            let sigma = (power / 10f64.powf(snr / 10.0) * params.fft_size as f64 / params.k_total as f64 / 2.0).sqrt();
            for c in x.iter_mut() {
                *c += Complex32::new((sigma * rng.gauss()) as f32, (sigma * rng.gauss()) as f32);
            }
        }
        // resampling (sample clock fs_out (1 + sco)) and frequency offset
        let sco = self.sco_ppm.map(|p| p * 1e-6).unwrap_or(-self.cfo_hz / self.rf_hz);
        let step = fs_t2 / (self.fs_out * (1.0 + sco));
        let half = 24i64;
        let cutoff = 0.5 * (self.fs_out / fs_t2).min(1.0);
        let kaiser = |t: f64| {
            let r = t / (half as f64 + 1.0);
            if r.abs() >= 1.0 {
                0.0
            } else {
                bessel_i0(8.0 * (1.0 - r * r).sqrt()) / bessel_i0(8.0)
            }
        };
        let n_out = ((x.len() as f64 - half as f64 - 1.0) / step) as usize;
        let samples = (0..n_out)
            .map(|m| {
                let t = m as f64 * step;
                let i0 = t.floor() as i64;
                let mut acc = Complex32::new(0.0, 0.0);
                for i in i0 - half + 1..=i0 + half {
                    if i < 0 || i as usize >= x.len() {
                        continue;
                    }
                    let d = t - i as f64;
                    let sinc = if d.abs() < 1e-12 { 2.0 * cutoff } else { (2.0 * PI * cutoff * d).sin() / (PI * d) };
                    acc += x[i as usize] * (sinc * kaiser(d)) as f32;
                }
                let ph = 2.0 * PI * self.cfo_hz * m as f64 / self.fs_out;
                acc * Complex32::from_polar((1.0 / power.sqrt()) as f32 * 0.25, ph as f32)
            })
            .collect();
        Generated { samples, ts, packets_by_frame }
    }
}

impl Bits {
    fn put_crc(mut self, crc: u32) -> Vec<u8> {
        self.put(32, crc as u64);
        self.0
    }
}

/// QPSK cell of two bits (bit 0 on the real axis; 0 -> positive).
fn qpsk(b0: u8, b1: u8) -> Complex32 {
    let a = |b: u8| if b == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { -std::f32::consts::FRAC_1_SQRT_2 };
    Complex32::new(a(b0), a(b1))
}

fn bessel_i0(x: f64) -> f64 {
    let (mut s, mut term) = (1.0, 1.0);
    for k in 1..50 {
        term *= (x / 2.0) / k as f64;
        s += term * term;
    }
    s
}

/// The samples of a generated signal as a [`SampleSource`](crate::io::SampleSource).
pub struct VecSource {
    samples: Vec<Complex32>,
    pos: usize,
    rate: f64,
    rf: Option<f64>,
}

impl VecSource {
    /// Samples at `rate` (Hz) of RF `rf` (Hz).
    pub fn new(samples: Vec<Complex32>, rate: f64, rf: Option<f64>) -> VecSource {
        VecSource { samples, pos: 0, rate, rf }
    }
}

impl crate::io::SampleSource for VecSource {
    fn read(&mut self, out: &mut Vec<Complex32>, max: usize) -> std::io::Result<usize> {
        let n = max.min(self.samples.len() - self.pos);
        out.extend_from_slice(&self.samples[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
    fn sample_rate(&self) -> f64 {
        self.rate
    }
    fn frequency(&self) -> Option<f64> {
        self.rf
    }
}
