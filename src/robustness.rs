//! Robustness: whatever comes from the air must not panic the receiver. The L1 signalling is
//! protected by a CRC-32 only against noise: a signal can carry any CRC-valid content, and a
//! BB header passes its CRC-8 by chance once in 128 corrupted frames. These tests feed random
//! field values through every stage that takes them.

use num_complex::Complex32;
use std::sync::Arc;

use crate::cell::Cell;
use crate::bbframe::{crc8, TsAssembler};
use crate::demod::{frame_params, DemodConfig, Demodulator, FrameCells, FrameConfig};
use crate::fec::{FecConfig, PlpDecoder};
use crate::io::SampleSource;
use crate::l1::{L1Decoder, L1Dynamic, L1Fec, L1Post, L1Pre, PlpConfig, PlpDynamic};
use crate::p1::P1Signalling;
use crate::params::{FftMode, FrameParams, Preamble};
use crate::push::PushDemodulator;

/// xorshift64*
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in 0..n.
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }

    /// A field of `bits` bits: mostly small values and the extremes, which find the edge
    /// cases, else uniform.
    fn field(&mut self, bits: u32) -> u32 {
        let max = ((1u64 << bits) - 1) as u32;
        match self.below(8) {
            0 => 0,
            1 => max,
            2 | 3 => self.below(8.min(max as u64 + 1)) as u32,
            _ => self.below(max as u64 + 1) as u32,
        }
    }

    fn cell(&mut self) -> Complex32 {
        let u = |r: &mut Rng| (r.below(2001) as f32 - 1000.0) / 700.0;
        Complex32::new(u(self), u(self))
    }
}

const FFTS: [FftMode; 6] = [FftMode::K1, FftMode::K2, FftMode::K4, FftMode::K8, FftMode::K16, FftMode::K32];

fn sig(fft: FftMode, miso: bool) -> P1Signalling {
    P1Signalling { s1: 0, s2: 0, preamble: if miso { Preamble::T2Miso } else { Preamble::T2Siso }, fft, mixed: false }
}

/// Every L1-pre frame structure field (all values of the 3/4 bit fields, the extremes of the
/// symbol count) gives either no frame or one that can be set up.
#[test]
fn any_l1_pre_frame_structure() {
    let mut rng = Rng(1);
    let mut accepted = Vec::new();
    for fft in FFTS {
        for miso in [false, true] {
            for gi in 0..8 {
                for pp in 0..16 {
                    for papr in 0..16 {
                        for ext in 0..2 {
                            for l_data in [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 100, 1000, 4095] {
                                let pre = L1Pre {
                                    guard_interval: gi,
                                    pilot_pattern: pp,
                                    papr,
                                    bwt_ext: ext,
                                    num_data_symbols: l_data,
                                    ..Default::default()
                                };
                                if let Some(p) = frame_params(&sig(fft, miso), &pre) {
                                    assert!(p.l_data >= 1 && p.c_data > 0);
                                    let _ = p.frame_cells();
                                    accepted.push(p);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(!accepted.is_empty());
    // the frame setup (pilot maps, interpolators) of a sample of them, including the shortest
    // frames
    for _ in 0..40 {
        let p = accepted[rng.below(accepted.len() as u64) as usize].clone();
        let _ = FrameConfig::new(p, 12);
    }
    for p in accepted.iter().filter(|p| p.l_data <= 2).take(20) {
        let _ = FrameConfig::new(p.clone(), 12);
    }
}

/// The L1-post decoder with any L1-pre signalling of the L1-post and any number of cells.
#[test]
fn any_l1_post_signalling() {
    let mut rng = Rng(2);
    let mut dec = L1Decoder::new();
    for _ in 0..400 {
        let pre = L1Pre {
            post_mod: rng.field(4),
            post_info_size: rng.field(18),
            post_size: rng.field(18),
            t2_version: rng.field(4),
            post_scrambled: rng.field(1),
            ..Default::default()
        };
        // the cell counts the decoder accepts are rare at random: often the size that matches
        // the signalled information size
        let n = match rng.below(3) {
            0 => rng.below(30_000) as usize,
            _ => {
                let eta = [1, 2, 4, 6].get(pre.post_mod as usize).copied().unwrap_or(1);
                let blocks = (pre.post_info_size as usize + 32).div_ceil(7032);
                let k_sig = (pre.post_info_size as usize + 32).div_ceil(blocks);
                // K_sig plus BCH (168) and a random part of the 9000 parity bits, per block
                (k_sig + 168 + rng.below(9001) as usize) / eta * blocks
            }
        };
        let cells: Vec<(Complex32, f32)> = (0..n).map(|_| (rng.cell(), 1.0)).collect();
        let _ = dec.post(&pre, &cells, 0.1);
    }
}

/// Shortening and puncturing of the L1 FEC for every information size it can be given.
#[test]
fn l1_fec_every_size() {
    let mut rng = Rng(3);
    for post_mod in 0..4 {
        let fec = L1Fec::l1_post(post_mod);
        for k_sig in (1..=7032).step_by(37).chain(350..=370).chain(7000..=7032) {
            let info: Vec<u8> = (0..k_sig).map(|_| rng.below(2) as u8).collect();
            let n_punc = rng.below(9001) as usize;
            let tx = fec.encode(&info, n_punc);
            assert_eq!(tx.len(), fec.n_tx(k_sig, n_punc));
        }
    }
    // and the encoded L1 decodes back
    let fec = L1Fec::l1_post(1);
    for (k_sig, n_punc) in [(361, 6000), (2000, 3000), (7032, 0)] {
        let info: Vec<u8> = (0..k_sig).map(|_| rng.below(2) as u8).collect();
        let llr: Vec<f32> = fec.encode(&info, n_punc).iter().map(|&b| if b == 0 { 8.0 } else { -8.0 }).collect();
        assert_eq!(fec.decode(&llr, k_sig), Some(info));
    }
}

/// A frame of `n` random cells whose L1-post describes one data PLP with random fields.
fn random_frame(rng: &mut Rng, frame_no: u64, n: usize, params: &Arc<FrameParams>) -> FrameCells {
    let id = rng.field(8);
    let plp = PlpConfig {
        id,
        typ: rng.field(3),
        modulation: rng.field(3),
        cod: rng.field(3),
        fec_type: rng.field(2),
        rotation: rng.field(1),
        // up to 1023 FEC blocks (huge interleaver tables) only now and then
        num_blocks_max: if rng.below(20) == 0 { rng.field(10) } else { rng.field(5) },
        frame_interval: rng.field(8),
        first_frame_idx: rng.field(8),
        time_il_length: rng.field(8),
        time_il_type: rng.field(1),
        ..Default::default()
    };
    let num_blocks = if rng.below(4) == 0 { rng.field(10) } else { rng.field(4) };
    let post = L1Post {
        sub_slices_per_frame: rng.field(15),
        plps: vec![plp],
        dynamic: L1Dynamic {
            frame_idx: rng.field(8),
            sub_slice_interval: rng.field(22),
            plps: vec![PlpDynamic { id, start: if rng.below(2) == 0 { 0 } else { rng.field(22) }, num_blocks }],
            ..Default::default()
        },
        ..Default::default()
    };
    let k = params.k_total as u32;
    FrameCells {
        frame_no,
        params: params.clone(),
        pre: Arc::new(L1Pre::default()),
        post: Arc::new(post),
        cells: (0..n).map(|_| Cell::new(rng.cell(), rng.below(100) as f32 / 50.0)).collect(),
        noise: 0.05,
        // origins, some out of the carrier range
        origin: Arc::new((0..n as u32).map(|i| (i / k) << 16 | (i % (k + 7))).collect()),
        stats: Default::default(),
    }
}

/// The PLP decoder (PLP selection, deinterleaving, demapping, FEC, BB frames) with any L1-post
/// PLP fields and any frame size.
#[test]
fn any_plp_signalling() {
    let mut rng = Rng(4);
    let params = Arc::new(frame_params(&sig(FftMode::K8, false), &L1Pre { pilot_pattern: 1, num_data_symbols: 10, ..Default::default() }).unwrap());
    for round in 0..60 {
        let cfg = FecConfig { max_iterations: 1, monitor_points: rng.below(3) as usize * 1000, ..Default::default() };
        let mut dec = PlpDecoder::new(cfg);
        let mut ts = Vec::new();
        for f in 0..6 {
            let n = match rng.below(3) {
                0 => rng.below(1000) as usize,
                1 => rng.below(200_000) as usize,
                _ => 64_800 * (1 + rng.below(4) as usize),
            };
            let frame = random_frame(&mut rng, f, n, &params);
            let r = dec.frame(&frame, &mut ts);
            assert!(r.is_ok(), "round {round} frame {f}: {r:?} with {:?}", frame.post);
        }
    }
}

/// TS reassembly from BB frames with random contents, with headers that pass the CRC.
#[test]
fn any_bbframe() {
    let mut rng = Rng(5);
    let mut ts = TsAssembler::new();
    let mut out = Vec::new();
    for _ in 0..20_000 {
        let len = match rng.below(4) {
            0 => rng.below(12) as usize,
            _ => rng.below(8000) as usize,
        };
        let mut bb: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        if bb.len() >= 10 && rng.below(4) != 0 {
            if rng.below(2) == 0 {
                bb[0] = 0xc0 | (bb[0] & 0x3f); // TS
            }
            // small DFL / SYNCD often, to make packets
            if rng.below(2) == 0 {
                let dfl = rng.below(8 * len as u64) as u16;
                bb[4..6].copy_from_slice(&dfl.to_be_bytes());
                let syncd = if rng.below(4) == 0 { 0xffff } else { rng.below(dfl as u64 + 2) as u16 };
                bb[7..9].copy_from_slice(&syncd.to_be_bytes());
            }
            // the CRC byte that makes the header valid in normal or high efficiency mode
            let target = if rng.below(2) == 0 { 0 } else { 0xab };
            bb[9] = (0..=255u8).find(|&c| {
                let mut h = [0u8; 10];
                h.copy_from_slice(&bb[..10]);
                h[9] = c;
                crc8(&h) == target
            }).unwrap();
        }
        ts.push(&bb, rng.below(2) == 0, &mut out);
        assert_eq!(out.len() % 188, 0);
        out.clear();
    }
    assert!(ts.stats.packets > 0);
}

/// Samples from a closure.
struct Synthetic<F: FnMut(&mut Rng) -> Complex32 + Send> {
    rng: Rng,
    left: usize,
    f: F,
}

impl<F: FnMut(&mut Rng) -> Complex32 + Send> SampleSource for Synthetic<F> {
    fn read(&mut self, out: &mut Vec<Complex32>, max: usize) -> std::io::Result<usize> {
        let n = max.min(self.left);
        for _ in 0..n {
            out.push((self.f)(&mut self.rng));
        }
        self.left -= n;
        Ok(n)
    }
    fn sample_rate(&self) -> f64 {
        9.2e6
    }
    fn frequency(&self) -> Option<f64> {
        Some(570e6)
    }
}

/// Noise, silence, clipping and non-finite samples.
#[test]
fn any_input() {
    let inputs: [fn(&mut Rng) -> Complex32; 5] = [
        |r| r.cell(),
        |_| Complex32::new(0.0, 0.0),
        |r| Complex32::new(if r.below(2) == 0 { 1.0 } else { -1.0 }, 1.0),
        |r| if r.below(1000) == 0 { Complex32::new(f32::NAN, 0.0) } else { r.cell() },
        |r| if r.below(1000) == 0 { Complex32::new(f32::INFINITY, f32::NEG_INFINITY) } else { r.cell() * 1e30 },
    ];
    for (i, f) in inputs.into_iter().enumerate() {
        let mut src = Synthetic { rng: Rng(10 + i as u64), left: 1_500_000, f };
        let mut demod = Demodulator::new(9.2e6, Some(570e6), DemodConfig::default()).unwrap();
        let r = demod.run(&mut src, &mut |_| {});
        assert!(r.is_ok(), "input {i}: {r:?}");
    }
}

#[test]
fn invalid_settings() {
    assert!(Demodulator::new(9.2e6, None, DemodConfig::with_bandwidth(9e6)).is_err());
    assert!(Demodulator::new(0.0, None, DemodConfig::default()).is_err());
    assert!(Demodulator::new(f64::NAN, None, DemodConfig::default()).is_err());
    assert!(Demodulator::new(9.2e6, Some(-1.0), DemodConfig::default()).is_err());
    assert!(Demodulator::new(1.9e6, None, DemodConfig::with_bandwidth(1.7e6)).is_ok());
}

/// The push interface ends cleanly: by finishing, by the stop handle, and by dropping it while
/// samples are pending.
#[test]
fn push_interface_ends() {
    let mut rng = Rng(20);
    let chunk = |rng: &mut Rng| (0..50_000).map(|_| rng.cell()).collect::<Vec<_>>();
    let mut p = PushDemodulator::new(Demodulator::new(9.2e6, None, DemodConfig::default()).unwrap()).unwrap();
    for _ in 0..10 {
        p.push(chunk(&mut rng)).unwrap();
    }
    let (frames, _) = p.finish().unwrap();
    assert!(frames.is_empty());

    let mut p = PushDemodulator::new(Demodulator::new(9.2e6, None, DemodConfig::default()).unwrap()).unwrap();
    p.push(chunk(&mut rng)).unwrap();
    p.stop_handle().stop();
    // pushes after the stop are dropped, without blocking
    for _ in 0..200 {
        p.push(chunk(&mut rng)).unwrap();
    }
    assert!(p.finish().is_ok());

    let mut p = PushDemodulator::new(Demodulator::new(9.2e6, None, DemodConfig::default()).unwrap()).unwrap();
    for _ in 0..5 {
        assert!(p.try_push(chunk(&mut rng)).is_ok());
    }
    drop(p);
}
