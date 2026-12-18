//! FEC chain over a simulated AWGN channel: LDPC encoding, bit interleaving, (rotated) QAM,
//! noise, demapping, LDPC decoding. Measures the block error rate against the SNR, with the
//! noise variance known and estimated (decision directed) as in the receiver.
//! fecsim [blocks per point] [snr dB ...]
use dvbt2::demap::{BitDeinterleaver, Demapper};
use dvbt2::ldpc::{self, CheckRule, LdpcCode};
use dvbt2::ldpc8::{Ldpc8, Scratch8, STRIDE};
use dvbt2::ldpc_qc::{QcLdpc, QcScratch, QcScratch16};
use dvbt2::params::{CodeRate, Constellation, FecType};
use dvbt2::plp::FecBlockCells;
use num_complex::Complex32;
use rayon::prelude::*;

fn prng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn gauss(seed: &mut u64) -> f32 {
    let u1 = (prng(seed) >> 11) as f64 / (1u64 << 53) as f64 + 1e-12;
    let u2 = (prng(seed) >> 11) as f64 / (1u64 << 53) as f64;
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let blocks: usize = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(40);
    let snrs: Vec<f32> =
        if args.len() > 2 { args[2..].iter().map(|s| s.parse().unwrap()).collect() } else { vec![15.0, 16.0, 17.0, 18.0] };
    let env = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (clip, alpha, iters) = (env("CLIP", 12.0), env("ALPHA", 0.8), env("ITERS", 50.0) as usize);
    let c = match std::env::var("QAM").as_deref() {
        Ok("4") => Constellation::Qpsk,
        Ok("16") => Constellation::Qam16,
        Ok("64") => Constellation::Qam64,
        _ => Constellation::Qam256,
    };
    // FEC=16k for short frames, RATE=1/2 ... 5/6, 1/3, 2/5 (default 64800, 3/5)
    let fec = if std::env::var("FEC").as_deref() == Ok("16k") { FecType::Short } else { FecType::Normal };
    let rate = match std::env::var("RATE").as_deref() {
        Ok("1/2") => CodeRate::R1_2,
        Ok("2/3") => CodeRate::R2_3,
        Ok("3/4") => CodeRate::R3_4,
        Ok("4/5") => CodeRate::R4_5,
        Ok("5/6") => CodeRate::R5_6,
        Ok("1/3") => CodeRate::R1_3,
        Ok("2/5") => CodeRate::R2_5,
        _ => CodeRate::R3_5,
    };
    let spa = std::env::var("SPA").is_ok();
    println!("clip {clip}, alpha {alpha}, {iters} iterations, {c:?}");
    let table = ldpc::table(fec, rate).unwrap();
    let enc = LdpcCode::new(table);
    let dec = QcLdpc::new(table);
    let dec8 = Ldpc8::new(&dec);
    let bd = BitDeinterleaver::new(c, fec, rate);
    let dm = Demapper::new(c, true);
    let bits = c.bits();
    let cells = enc.n / bits;
    println!("{c:?} rotated, LDPC {rate:?} {}, AWGN, {blocks} blocks per point", enc.n);
    for &snr in &snrs {
        let its = std::sync::atomic::AtomicUsize::new(0);
        let sigma2 = 10f32.powf(-snr / 10.0);
        let res: Vec<(bool, bool, f32)> = (0..blocks)
            .into_par_iter()
            .map(|i| {
                let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ ((i as u64 + 1) * 0x1234_5678_9abc) ^ (snr.to_bits() as u64);
                let mut cw = vec![0u8; enc.n];
                for b in cw[..enc.k].iter_mut() {
                    *b = (prng(&mut seed) & 1) as u8;
                }
                enc.encode(&mut cw);
                let tx = dec.natural_to_tx(&cw);
                let mut blk = FecBlockCells {
                    cells: Vec::with_capacity(cells),
                    csi_re: vec![1.0; cells],
                    csi_im: vec![1.0; cells],
                    origin: Vec::new(),
                };
                let mut y = [0u8; 8];
                for q in 0..cells {
                    for b in 0..bits {
                        y[b] = tx[bd.addr[q * bits + b] as usize];
                    }
                    let x = dm.point(&y[..bits]);
                    let s = (sigma2 / 2.0).sqrt();
                    blk.cells.push(x + Complex32::new(gauss(&mut seed) * s, gauss(&mut seed) * s));
                }
                let (est, _, _) = dm.noise(std::slice::from_ref(&blk), 0);
                let mut ok = [false; 2];
                for (j, noise) in [sigma2 / 2.0, est].into_iter().enumerate() {
                    let mut llr_dm = Vec::new();
                    dm.llr(&blk, noise, &mut llr_dm);
                    let mut llr = vec![0.0f32; enc.n];
                    for (i, &a) in bd.addr.iter().enumerate() {
                        llr[a as usize] = llr_dm[i].clamp(-clip, clip);
                    }
                    if spa {
                        // exact sum-product on the natural order code: undo the parity interleaving
                        let (k, q) = (enc.k, (enc.n - enc.k) / 360);
                        let mut nat = llr[..k].to_vec();
                        nat.resize(enc.n, 0.0);
                        for t in 0..q {
                            for s in 0..360 {
                                nat[k + q * s + t] = llr[k + 360 * t + s];
                            }
                        }
                        let mut msg = Vec::new();
                        let rule = if std::env::var("SPA").as_deref() == Ok("ms") { CheckRule::MinSum(alpha) } else { CheckRule::SumProduct };
                        enc.decode(&mut nat, &mut msg, iters, rule);
                        ok[j] = nat.iter().zip(&cw).all(|(l, &b)| (*l < 0.0) as u8 == b);
                    } else {
                        if std::env::var("FX8").is_ok() {
                            let scale = env("FX8", 4.0);
                            let mut app = vec![0i8; dec8.len()];
                            for (i, &l) in llr.iter().enumerate() {
                                app[i / 360 * STRIDE + i % 360] = (l * scale).round().clamp(-127.0, 127.0) as i8;
                            }
                            let it = dec8.decode(&mut app, &mut Scratch8::default(), iters);
                            its.fetch_add(it.unwrap_or(iters), std::sync::atomic::Ordering::Relaxed);
                            for (i, l) in llr.iter_mut().enumerate() {
                                *l = app[i / 360 * STRIDE + i % 360] as f32;
                            }
                        } else if std::env::var("FIXED").is_ok() {
                            let mut sc = QcScratch16::default();
                            let it = dec.decode_fixed(&mut llr, &mut sc, iters);
                            its.fetch_add(it.unwrap_or(iters), std::sync::atomic::Ordering::Relaxed);
                        } else {
                            let mut sc = QcScratch::default();
                            dec.decode(&mut llr, &mut sc, iters, alpha);
                        }
                        ok[j] = llr.iter().zip(&tx).all(|(l, &b)| (*l < 0.0) as u8 == b);
                    }
                }
                (ok[0], ok[1], est / (sigma2 / 2.0))
            })
            .collect();
        let fer_true = res.iter().filter(|r| !r.0).count() as f64 / blocks as f64;
        let fer_est = res.iter().filter(|r| !r.1).count() as f64 / blocks as f64;
        let ratio = res.iter().map(|r| r.2).sum::<f32>() / blocks as f32;
        println!(
            "SNR {snr:5.1} dB: block errors {:5.1}% (true noise), {:5.1}% (estimated noise, {:.1} dB low), {:.1} iterations",
            100.0 * fer_true,
            100.0 * fer_est,
            -10.0 * ratio.log10(),
            its.load(std::sync::atomic::Ordering::Relaxed) as f64 / (2 * blocks) as f64
        );
    }
}
