//! Times the stages of the FEC chain on a demodulated frame (single thread).
use dvbt2::demap::{n_parity, BitDeinterleaver, Demapper};
use dvbt2::{DemodConfig, Demodulator};
use dvbt2::io::{FileSource, SampleSource};
use dvbt2::ldpc;
use dvbt2::ldpc_qc::{QcLdpc, QcScratch, QcScratch16};
use dvbt2::plp::{PlpCoding, PlpDeinterleaver};
use std::path::Path;
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let mut src = FileSource::open(Path::new(&path), None, None, None, 0.0, Some(0.8)).unwrap();
    let mut d = Demodulator::new(src.sample_rate(), src.frequency(), DemodConfig::default()).unwrap();
    let mut frames = Vec::new();
    d.run(&mut src, &mut |f| frames.push(f)).unwrap();
    let f = frames.pop().unwrap();
    let cfg = &f.post.plps[0];
    let coding = PlpCoding::new(cfg).unwrap();
    let mut deint = PlpDeinterleaver::new(coding.clone(), cfg.num_blocks_max as usize);
    let t = Instant::now();
    let blocks = deint.frame(&f.post, &f.cells, &f.csi, &f.origin).unwrap();
    println!("deinterleave: {:.1} ms for {} blocks", t.elapsed().as_secs_f64() * 1e3, blocks.len());
    let dm = Demapper::new(coding.constellation, coding.rotation);
    let t = Instant::now();
    let (noise, _, _) = dm.noise(&blocks, 0);
    println!("noise: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let bd = BitDeinterleaver::new(coding.constellation, coding.fec, coding.rate);
    let code = QcLdpc::new(ldpc::table(coding.fec, coding.rate).unwrap());
    let _ = n_parity;
    let (mut t_dm, mut t_bd, mut t_ld, mut its) = (0.0, 0.0, 0.0, 0);
    let mut llr_dm = Vec::new();
    let mut msg = QcScratch::default();
    let mut msg16 = QcScratch16::default();
    let (mut t_fx, mut its_fx) = (0.0, 0);
    for b in blocks.iter().take(40) {
        let t = Instant::now();
        dm.llr(b, noise, &mut llr_dm);
        t_dm += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut llr = vec![0.0f32; llr_dm.len()];
        for (i, &a) in bd.addr.iter().enumerate() {
            llr[a as usize] = llr_dm[i].clamp(-12.0, 12.0);
        }
        t_bd += t.elapsed().as_secs_f64();
        let mut llr16 = llr.clone();
        let t = Instant::now();
        its += code.decode(&mut llr, &mut msg, 50, 1.0).unwrap_or(50);
        t_ld += t.elapsed().as_secs_f64();
        let t = Instant::now();
        its_fx += code.decode_fixed(&mut llr16, &mut msg16, 50).unwrap_or(50);
        t_fx += t.elapsed().as_secs_f64();
    }
    println!("LDPC fixed point {:.2} ms ({:.1} iterations)", t_fx * 25.0, its_fx as f64 / 40.0);
    // fixed number of iterations on one block: cost per iteration
    if let Some(b) = blocks.first() {
        dm.llr(b, noise, &mut llr_dm);
        let mut base = vec![0.0f32; llr_dm.len()];
        for (i, &a) in bd.addr.iter().enumerate() {
            base[a as usize] = llr_dm[i].clamp(-12.0, 12.0) * 0.2; // weak: no early stop
        }
        for round in 0..2 {
            let t = Instant::now();
            for _ in 0..10 {
                let mut l = base.clone();
                code.decode(&mut l, &mut msg, 20, 1.0);
            }
            let tf = t.elapsed().as_secs_f64() / 200.0;
            let t = Instant::now();
            for _ in 0..10 {
                let mut l = base.clone();
                code.decode_fixed(&mut l, &mut msg16, 20);
            }
            let tx = t.elapsed().as_secs_f64() / 200.0;
            println!("round {round}: per iteration float {:.3} ms, fixed {:.3} ms", tf * 1e3, tx * 1e3);
        }
    }
    println!("per block: demap {:.2} ms, bit deint {:.2} ms, LDPC {:.2} ms ({:.1} iterations)",
        t_dm * 25.0, t_bd * 25.0, t_ld * 25.0, its as f64 / 40.0);
}
