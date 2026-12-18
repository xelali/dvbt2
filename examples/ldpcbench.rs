//! Times the 8 bit LDPC decoder (64800 bit, rate 3/5) on noisy all-zero codewords:
//! ldpcbench [threads]
use dvbt2::ldpc;
use dvbt2::ldpc8::{Ldpc8, Scratch8};
use dvbt2::ldpc_qc::QcLdpc;
use dvbt2::params::{CodeRate, FecType};
use std::time::Instant;

fn main() {
    let threads: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(1);
    let dec = Ldpc8::new(&QcLdpc::new(ldpc::table(FecType::Normal, CodeRate::R3_5).unwrap()));
    let mut seed = 1u64;
    let mut input = vec![0i8; dec.len()];
    for x in input.iter_mut() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // 4% of the bits wrong
        *x = if (seed >> 33) % 100 < 4 { -8 } else { 10 };
    }
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let (mut sc, mut its, mut app) = (Scratch8::default(), 0, input.clone());
                let t = Instant::now();
                for _ in 0..200 {
                    app.copy_from_slice(&input);
                    its += dec.decode(&mut app, &mut sc, 50).expect("converges");
                }
                let dt = t.elapsed().as_secs_f64() * 1e3;
                println!("{:.3} ms per block, {:.1} iterations, {:.3} ms per iteration", dt / 200.0, its as f64 / 200.0, dt / its as f64);
            });
        }
    });
}
