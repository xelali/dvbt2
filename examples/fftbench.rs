//! Times the 32K symbol FFT against rustfft: fftbench [threads]
use num_complex::Complex32;
use std::time::Instant;

fn main() {
    let threads: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(1);
    let n = 32768;
    let own = dvbt2::fft::SymbolFft::new(n);
    let rf = rustfft::FftPlanner::<f32>::new().plan_fft_forward(n);
    let only_own = std::env::args().nth(2).is_some();
    let x: Vec<Complex32> = (0..50 * n).map(|i| Complex32::new((i % 1001) as f32, (i % 77) as f32)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let x = x.clone();
                let reps = if only_own { 4000 } else { 100 };
                let t = Instant::now();
                for i in 0..reps {
                    std::hint::black_box(own.bins(&x[i % 50 * n..][..n], 19000, 27265));
                }
                let a = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
                if only_own {
                    return println!("own {a:.2} ms");
                }
                let t = Instant::now();
                for i in 0..100 {
                    let mut y = x[i % 50 * n..][..n].to_vec();
                    rf.process(&mut y);
                    std::hint::black_box(y);
                }
                println!("own {a:.2} ms, rustfft {:.2} ms", t.elapsed().as_secs_f64() * 10.0);
            });
        }
    });
}
