//! Times the 32K symbol FFTs: the four-step one and the one used on this processor (rustfft
//! on x86_64): fftbench [threads]
use dvbt2::fft::{FourStepFft, SymbolFft};
use num_complex::Complex32;
use std::time::Instant;

const REPS: usize = 400;

/// Milliseconds per transform.
fn time(x: &[Complex32], n: usize, bins: impl Fn(&[Complex32]) -> Vec<Complex32>) -> f64 {
    let t = Instant::now();
    for i in 0..REPS {
        std::hint::black_box(bins(&x[i % 50 * n..][..n]));
    }
    t.elapsed().as_secs_f64() * 1e3 / REPS as f64
}

fn main() {
    let threads: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(1);
    let n = 32768;
    let (four, used) = (FourStepFft::new(n), SymbolFft::new(n));
    let x: Vec<Complex32> = (0..50 * n).map(|i| Complex32::new((i % 1001) as f32, (i % 77) as f32)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let a = time(&x, n, |x| four.bins(x, 19000, 27265));
                let b = time(&x, n, |x| used.bins(x, 19000, 27265));
                println!("four-step {a:.3} ms, used here {b:.3} ms");
            });
        }
    });
}
