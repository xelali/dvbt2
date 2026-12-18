//! Times the resampler (10 MS/s in, 9.14 MS/s out).
use dvbt2::dsp::Resampler;
use num_complex::Complex32;
fn main() {
    let mut r = Resampler::new(10.0 / (64.0 / 7.0), 0.39);
    let x: Vec<Complex32> = (0..4096).map(|i| Complex32::new((i % 97) as f32, (i % 31) as f32)).collect();
    let mut out = Vec::new();
    let mut n = 0;
    let t = std::time::Instant::now();
    for _ in 0..1600 {
        out.clear();
        r.process(&x, &mut out);
        n += out.len();
    }
    println!("{:.1} ns per output", t.elapsed().as_secs_f64() * 1e9 / n as f64);
}
