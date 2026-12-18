use dvbt2::dsp::Resampler;
use dvbt2::io::{FileSource, SampleSource};
use dvbt2::p1::P1Detector;
use dvbt2::params::T2_SAMPLE_RATE;
use std::path::Path;

fn main() {
    // p1scan <file> [skip seconds] [length seconds]
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let skip = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(0.0);
    let length = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let mut src = FileSource::open(Path::new(path), None, None, None, skip, Some(length)).unwrap();
    let mut raw = Vec::new();
    while src.read(&mut raw, 1 << 20).unwrap() > 0 {}
    let mut rs = Resampler::new(src.sample_rate() / T2_SAMPLE_RATE, 0.427 * T2_SAMPLE_RATE / src.sample_rate());
    let mut x = Vec::new();
    rs.process(&raw, &mut x);
    let p = P1Detector::new();
    let hits = p.detect_all(&x, 0.3);
    // group hits into peaks
    let mut peaks: Vec<(usize, f32)> = Vec::new();
    for (s, m) in hits {
        match peaks.last_mut() {
            Some(l) if s < l.0 + 1000 => { if m > l.1 { *l = (s, m); } }
            _ => peaks.push((s, m)),
        }
    }
    let mut prev = 0;
    for &(s, m) in &peaks {
        let Some(det) = p.detect(&x[s.saturating_sub(100)..(s + 2200).min(x.len())], 0.3) else { continue };
        let s0 = s.saturating_sub(100) + det.pos;
        let dec = p.decode(&x[s0..s0 + 2048], det.cfo_frac, 10);
        println!("P1 at {s0} (+{}), metric {m:.3}, frac cfo {:.1} Hz, decode {:?}", s0 - prev, det.cfo_frac * T2_SAMPLE_RATE,
            dec.map(|(sig, cfo, q)| (sig.preamble, sig.fft, sig.mixed, cfo * T2_SAMPLE_RATE, q)));
        prev = s0;
    }
}
