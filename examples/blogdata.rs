//! Dumps data for illustrations from a capture: per carrier channel power (CSI) and decoder
//! noise, frame cells and derotated FEC block cells of the first PLP.
//! blogdata <iq file> <out dir> [frames]
use dvbt2::io::{FileSource, SampleSource};
use dvbt2::{DemodConfig, Demodulator, FecConfig, PlpDecoder};
use std::io::Write;

fn write_f32(path: &str, v: impl Iterator<Item = f32>) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    for x in v {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = &a[2];
    let frames: u64 = a.get(3).map_or(8, |s| s.parse().unwrap());
    let mut src = FileSource::open(std::path::Path::new(&a[1]), None, None, None, 0.0, None).unwrap();
    let mut demod = Demodulator::new(src.sample_rate(), src.frequency(), DemodConfig::default()).unwrap();
    let mut cfg = FecConfig::default();
    cfg.monitor_points = 200_000;
    let mut dec = PlpDecoder::new(cfg);
    let mut ts = Vec::new();
    let mut done = false;
    let _ = demod.run(&mut src, &mut |f| {
        if done {
            return;
        }
        dec.frame(&f, &mut ts).unwrap();
        if f.frame_no == 1 {
            write_f32(&format!("{out}/frame_cells.f32"), f.cells.iter().take(200_000).flat_map(|c| [c.value().re, c.value().im]));
        }
        if f.frame_no >= frames {
            let k = f.params.k_total;
            let mut sum = vec![0f64; k];
            let mut n = vec![0u32; k];
            for (c, &o) in f.cells.iter().zip(f.origin.iter()) {
                let kk = (o & 0xffff) as usize;
                if kk < k {
                    sum[kk] += c.csi() as f64;
                    n[kk] += 1;
                }
            }
            write_f32(&format!("{out}/csi.f32"), (0..k).map(|i| if n[i] > 0 { (sum[i] / n[i] as f64) as f32 } else { f32::NAN }));
            write_f32(&format!("{out}/carrier_noise.f32"), dec.carrier_noise().iter().copied());
            write_f32(&format!("{out}/points.f32"), dec.points().iter().flat_map(|c| [c.re, c.im]));
            eprintln!("k_total {k}, fft {}, MER {:.1} dB, SNR {:.1} dB, CFO {:.1} Hz, SCO {:.3} ppm", f.params.fft_size, dec.stats().mer_db, f.stats.snr_db, f.stats.cfo_hz, f.stats.sco_ppm);
            done = true;
        }
    });
}
