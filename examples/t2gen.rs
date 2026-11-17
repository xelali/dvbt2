//! Writes a generated DVB-T2 test signal as a recording (cs16 with its .txt sidecar) and the
//! transport stream it carries, e.g. to try the decoder without an SDR:
//!
//!   cargo run --release --example t2gen -- /tmp/t2.cs16
//!   ./target/release/dvbt2-decode /tmp/t2.cs16 && cmp /tmp/t2.cs16.ts /tmp/t2.cs16.sent.ts
//!
//! Options (after the file): frames=N snr=dB cfo=Hz
use dvbt2::testsignal::TestSignal;
use std::io::Write;

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = a.first() else {
        eprintln!("usage: t2gen <out.cs16> [frames=N] [snr=dB] [cfo=Hz]");
        std::process::exit(1)
    };
    let mut sig = TestSignal::default();
    for o in &a[1..] {
        match o.split_once('=') {
            Some(("frames", v)) => sig.frames = v.parse().expect("frames"),
            Some(("snr", v)) => sig.snr_db = Some(v.parse().expect("snr")),
            Some(("cfo", v)) => sig.cfo_hz = v.parse().expect("cfo"),
            _ => panic!("unknown option {o}"),
        }
    }
    let g = sig.generate();
    // 12 bit range like the PlutoSDR captures (the decoder scales cs16 by 1/2048)
    let peak = g.samples.iter().map(|c| c.re.abs().max(c.im.abs())).fold(0.0, f32::max);
    let scale = 2000.0 / peak;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for c in &g.samples {
        f.write_all(&((c.re * scale).round() as i16).to_le_bytes())?;
        f.write_all(&((c.im * scale).round() as i16).to_le_bytes())?;
    }
    std::fs::write(format!("{path}.txt"), format!("format=cs16\nsample_rate={}\nfrequency={}\n", sig.fs_out, sig.rf_hz))?;
    std::fs::write(format!("{path}.sent.ts"), &g.ts)?;
    eprintln!("{path}: {} samples at {} S/s, {} TS packets", g.samples.len(), sig.fs_out, g.ts.len() / 188);
    Ok(())
}
