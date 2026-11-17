//! Lists the services of a multiplex: decodes a recording (or a stream on stdin) and reads
//! the service information of the transport stream with the `mpegts` crate.
//!
//!   cargo run --release --example services -- <iq file>
//!   rtl_sdr ... | cargo run --release --example services -- - cu8 2400000 <RF Hz> [bandwidth Hz]
use dvbt2::io::{FileSource, SampleFormat, SampleSource, StreamSource};
use dvbt2::{DemodConfig, Demodulator, FecConfig, PlpDecoder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut src: Box<dyn SampleSource> = match a.first().map(String::as_str) {
        Some("-") => {
            let format = SampleFormat::parse(a.get(1).ok_or("format")?).ok_or("format: cs16, cf32, cu8")?;
            Box::new(StreamSource::new(std::io::stdin(), format, a.get(2).ok_or("rate")?.parse()?, a.get(3).map(|f| f.parse()).transpose()?))
        }
        Some(path) => Box::new(FileSource::open(path.as_ref(), None, None, None, 0.0, Some(10.0))?),
        None => return Err("usage: services <iq file> | - <format> <rate> [RF] [bandwidth]".into()),
    };
    let bandwidth = a.get(4).map(|b| b.parse()).transpose()?.unwrap_or(8e6);

    let mut demod = Demodulator::new(src.sample_rate(), src.frequency(), DemodConfig::with_bandwidth(bandwidth))?;
    // stop once the service list is complete (or after 10 s of signal)
    let stop = demod.stop_handle();
    let mut plp = PlpDecoder::new(FecConfig::default());
    let mut psi = mpegts::Demux::new();
    let mut ts = Vec::new();
    demod.run(src.as_mut(), &mut |frame| {
        ts.clear();
        if let Err(e) = plp.frame(&frame, &mut ts) {
            eprintln!("{e}");
        }
        psi.push(&ts);
        let programs = psi.programs();
        if frame.frame_no > 40 || (!programs.is_empty() && programs.iter().all(|p| !p.name.is_empty() && p.now.is_some())) {
            stop.stop();
        }
    })?;

    println!("network: {}  ({} packets, {} with errors)", psi.network_name, plp.ts_stats().packets, plp.ts_stats().error_packets);
    for p in psi.programs() {
        let now = p.now.as_ref().map(|e| e.name.as_str()).unwrap_or("");
        println!("{:5}  {:<24} {:<6} {}", p.number, p.label(), if p.is_tv() { "TV" } else if p.is_radio() { "radio" } else { "data" }, now);
    }
    Ok(())
}
