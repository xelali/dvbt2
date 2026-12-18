//! DVB-T2 decoder: I/Q samples (file or stream) in, MPEG transport stream out.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use dvbt2::io::{FileSource, SampleFormat, SampleSource, StreamSource};
use dvbt2::{DemodConfig, Demodulator, Effort, FecConfig, FrameCells, PlpDecoder, Profile};

fn usage() -> ! {
    eprintln!(
        "Usage: dvbt2-decode [options] <iq file | ->
  Input: interleaved I/Q samples; '-' reads a stream from stdin (e.g. piped from an SDR tool).
  -o <file>      TS output ('-' for stdout, default <iq file>.ts, stdout for stdin input)
  -u <host:port> send the TS over UDP instead (7 packets per datagram), e.g. 127.0.0.1:7654
  -p <plp>       PLP id (default: first data PLP)
  -F <format>    cs16 | cf32 | cu8 (default: from <iq file>.txt, else cs16)
  -r <Hz>        sample rate (default: from <iq file>.txt, else 9200000)
  -f <Hz>        RF frequency, used to derive the sample clock error from the
                 frequency error (default: from <iq file>.txt)
  -b <MHz>       channel bandwidth: 1.7, 5, 6, 7, 8 (default) or 10
  -s <seconds>   skip the first seconds (files only)
  -n <seconds>   decode only this many seconds (files only)
  -v             report acquisition and every frame
  -e <effort>    low | medium | high (default): LDPC iterations (20 / 30 / 50), second
                 decoding of failed blocks (high), channel interpolation length (low:
                 shorter). Lower effort needs less CPU and loses sensitivity near threshold
  -W             no per carrier noise weighting of the LLRs
  -L / -B        demodulate the T2-Lite / T2-base part (default: T2-base, T2-Lite if the
                 signal has no T2-base frames)
  -d             debug output (per frame synchronisation, LDPC diagnostics)
  -q             no periodic status"
    );
    std::process::exit(1)
}

fn parse<T: std::str::FromStr>(v: String) -> T {
    v.parse().unwrap_or_else(|_| usage())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut input, mut output, mut udp) = (None::<String>, None::<String>, None::<String>);
    let (mut plp, mut format, mut rate, mut freq) = (None, None, None, None);
    let (mut skip, mut length, mut bw_mhz) = (0.0, None, 8.0f64);
    let (mut verbose, mut debug, mut quiet, mut no_weighting) = (false, false, false, false);
    let mut profile = Profile::Auto;
    let mut effort = Effort::High;
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "-o" => output = Some(val()),
            "-u" => udp = Some(val()),
            "-p" => plp = Some(parse(val())),
            "-F" => format = Some(SampleFormat::parse(&val()).unwrap_or_else(|| usage())),
            "-r" => rate = Some(parse(val())),
            "-f" => freq = Some(parse(val())),
            "-b" => bw_mhz = parse(val()),
            "-s" => skip = parse(val()),
            "-n" => length = Some(parse(val())),
            "-v" => verbose = true,
            "-d" => debug = true,
            "-q" => quiet = true,
            "-W" => no_weighting = true,
            "-e" => effort = Effort::parse(&val()).unwrap_or_else(|| usage()),
            "-L" => profile = Profile::Lite,
            "-B" => profile = Profile::Base,
            "-h" | "--help" => usage(),
            "-" => input = Some(a),
            _ if a.starts_with('-') => usage(),
            _ => input = Some(a),
        }
    }
    let input = input.unwrap_or_else(|| usage());
    if dvbt2::t2_sample_rate(bw_mhz * 1e6).is_none() {
        usage();
    }
    // the library's messages: acquisition and configuration (-v), per frame details (-d)
    let level = if debug {
        log::LevelFilter::Trace
    } else if verbose {
        log::LevelFilter::Info
    } else {
        log::LevelFilter::Warn
    };
    log::set_logger(&StderrLogger).ok();
    log::set_max_level(level);

    let mut src: Box<dyn SampleSource> = if input == "-" {
        let rate = rate.unwrap_or(9.2e6);
        Box::new(StreamSource::new(std::io::stdin(), format.unwrap_or(SampleFormat::Cs16), rate, freq))
    } else {
        let path = PathBuf::from(&input);
        let s = FileSource::open(&path, format, rate, freq, skip, length).unwrap_or_else(|e| {
            eprintln!("{input}: {e}");
            std::process::exit(1)
        });
        eprintln!("{input}: {:.2} s", s.remaining() as f64 / s.sample_rate());
        Box::new(s)
    };
    let fs = src.sample_rate();
    eprintln!(
        "input {:.0} S/s, RF {}, {bw_mhz} MHz channel",
        fs,
        src.frequency().map(|f| format!("{f:.0} Hz")).unwrap_or("unknown".into())
    );

    let mut sink: Box<dyn Write + Send> = match (&udp, output.as_deref()) {
        (Some(addr), _) => Box::new(UdpSink::new(addr)),
        (None, Some("-")) => Box::new(std::io::stdout()),
        (None, None) if input == "-" => Box::new(std::io::stdout()),
        (None, o) => {
            let path = o.map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("{input}.ts")));
            Box::new(std::io::BufWriter::new(std::fs::File::create(&path).unwrap_or_else(|e| {
                eprintln!("{}: {e}", path.display());
                std::process::exit(1)
            })))
        }
    };

    keep_memory();
    let t0 = Instant::now();
    let (tx, rx) = crossbeam_channel::bounded::<FrameCells>(2);
    let fec = std::thread::spawn(move || {
        let mut cfg = FecConfig::with_effort(effort);
        cfg.plp = plp;
        cfg.carrier_weighting = !no_weighting;
        let mut dec = PlpDecoder::new(cfg);
        let mut ts = Vec::new();
        let mut shown = false;
        let mut last = dec.stats().clone();
        let mut last_ts = dec.ts_stats().clone();
        for frame in rx {
            let dstats = frame.stats.clone();
            if verbose && frame.frame_no == 1 {
                let p = &frame.post;
                eprintln!(
                    "L1-post: {} PLPs, {} aux streams, {} sub-slices, FEF {:?}",
                    p.plps.len(),
                    p.num_aux,
                    p.sub_slices_per_frame,
                    p.fef
                );
                for (c, d) in p.plps.iter().zip(&p.dynamic.plps) {
                    eprintln!(
                        "  PLP {:3}: type {} payload {} group {} cod {} mod {} rot {} fec {} blocks {} (max {}) interval {} TI {}/{} start {}",
                        c.id, c.typ, c.payload_type, c.group_id, c.cod, c.modulation, c.rotation, c.fec_type,
                        d.num_blocks, c.num_blocks_max, c.frame_interval, c.time_il_type, c.time_il_length, d.start
                    );
                }
            }
            ts.clear();
            let before = dec.stats().clone();
            if let Err(e) = dec.frame(&frame, &mut ts) {
                eprintln!("frame {}: {e}", frame.frame_no);
            }
            let s = dec.stats();
            if !shown
                && let Some(h) = dec.bb_header() {
                    let mode = match h.mode {
                        dvbt2::bbframe::Mode::HighEfficiency => "high efficiency",
                        dvbt2::bbframe::Mode::Normal => "normal",
                    };
                    let kind = if h.ts_gs == 3 { "TS" } else { "generic stream (not supported)" };
                    eprintln!("BB frames: {kind}, {mode} mode, ISSY {}, null packet deletion {}", h.issyi, h.npd);
                    shown = true;
                }
            if verbose {
                let blocks = s.fec_blocks - before.fec_blocks;
                let failed = s.ldpc_failed - before.ldpc_failed;
                eprintln!(
                    "frame {:5}: {blocks} FEC blocks, pilot SNR {:.1} dB, MER {:.1} dB, LDPC {:.1} iterations, {failed} not converged, BCH failed {}",
                    frame.frame_no,
                    dstats.snr_db,
                    s.mer_db,
                    (s.ldpc_iterations - before.ldpc_iterations) as f64 / (blocks - failed).max(1) as f64,
                    s.bch_failed - before.bch_failed
                );
            } else if !quiet && frame.frame_no % 4 == 0 {
                let t = dec.ts_stats();
                eprintln!(
                    "[{:7.1}s] frames {:6}  CFO {:+7.1} Hz  SCO {:+6.2} ppm  SNR {:4.1} dB  MER {:4.1} dB  LDPC it {:4.1}  BCH fail {:3}  packets {:9} (err {})",
                    t0.elapsed().as_secs_f64(),
                    frame.frame_no,
                    dstats.cfo_hz,
                    dstats.sco_ppm,
                    dstats.snr_db,
                    s.mer_db,
                    (s.ldpc_iterations - last.ldpc_iterations) as f64
                        / ((s.fec_blocks - last.fec_blocks) - (s.ldpc_failed - last.ldpc_failed)).max(1) as f64,
                    s.bch_failed - last.bch_failed,
                    t.packets,
                    t.error_packets - last_ts.error_packets
                );
                last = s.clone();
                last_ts = t.clone();
            }
            if sink.write_all(&ts).is_err() {
                eprintln!("TS output closed");
                break;
            }
        }
        sink.flush().ok();
        dec
    });

    let mut cfg = DemodConfig::with_bandwidth(bw_mhz * 1e6);
    cfg.profile = profile;
    cfg.effort = effort;
    let mut demod = Demodulator::new(fs, src.frequency(), cfg).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    let mut frames = 0u64;
    let res = demod.run(src.as_mut(), &mut |f| {
        frames += 1;
        tx.send(f).ok();
    });
    let stats = demod.stats().clone();
    drop(tx);
    let dec = fec.join().unwrap();
    if let Err(e) = res {
        eprintln!("{e}");
    }
    let wall = t0.elapsed().as_secs_f64();
    let s = dec.stats();
    let t = dec.ts_stats();
    eprintln!("\n{frames} T2 frames in {wall:.1} s");
    eprintln!(
        "demodulator: CFO {:+.1} Hz, SCO {:+.3} ppm, pilot SNR {:.1} dB, L1-pre errors {}, L1-post errors {}, resyncs {}, input gaps {}, symbols erased {}",
        stats.cfo_hz, stats.sco_ppm, stats.snr_db, stats.l1_pre_errors, stats.l1_post_errors, stats.resyncs, stats.gaps, stats.destroyed
    );
    eprintln!(
        "FEC: {} blocks, MER {:.1} dB, LDPC not converged {} (avg {:.1} iterations), BCH corrected {} blocks / {} bits, BCH failed {}, retried {} ({} recovered), skipped {}",
        s.fec_blocks,
        s.mer_db,
        s.ldpc_failed,
        s.ldpc_iterations as f64 / (s.fec_blocks - s.ldpc_failed).max(1) as f64,
        s.bch_corrected_blocks,
        s.bch_corrected_bits,
        s.bch_failed,
        s.retried,
        s.retried_ok,
        s.skipped
    );
    eprintln!(
        "TS: {} BB frames ({} header errors), {} packets ({} with errors), {} resyncs",
        t.bbframes, t.bb_crc_errors, t.packets, t.error_packets, t.resyncs
    );
}

/// Prints the library's log messages as they are.
struct StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, r: &log::Record) {
        eprintln!("{}", r.args());
    }
    fn flush(&self) {}
}

/// Writes TS packets to UDP in datagrams of 7 packets.
struct UdpSink {
    sock: std::net::UdpSocket,
    buf: Vec<u8>,
}

impl UdpSink {
    fn new(addr: &str) -> UdpSink {
        let sock = std::net::UdpSocket::bind("0.0.0.0:0").expect("UDP socket");
        sock.connect(addr).unwrap_or_else(|e| {
            eprintln!("{addr}: {e}");
            std::process::exit(1)
        });
        UdpSink { sock, buf: Vec::new() }
    }
}

impl Write for UdpSink {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(data);
        let mut off = 0;
        while self.buf.len() - off >= 7 * 188 {
            // a closed receiver port is not an error for a broadcast style output
            let _ = self.sock.send(&self.buf[off..off + 7 * 188]);
            off += 7 * 188;
        }
        self.buf.drain(..off);
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Has the allocator keep the buffers of the symbols (some 100 kB each, hundreds per frame) instead
/// of returning them to the system: mapping and clearing their pages again costs more than
/// what is done with some of them.
fn keep_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        const M_TRIM_THRESHOLD: i32 = -1;
        const M_MMAP_THRESHOLD: i32 = -3;
        // SAFETY: glibc's documented interface; a refused value changes nothing
        unsafe {
            mallopt(M_TRIM_THRESHOLD, 512 << 20);
            mallopt(M_MMAP_THRESHOLD, 32 << 20);
        }
    }
}
