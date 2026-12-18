//! End to end decoding of generated test signals (no recordings needed).
//! The transport stream out must be exactly the one sent.

use dvbt2::testsignal::{Generated, TestSignal, VecSource};
use dvbt2::{DemodConfig, Demodulator, FecConfig, FrameCells, PlpDecoder};

fn demodulate(sig: &TestSignal, g: &Generated, cfg: DemodConfig) -> (Vec<FrameCells>, dvbt2::DemodStats) {
    let mut src = VecSource::new(g.samples.clone(), sig.fs_out, Some(sig.rf_hz));
    let mut demod = Demodulator::new(sig.fs_out, Some(sig.rf_hz), cfg).unwrap();
    let mut frames = Vec::new();
    demod.run(&mut src, &mut |f| frames.push(f)).unwrap();
    (frames, demod.stats().clone())
}

fn decode(frames: &[FrameCells], cfg: FecConfig) -> (Vec<u8>, dvbt2::FecStats) {
    let mut dec = PlpDecoder::new(cfg);
    let mut ts = Vec::new();
    for f in frames {
        dec.frame(f, &mut ts).unwrap();
    }
    (ts, dec.stats().clone())
}

/// The decoded stream is the sent one from its start, at least up to the packets of the
/// frames delivered but the last.
fn check(sig: &TestSignal, g: &Generated, frames: &[FrameCells], ts: &[u8]) {
    assert!(frames.len() + 1 >= sig.frames, "{} of {} frames", frames.len(), sig.frames);
    assert!(!ts.is_empty());
    assert!(ts.len() <= g.ts.len());
    assert!(ts == &g.ts[..ts.len()], "the transport stream differs from the one sent");
    let min = g.packets_by_frame[frames.len() - 2] * 188;
    assert!(ts.len() >= min, "{} packets, at least {} expected", ts.len() / 188, min / 188);
}

#[test]
fn default_signal() {
    let sig = TestSignal::default();
    let g = sig.generate();
    let (frames, dstats) = demodulate(&sig, &g, DemodConfig::default());
    let (ts, fstats) = decode(&frames, FecConfig::default());
    eprintln!(
        "{} frames, CFO {:.1} Hz, SCO {:.2} ppm, SNR {:.1} dB, MER {:.1} dB, {} blocks, {} packets",
        frames.len(),
        dstats.cfo_hz,
        dstats.sco_ppm,
        dstats.snr_db,
        fstats.mer_db,
        fstats.fec_blocks,
        ts.len() / 188
    );
    check(&sig, &g, &frames, &ts);
    assert_eq!(fstats.bch_failed, 0);
    assert!((dstats.cfo_hz - sig.cfo_hz).abs() < 20.0, "CFO {} Hz", dstats.cfo_hz);
    assert!((dstats.sco_ppm + sig.cfo_hz / sig.rf_hz * 1e6).abs() < 0.5, "SCO {} ppm", dstats.sco_ppm);
}

/// Other modes: 2K (8 P2 symbols), QPSK 1/2 16K LDPC without rotation, 7 MHz channel at the
/// T2 rate with a clock error independent of the frequency error; 32K 256QAM.
#[test]
fn other_modes() {
    use dvbt2::params::*;
    let cases = [
        TestSignal {
            fft: FftMode::K2,
            gi: GuardInterval::G1_16,
            pp: PilotPattern::PP2,
            l_data: 30,
            constellation: Constellation::Qpsk,
            rotation: false,
            fec: FecType::Short,
            rate: CodeRate::R1_2,
            blocks: 4,
            frames: 5,
            bandwidth_hz: 7e6,
            fs_out: 8e6,
            cfo_hz: -1500.0,
            sco_ppm: Some(12.0),
            ..Default::default()
        },
        TestSignal {
            fft: FftMode::K32,
            gi: GuardInterval::G1_128,
            pp: PilotPattern::PP7,
            l_data: 3,
            constellation: Constellation::Qam256,
            rotation: true,
            fec: FecType::Normal,
            rate: CodeRate::R2_3,
            blocks: 4,
            frames: 4,
            snr_db: Some(30.0),
            ..Default::default()
        },
    ];
    for sig in cases {
        let g = sig.generate();
        let mut cfg = DemodConfig::with_bandwidth(sig.bandwidth_hz);
        cfg.effort = dvbt2::Effort::High;
        let (frames, _) = demodulate(&sig, &g, cfg);
        let (ts, fstats) = decode(&frames, FecConfig::default());
        check(&sig, &g, &frames, &ts);
        assert_eq!(fstats.bch_failed, 0, "{:?}", sig.fft);
    }
}

/// The push interface gives the same stream as the pull interface, with the samples pushed in
/// odd sized pieces.
#[test]
fn push_interface_same_output() {
    let sig = TestSignal { frames: 4, ..Default::default() };
    let g = sig.generate();
    let (pulled, _) = demodulate(&sig, &g, DemodConfig::default());
    let mut push = dvbt2::PushDemodulator::new(Demodulator::new(sig.fs_out, Some(sig.rf_hz), DemodConfig::default()).unwrap()).unwrap();
    let mut pushed = Vec::new();
    let (mut pos, mut n) = (0, 1000);
    while pos < g.samples.len() {
        let end = (pos + n).min(g.samples.len());
        push.push(g.samples[pos..end].to_vec()).unwrap();
        pushed.extend(push.frames());
        pos = end;
        n = n * 7 % 100_001 + 1;
    }
    let (rest, _) = push.finish().unwrap();
    pushed.extend(rest);
    assert_eq!(pulled.len(), pushed.len());
    // the front end applies its corrections from where the input was read so far: the cells
    // differ a little with the read sizes, the decoded stream does not
    assert!(decode(&pulled, FecConfig::default()).0 == decode(&pushed, FecConfig::default()).0);
}

/// Decoding in a caller's thread pool gives the same result as in the global pool.
#[test]
fn thread_pool_same_output() {
    let sig = TestSignal { frames: 4, ..Default::default() };
    let g = sig.generate();
    let pool = std::sync::Arc::new(dvbt2::rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap());
    let (a, _) = demodulate(&sig, &g, DemodConfig::default());
    let mut cfg = DemodConfig::default();
    cfg.thread_pool = Some(pool.clone());
    let (b, _) = demodulate(&sig, &g, cfg);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert!(x.cells == y.cells, "frame {}: different cells", x.frame_no);
    }
    let mut fcfg = FecConfig::default();
    fcfg.thread_pool = Some(pool);
    assert!(decode(&a, FecConfig::default()).0 == decode(&b, fcfg).0);
}

/// Near the threshold the decoder must deliver the packets it could decode as they were
/// sent, and mark the others with the transport error indicator: never packets that differ
/// silently. (Packets of frames whose BB header was lost are missing.)
#[test]
fn low_snr_no_silent_errors() {
    let sig = TestSignal { snr_db: Some(8.3), echo: None, ..Default::default() };
    let g = sig.generate();
    let (frames, _) = demodulate(&sig, &g, DemodConfig::default());
    let (ts, fstats) = decode(&frames, FecConfig::default());
    let sent: std::collections::HashMap<&[u8], usize> = g.ts.chunks(188).enumerate().map(|(i, p)| (p, i)).collect();
    let (mut last, mut good) = (None, 0);
    for (i, p) in ts.chunks(188).enumerate() {
        if p[1] & 0x80 != 0 {
            continue;
        }
        let n = *sent.get(p).unwrap_or_else(|| panic!("packet {i} was not sent, and has no error indicator"));
        assert!(last.is_none_or(|l| n > l), "packet {i} out of order");
        last = Some(n);
        good += 1;
    }
    eprintln!("{} of {} blocks failed; {good} good packets of {}", fstats.bch_failed, fstats.fec_blocks, ts.len() / 188);
    assert!(fstats.bch_failed > 0 && good > 0, "the SNR should be at the threshold");
}
