//! DVB-T2 receiver with a video preview, tuning controls and signal analysis.
//!
//!   dvbt2-gui [options] host:port | recording
//!
//! host:port is an `airspy_tcp` server (tools/airspy_tcp.c); a recording (with its .txt
//! sidecar) is played in real time, looped.

mod app;
mod receiver;
mod recorder;
mod source;
mod teletext;
mod video;

use std::path::PathBuf;

use airspy_net::Gain;
use dvbt2::params::Effort;

fn usage() -> ! {
    eprintln!(
        "usage: dvbt2-gui [options] host:port | recording
  -f MHz        frequency (network input; default 570)
  -g GAIN       Airspy gain: lN linearity, sN sensitivity (0-21), mLNA,MIX,VGA, agc (default l15)
  -T            bias tee on
  -b MHz        channel bandwidth (default 8)
  -p PLP        PLP id (default: first data PLP)
  -P SERVICE    program (service id) to play first (default: first TV service)
  -t PAGE       open teletext at a page (100; subtitles: usually 888)
  -e EFFORT     low | medium | high (default high)
  -r RATE       sample rate of a recording without sidecar
  --no-audio    video only
  --no-hwaccel  software video decoding (mpv)"
    );
    std::process::exit(1)
}

fn parse_gain(s: &str) -> Option<Gain> {
    Some(match s.as_bytes().first()? {
        b'l' => Gain::Linearity(s[1..].parse().ok()?),
        b's' => Gain::Sensitivity(s[1..].parse().ok()?),
        b'm' => {
            let v: Vec<u8> = s[1..].split(',').map(|x| x.parse().ok()).collect::<Option<_>>()?;
            if v.len() != 3 {
                return None;
            }
            Gain::Manual { lna: v[0], mixer: v[1], vga: v[2] }
        }
        b'a' => Gain::Agc,
        _ => return None,
    })
}

fn main() -> eframe::Result {
    receiver::install_logger();
    let mut args = std::env::args().skip(1);
    let (mut freq, mut gain, mut bias, mut bw, mut plp, mut effort, mut rate) = (570.0, Gain::Linearity(15), false, 8.0, None, Effort::High, None);
    let (mut audio, mut hwaccel, mut target, mut program, mut teletext) = (true, true, None, None, None);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "-f" => freq = val().parse().unwrap_or_else(|_| usage()),
            "-g" => gain = parse_gain(&val()).unwrap_or_else(|| usage()),
            "-T" => bias = true,
            "-b" => bw = val().parse().unwrap_or_else(|_| usage()),
            "-p" => plp = Some(val().parse().unwrap_or_else(|_| usage())),
            "-P" => program = Some(val().parse().unwrap_or_else(|_| usage())),
            "-t" => teletext = Some(u16::from_str_radix(&val(), 16).ok().filter(|p| (0x100..=0x899).contains(p)).unwrap_or_else(|| usage())),
            "-e" => effort = Effort::parse(&val()).unwrap_or_else(|| usage()),
            "-r" => rate = Some(val().parse().unwrap_or_else(|_| usage())),
            "--no-audio" => audio = false,
            "--no-hwaccel" => hwaccel = false,
            "-h" | "--help" => usage(),
            _ if !a.starts_with('-') => target = Some(a),
            _ => usage(),
        }
    }
    let target = target.unwrap_or_else(|| usage());
    let path = PathBuf::from(&target);
    let input = if path.exists() {
        source::Input::File { path, rate, freq: None }
    } else if target.contains(':') {
        source::Input::Network(target)
    } else {
        eprintln!("{target}: no such file, and not host:port");
        std::process::exit(1)
    };
    let options = app::Options {
        input,
        tuner: source::Tuner { frequency: freq * 1e6, gain, bias_tee: bias },
        settings: receiver::DecoderSettings { bandwidth_mhz: bw, plp, effort, profile: dvbt2::Profile::Auto },
        audio,
        hwaccel,
        program,
        teletext,
    };
    let native = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1680.0, 960.0]).with_title("DVB-T2 receiver"),
        ..Default::default()
    };
    eframe::run_native("dvbt2-gui", native, Box::new(|cc| Ok(Box::new(app::App::new(options, cc.egui_ctx.clone())))))
}
