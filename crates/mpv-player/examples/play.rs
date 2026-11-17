//! Plays a file through the player's pipe (paced at `rate` bytes/s), printing stats:
//! play file.ts [bytes_per_second] [seconds]
//! AUDIO=1 plays the audio; MPV_OPTS="name=value;..." sets further mpv options; PROGRAM=n
//! filters a multiplex to one program; BURST=s delivers the input in bursts of s seconds.
use std::io::{Read, Write};
use std::time::{Duration, Instant};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let rate: f64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(4e6);
    let secs: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let options = std::env::var("MPV_OPTS")
        .unwrap_or_default()
        .split(';')
        .filter_map(|kv| kv.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    let cfg = mpv_player::Config { audio: std::env::var("AUDIO").is_ok(), options, ..Default::default() };
    let (p, mut pipe) = match mpv_player::Player::start(&cfg, || {}) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("start: {e}");
            std::process::exit(1)
        }
    };
    let mut f = std::fs::File::open(&a[1]).expect("open");
    let t0 = Instant::now();
    let mut sent = 0usize;
    let mut buf = vec![0u8; 188 * 700];
    let mut filter = std::env::var("PROGRAM").ok().and_then(|p| p.parse().ok()).map(mpegts::ProgramFilter::new);
    let burst: f64 = std::env::var("BURST").ok().and_then(|b| b.parse().ok()).unwrap_or(0.0);
    let mut out = Vec::new();
    let mut last = Instant::now();
    while t0.elapsed().as_secs_f64() < secs {
        let mut at = sent as f64 / rate;
        if burst > 0.0 {
            at = (at / burst).floor() * burst;
        }
        let due = t0 + Duration::from_secs_f64(at);
        if due > Instant::now() {
            std::thread::sleep(due - Instant::now());
        }
        let n = f.read(&mut buf).unwrap_or(0);
        if n == 0 {
            break;
        }
        let data: &[u8] = match filter.as_mut() {
            Some(f) => {
                out.clear();
                f.push(&buf[..n], &mut out);
                &out
            }
            None => &buf[..n],
        };
        if pipe.write_all(data).is_err() {
            break;
        }
        sent += n;
        if last.elapsed() > Duration::from_secs(1) {
            last = Instant::now();
            let s = p.stats();
            let fr = p.frame().map(|f| (f.serial, f.width, f.height));
            if std::env::var("TIMING").is_ok() {
                let g = |n: &str| p.property_f64(n).unwrap_or(f64::NAN);
                println!(
                    "{:5.1}s time-pos {:8.3} cache-time {:8.3} cache-dur {:6.3} speed {:.4} waiting {}",
                    t0.elapsed().as_secs_f64(),
                    g("time-pos"),
                    g("demuxer-cache-time"),
                    g("demuxer-cache-duration"),
                    s.speed,
                    s.waiting
                );
            } else {
                println!("{:5.1}s frame {:?} {:?}", t0.elapsed().as_secs_f64(), fr, s);
            }
        }
    }
    for l in p.log() {
        println!("log: {l}");
    }
}
