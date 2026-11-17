//! Program playback: the decoded transport stream, filtered to the selected program, is
//! played by an embedded mpv (audio to the system output, video frames rendered into memory
//! and shown by the GUI). mpv synchronises video to the audio clock and the player holds the
//! live latency constant.

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crossbeam_channel::Receiver;
use mpv_player::{Config, Frame, Player, Stats};

#[derive(Clone, Debug, PartialEq)]
pub struct PlayOptions {
    pub program: u16,
    pub audio: bool,
    /// Audio stream index within the program (0-based).
    pub audio_track: usize,
    pub hwaccel: bool,
    pub volume: f64,
}

pub struct Video {
    player: Option<Player>,
    stop: Arc<AtomicBool>,
    feeder: Option<std::thread::JoinHandle<()>>,
}

impl Video {
    /// Starts playback of a program from a TS subscription; `repaint` is called when a new
    /// frame is ready.
    pub fn start(ts: Receiver<Arc<Vec<u8>>>, o: &PlayOptions, repaint: impl Fn() + Send + 'static) -> Result<Video, String> {
        let cfg = Config {
            audio: o.audio,
            audio_track: o.audio_track + 1,
            hwdec: o.hwaccel,
            buffer: 0.8,
            volume: o.volume,
            live_sync: std::env::var("DVBT2_NO_LIVE_SYNC").is_err(),
            // further mpv options for experiments: DVBT2_MPV_OPTS="name=value;name=value"
            options: std::env::var("DVBT2_MPV_OPTS")
                .unwrap_or_default()
                .split(';')
                .filter_map(|kv| kv.split_once('=').map(|(k, v)| (k.trim().to_string(), v.trim().to_string())))
                .collect(),
        };
        let (player, mut pipe) = Player::start(&cfg, repaint)?;
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let program = o.program;
        let feeder = std::thread::Builder::new()
            .name("video-feed".into())
            .spawn(move || {
                let mut filter = mpegts::ProgramFilter::new(program);
                let mut out = Vec::new();
                while !st.load(Ordering::SeqCst) {
                    let Ok(chunk) = ts.recv_timeout(Duration::from_millis(200)) else { continue };
                    out.clear();
                    filter.push(&chunk, &mut out);
                    if !out.is_empty() && pipe.write_all(&out).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Video { player: Some(player), stop, feeder: Some(feeder) })
    }

    fn player(&self) -> &Player {
        self.player.as_ref().expect("player")
    }

    pub fn frame(&self) -> Option<Frame> {
        self.player().frame()
    }

    pub fn set_render_size(&self, w: usize, h: usize) {
        self.player().set_render_size(w, h);
    }

    pub fn stats(&self) -> Stats {
        self.player().stats()
    }

    pub fn set_volume(&self, v: f64) {
        self.player().set_volume(v);
    }

    pub fn log(&self) -> Vec<String> {
        self.player().log()
    }
}

impl Drop for Video {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // mpv first: closing its end of the pipe releases a feeder blocked in a write
        self.player.take();
        if let Some(f) = self.feeder.take() {
            f.join().ok();
        }
    }
}
