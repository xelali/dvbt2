//! Writes the decoded transport stream to a file (from a TS subscription).

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use crossbeam_channel::Receiver;

pub struct Recorder {
    pub path: PathBuf,
    bytes: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Recorder {
    pub fn start(ts: Receiver<Arc<Vec<u8>>>, frequency: f64) -> std::io::Result<Recorder> {
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let path = PathBuf::from(format!("dvbt2_{:.0}MHz_{secs}.ts", frequency / 1e6));
        let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&path)?);
        let bytes = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (b, s) = (bytes.clone(), stop.clone());
        let thread = std::thread::spawn(move || {
            while !s.load(Ordering::SeqCst) {
                if let Ok(chunk) = ts.recv_timeout(Duration::from_millis(200)) {
                    if f.write_all(&chunk).is_err() {
                        break;
                    }
                    b.fetch_add(chunk.len() as u64, Ordering::Relaxed);
                }
            }
            f.flush().ok();
        });
        Ok(Recorder { path, bytes, stop, thread: Some(thread) })
    }

    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            t.join().ok();
        }
    }
}
