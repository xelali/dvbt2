//! Embedded libmpv playback of a live byte stream (e.g. an MPEG transport stream).
//!
//! mpv demultiplexes, decodes and synchronises: audio goes to the system output and sets the
//! clock, video frames are rendered (software render API) into memory at the time mpv wants
//! them shown, for the application to display. The stream is written into a pipe that mpv
//! reads. For live input the player holds the buffered duration near a target by adjusting
//! the playback speed slightly (clock drift between the source and the sound card), and
//! rebuffers when the input runs dry.

mod ffi;

use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_void};
use std::io::PipeWriter;
use std::os::fd::IntoRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub audio: bool,
    /// Audio track (1-based among the audio tracks; 0: mpv's choice).
    pub audio_track: usize,
    /// Hardware decoding (with copy back to memory), falls back to software.
    pub hwdec: bool,
    /// Buffered duration (s) to reach before playback starts or resumes, and to hold during
    /// playback.
    pub buffer: f64,
    /// Volume 0..=100.
    pub volume: f64,
    /// Hold the buffered duration at `buffer` with small speed changes (live input).
    pub live_sync: bool,
    /// Further mpv options (name, value).
    pub options: Vec<(String, String)>,
}

impl Default for Config {
    fn default() -> Self {
        Config { audio: true, audio_track: 0, hwdec: true, buffer: 0.8, volume: 100.0, live_sync: true, options: Vec::new() }
    }
}

/// A rendered video frame: RGBA (alpha 255), `width * height * 4` bytes.
#[derive(Clone)]
pub struct Frame {
    pub serial: u64,
    pub width: usize,
    pub height: usize,
    pub rgba: Arc<Vec<u8>>,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Seconds of stream buffered ahead of playback.
    pub buffered: f64,
    pub speed: f64,
    /// Audio/video difference (s) as measured by mpv.
    pub avsync: f64,
    pub fps: f64,
    pub dropped_frames: i64,
    pub waiting: bool,
    pub video: String,
    pub audio: String,
}

struct Handle(*mut ffi::mpv_handle);
// libmpv client handles are thread safe
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

struct Signal {
    pending: Mutex<bool>,
    cv: Condvar,
}

unsafe extern "C" fn on_update(ctx: *mut c_void) {
    let s = unsafe { &*(ctx as *const Signal) };
    *s.pending.lock().unwrap() = true;
    s.cv.notify_one();
}

pub struct Player {
    mpv: Arc<Handle>,
    frame: Arc<Mutex<Option<Frame>>>,
    size: Arc<(AtomicU64, AtomicBool)>,
    signal: Arc<Signal>,
    stop: Arc<AtomicBool>,
    threads: Vec<std::thread::JoinHandle<()>>,
    log: Arc<Mutex<VecDeque<String>>>,
    speed: Arc<Mutex<f64>>,
}

fn cstr(s: &str) -> CString {
    CString::new(s).unwrap_or_default()
}

fn check(r: i32, what: &str) -> Result<(), String> {
    if r >= 0 {
        Ok(())
    } else {
        let e = unsafe { CStr::from_ptr(ffi::mpv_error_string(r)) }.to_string_lossy();
        Err(format!("{what}: {e}"))
    }
}

impl Handle {
    fn option(&self, k: &str, v: &str) -> Result<(), String> {
        check(unsafe { ffi::mpv_set_option_string(self.0, cstr(k).as_ptr(), cstr(v).as_ptr()) }, &format!("option {k}={v}"))
    }

    fn set(&self, k: &str, v: &str) -> Result<(), String> {
        check(unsafe { ffi::mpv_set_property_string(self.0, cstr(k).as_ptr(), cstr(v).as_ptr()) }, &format!("property {k}={v}"))
    }

    fn get_f64(&self, k: &str) -> Option<f64> {
        let mut v = 0f64;
        let r = unsafe { ffi::mpv_get_property(self.0, cstr(k).as_ptr(), ffi::MPV_FORMAT_DOUBLE, &mut v as *mut f64 as *mut c_void) };
        (r >= 0).then_some(v)
    }

    fn get_i64(&self, k: &str) -> Option<i64> {
        let mut v = 0i64;
        let r = unsafe { ffi::mpv_get_property(self.0, cstr(k).as_ptr(), ffi::MPV_FORMAT_INT64, &mut v as *mut i64 as *mut c_void) };
        (r >= 0).then_some(v)
    }

    fn get_flag(&self, k: &str) -> Option<bool> {
        let mut v = 0i32;
        let r = unsafe { ffi::mpv_get_property(self.0, cstr(k).as_ptr(), ffi::MPV_FORMAT_FLAG, &mut v as *mut i32 as *mut c_void) };
        (r >= 0).then_some(v != 0)
    }

    fn get_string(&self, k: &str) -> Option<String> {
        let mut p: *mut std::ffi::c_char = std::ptr::null_mut();
        // MPV_FORMAT_STRING (1): mpv allocates the string, freed with mpv_free
        let r = unsafe { ffi::mpv_get_property(self.0, cstr(k).as_ptr(), 1, &mut p as *mut _ as *mut c_void) };
        if r < 0 || p.is_null() {
            return None;
        }
        let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
        unsafe { mpv_free(p as *mut c_void) };
        Some(s)
    }

    fn command(&self, args: &[&str]) -> Result<(), String> {
        let owned: Vec<CString> = args.iter().map(|a| cstr(a)).collect();
        let mut ptrs: Vec<*const std::ffi::c_char> = owned.iter().map(|c| c.as_ptr()).collect();
        ptrs.push(std::ptr::null());
        check(unsafe { ffi::mpv_command(self.0, ptrs.as_mut_ptr()) }, &format!("command {}", args.join(" ")))
    }
}

#[link(name = "mpv")]
unsafe extern "C" {
    fn mpv_free(data: *mut c_void);
}

impl Player {
    /// Starts a player; the stream is written to the returned pipe. `on_frame` is called (on
    /// the render thread) whenever a new frame is available.
    pub fn start(cfg: &Config, on_frame: impl Fn() + Send + 'static) -> Result<(Player, PipeWriter), String> {
        let h = unsafe { ffi::mpv_create() };
        if h.is_null() {
            return Err("mpv_create failed".into());
        }
        let mpv = Arc::new(Handle(h));
        let b = format!("{:.2}", cfg.buffer);
        let mut opts: Vec<(&str, String)> = vec![
            ("vo", "libmpv".into()),
            ("terminal", "no".into()),
            ("input-default-bindings", "no".into()),
            ("idle", "yes".into()),
            ("hwdec", if cfg.hwdec { "vaapi-copy,auto-copy" } else { "no" }.into()),
            ("deinterlace", "auto".into()),
            ("cache", "yes".into()),
            ("cache-pause", "yes".into()),
            ("cache-pause-initial", "yes".into()),
            ("cache-pause-wait", b.clone()),
            ("demuxer-readahead-secs", "10".into()),
            ("audio-pitch-correction", "no".into()),
            ("audio-client-name", "dvbt2-gui".into()),
            ("volume", format!("{:.0}", cfg.volume)),
            ("aid", if !cfg.audio { "no".into() } else if cfg.audio_track == 0 { "auto".into() } else { cfg.audio_track.to_string() }),
            ("sid", "no".into()),
        ];
        for (k, v) in &cfg.options {
            opts.push((k.as_str(), v.clone()));
        }
        for (k, v) in &opts {
            mpv.option(k, v)?;
        }
        check(unsafe { ffi::mpv_initialize(h) }, "mpv_initialize")?;
        unsafe { ffi::mpv_request_log_messages(h, cstr("error").as_ptr()) };

        let stop = Arc::new(AtomicBool::new(false));
        let frame = Arc::new(Mutex::new(None));
        let size = Arc::new((AtomicU64::new((1280u64 << 32) | 720), AtomicBool::new(false)));
        let signal = Arc::new(Signal { pending: Mutex::new(false), cv: Condvar::new() });
        let log = Arc::new(Mutex::new(VecDeque::new()));
        let speed = Arc::new(Mutex::new(1.0));
        let mut threads = Vec::new();

        // render thread: owns the render context
        {
            let (mpv, stop, frame, size, signal) = (mpv.clone(), stop.clone(), frame.clone(), size.clone(), signal.clone());
            let (ready_tx, ready_rx) = std::sync::mpsc::channel();
            threads.push(std::thread::Builder::new().name("mpv-render".into()).spawn(move || {
                render_thread(mpv, stop, frame, size, signal, ready_tx, on_frame)
            }).map_err(|e| e.to_string())?);
            ready_rx.recv().map_err(|_| "render thread failed".to_string())??;
        }
        // events: log messages
        {
            let (mpv, stop, log) = (mpv.clone(), stop.clone(), log.clone());
            threads.push(std::thread::Builder::new().name("mpv-events".into()).spawn(move || event_thread(mpv, stop, log)).map_err(|e| e.to_string())?);
        }
        // live latency: hold the buffered duration near the target
        if cfg.live_sync {
            let (mpv, stop, speed) = (mpv.clone(), stop.clone(), speed.clone());
            let target = cfg.buffer;
            threads.push(std::thread::Builder::new().name("mpv-live".into()).spawn(move || live_thread(mpv, stop, speed, target)).map_err(|e| e.to_string())?);
        }

        let (reader, writer) = std::io::pipe().map_err(|e| e.to_string())?;
        let fd = reader.into_raw_fd();
        mpv.command(&["loadfile", &format!("fdclose://{fd}")])?;
        Ok((Player { mpv, frame, size, signal, stop, threads, log, speed }, writer))
    }

    /// Size (pixels) to render the video at (the picture keeps its aspect, letterboxed).
    pub fn set_render_size(&self, width: usize, height: usize) {
        // multiples of 16 pixels keep the rows 64 byte aligned
        let w = (width.clamp(64, 3840) / 16 * 16) as u64;
        let h = height.clamp(36, 2160) as u64;
        let v = (w << 32) | h;
        if self.size.0.swap(v, Ordering::SeqCst) != v {
            self.size.1.store(true, Ordering::SeqCst);
            on_update_rust(&self.signal);
        }
    }

    /// The latest frame.
    pub fn frame(&self) -> Option<Frame> {
        self.frame.lock().unwrap().clone()
    }

    pub fn set_volume(&self, v: f64) {
        self.mpv.set("volume", &format!("{:.0}", v.clamp(0.0, 100.0))).ok();
    }

    pub fn set_mute(&self, m: bool) {
        self.mpv.set("mute", if m { "yes" } else { "no" }).ok();
    }

    pub fn stats(&self) -> Stats {
        let m = &self.mpv;
        Stats {
            buffered: m.get_f64("demuxer-cache-duration").unwrap_or(0.0),
            speed: *self.speed.lock().unwrap(),
            avsync: m.get_f64("avsync").unwrap_or(0.0),
            fps: m.get_f64("estimated-vf-fps").unwrap_or(0.0),
            dropped_frames: m.get_i64("frame-drop-count").unwrap_or(0) + m.get_i64("decoder-frame-drop-count").unwrap_or(0),
            waiting: m.get_flag("paused-for-cache").unwrap_or(false),
            video: match (m.get_string("video-format"), m.get_i64("video-params/w"), m.get_i64("video-params/h")) {
                (Some(f), Some(w), Some(h)) if w > 0 => format!(
                    "{f} {w}x{h}{}",
                    m.get_string("hwdec-current").filter(|s| !s.is_empty() && s != "no").map(|s| format!(" ({s})")).unwrap_or_default()
                ),
                _ => String::new(),
            },
            audio: format!(
                "{} {} Hz {}",
                m.get_string("audio-codec-name").unwrap_or_default(),
                m.get_i64("audio-params/samplerate").unwrap_or(0),
                m.get_string("audio-params/hr-channels").unwrap_or_default()
            ),
        }
    }

    /// Any numeric mpv property (for diagnostics).
    pub fn property_f64(&self, name: &str) -> Option<f64> {
        self.mpv.get_f64(name)
    }

    /// Warnings and errors reported by mpv (oldest first).
    pub fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().iter().cloned().collect()
    }
}

fn on_update_rust(s: &Signal) {
    *s.pending.lock().unwrap() = true;
    s.cv.notify_one();
}

impl Drop for Player {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        on_update_rust(&self.signal);
        unsafe { ffi::mpv_wakeup(self.mpv.0) };
        for t in self.threads.drain(..) {
            t.join().ok();
        }
        // all other users of the handle have stopped
        unsafe { ffi::mpv_terminate_destroy(self.mpv.0) };
    }
}

fn render_thread(
    mpv: Arc<Handle>,
    stop: Arc<AtomicBool>,
    frame: Arc<Mutex<Option<Frame>>>,
    size: Arc<(AtomicU64, AtomicBool)>,
    signal: Arc<Signal>,
    ready: std::sync::mpsc::Sender<Result<(), String>>,
    on_frame: impl Fn(),
) {
    let mut ctx: *mut ffi::mpv_render_context = std::ptr::null_mut();
    let api = cstr("sw");
    let mut params = [
        ffi::mpv_render_param { type_: ffi::MPV_RENDER_PARAM_API_TYPE, data: api.as_ptr() as *mut c_void },
        ffi::mpv_render_param { type_: ffi::MPV_RENDER_PARAM_INVALID, data: std::ptr::null_mut() },
    ];
    if let Err(e) = check(unsafe { ffi::mpv_render_context_create(&mut ctx, mpv.0, params.as_mut_ptr()) }, "render context") {
        ready.send(Err(e)).ok();
        return;
    }
    unsafe { ffi::mpv_render_context_set_update_callback(ctx, Some(on_update), Arc::as_ptr(&signal) as *mut c_void) };
    ready.send(Ok(())).ok();
    let format = cstr("rgb0");
    let mut serial = 0u64;
    let mut buf: Vec<u8> = Vec::new();
    while !stop.load(Ordering::SeqCst) {
        {
            let mut p = signal.pending.lock().unwrap();
            while !*p && !stop.load(Ordering::SeqCst) {
                p = signal.cv.wait_timeout(p, Duration::from_millis(100)).unwrap().0;
            }
            *p = false;
        }
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let flags = unsafe { ffi::mpv_render_context_update(ctx) };
        let resized = size.1.swap(false, Ordering::SeqCst);
        if flags & ffi::MPV_RENDER_UPDATE_FRAME == 0 && !resized {
            continue;
        }
        let v = size.0.load(Ordering::SeqCst);
        let (w, h) = ((v >> 32) as usize, (v & 0xffff_ffff) as usize);
        let mut dims = [w as i32, h as i32];
        let mut stride = w * 4;
        buf.resize(w * h * 4 + 64, 0);
        // 64 byte aligned start inside the buffer
        let off = buf.as_ptr().align_offset(64);
        let ptr = unsafe { buf.as_mut_ptr().add(off) };
        let mut rp = [
            ffi::mpv_render_param { type_: ffi::MPV_RENDER_PARAM_SW_SIZE, data: dims.as_mut_ptr() as *mut c_void },
            ffi::mpv_render_param { type_: ffi::MPV_RENDER_PARAM_SW_FORMAT, data: format.as_ptr() as *mut c_void },
            ffi::mpv_render_param { type_: ffi::MPV_RENDER_PARAM_SW_STRIDE, data: &mut stride as *mut usize as *mut c_void },
            ffi::mpv_render_param { type_: ffi::MPV_RENDER_PARAM_SW_POINTER, data: ptr as *mut c_void },
            ffi::mpv_render_param { type_: ffi::MPV_RENDER_PARAM_INVALID, data: std::ptr::null_mut() },
        ];
        if unsafe { ffi::mpv_render_context_render(ctx, rp.as_mut_ptr()) } < 0 {
            continue;
        }
        let mut rgba = buf[off..off + w * h * 4].to_vec();
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        serial += 1;
        *frame.lock().unwrap() = Some(Frame { serial, width: w, height: h, rgba: Arc::new(rgba) });
        on_frame();
    }
    unsafe {
        ffi::mpv_render_context_set_update_callback(ctx, None, std::ptr::null_mut());
        ffi::mpv_render_context_free(ctx);
    }
}

fn event_thread(mpv: Arc<Handle>, stop: Arc<AtomicBool>, log: Arc<Mutex<VecDeque<String>>>) {
    let push = |s: String| {
        let mut l = log.lock().unwrap();
        l.push_back(s);
        while l.len() > 200 {
            l.pop_front();
        }
    };
    while !stop.load(Ordering::SeqCst) {
        let ev = unsafe { &*ffi::mpv_wait_event(mpv.0, 0.5) };
        match ev.event_id {
            ffi::MPV_EVENT_LOG_MESSAGE if !ev.data.is_null() => {
                let m = unsafe { &*(ev.data as *const ffi::mpv_event_log_message) };
                let (p, t) = unsafe { (CStr::from_ptr(m.prefix).to_string_lossy(), CStr::from_ptr(m.text).to_string_lossy()) };
                push(format!("{p}: {}", t.trim_end()));
            }
            ffi::MPV_EVENT_END_FILE if !ev.data.is_null() => {
                let e = unsafe { &*(ev.data as *const ffi::mpv_event_end_file) };
                push(format!("end of stream (reason {}, error {})", e.reason, e.error));
            }
            ffi::MPV_EVENT_FILE_LOADED => push("stream opened".into()),
            ffi::MPV_EVENT_VIDEO_RECONFIG | ffi::MPV_EVENT_PLAYBACK_RESTART => {}
            ffi::MPV_EVENT_SHUTDOWN => break,
            _ => {}
        }
    }
}

/// Holds the buffered duration at `target` with small speed changes (±0.5 %): the source
/// clock and the audio output clock differ (tens of ppm for a sound card, more for virtual
/// outputs such as remote desktop audio), which would otherwise make the buffer grow
/// (latency) or run dry (rebuffering) over time. Proportional-integral: the integral term
/// learns the clock ratio, so the buffer settles on the target.
fn live_thread(mpv: Arc<Handle>, stop: Arc<AtomicBool>, speed: Arc<Mutex<f64>>, target: f64) {
    let mut avg: Option<f64> = None;
    let mut integral = 0.0;
    let mut current = 1.0;
    while !stop.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(250));
        let waiting = mpv.get_flag("paused-for-cache").unwrap_or(true);
        let Some(b) = mpv.get_f64("demuxer-cache-duration") else { continue };
        if waiting {
            avg = None;
            continue;
        }
        // the input arrives in bursts (T2 frames): average over about 10 s
        let a = match avg {
            None => b,
            Some(a) => a + (b - a) * 0.025,
        };
        avg = Some(a);
        // buffer' = 1 - speed * ratio: with kp 0.01 and ki 5e-5 /s the loop is near critically
        // damped (natural period about 15 min, proportional time constant 100 s)
        integral = (integral + (a - target) * 0.25 * 5e-5).clamp(-0.004, 0.004);
        let s = (1.0 + (a - target) * 0.01 + integral).clamp(0.995, 1.005);
        if (s - current).abs() >= 0.0005 {
            current = s;
            mpv.set("speed", &format!("{s:.4}")).ok();
            *speed.lock().unwrap() = s;
        }
    }
}
