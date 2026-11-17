//! Teletext of the playing service: its pages are collected from the transport stream on a
//! thread of their own and drawn over the video (pages, or subtitles in their boxes).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::Receiver;
use eframe::egui::{self, Color32, Pos2, Rect};
use teletext::{COLS, Decoder, Height, ROWS, Screen};

/// The teletext decoder of one elementary stream, fed from a TS subscription.
pub struct Teletext {
    pub pid: u16,
    decoder: Arc<Mutex<Decoder>>,
    stop: Arc<AtomicBool>,
    /// Repaint the window when a page completes (the view is open).
    watched: Arc<AtomicBool>,
    delay_ms: Arc<AtomicU32>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Teletext {
    pub fn start(ts: Receiver<Arc<Vec<u8>>>, pid: u16, repaint: impl Fn() + Send + 'static) -> Teletext {
        let decoder = Arc::new(Mutex::new(Decoder::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let watched = Arc::new(AtomicBool::new(false));
        let delay_ms = Arc::new(AtomicU32::new(0));
        let (dec, st, wa, de) = (decoder.clone(), stop.clone(), watched.clone(), delay_ms.clone());
        let thread = std::thread::Builder::new()
            .name("teletext".into())
            .spawn(move || {
                let mut queue: VecDeque<(Instant, Arc<Vec<u8>>)> = VecDeque::new();
                let mut carry: Vec<u8> = Vec::new();
                while !st.load(Ordering::SeqCst) {
                    let delay = Duration::from_millis(de.load(Ordering::Relaxed) as u64);
                    // wait for the next chunk, or until the oldest one held back is due
                    let wait = queue.front().map_or(Duration::from_millis(200), |(t, _)| (*t + delay).saturating_duration_since(Instant::now()));
                    match ts.recv_timeout(wait.min(Duration::from_millis(200))) {
                        Ok(chunk) => queue.push_back((Instant::now(), chunk)),
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                        Err(_) => break,
                    }
                    let mut d = dec.lock().unwrap();
                    let before = d.version();
                    while queue.front().is_some_and(|(t, _)| t.elapsed() >= delay) {
                        let (_, chunk) = queue.pop_front().unwrap();
                        carry.extend_from_slice(&chunk);
                        let mut pos = 0;
                        while pos + 188 <= carry.len() {
                            if carry[pos] != 0x47 {
                                pos += 1;
                                continue;
                            }
                            let p = &carry[pos..pos + 188];
                            if u16::from_be_bytes([p[1] & 0x1f, p[2]]) == pid {
                                d.ts_packet(p);
                            }
                            pos += 188;
                        }
                        carry.drain(..pos);
                    }
                    let changed = d.version() != before;
                    drop(d);
                    if changed && wa.load(Ordering::Relaxed) {
                        repaint();
                    }
                }
            })
            .expect("spawn teletext");
        Teletext { pid, decoder, stop, watched, delay_ms, thread: Some(thread) }
    }

    /// Reads the decoder (pages, statistics).
    pub fn with<R>(&self, f: impl FnOnce(&Decoder) -> R) -> R {
        f(&self.decoder.lock().unwrap())
    }

    /// Whether the window is to be repainted when a page completes.
    pub fn watch(&self, on: bool) {
        self.watched.store(on, Ordering::Relaxed);
    }

    /// Holds the stream back by the latency of the video player, so that subtitles appear
    /// with their pictures.
    pub fn set_delay(&self, seconds: f64) {
        self.delay_ms.store((seconds.clamp(0.0, 5.0) * 1000.0) as u32, Ordering::Relaxed);
    }
}

impl Drop for Teletext {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            t.join().ok();
        }
    }
}

/// What the teletext view shows.
pub struct View {
    pub open: bool,
    /// Page number, three hexadecimal digits (0x100).
    pub page: u16,
    /// Sub-page held (None: the one received last).
    pub sub: Option<u16>,
    /// Digits of a page number being typed.
    pub entry: String,
    /// Text over the video instead of on its background.
    pub mix: bool,
    /// Show concealed text.
    pub reveal: bool,
}

impl View {
    pub fn new(page: Option<u16>) -> View {
        View { open: page.is_some(), page: page.unwrap_or(0x100), sub: None, entry: String::new(), mix: false, reveal: false }
    }

    pub fn go(&mut self, page: u16) {
        self.page = page;
        self.sub = None;
        self.entry.clear();
        self.reveal = false;
    }

    /// A digit of a page number; the page changes with the third.
    pub fn digit(&mut self, d: u8) {
        if self.entry.is_empty() && !(1..=8).contains(&d) {
            return;
        }
        self.entry.push((b'0' + d) as char);
        if self.entry.len() == 3 {
            let page = u16::from_str_radix(&self.entry, 16).unwrap_or(0x100);
            self.go(page);
        }
    }

    /// The screen to draw: the page, with the digits typed so far in the top row.
    pub fn screen(&self, d: &Decoder) -> Screen {
        let mut s = d.screen(self.page, self.sub, self.reveal);
        if !self.entry.is_empty() {
            // a page number is being typed: shown also over a subtitle page
            s.print(0, 0, &format!("P{:-<3}", self.entry), 3);
            for col in 0..4 {
                s.cell_mut(0, col).boxed = true;
            }
        }
        s
    }
}

const PALETTE: [Color32; 8] = [
    Color32::from_rgb(0, 0, 0),
    Color32::from_rgb(255, 40, 40),
    Color32::from_rgb(40, 230, 40),
    Color32::from_rgb(250, 240, 40),
    Color32::from_rgb(50, 70, 255),
    Color32::from_rgb(240, 60, 240),
    Color32::from_rgb(50, 235, 235),
    Color32::from_rgb(255, 255, 255),
];

pub fn colour(c: u8) -> Color32 {
    PALETTE[(c & 7) as usize]
}

/// The rectangle of the page in the video area: a 4:3 like page in the middle, or the
/// picture (16:9) for text shown over the video.
pub fn page_rect(area: Rect, over_video: bool) -> Rect {
    let aspect = if over_video { 16.0 / 9.0 } else { 4.0 / 3.0 };
    let w = area.width().min(area.height() * aspect);
    let h = (w / aspect).min(area.height());
    Rect::from_center_size(area.center(), egui::vec2(w, h))
}

/// The page number under a position: three digits (100 to 899) standing alone in the text.
pub fn page_at(screen: &Screen, rect: Rect, pos: Pos2) -> Option<u16> {
    if !rect.contains(pos) {
        return None;
    }
    let col = (((pos.x - rect.left()) / rect.width() * COLS as f32) as usize).min(COLS - 1);
    let row = (((pos.y - rect.top()) / rect.height() * ROWS as f32) as usize).min(ROWS - 1);
    // the lower half of a double height row reads as the row above
    let row = if row > 0 && screen.cell(row, col).height == Height::Bottom { row - 1 } else { row };
    let digit = |c: usize| screen.cell(row, c).ch.to_digit(10).filter(|_| screen.cell(row, c).mosaic.is_none());
    digit(col)?;
    let start = (0..=col).rev().take_while(|&c| digit(c).is_some()).last()?;
    let end = (col..COLS).take_while(|&c| digit(c).is_some()).last()?;
    if end - start != 2 || row == 0 && start < 8 {
        return None;
    }
    let n = (start..=end).fold(0u16, |n, c| n << 4 | digit(c).unwrap() as u16);
    (0x100..=0x899).contains(&n).then_some(n)
}

/// Draws a screen into `rect`. `transparent`: no backgrounds, the video shows through.
/// Returns whether something on it flashes (to be drawn again soon).
pub fn paint(ui: &egui::Ui, rect: Rect, screen: &Screen, transparent: bool) -> bool {
    let painter = ui.painter_at(rect);
    let (cw, ch) = (rect.width() / COLS as f32, rect.height() / ROWS as f32);
    // edges on physical pixels: no gaps between cells
    let ppp = ui.ctx().pixels_per_point();
    let snap = |v: f32| (v * ppp).round() / ppp;
    let x = |col: usize| snap(rect.left() + col as f32 * cw);
    let y = |row: usize| snap(rect.top() + row as f32 * ch);
    let cell_rect = |row: usize, col: usize, rows: usize| Rect::from_min_max(egui::pos2(x(col), y(row)), egui::pos2(x(col + 1), y((row + rows).min(ROWS))));
    // flashing: off for a third of a second every second
    let flash_off = ui.ctx().input(|i| i.time).fract() > 0.67;

    let mut shapes = egui::Mesh::default();
    let mut text = String::new();
    let mut targets: Vec<(Rect, Color32)> = Vec::new();
    let mut flashing = false;
    for row in 0..ROWS {
        for col in 0..COLS {
            let c = screen.cell(row, col);
            if screen.overlay && !c.boxed {
                continue;
            }
            let r = cell_rect(row, col, 1);
            if !transparent || screen.overlay {
                shapes.add_colored_rect(r, colour(c.bg));
            } else if !c.is_blank() {
                shapes.add_colored_rect(r, Color32::from_black_alpha(150));
            }
            if c.is_blank() {
                continue;
            }
            flashing |= c.flash;
            if c.flash && flash_off {
                continue;
            }
            let fg = colour(c.fg);
            if let Some(m) = c.mosaic {
                // 2 x 3 blocks; over two rows when double height (drawn from the upper cell)
                let r = match c.height {
                    Height::Normal => r,
                    Height::Top => cell_rect(row, col, 2),
                    Height::Bottom => continue,
                };
                let xs = [r.left(), snap(r.center().x), r.right()];
                let ys = [r.top(), snap(r.top() + r.height() / 3.0), snap(r.top() + r.height() * 2.0 / 3.0), r.bottom()];
                for bit in 0..6 {
                    if m & (1 << bit) != 0 {
                        let (bx, by) = (bit % 2, bit / 2);
                        let mut b = Rect::from_min_max(egui::pos2(xs[bx], ys[by]), egui::pos2(xs[bx + 1], ys[by + 1]));
                        if c.separated {
                            b = Rect::from_min_max(b.min + egui::vec2(snap(cw * 0.12), snap(ch * 0.07)), b.max);
                        }
                        shapes.add_colored_rect(b, fg);
                    }
                }
            } else {
                match c.height {
                    Height::Normal => targets.push((r, fg)),
                    Height::Top => targets.push((cell_rect(row, col, 2), fg)),
                    Height::Bottom => continue,
                }
                text.push(c.ch);
            }
        }
    }
    painter.add(egui::Shape::mesh(shapes));
    if text.is_empty() {
        return flashing;
    }
    // The characters come from the font atlas, each glyph stretched to its cell: laid out as
    // one line at a size that fills the cell in both directions without magnifying.
    let font = |size: f32| egui::FontId::monospace(size);
    let (advance, height) = ui.ctx().fonts_mut(|f| (f.glyph_width(&font(100.0), 'M') / 100.0, f.row_height(&font(100.0)) / 100.0));
    let size = (cw / advance.max(0.1)).max(ch / height.max(0.1)).clamp(4.0, 200.0);
    let galley = painter.layout_no_wrap(text, font(size), Color32::WHITE);
    let [tw, th] = ui.ctx().fonts(|f| f.font_image_size());
    let mut glyphs = egui::Mesh::with_texture(egui::TextureId::default());
    for (g, (target, color)) in galley.rows.iter().flat_map(|r| r.row.glyphs.iter()).zip(targets) {
        if g.uv_rect.is_nothing() {
            continue;
        }
        // from the glyph's box in the line to the cell
        let from = g.logical_rect();
        let scale = egui::vec2(target.width() / from.width().max(0.01), target.height() / from.height().max(0.01));
        let min = g.pos + g.uv_rect.offset;
        let map = |p: Pos2| target.min + (p - from.min) * scale;
        let quad = Rect::from_min_max(map(min), map(min + g.uv_rect.size));
        let uv = Rect::from_min_max(
            egui::pos2(g.uv_rect.min[0] as f32 / tw as f32, g.uv_rect.min[1] as f32 / th as f32),
            egui::pos2(g.uv_rect.max[0] as f32 / tw as f32, g.uv_rect.max[1] as f32 / th as f32),
        );
        glyphs.add_rect_with_uv(quad, uv, color);
    }
    painter.add(egui::Shape::mesh(glyphs));
    flashing
}
