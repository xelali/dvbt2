//! The window: video preview in the middle, receiver controls and signal analysis on the side.

use std::time::{Duration, Instant};

use airspy_net::Gain;
use dvbt2::params::{CodeRate, Constellation};
use dvbt2::{Effort, Profile};
use eframe::egui::{self, Color32, RichText};
use egui_plot::{HLine, Line, Plot, PlotPoints, Points, VLine};

use crate::receiver::{DecoderSettings, Radio, Telemetry};
use crate::recorder::Recorder;
use crate::source::{Input, Tuner};
use crate::teletext::{self, Teletext};
use crate::video::{PlayOptions, Video};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GainMode {
    Linearity,
    Sensitivity,
    Manual,
    Agc,
}

pub struct Options {
    pub input: Input,
    pub tuner: Tuner,
    pub settings: DecoderSettings,
    pub audio: bool,
    pub hwaccel: bool,
    /// Program to play first.
    pub program: Option<u16>,
    /// Teletext page to open at the start.
    pub teletext: Option<u16>,
}

pub struct App {
    radio: Radio,
    player: Option<Video>,
    shown_serial: u64,
    volume: f64,
    ctx: egui::Context,
    texture: Option<egui::TextureHandle>,
    program: Option<u16>,
    preferred: Option<u16>,
    audio: bool,
    audio_track: usize,
    hwaccel: bool,
    recorder: Option<Recorder>,
    // tuner controls
    freq_mhz: f64,
    gain_mode: GainMode,
    gain_preset: u8,
    manual: [u8; 3],
    bias: bool,
    video_stats: (Instant, Option<mpv_player::Stats>),
    const_tex: Option<(egui::TextureHandle, u64)>,
    /// Teletext of the playing program (collected whether shown or not).
    teletext: Option<Teletext>,
    ttx: teletext::View,
}

impl App {
    pub fn new(o: Options, ctx: egui::Context) -> App {
        let (gain_mode, gain_preset, manual) = match o.tuner.gain {
            Gain::Linearity(g) => (GainMode::Linearity, g, [8, 8, 8]),
            Gain::Sensitivity(g) => (GainMode::Sensitivity, g, [8, 8, 8]),
            Gain::Manual { lna, mixer, vga } => (GainMode::Manual, 15, [lna, mixer, vga]),
            Gain::Agc => (GainMode::Agc, 15, [8, 8, 8]),
        };
        let freq_mhz = o.tuner.frequency / 1e6;
        let bias = o.tuner.bias_tee;
        App {
            radio: Radio::start(o.input, o.tuner, o.settings),
            player: None,
            shown_serial: 0,
            volume: 80.0,
            ctx,
            texture: None,
            program: None,
            preferred: o.program,
            audio: o.audio,
            audio_track: 0,
            hwaccel: o.hwaccel,
            recorder: None,
            freq_mhz,
            gain_mode,
            gain_preset,
            manual,
            bias,
            video_stats: (Instant::now(), None),
            const_tex: None,
            teletext: None,
            ttx: teletext::View::new(o.teletext),
        }
    }

    fn gain(&self) -> Gain {
        match self.gain_mode {
            GainMode::Linearity => Gain::Linearity(self.gain_preset),
            GainMode::Sensitivity => Gain::Sensitivity(self.gain_preset),
            GainMode::Manual => Gain::Manual { lna: self.manual[0], mixer: self.manual[1], vga: self.manual[2] },
            GainMode::Agc => Gain::Agc,
        }
    }

    fn apply_tuner(&mut self) {
        let t = Tuner { frequency: self.freq_mhz * 1e6, gain: self.gain(), bias_tee: self.bias };
        let old = self.radio.tuner();
        self.radio.set_tuner(t);
        if old.frequency != t.frequency {
            // a new multiplex: programs are found again
            self.play(None);
        }
    }

    fn play(&mut self, program: Option<u16>) {
        self.player = None;
        self.teletext = None;
        self.texture = None;
        self.shown_serial = 0;
        self.video_stats = (Instant::now(), None);
        self.program = program;
        if let Some(p) = program {
            let opts = PlayOptions {
                program: p,
                audio: self.audio,
                audio_track: self.audio_track,
                hwaccel: self.hwaccel,
                volume: self.volume,
            };
            let ctx = self.ctx.clone();
            match Video::start(self.radio.subscribe_ts(512), &opts, move || ctx.request_repaint()) {
                Ok(v) => {
                    self.player = Some(v);
                    self.radio.log(format!("playing program {p}"));
                }
                Err(e) => self.radio.log(format!("player: {e}")),
            }
        }
    }

    /// Picks a program once the multiplex is known (first TV service), and again when the
    /// playing one disappears.
    fn auto_select(&mut self, tel: &Telemetry) {
        if tel.programs.is_empty() {
            return;
        }
        if self.program.is_some_and(|p| tel.programs.iter().any(|q| q.number == p)) {
            return;
        }
        let pick = tel
            .programs
            .iter()
            .find(|p| Some(p.number) == self.preferred)
            .or_else(|| tel.programs.iter().find(|p| p.is_tv() && !p.scrambled))
            .or(tel.programs.first())
            .map(|p| p.number);
        self.play(pick);
    }

    fn service<'a>(&self, tel: &'a Telemetry) -> Option<&'a mpegts::Program> {
        self.program.and_then(|p| tel.programs.iter().find(|q| q.number == p))
    }

    /// Collects the teletext of the playing program (its teletext stream may appear, change
    /// or go with the PMT).
    fn update_teletext(&mut self, tel: &Telemetry) {
        let pid = self.service(tel).and_then(|p| p.streams.iter().find(|s| s.is_teletext())).map(|s| s.pid);
        if self.teletext.as_ref().map(|t| t.pid) != pid {
            self.teletext = pid.map(|pid| {
                let ctx = self.ctx.clone();
                Teletext::start(self.radio.subscribe_ts(512), pid, move || ctx.request_repaint())
            });
        }
        if let Some(t) = &self.teletext {
            t.watch(self.ttx.open);
            // the video is shown later than its packets arrive, by what the player buffers
            let latency = self.video_stats.1.as_ref().filter(|_| self.player.is_some()).map_or(0.0, |s| s.buffered);
            t.set_delay(latency);
        }
    }

    /// The page announced for subtitles (teletext descriptor), or 888.
    fn subtitle_page(&self, tel: &Telemetry) -> u16 {
        self.service(tel)
            .and_then(|p| p.streams.iter().flat_map(|s| &s.teletext).find(|t| t.is_subtitle()))
            .map_or(0x888, |t| t.page)
    }

    /// Keys of the teletext view: T opens and closes it; digits choose a page, the arrow
    /// keys step through the pages (up, down) and sub-pages (left, right).
    fn teletext_keys(&mut self, ui: &egui::Ui) {
        if ui.ctx().egui_wants_keyboard_input() || self.teletext.is_none() {
            return;
        }
        use egui::Key;
        const DIGITS: [Key; 10] = [Key::Num0, Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6, Key::Num7, Key::Num8, Key::Num9];
        let (toggle, digits, keys) = ui.ctx().input(|i| {
            let digits: Vec<u8> = (0..10u8).filter(|&d| i.key_pressed(DIGITS[d as usize])).collect();
            let keys = [Key::ArrowUp, Key::PageUp, Key::ArrowDown, Key::PageDown, Key::ArrowLeft, Key::ArrowRight, Key::Escape].map(|k| i.key_pressed(k));
            (i.key_pressed(Key::T), digits, keys)
        });
        if toggle {
            self.ttx.open = !self.ttx.open;
        }
        if !self.ttx.open {
            return;
        }
        for d in digits {
            self.ttx.digit(d);
        }
        if keys[0] || keys[1] {
            self.teletext_step(true);
        }
        if keys[2] || keys[3] {
            self.teletext_step(false);
        }
        if keys[4] || keys[5] {
            self.teletext_sub(keys[5]);
        }
        if keys[6] {
            if self.ttx.entry.is_empty() {
                self.ttx.open = false;
            } else {
                self.ttx.entry.clear();
            }
        }
    }

    /// To the next or previous page received.
    fn teletext_step(&mut self, forward: bool) {
        if let Some(n) = self.teletext.as_ref().and_then(|t| t.with(|d| d.neighbour(self.ttx.page, forward))) {
            self.ttx.go(n);
        }
    }

    /// Holds the next or previous sub-page.
    fn teletext_sub(&mut self, forward: bool) {
        let Some(t) = &self.teletext else { return };
        let (subs, current) = t.with(|d| (d.subpages(self.ttx.page), d.page(self.ttx.page, self.ttx.sub).map(|p| p.subcode)));
        if subs.is_empty() {
            return;
        }
        let i = current.and_then(|c| subs.iter().position(|&s| s == c)).unwrap_or(0);
        let n = subs.len();
        self.ttx.sub = Some(subs[if forward { (i + 1) % n } else { (i + n - 1) % n }]);
    }

    /// The controls of the teletext view, above the video.
    fn teletext_bar(&mut self, ui: &mut egui::Ui, tel: &Telemetry) {
        let (subs, current, links, pages, stats) = match &self.teletext {
            Some(t) => t.with(|d| {
                let page = d.page(self.ttx.page, self.ttx.sub);
                (d.subpages(self.ttx.page), page.map(|p| p.subcode), page.map(|p| p.links).unwrap_or_default(), d.pages().len(), d.stats())
            }),
            None => Default::default(),
        };
        let subtitles = self.subtitle_page(tel);
        egui::Frame::new().fill(Color32::from_gray(28)).inner_margin(egui::Margin::symmetric(8, 4)).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Teletext").strong());
                if ui.button("◀").on_hover_text("previous page (arrow down)").clicked() {
                    self.teletext_step(false);
                }
                let shown = if self.ttx.entry.is_empty() { format!("{:03x}", self.ttx.page) } else { format!("{:-<3}", self.ttx.entry) };
                ui.label(RichText::new(shown).monospace().size(16.0).color(Color32::WHITE)).on_hover_text("type a page number, or click one on the page");
                if ui.button("▶").on_hover_text("next page (arrow up)").clicked() {
                    self.teletext_step(true);
                }
                if ui.button("index").clicked() {
                    self.ttx.go(links[5].map_or(0x100, |l| l.0));
                }
                // the four coloured keys: the pages linked by the page shown
                for (i, c) in [1u8, 2, 3, 6].into_iter().enumerate() {
                    if let Some((n, _)) = links[i]
                        && ui.add(egui::Button::new(RichText::new(format!("{n:03x}")).monospace().color(Color32::BLACK)).fill(teletext::colour(c))).clicked()
                    {
                        self.ttx.go(n);
                    }
                }
                if subs.len() > 1 {
                    ui.separator();
                    if ui.button("◀").on_hover_text("previous sub-page (arrow left)").clicked() {
                        self.teletext_sub(false);
                    }
                    let i = current.and_then(|c| subs.iter().position(|&s| s == c)).map_or("-".to_string(), |i| (i + 1).to_string());
                    ui.label(format!("{i}/{}", subs.len())).on_hover_text("sub-pages received");
                    if ui.button("▶").on_hover_text("next sub-page (arrow right)").clicked() {
                        self.teletext_sub(true);
                    }
                    let mut hold = self.ttx.sub.is_some();
                    if ui.toggle_value(&mut hold, "hold").on_hover_text("stay on this sub-page").changed() {
                        self.ttx.sub = if hold { current } else { None };
                    }
                }
                ui.separator();
                if ui.selectable_label(self.ttx.page == subtitles, format!("subtitles {subtitles:03x}")).clicked() {
                    self.ttx.go(subtitles);
                }
                ui.toggle_value(&mut self.ttx.mix, "mix").on_hover_text("text over the video");
                ui.toggle_value(&mut self.ttx.reveal, "reveal").on_hover_text("show concealed text");
                ui.separator();
                let errors = stats.hamming_errors + stats.parity_errors + stats.triplet_errors + stats.ts_errors;
                ui.label(RichText::new(format!("{pages} pages{}", if errors > 0 { format!(", {errors} errors") } else { String::new() })).small().color(Color32::GRAY));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("✕").on_hover_text("close teletext (T)").clicked() {
                        self.ttx.open = false;
                    }
                });
            });
        });
    }

    /// The teletext page over the video area.
    fn teletext_page(&mut self, ui: &mut egui::Ui, area: egui::Rect) {
        let Some(t) = &self.teletext else {
            ui.painter().text(area.center(), egui::Align2::CENTER_CENTER, "this service has no teletext", egui::FontId::proportional(20.0), Color32::GRAY);
            return;
        };
        let screen = t.with(|d| self.ttx.screen(d));
        let rect = teletext::page_rect(area, self.ttx.mix || screen.overlay);
        if teletext::paint(ui, rect, &screen, self.ttx.mix) {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
        // a page number on the page is a link
        let response = ui.interact(rect, ui.id().with("teletext page"), egui::Sense::click());
        if response.hover_pos().is_some_and(|pos| teletext::page_at(&screen, rect, pos).is_some()) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if response.clicked()
            && let Some(n) = response.interact_pointer_pos().and_then(|pos| teletext::page_at(&screen, rect, pos))
        {
            self.ttx.go(n);
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let tel = self.radio.telemetry();
        let input = self.radio.input.shared.stats.lock().unwrap().clone();
        self.auto_select(&tel);
        self.update_teletext(&tel);

        // new video frame (mpv renders it when it is due)
        if let Some(p) = &self.player
            && let Some(f) = p.frame()
            && f.serial != self.shown_serial
        {
            self.shown_serial = f.serial;
            let img = egui::ColorImage::from_rgba_premultiplied([f.width, f.height], &f.rgba);
            match self.texture.as_mut() {
                Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                None => self.texture = Some(ui.ctx().load_texture("video", img, egui::TextureOptions::LINEAR)),
            }
        }
        if let Some(p) = &self.player
            && (self.video_stats.1.is_none() || self.video_stats.0.elapsed() >= Duration::from_millis(500))
        {
            self.video_stats = (Instant::now(), Some(p.stats()));
        }

        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui, &tel, &input));
        egui::Panel::right("side").resizable(true).default_size(460.0).min_size(320.0).show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| self.side(ui, &tel, &input));
        });
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(Color32::BLACK)).show(ui, |ui| self.video(ui, &tel));
        ui.ctx().request_repaint_after(Duration::from_millis(250));
    }
}

fn locked(tel: &Telemetry) -> bool {
    tel.last_frame.is_some_and(|t| t.elapsed() < Duration::from_millis(1500))
}

fn lock_badge(tel: &Telemetry, connected: bool) -> RichText {
    let last_failed = tel.history.back().map(|h| h.failed).unwrap_or(0);
    if !connected {
        RichText::new(" NO INPUT ").background_color(Color32::DARK_GRAY).color(Color32::WHITE)
    } else if !locked(tel) {
        RichText::new(" NO SIGNAL ").background_color(Color32::from_rgb(170, 30, 30)).color(Color32::WHITE)
    } else if last_failed > 0 {
        RichText::new(" ERRORS ").background_color(Color32::from_rgb(200, 140, 0)).color(Color32::BLACK)
    } else {
        RichText::new(" LOCKED ").background_color(Color32::from_rgb(30, 140, 50)).color(Color32::WHITE)
    }
}

impl App {
    fn status_bar(&mut self, ui: &mut egui::Ui, tel: &Telemetry, input: &crate::source::InputStats) {
        ui.horizontal(|ui| {
            ui.label(lock_badge(tel, input.connected).strong());
            ui.separator();
            ui.label(match input.frequency {
                Some(f) => format!("{:.3} MHz", f / 1e6),
                None => "RF ?".into(),
            });
            if locked(tel) {
                ui.separator();
                ui.label(format!("SNR {:.1} dB  MER {:.1} dB", tel.demod.snr_db, tel.fec.mer_db));
                if let Some(h) = tel.history.back() {
                    ui.separator();
                    ui.label(format!("LDPC {:.1} it  BCH fail {}", h.iterations, h.failed));
                }
                ui.separator();
                ui.label(format!("TS {:.2} Mbit/s", tel.ts_bitrate / 1e6));
            }
            ui.separator();
            let q = input.queued as f64 / input.queue_capacity.max(1) as f64;
            let qc = if q > 0.5 { Color32::from_rgb(220, 120, 0) } else { ui.visuals().text_color() };
            ui.colored_label(qc, format!("input queue {:3.0}%", q * 100.0));
            if input.dropped > 0 {
                ui.colored_label(Color32::from_rgb(220, 60, 60), format!("dropped {:.2} s", input.dropped as f64 / input.sample_rate.max(1.0)));
            }
            if let (Some(_), Some(st)) = (&self.player, &self.video_stats.1) {
                ui.separator();
                let state = if st.waiting { "buffering, ".to_string() } else { String::new() };
                ui.label(format!(
                    "video {state}{:.0} fps, buffer {:.2} s, speed {:.3}, A-V {:+.3} s{}",
                    st.fps,
                    st.buffered,
                    st.speed,
                    st.avsync,
                    if st.dropped_frames > 0 { format!(", dropped {}", st.dropped_frames) } else { String::new() }
                ));
            }
            if let Some(r) = &self.recorder {
                ui.separator();
                ui.colored_label(Color32::from_rgb(220, 60, 60), format!("● REC {:.1} MB", r.bytes() as f64 / 1e6));
            }
        });
    }

    fn video(&mut self, ui: &mut egui::Ui, tel: &Telemetry) {
        self.teletext_keys(ui);
        if self.ttx.open {
            self.teletext_bar(ui, tel);
        }
        // mpv renders at the size of the area (letterboxed): sharp at any window size
        let area = ui.available_rect_before_wrap();
        let avail = area.size();
        let ppp = ui.ctx().pixels_per_point();
        if let Some(p) = &self.player {
            p.set_render_size((avail.x * ppp) as usize, (avail.y * ppp) as usize);
        }
        let size = avail;
        let service = self.service(tel);
        let scrambled = service.is_some_and(|s| s.scrambled)
            || service.is_some_and(|s| s.streams.iter().any(|st| tel.scrambled_pids.contains(&st.pid)));
        let audio_only = service.is_some_and(|s| !s.streams.is_empty() && !s.streams.iter().any(|st| st.is_video()));
        ui.centered_and_justified(|ui| {
            if let (Some(t), Some(_), false) = (&self.texture, &self.player, audio_only) {
                ui.add(egui::Image::new((t.id(), size)));
            } else {
                let msg = if scrambled {
                    "this service is scrambled (conditional access): it cannot be shown".to_string()
                } else if !locked(tel) {
                    "waiting for a DVB-T2 signal".to_string()
                } else if tel.programs.is_empty() {
                    "reading the service information".to_string()
                } else if self.player.is_some() && audio_only {
                    "♪  audio only".to_string()
                } else if self.player.is_some() {
                    "starting…".to_string()
                } else {
                    "no program selected".to_string()
                };
                ui.label(RichText::new(msg).color(Color32::GRAY).size(20.0));
            }
        });
        // overlay: service name and event (not over a teletext page)
        if let Some(s) = service
            && !self.ttx.open
        {
            let rect = area;
            let painter = ui.painter();
            let mut text = s.label();
            if let Some(e) = &s.now {
                text += &format!("  —  {}", e.name);
            }
            if let Some(p) = &self.player {
                if self.video_stats.1.as_ref().is_some_and(|s| s.waiting) && locked(tel) {
                    text += "  (buffering)";
                }
                if self.texture.is_none()
                    && let Some(err) = p.log().last()
                {
                    text += &format!("\n{err}");
                }
            }
            painter.text(rect.left_top() + egui::vec2(12.0, 10.0), egui::Align2::LEFT_TOP, text, egui::FontId::proportional(16.0), Color32::from_white_alpha(200));
        }
        if self.ttx.open {
            self.teletext_page(ui, area);
        }
    }

    fn side(&mut self, ui: &mut egui::Ui, tel: &Telemetry, input: &crate::source::InputStats) {
        egui::CollapsingHeader::new(RichText::new("Tuning").strong()).default_open(true).show(ui, |ui| self.tuning(ui, input));
        egui::CollapsingHeader::new(RichText::new("Programs").strong()).default_open(true).show(ui, |ui| self.programs(ui, tel));
        egui::CollapsingHeader::new(RichText::new("Signal").strong()).default_open(true).show(ui, |ui| signal(ui, tel, input));
        egui::CollapsingHeader::new(RichText::new("Spectrum").strong()).default_open(true).show(ui, |ui| self.spectrum(ui, tel, input));
        egui::CollapsingHeader::new(RichText::new("Constellation").strong()).default_open(true).show(ui, |ui| constellation(ui, tel, &mut self.const_tex));
        egui::CollapsingHeader::new(RichText::new("Channel").strong()).default_open(false).show(ui, |ui| channel(ui, tel, self.radio.settings().bandwidth_mhz));
        egui::CollapsingHeader::new(RichText::new("History").strong()).default_open(true).show(ui, |ui| history(ui, tel));
        egui::CollapsingHeader::new(RichText::new("L1 signalling").strong()).default_open(false).show(ui, |ui| l1(ui, tel));
        egui::CollapsingHeader::new(RichText::new("Decoder").strong()).default_open(false).show(ui, |ui| self.decoder(ui, tel));
        egui::CollapsingHeader::new(RichText::new("Transport stream").strong()).default_open(false).show(ui, |ui| transport(ui, tel));
        egui::CollapsingHeader::new(RichText::new("Log").strong()).default_open(false).show(ui, |ui| {
            for l in tel.log.iter().rev().take(60) {
                ui.label(RichText::new(l).monospace().size(11.0));
            }
        });
    }

    fn tuning(&mut self, ui: &mut egui::Ui, input: &crate::source::InputStats) {
        let network = self.radio.source.is_network();
        ui.horizontal(|ui| {
            ui.label(self.radio.source.describe());
            let (c, t) = if input.connected { (Color32::from_rgb(60, 170, 80), "connected") } else { (Color32::from_rgb(200, 60, 60), "not connected") };
            ui.colored_label(c, t);
        });
        if let Some(e) = &input.error {
            ui.colored_label(Color32::from_rgb(200, 60, 60), e);
        }
        ui.label(format!(
            "{:.3} MS/s (measured {:.3}), {:.1} s received",
            input.sample_rate / 1e6,
            input.measured_rate / 1e6,
            input.samples as f64 / input.sample_rate.max(1.0)
        ));
        let mut retune = false;
        ui.add_enabled_ui(network, |ui| {
            egui::Grid::new("tuning").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Channel");
                let current = channel_of(self.freq_mhz);
                egui::ComboBox::from_id_salt("channel")
                    .selected_text(current.map(|(n, _)| format!("{n}")).unwrap_or("-".into()))
                    .height(400.0)
                    .show_ui(ui, |ui| {
                        for (n, f) in channels() {
                            if ui.selectable_label(current.map(|c| c.0) == Some(n), format!("{n:>2}   {f:.3} MHz")).clicked() {
                                self.freq_mhz = f;
                                retune = true;
                            }
                        }
                    });
                ui.end_row();
                ui.label("Frequency");
                ui.horizontal(|ui| {
                    let r = ui.add(egui::DragValue::new(&mut self.freq_mhz).range(24.0..=1800.0).speed(0.1).fixed_decimals(3).suffix(" MHz"));
                    if r.lost_focus() || r.drag_stopped() {
                        retune = true;
                    }
                });
                ui.end_row();
                ui.label("Gain");
                ui.horizontal(|ui| {
                    for (m, name) in [(GainMode::Linearity, "linearity"), (GainMode::Sensitivity, "sensitivity"), (GainMode::Manual, "manual"), (GainMode::Agc, "AGC")] {
                        if ui.selectable_value(&mut self.gain_mode, m, name).changed() {
                            retune = true;
                        }
                    }
                });
                ui.end_row();
                match self.gain_mode {
                    GainMode::Linearity | GainMode::Sensitivity => {
                        ui.label("");
                        if ui.add(egui::Slider::new(&mut self.gain_preset, 0..=21)).changed() {
                            retune = true;
                        }
                        ui.end_row();
                    }
                    GainMode::Manual => {
                        for (i, name) in ["LNA", "Mixer", "VGA"].iter().enumerate() {
                            ui.label(*name);
                            if ui.add(egui::Slider::new(&mut self.manual[i], 0..=15)).changed() {
                                retune = true;
                            }
                            ui.end_row();
                        }
                    }
                    GainMode::Agc => {}
                }
                ui.label("Bias tee");
                if ui.checkbox(&mut self.bias, "antenna power").changed() {
                    retune = true;
                }
                ui.end_row();
            });
        });
        if retune && network {
            self.apply_tuner();
        }
        let mut s = self.radio.settings();
        let before = s;
        egui::Grid::new("decoder settings").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
            ui.label("Bandwidth");
            egui::ComboBox::from_id_salt("bw").selected_text(format!("{} MHz", s.bandwidth_mhz)).show_ui(ui, |ui| {
                for b in [1.7, 5.0, 6.0, 7.0, 8.0, 10.0] {
                    ui.selectable_value(&mut s.bandwidth_mhz, b, format!("{b} MHz"));
                }
            });
            ui.end_row();
            ui.label("Profile");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut s.profile, Profile::Auto, "auto");
                ui.selectable_value(&mut s.profile, Profile::Base, "T2-base");
                ui.selectable_value(&mut s.profile, Profile::Lite, "T2-Lite");
            });
            ui.end_row();
            ui.label("Effort");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut s.effort, Effort::Low, "low");
                ui.selectable_value(&mut s.effort, Effort::Medium, "medium");
                ui.selectable_value(&mut s.effort, Effort::High, "high");
            });
            ui.end_row();
        });
        if s != before {
            self.radio.set_settings(s);
        }
    }

    fn programs(&mut self, ui: &mut egui::Ui, tel: &Telemetry) {
        // PLP choice (multiple PLP multiplexes)
        if let Some(post) = &tel.post {
            let data: Vec<_> = post.plps.iter().filter(|p| p.typ == 1 || p.typ == 2).collect();
            if data.len() > 1 {
                let mut s = self.radio.settings();
                ui.horizontal(|ui| {
                    ui.label("PLP");
                    egui::ComboBox::from_id_salt("plp").selected_text(tel.plp_id.map(|p| p.to_string()).unwrap_or("-".into())).show_ui(ui, |ui| {
                        for p in &data {
                            if ui.selectable_label(tel.plp_id == Some(p.id), format!("{}: {}", p.id, plp_mode(p))).clicked() {
                                s.plp = Some(p.id);
                            }
                        }
                    });
                });
                if s != self.radio.settings() {
                    self.radio.set_settings(s);
                    self.play(None);
                }
            }
        }
        if !tel.network_name.is_empty() {
            ui.label(format!("Network: {}", tel.network_name));
        }
        if tel.programs.is_empty() {
            ui.label(RichText::new("no service information yet").color(Color32::GRAY));
        }
        let mut choose = None;
        egui::Grid::new("programs").num_columns(2).striped(true).spacing([8.0, 3.0]).show(ui, |ui| {
            for p in &tel.programs {
                let icon = if p.is_tv() { "📺" } else if p.is_radio() { "📻" } else { "▫" };
                let mut name = format!("{icon} {}", p.label());
                if p.scrambled {
                    name += " 🔒";
                }
                if ui.selectable_label(self.program == Some(p.number), name).clicked() {
                    choose = Some(p.number);
                }
                let now = p.now.as_ref().map(|e| e.name.clone()).unwrap_or_default();
                ui.add(egui::Label::new(RichText::new(now).small()).truncate()).on_hover_ui(|ui| {
                    for (w, e) in [("now", &p.now), ("next", &p.next)] {
                        if let Some(e) = e {
                            ui.label(RichText::new(format!("{w}: {} {} ({} min)", &e.start[11..], e.name, e.duration / 60)).strong());
                            if !e.text.is_empty() {
                                ui.label(&e.text);
                            }
                        }
                    }
                    ui.label(format!("service {} ({:#04x}), PMT PID {:#x}", p.number, p.service_type, p.pmt_pid));
                    for s in &p.streams {
                        ui.label(format!("PID {:#06x}  {}  {}", s.pid, s.kind(), s.language.as_deref().unwrap_or("")));
                    }
                });
                ui.end_row();
            }
        });
        if let Some(c) = choose {
            self.play(Some(c));
        }
        // audio
        let audio_tracks: Vec<String> = self
            .program
            .and_then(|p| tel.programs.iter().find(|q| q.number == p))
            .map(|p| p.streams.iter().filter(|s| s.is_audio()).map(|s| format!("{} {}", s.kind(), s.language.as_deref().unwrap_or(""))).collect())
            .unwrap_or_default();
        let mut restart = false;
        ui.horizontal(|ui| {
            restart |= ui.checkbox(&mut self.audio, "audio").changed();
            if audio_tracks.len() > 1 {
                egui::ComboBox::from_id_salt("audio track")
                    .selected_text(audio_tracks.get(self.audio_track).cloned().unwrap_or_default())
                    .show_ui(ui, |ui| {
                        for (i, t) in audio_tracks.iter().enumerate() {
                            restart |= ui.selectable_value(&mut self.audio_track, i, format!("{}: {t}", i + 1)).changed();
                        }
                    });
            }
            if ui.add(egui::Slider::new(&mut self.volume, 0.0..=100.0).text("volume").show_value(false)).changed()
                && let Some(p) = &self.player
            {
                p.set_volume(self.volume);
            }
            restart |= ui.checkbox(&mut self.hwaccel, "HW decode").changed();
        });
        if restart && self.program.is_some() {
            self.play(self.program);
        }
        if let Some(st) = &self.video_stats.1
            && self.player.is_some()
        {
            ui.label(RichText::new(format!("{}   {}", st.video, st.audio)).small().color(Color32::GRAY));
        }
        // teletext of the playing program
        ui.add_enabled_ui(self.teletext.is_some(), |ui| {
            ui.horizontal(|ui| {
                let subtitles = self.subtitle_page(tel);
                let on_subtitles = self.ttx.open && self.ttx.page == subtitles;
                if ui.selectable_label(self.ttx.open && !on_subtitles, "Teletext").on_hover_text("pages of the service (T)").clicked() {
                    self.ttx.open = !self.ttx.open || on_subtitles;
                    if on_subtitles {
                        self.ttx.go(0x100);
                    }
                }
                if ui.selectable_label(on_subtitles, "Subtitles").on_hover_text(format!("teletext page {subtitles:03x} over the video")).clicked() {
                    self.ttx.open = !on_subtitles;
                    if !on_subtitles {
                        self.ttx.go(subtitles);
                    }
                }
                if self.teletext.is_none() && self.program.is_some() {
                    ui.label(RichText::new("no teletext").small());
                }
            });
        });
        ui.horizontal(|ui| {
            if self.recorder.is_none() {
                if ui.button("⏺ Record TS").clicked() {
                    let f = self.radio.tuner().frequency;
                    match Recorder::start(self.radio.subscribe_ts(4096), f) {
                        Ok(r) => {
                            self.radio.log(format!("recording to {}", r.path.display()));
                            self.recorder = Some(r);
                        }
                        Err(e) => self.radio.log(format!("recording failed: {e}")),
                    }
                }
            } else if ui.button("⏹ Stop recording").clicked()
                && let Some(r) = self.recorder.take()
            {
                self.radio.log(format!("recorded {:.1} MB to {}", r.bytes() as f64 / 1e6, r.path.display()));
            }
            if let Some(r) = &self.recorder {
                ui.label(RichText::new(r.path.display().to_string()).small());
            }
        });
    }

    fn spectrum(&mut self, ui: &mut egui::Ui, tel: &Telemetry, input: &crate::source::InputStats) {
        let (spec, _) = self.radio.input.shared.spectrum.lock().unwrap().clone();
        let f0 = input.frequency.unwrap_or(0.0) / 1e6;
        let fs = input.sample_rate / 1e6;
        let n = spec.len().max(1) as f64;
        let pts: PlotPoints = spec.iter().enumerate().map(|(i, &p)| [f0 + (i as f64 - n / 2.0) * fs / n, p as f64]).collect();
        let occupied = tel.params.as_ref().map(|p| p.k_total as f64 / p.fft_size as f64 * fs_t2(self.radio.settings().bandwidth_mhz) / 1e6).unwrap_or(0.0);
        Plot::new("spectrum")
            .height(170.0)
            .allow_scroll(false)
            .y_axis_label("dBFS")
            .x_axis_formatter(|m, _| format!("{:.1}", m.value))
            .include_y(-100.0)
            .include_y(-20.0)
            .show(ui, |p| {
                p.line(Line::new("power", pts).color(Color32::from_rgb(90, 170, 255)));
                if occupied > 0.0 {
                    for x in [f0 - occupied / 2.0, f0 + occupied / 2.0] {
                        p.vline(VLine::new("channel", x).color(Color32::from_rgba_unmultiplied(255, 200, 0, 160)));
                    }
                }
            });
    }

    fn decoder(&mut self, ui: &mut egui::Ui, tel: &Telemetry) {
        let d = &tel.demod;
        let f = &tel.fec;
        let t = &tel.ts;
        egui::Grid::new("decoder").num_columns(2).striped(true).show(ui, |ui| {
            let mut row = |k: &str, v: String| {
                ui.label(k);
                ui.label(RichText::new(v).monospace());
                ui.end_row();
            };
            row("Frequency offset", format!("{:+.1} Hz", d.cfo_hz));
            row("Sample clock offset", format!("{:+.3} ppm", d.sco_ppm));
            row("Pilot SNR", format!("{:.1} dB", d.snr_db));
            row("MER", format!("{:.1} dB", f.mer_db));
            row("T2 frames", format!("{}", d.frames));
            row("L1-pre / post errors", format!("{} / {}", d.l1_pre_errors, d.l1_post_errors));
            row("Resyncs", format!("{}", d.resyncs));
            row("FEC blocks", format!("{}", f.fec_blocks));
            row("LDPC not converged", format!("{}", f.ldpc_failed));
            row("LDPC iterations (avg)", format!("{:.2}", f.ldpc_iterations as f64 / (f.fec_blocks - f.ldpc_failed).max(1) as f64));
            row("BCH corrected", format!("{} blocks / {} bits", f.bch_corrected_blocks, f.bch_corrected_bits));
            row("BCH failed", format!("{}", f.bch_failed));
            row("Retried (recovered)", format!("{} ({})", f.retried, f.retried_ok));
            row("BB frames (CRC errors)", format!("{} ({})", t.bbframes, t.bb_crc_errors));
            row("TS packets (errors)", format!("{} ({})", t.packets, t.error_packets));
            row("Null packets reinserted", format!("{}", t.null_packets));
            row("TS bit rate", format!("{:.3} Mbit/s", tel.ts_bitrate / 1e6));
        });
    }
}

fn fs_t2(bw_mhz: f64) -> f64 {
    dvbt2::params::t2_sample_rate(bw_mhz * 1e6).unwrap_or(dvbt2::params::T2_SAMPLE_RATE)
}

fn signal(ui: &mut egui::Ui, tel: &Telemetry, input: &crate::source::InputStats) {
    ui.horizontal(|ui| {
        ui.label(lock_badge(tel, input.connected).strong().size(15.0));
        if let Some(p) = &tel.params {
            ui.label(format!("{:?} {:?} {:?}{}", p.fft, p.gi, p.pp, if p.miso { " MISO" } else { "" }));
        }
    });
    if let (Some(post), Some(id)) = (&tel.post, tel.plp_id)
        && let Some(p) = post.plps.iter().find(|p| p.id == id)
    {
        ui.label(format!("PLP {id}: {}", plp_mode(p)));
    }
    let bar = |ui: &mut egui::Ui, label: &str, v: f32, lo: f32, hi: f32, unit: &str| {
        ui.horizontal(|ui| {
            ui.add_sized([70.0, 16.0], egui::Label::new(label));
            let frac = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
            let color = Color32::from_rgb((230.0 * (1.0 - frac)) as u8 + 20, (190.0 * frac) as u8 + 40, 60);
            ui.add(egui::ProgressBar::new(frac).desired_width(220.0).fill(color).text(format!("{v:.1} {unit}")));
        });
    };
    if locked(tel) {
        bar(ui, "SNR", tel.demod.snr_db, 0.0, 35.0, "dB");
        bar(ui, "MER", tel.fec.mer_db, 0.0, 35.0, "dB");
        if let Some(h) = tel.history.back() {
            let ok = 1.0 - h.failed as f32 / h.blocks.max(1) as f32;
            bar(ui, "blocks ok", ok * 100.0, 0.0, 100.0, "%");
        }
    }
}

/// Constellation as a density image (cheap to draw at any number of cells), with the ideal
/// points on top.
fn constellation(ui: &mut egui::Ui, tel: &Telemetry, tex: &mut Option<(egui::TextureHandle, u64)>) {
    const N: usize = 256;
    const RANGE: f32 = 1.45;
    if tex.as_ref().is_none_or(|t| t.1 != tel.frames) {
        let mut count = vec![0u32; N * N];
        for c in &tel.points {
            let x = ((c.re / RANGE + 1.0) * 0.5 * N as f32) as isize;
            let y = ((1.0 - c.im / RANGE) * 0.5 * N as f32) as isize;
            if (0..N as isize).contains(&x) && (0..N as isize).contains(&y) {
                count[y as usize * N + x as usize] += 1;
            }
        }
        let max = count.iter().copied().max().unwrap_or(1).max(1) as f32;
        let pixels = count
            .iter()
            .map(|&n| {
                if n == 0 {
                    return Color32::from_rgb(12, 14, 20);
                }
                let v = ((1.0 + n as f32).ln() / (1.0 + max).ln()).clamp(0.0, 1.0);
                // dark blue -> cyan -> yellow -> white
                let (r, g, b) = if v < 0.5 {
                    (0.0, v * 2.0, 0.5 + v)
                } else {
                    ((v - 0.5) * 2.0, 1.0, (1.0 - (v - 0.5) * 2.0).max(0.3))
                };
                Color32::from_rgb((60.0 + 195.0 * r) as u8, (60.0 + 195.0 * g) as u8, (80.0 + 175.0 * b) as u8)
            })
            .collect();
        let img = egui::ColorImage { size: [N, N], source_size: egui::vec2(N as f32, N as f32), pixels };
        match tex {
            Some((t, f)) => {
                t.set(img, egui::TextureOptions::NEAREST);
                *f = tel.frames;
            }
            None => *tex = Some((ui.ctx().load_texture("constellation", img, egui::TextureOptions::NEAREST), tel.frames)),
        }
    }
    let title = tel.modulation.map(|m| format!("{m:?}")).unwrap_or_default();
    ui.label(format!("{title}  ({} cells, derotated)", tel.points.len()));
    let side = ui.available_width().min(320.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
    if let Some((t, _)) = tex {
        ui.painter().image(t.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
    }
    let to_screen = |x: f64, y: f64| {
        egui::pos2(rect.center().x + (x as f32 / RANGE) * rect.width() * 0.5, rect.center().y - (y as f32 / RANGE) * rect.height() * 0.5)
    };
    let axis = egui::Stroke::new(1.0, Color32::from_white_alpha(40));
    ui.painter().line_segment([to_screen(-1.45, 0.0), to_screen(1.45, 0.0)], axis);
    ui.painter().line_segment([to_screen(0.0, -1.45), to_screen(0.0, 1.45)], axis);
    for [x, y] in tel.modulation.map(ideal_points).unwrap_or_default() {
        ui.painter().circle_filled(to_screen(x, y), 1.5, Color32::from_rgb(255, 70, 70));
    }
}

/// Unrotated constellation points, normalised to unit power.
fn ideal_points(c: Constellation) -> Vec<[f64; 2]> {
    let m = 1usize << (c.bits() / 2);
    let norm = (2.0 * ((m * m) as f64 - 1.0) / 3.0).sqrt();
    let lv: Vec<f64> = (0..m).map(|i| (2 * i) as f64 - (m - 1) as f64).map(|v| v / norm).collect();
    lv.iter().flat_map(|&a| lv.iter().map(move |&b| [a, b])).collect()
}

fn channel(ui: &mut egui::Ui, tel: &Telemetry, bw_mhz: f64) {
    let n = tel.channel_db.len().max(1) as f64;
    // carrier position to MHz from the channel centre
    let span = tel.params.as_ref().map(|p| p.k_total as f64 / p.fft_size as f64 * fs_t2(bw_mhz) / 1e6).unwrap_or(1.0);
    let ch: PlotPoints = tel.channel_db.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(i, &v)| [(i as f64 / n - 0.5) * span, v as f64]).collect();
    ui.label("|H|² per carrier (dB) vs. MHz from the channel centre");
    Plot::new("channel").height(130.0).allow_scroll(false).show(ui, |p| {
        p.line(Line::new("|H|²", ch).color(Color32::from_rgb(120, 220, 120)));
    });
    let mer: PlotPoints = tel.carrier_mer_db.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(i, &v)| [(i as f64 / n - 0.5) * span, v as f64]).collect();
    ui.label("MER per carrier (dB, from decoded codewords)");
    Plot::new("carrier mer").height(130.0).allow_scroll(false).include_y(0.0).show(ui, |p| {
        p.line(Line::new("MER", mer).color(Color32::from_rgb(255, 170, 60)));
    });
}

fn history(ui: &mut egui::Ui, tel: &Telemetry) {
    let t1 = tel.history.back().map(|h| h.t).unwrap_or(0.0);
    let pts = |f: &dyn Fn(&crate::receiver::HistoryPoint) -> f64| -> PlotPoints { tel.history.iter().map(|h| [h.t - t1, f(h)]).collect() };
    Plot::new("history")
        .height(140.0)
        .allow_scroll(false)
        .include_y(0.0)
        .include_y(30.0)
        .legend(egui_plot::Legend::default())
        .x_axis_formatter(|m, _| format!("{:.0} s", m.value))
        .show(ui, |p| {
            p.line(Line::new("SNR dB", pts(&|h| h.snr_db as f64)).color(Color32::from_rgb(90, 170, 255)));
            p.line(Line::new("MER dB", pts(&|h| h.mer_db as f64)).color(Color32::from_rgb(120, 220, 120)));
            p.line(Line::new("LDPC it", pts(&|h| h.iterations as f64)).color(Color32::from_rgb(200, 200, 200)));
            p.points(
                Points::new("failed blocks", tel.history.iter().filter(|h| h.failed > 0).map(|h| [h.t - t1, (h.failed as f64).min(30.0)]).collect::<PlotPoints>())
                    .radius(2.5)
                    .color(Color32::from_rgb(255, 70, 70)),
            );
            p.hline(HLine::new("", 0.0).color(Color32::DARK_GRAY));
        });
}

fn plp_mode(p: &dvbt2::l1::PlpConfig) -> String {
    let m = Constellation::from_l1(p.modulation).map(|c| format!("{c:?}")).unwrap_or("?".into());
    let r = CodeRate::from_l1(p.cod).map(|c| format!("{c:?}")).unwrap_or("?".into());
    format!("{m} {r}{} {}", if p.rotation != 0 { " rotated" } else { "" }, if p.fec_type == 0 { "16K" } else { "64K" })
}

fn l1(ui: &mut egui::Ui, tel: &Telemetry) {
    let (Some(params), Some(pre), Some(post)) = (&tel.params, &tel.pre, &tel.post) else {
        ui.label("not locked");
        return;
    };
    egui::Grid::new("l1").num_columns(2).striped(true).show(ui, |ui| {
        let mut row = |k: &str, v: String| {
            ui.label(k);
            ui.label(RichText::new(v).monospace());
            ui.end_row();
        };
        row("FFT", format!("{:?}{}{}", params.fft, if params.extended { " extended" } else { "" }, if params.miso { " MISO" } else { " SISO" }));
        row("Guard interval", format!("{:?}", params.gi));
        row("Pilot pattern", format!("{:?}", params.pp));
        row("PAPR", format!("{:?}", params.papr));
        row("Active carriers", format!("{}", params.k_total));
        row("P2 symbols", format!("{}", params.n_p2));
        row("Data symbols", format!("{}{}", params.l_data, if params.fc { " (incl. frame closing)" } else { "" }));
        row("T2 frames / superframe", format!("{}", pre.num_t2_frames));
        row("Stream type", match pre.typ { 0 => "TS", 1 => "GS", 2 => "TS+GS", _ => "?" }.to_string());
        row("T2 version", format!("{}", pre.t2_version));
        row("Cell ID", format!("{:#06x}", pre.cell_id));
        row("Network ID", format!("{:#06x}", pre.network_id));
        row("T2 system ID", format!("{:#06x}", pre.t2_system_id));
        row("RF channels", format!("{} (this {})", pre.num_rf, pre.current_rf_idx));
        row("L1-post", format!("{} {} ({} bits)", Constellation::from_l1(pre.post_mod).map(|c| format!("{c:?}")).unwrap_or("?".into()), if pre.post_scrambled != 0 { "scrambled" } else { "" }, pre.post_info_size));
        row("Sub-slices", format!("{}", post.sub_slices_per_frame));
        row("Aux streams", format!("{}", post.num_aux));
        row("FEF", format!("{:?}", post.fef));
        row("Frame index", format!("{}", post.dynamic.frame_idx));
    });
    ui.add_space(4.0);
    egui::Grid::new("plps").num_columns(6).striped(true).show(ui, |ui| {
        for h in ["PLP", "type", "mode", "blocks", "TI", "start"] {
            ui.label(RichText::new(h).strong());
        }
        ui.end_row();
        for (c, d) in post.plps.iter().zip(&post.dynamic.plps) {
            ui.label(format!("{}", c.id));
            ui.label(match c.typ { 0 => "common", 1 => "data 1", 2 => "data 2", _ => "?" });
            ui.label(plp_mode(c));
            ui.label(format!("{} / {}", d.num_blocks, c.num_blocks_max));
            ui.label(format!("{}{}", if c.time_il_type == 0 { "N_TI " } else { "P_I " }, c.time_il_length));
            ui.label(format!("{}", d.start));
            ui.end_row();
        }
    });
}

fn transport(ui: &mut egui::Ui, tel: &Telemetry) {
    ui.label(format!("{:.3} Mbit/s, {} programs", tel.ts_bitrate / 1e6, tel.programs.len()));
    egui::Grid::new("pids").num_columns(3).striped(true).show(ui, |ui| {
        for h in ["PID", "packets", "CC errors"] {
            ui.label(RichText::new(h).strong());
        }
        ui.end_row();
        for &(pid, n, cc) in &tel.pids {
            ui.label(RichText::new(format!("{pid:#06x}")).monospace());
            ui.label(format!("{n}"));
            ui.label(if cc > 0 { RichText::new(format!("{cc}")).color(Color32::from_rgb(230, 80, 80)) } else { RichText::new("0") });
            ui.end_row();
        }
    });
}

/// (channel number, centre frequency MHz): VHF band III (7 MHz) and UHF (8 MHz), Europe.
fn channels() -> Vec<(u32, f64)> {
    let mut v: Vec<(u32, f64)> = (5..=12).map(|n| (n, 177.5 + 7.0 * (n - 5) as f64)).collect();
    v.extend((21..=69).map(|n| (n, 474.0 + 8.0 * (n - 21) as f64)));
    v
}

fn channel_of(mhz: f64) -> Option<(u32, f64)> {
    channels().into_iter().find(|&(_, f)| (f - mhz).abs() < 0.01)
}
