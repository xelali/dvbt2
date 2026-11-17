//! A page as shown: 25 rows of 40 character cells with their display attributes.

use crate::charset;
use crate::{COLS, Page, ROWS};

/// Part of a double height character shown in a cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Height {
    #[default]
    Normal,
    /// Upper half of a double height character.
    Top,
    /// Lower half (in the row below).
    Bottom,
}

/// A character cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    /// The character (a space for a mosaic).
    pub ch: char,
    /// Block mosaic: bit 0 top left, 1 top right, 2 middle left, 3 middle right, 4 bottom
    /// left, 5 bottom right.
    pub mosaic: Option<u8>,
    /// Mosaic blocks drawn apart (separated mosaics).
    pub separated: bool,
    /// Colours: 0 black, 1 red, 2 green, 3 yellow, 4 blue, 5 magenta, 6 cyan, 7 white.
    pub fg: u8,
    pub bg: u8,
    /// The foreground blinks.
    pub flash: bool,
    /// Concealed text (a space unless revealed).
    pub concealed: bool,
    /// Inside a box: the part shown of a subtitle or newsflash page.
    pub boxed: bool,
    pub height: Height,
}

impl Cell {
    const BLANK: Cell = Cell { ch: ' ', mosaic: None, separated: false, fg: 7, bg: 0, flash: false, concealed: false, boxed: false, height: Height::Normal };

    /// Nothing but background.
    pub fn is_blank(&self) -> bool {
        self.ch == ' ' && self.mosaic.is_none_or(|m| m == 0)
    }
}

/// The display of a page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Screen {
    cells: Vec<Cell>,
    /// Subtitle or newsflash: only the boxed cells are shown, over the picture.
    pub overlay: bool,
    /// The page has been received (set by [`crate::Decoder::screen`]).
    pub found: bool,
}

impl Screen {
    pub fn blank() -> Screen {
        Screen { cells: vec![Cell::BLANK; ROWS * COLS], overlay: false, found: false }
    }

    pub fn cell(&self, row: usize, col: usize) -> &Cell {
        &self.cells[row * COLS + col]
    }

    pub fn cell_mut(&mut self, row: usize, col: usize) -> &mut Cell {
        &mut self.cells[row * COLS + col]
    }

    /// Sets a plain character.
    pub fn put(&mut self, row: usize, col: usize, ch: char, fg: u8) {
        if row < ROWS && col < COLS {
            self.cells[row * COLS + col] = Cell { ch, fg, ..Cell::BLANK };
        }
    }

    /// Writes plain text.
    pub fn print(&mut self, row: usize, col: usize, text: &str, fg: u8) {
        for (i, ch) in text.chars().enumerate() {
            self.put(row, col + i, ch, fg);
        }
    }

    /// The rows as text, without trailing spaces: mosaics as block characters, and of a
    /// subtitle or newsflash page only the boxed parts.
    pub fn text(&self) -> Vec<String> {
        self.cells
            .chunks(COLS)
            .map(|row| {
                let s: String = row
                    .iter()
                    .map(|c| match c.mosaic {
                        _ if self.overlay && !c.boxed => ' ',
                        _ if c.height == Height::Bottom => ' ',
                        Some(m) => mosaic_char(m),
                        None => c.ch,
                    })
                    .collect();
                s.trim_end().to_string()
            })
            .collect()
    }

    /// The display of a page; `reveal` shows concealed text.
    pub fn render(page: &Page, reveal: bool) -> Screen {
        let mut s = Screen::blank();
        s.overlay = page.flags.subtitle || page.flags.newsflash;
        let subset = charset::subset(page.region, page.national);
        let extra = enhancements(page);
        let mut lower_half = false;
        for r in 0..ROWS {
            // the row under double height characters shows their lower halves
            if std::mem::take(&mut lower_half) {
                continue;
            }
            if page.received & (1 << r) == 0 || (r == 0 && page.flags.suppress_header) {
                continue;
            }
            let mut double = false;
            let mut st = Attributes::default();
            for col in 0..COLS {
                let mut cell = st.next(page.rows[r][col], subset);
                if let Some(&(_, _, ch)) = extra.iter().rev().find(|e| (e.0, e.1) == (r, col)) {
                    cell.ch = ch;
                    cell.mosaic = None;
                }
                if cell.concealed && !reveal {
                    cell.ch = ' ';
                    cell.mosaic = None;
                }
                double |= cell.height == Height::Top;
                s.cells[r * COLS + col] = cell;
            }
            if double && r + 1 < ROWS {
                lower_half = true;
                for col in 0..COLS {
                    let up = s.cells[r * COLS + col];
                    s.cells[(r + 1) * COLS + col] = match up.height {
                        Height::Top => Cell { height: Height::Bottom, ..up },
                        _ => Cell { ch: ' ', mosaic: None, ..up },
                    };
                }
            }
        }
        s
    }
}

/// Unicode block character of a mosaic (legacy computing sextants).
fn mosaic_char(m: u8) -> char {
    match m & 0x3f {
        0 => ' ',
        0x15 => '▌',
        0x2a => '▐',
        0x3f => '█',
        m => char::from_u32(0x1fb00 + m as u32 - 1 - (m > 0x15) as u32 - (m > 0x2a) as u32).unwrap_or('▒'),
    }
}

/// Attribute state along a row (clause 12.2: spacing attributes).
struct Attributes {
    fg: u8,
    bg: u8,
    mosaic: bool,
    separated: bool,
    flash: bool,
    conceal: bool,
    boxed: bool,
    double: bool,
    hold: bool,
    /// Last mosaic shown, for held mosaics: (pattern, separated).
    held: (u8, bool),
}

impl Default for Attributes {
    fn default() -> Self {
        Attributes { fg: 7, bg: 0, mosaic: false, separated: false, flash: false, conceal: false, boxed: false, double: false, hold: false, held: (0, false) }
    }
}

impl Attributes {
    /// The cell for the next code of the row.
    fn next(&mut self, c: u8, subset: usize) -> Cell {
        let mut cell = Cell::BLANK;
        if c < 0x20 {
            // attributes that apply from this cell on
            match c {
                0x09 => self.flash = false,
                0x0c => {
                    if self.double {
                        self.held = (0, false);
                    }
                    self.double = false;
                }
                0x18 => self.conceal = true,
                0x19 => self.separated = false,
                0x1a => self.separated = true,
                0x1c => self.bg = 0,
                0x1d => self.bg = self.fg,
                0x1e => self.hold = true,
                _ => {}
            }
            if self.hold && self.mosaic {
                cell.mosaic = Some(self.held.0);
                cell.separated = self.held.1;
            }
        } else if self.mosaic && c & 0x20 != 0 {
            let m = (c & 0x1f) | (c & 0x40) >> 1;
            cell.mosaic = Some(m);
            cell.separated = self.separated;
            self.held = (m, self.separated);
        } else {
            cell.ch = charset::g0(c, subset);
        }
        cell.fg = self.fg;
        cell.bg = self.bg;
        cell.flash = self.flash;
        cell.concealed = self.conceal;
        cell.boxed = self.boxed;
        cell.height = if self.double { Height::Top } else { Height::Normal };
        // attributes that apply from the next cell on
        match c {
            0x00..=0x07 => {
                if self.mosaic {
                    self.held = (0, false);
                }
                self.fg = c;
                self.mosaic = false;
                self.conceal = false;
            }
            0x10..=0x17 => {
                if !self.mosaic {
                    self.held = (0, false);
                }
                self.fg = c - 0x10;
                self.mosaic = true;
                self.conceal = false;
            }
            0x08 => self.flash = true,
            0x0a => self.boxed = false,
            0x0b => self.boxed = true,
            0x0d | 0x0f => {
                if !self.double {
                    self.held = (0, false);
                }
                self.double = true;
            }
            0x1f => self.hold = false,
            _ => {}
        }
        cell
    }
}

/// Characters placed by the packets X/26 of a page (clause 12.3, level 1.5): (row, column,
/// character).
fn enhancements(page: &Page) -> Vec<(usize, usize, char)> {
    let mut out = Vec::new();
    let mut row = 0usize;
    'packets: for (_, triplets) in &page.enhancements {
        for &t in triplets {
            if t == u32::MAX {
                continue;
            }
            let (address, mode, data) = ((t & 0x3f) as usize, (t >> 6) & 0x1f, (t >> 11) as u8 & 0x7f);
            if address >= 40 {
                match mode {
                    // full row colour, set active position
                    0x01 | 0x04 => row = if address == 40 { 24 } else { address - 40 },
                    0x07 if address == 63 => row = 0,
                    0x1f => break 'packets,
                    _ => {}
                }
                continue;
            }
            match mode {
                0x0f if data >= 0x20 => out.push((row, address, charset::g2(data))),
                0x10 if data == 0x2a => out.push((row, address, '@')),
                0x10..=0x1f if data >= 0x20 => out.push((row, address, charset::with_diacritic(charset::g0_base(data), (mode - 0x10) as u8))),
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Decoder;
    use crate::tests::{header, row, triplets};

    fn decode(lines: &[[u8; 42]]) -> Decoder {
        let mut d = Decoder::new();
        for l in lines {
            d.packet(l);
        }
        d.packet(&header(0x1ff, 0, 0x80, ""));
        d
    }

    #[test]
    fn double_height_and_mosaics() {
        let d = decode(&[
            header(0x100, 0, 0x81, ""),
            row(1, 1, b"\x0dBig\x0c small"),
            row(1, 2, b"hidden by the row above"),
            // mosaics: letters blast through, hold repeats the last mosaic over an attribute
            row(1, 3, b"\x17\x7f\x35A\x1e\x11\x1a\x21\x1f\x01\x7f"),
        ]);
        let s = d.screen(0x100, None, false);
        assert_eq!(s.text()[1], " Big  small");
        assert_eq!(s.text()[2], "");
        assert_eq!((s.cell(1, 1).height, s.cell(2, 1).height, s.cell(2, 1).ch), (Height::Top, Height::Bottom, 'B'));
        assert_eq!((s.cell(1, 6).height, s.cell(2, 6).ch), (Height::Normal, ' '));
        let m: Vec<Option<u8>> = (0..11).map(|c| s.cell(3, c).mosaic).collect();
        assert_eq!(m, [None, Some(0x3f), Some(0x15), None, Some(0x15), Some(0x15), Some(0x15), Some(0x01), Some(0x01), None, None]);
        assert_eq!((s.cell(3, 3).ch, s.cell(3, 3).fg), ('A', 7));
        // the held mosaic takes the colour in force; the new colour applies after the attribute
        assert_eq!((s.cell(3, 5).fg, s.cell(3, 6).fg), (7, 1));
        assert!(!s.cell(3, 6).separated && s.cell(3, 7).separated);
        assert_eq!(s.cell(3, 10).ch, '■');
        assert_eq!(s.text()[3], " █▌A▌▌▌\u{1fb00}\u{1fb00} ■");
    }

    #[test]
    fn conceal_flash_national_and_enhancement() {
        let d = decode(&[
            // national option 001 (C14): German
            header(0x100, 0, 0x81 | 1 << 10, ""),
            row(1, 1, b"\x18secret\x07shown \x08blink\x09 [e "),
            // row 1 column 23: e with diaeresis; column 24: the euro sign of the G2 set
            triplets(1, 26, 0, &[(41, 0x04, 0), (23, 0x18, b'e'), (24, 0x0f, 0x56)]),
        ]);
        let s = d.screen(0x100, None, false);
        assert_eq!(s.text()[1], "        shown  blink  Äë€");
        assert!(s.cell(1, 1).concealed && !s.cell(1, 8).concealed);
        assert!(s.cell(1, 15).flash && !s.cell(1, 21).flash);
        assert_eq!(d.screen(0x100, None, true).text()[1], " secret shown  blink  Äë€");
    }
}
