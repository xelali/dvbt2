//! Teletext (ETSI EN 300 706) from a DVB transport stream (EN 300 472): the packets of a
//! teletext PID are assembled into pages, which are rendered to a 40 x 25 character screen.
//!
//! Display level 1.5: spacing attributes (colours, mosaics, double height, flash, conceal,
//! boxes for subtitles and newsflashes), the Latin national option subsets, and the
//! characters and diacritical marks of packets X/26. Linked pages of packet X/27 (the four
//! coloured keys) are kept. Not done: level 2.5 and above (redefined colours, objects, DRCS),
//! non-Latin character sets.
//!
//! ```no_run
//! let mut ttx = teletext::Decoder::new();
//! # let packets: Vec<[u8; 188]> = Vec::new();
//! for packet in &packets {
//!     ttx.ts_packet(packet); // the packets of the teletext PID
//! }
//! for line in ttx.screen(0x100, None, false).text() {
//!     println!("{line}");
//! }
//! ```

pub mod charset;
mod screen;

use std::collections::{BTreeMap, HashMap};

pub use screen::{Cell, Height, Screen};

pub const ROWS: usize = 25;
pub const COLS: usize = 40;

const fn ham84_encode(d: u8) -> u8 {
    let (d1, d2, d3, d4) = (d & 1, (d >> 1) & 1, (d >> 2) & 1, (d >> 3) & 1);
    let p1 = 1 ^ d1 ^ d3 ^ d4;
    let p2 = 1 ^ d1 ^ d2 ^ d4;
    let p3 = 1 ^ d1 ^ d2 ^ d3;
    let p4 = 1 ^ p1 ^ d1 ^ p2 ^ d2 ^ p3 ^ d3 ^ d4;
    p1 | d1 << 1 | p2 << 2 | d2 << 3 | p3 << 4 | d3 << 5 | p4 << 6 | d4 << 7
}

/// Hamming 8/4 decoding table: the value, or -1 for two bit errors.
const HAM84: [i8; 256] = {
    let mut t = [-1i8; 256];
    let mut b = 0;
    while b < 256 {
        let mut d = 0;
        while d < 16 {
            if (b as u8 ^ ham84_encode(d)).count_ones() <= 1 {
                t[b] = d as i8;
            }
            d += 1;
        }
        b += 1;
    }
    t
};

/// Hamming 8/4 (clause 8.2): four bits, single errors corrected.
fn ham84(b: u8) -> Option<u8> {
    let v = HAM84[b as usize];
    (v >= 0).then_some(v as u8)
}

/// Odd parity (clause 8.1): seven bits.
fn parity(b: u8) -> Option<u8> {
    (b.count_ones() & 1 == 1).then_some(b & 0x7f)
}

/// Hamming 24/18 (clause 8.3): 18 bits, single errors corrected.
fn ham2418(b: &[u8]) -> Option<u32> {
    let mut v = b[0] as u32 | (b[1] as u32) << 8 | (b[2] as u32) << 16;
    // bit `pos - 1` of v is the bit at position `pos` of the triplet
    let mut syndrome = 0;
    for i in 0..5 {
        let mask = (1..=23u32).filter(|pos| pos & (1 << i) != 0).fold(0u32, |m, pos| m | 1 << (pos - 1));
        if (v & mask).count_ones() & 1 == 0 {
            syndrome |= 1 << i;
        }
    }
    let odd = v.count_ones() & 1 == 1;
    match (syndrome, odd) {
        (0, _) => {}
        (s, false) if s <= 23 => v ^= 1 << (s - 1),
        _ => return None,
    }
    Some(((v >> 2) & 1) | ((v >> 4) & 7) << 1 | ((v >> 8) & 0x7f) << 4 | ((v >> 16) & 0x7f) << 11)
}

/// Control bits of a page header (clause 9.3.1.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flags {
    /// C4: the page differs from its previous transmission.
    pub erase: bool,
    /// C5: only the boxed parts are shown, over the picture.
    pub newsflash: bool,
    /// C6: only the boxed parts are shown, over the picture.
    pub subtitle: bool,
    /// C7: row 0 is not shown.
    pub suppress_header: bool,
    /// C8
    pub update: bool,
    /// C10: the page is not shown.
    pub inhibit_display: bool,
}

/// A page as received.
#[derive(Clone, Debug)]
pub struct Page {
    /// Page number as shown: three hexadecimal digits, 0x100 to 0x899.
    pub number: u16,
    /// Sub-code S1 to S4 of the header (0x0001.. for the sub-pages of a rotating page).
    pub subcode: u16,
    pub flags: Flags,
    /// National option C12 C13 C14.
    pub national: u8,
    /// Region of the character set designation (X/28, M/29; 0 without).
    pub region: u8,
    /// Characters and spacing attributes, parity removed. Row 0 from column 8 is the header.
    pub rows: [[u8; COLS]; ROWS],
    /// Bit per row received.
    pub received: u32,
    /// Packets X/26 by designation code: 13 triplets each (`u32::MAX` if uncorrectable).
    pub enhancements: Vec<(u8, [u32; 13])>,
    /// Linked pages of X/27/0 (red, green, yellow, blue, a fifth, index), with their sub-code.
    pub links: [Option<(u16, u16)>; 6],
    /// Value of [`Decoder::version`] when the page was completed.
    pub seq: u64,
}

impl Page {
    fn blank(number: u16) -> Page {
        Page {
            number,
            subcode: 0,
            flags: Flags::default(),
            national: 0,
            region: 0,
            rows: [[0x20; COLS]; ROWS],
            received: 0,
            enhancements: Vec::new(),
            links: [None; 6],
            seq: 0,
        }
    }

    /// Key of the page among the sub-pages of its number: the sub-code of a rotating page
    /// (01 to 79), otherwise 0 (the sub-code may carry other things, such as a time).
    fn sub_key(subcode: u16) -> u16 {
        let (lo, hi) = (subcode & 0x0f, (subcode >> 4) & 0x0f);
        if subcode >> 8 == 0 && subcode != 0 && lo <= 9 && hi <= 7 { subcode } else { 0 }
    }
}

/// Counters of a [`Decoder`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Teletext packets (lines).
    pub packets: u64,
    /// Packets dropped for an uncorrectable address or header.
    pub hamming_errors: u64,
    /// Characters with a parity error (the previous character is kept).
    pub parity_errors: u64,
    /// Uncorrectable triplets of packets X/26 to M/29.
    pub triplet_errors: u64,
    /// Pages completed.
    pub pages: u64,
    /// Transport stream packets lost or damaged (PES packets dropped).
    pub ts_errors: u64,
}

#[derive(Default)]
struct Entry {
    subs: BTreeMap<u16, Page>,
    latest: u16,
}

/// Teletext decoder of one service: collects the pages of a teletext elementary stream.
#[derive(Default)]
pub struct Decoder {
    pages: HashMap<u16, Entry>,
    /// Page being received, per magazine.
    current: [Option<Page>; 8],
    /// Character set region of M/29, per magazine.
    mag_region: [u8; 8],
    /// Text of the last header (the rolling header and the clock).
    header: [u8; 32],
    version: u64,
    stats: Stats,
    // PES reassembly
    pes: Vec<u8>,
    in_pes: bool,
    last_cc: Option<u8>,
}

impl Decoder {
    pub fn new() -> Decoder {
        Decoder { header: [0x20; 32], ..Default::default() }
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Increments whenever a page is completed.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Text of the most recent page header of any page (32 characters: the service's
    /// header line, ending in the clock).
    pub fn header(&self) -> &[u8; 32] {
        &self.header
    }

    /// A page: sub-page `sub`, or the one received last.
    pub fn page(&self, number: u16, sub: Option<u16>) -> Option<&Page> {
        let e = self.pages.get(&number)?;
        e.subs.get(&sub.unwrap_or(e.latest))
    }

    /// Numbers of the pages received, ascending.
    pub fn pages(&self) -> Vec<u16> {
        let mut v: Vec<u16> = self.pages.keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// Sub-pages received of a page (empty for a page without sub-pages).
    pub fn subpages(&self, number: u16) -> Vec<u16> {
        self.pages.get(&number).map(|e| e.subs.keys().copied().filter(|&k| k != 0).collect()).unwrap_or_default()
    }

    /// The received page after (`forward`) or before `number`, wrapping around.
    pub fn neighbour(&self, number: u16, forward: bool) -> Option<u16> {
        let pages = self.pages();
        if forward {
            pages.iter().find(|&&p| p > number).or(pages.first()).copied()
        } else {
            pages.iter().rev().find(|&&p| p < number).or(pages.last()).copied()
        }
    }

    /// The screen for page `number`: the page (sub-page `sub`, or the latest) with the page
    /// number and the running clock in the top row, or the rolling header while the page has
    /// not been received. `reveal` shows concealed text.
    pub fn screen(&self, number: u16, sub: Option<u16>, reveal: bool) -> Screen {
        let page = self.page(number, sub);
        let mut s = match page {
            Some(p) if !p.flags.inhibit_display => Screen::render(p, reveal),
            _ => Screen::blank(),
        };
        s.found = page.is_some();
        if s.overlay {
            return s;
        }
        s.print(0, 0, &format!("P{number:03x}"), 7);
        let live = |i: usize| charset::g0(self.header[i], 0);
        match page {
            None => {
                for i in 0..32 {
                    s.put(0, 8 + i, live(i), 2);
                }
            }
            Some(p) if !p.flags.suppress_header => {
                for i in 24..32 {
                    if self.header[i] >= 0x20 {
                        s.cell_mut(0, 8 + i).ch = live(i);
                    }
                }
            }
            _ => {}
        }
        s
    }

    /// A transport stream packet (188 bytes) of the teletext PID.
    pub fn ts_packet(&mut self, p: &[u8]) {
        if p.len() < 188 || p[0] != 0x47 {
            return;
        }
        let afc = (p[3] >> 4) & 3;
        let cc = p[3] & 0x0f;
        if p[1] & 0x80 != 0 {
            self.stats.ts_errors += 1;
            self.in_pes = false;
            self.last_cc = None;
            return;
        }
        // no payload, or scrambled
        if afc & 1 == 0 || p[3] >> 6 != 0 {
            return;
        }
        if let Some(last) = self.last_cc.replace(cc) {
            if cc == last {
                return; // repeated packet
            }
            if cc != (last + 1) & 0x0f {
                self.stats.ts_errors += 1;
                self.in_pes = false;
            }
        }
        let mut pay = &p[4..188];
        if afc & 2 != 0 {
            let l = pay[0] as usize + 1;
            if l >= pay.len() {
                return;
            }
            pay = &pay[l..];
        }
        if p[1] & 0x40 != 0 {
            // a PES packet without length ends where the next one starts
            if self.in_pes && !self.pes.is_empty() {
                let pes = std::mem::take(&mut self.pes);
                self.pes(&pes);
            }
            self.pes.clear();
            self.in_pes = true;
        }
        if !self.in_pes {
            return;
        }
        self.pes.extend_from_slice(pay);
        if self.pes.len() >= 6 {
            let len = u16::from_be_bytes([self.pes[4], self.pes[5]]) as usize;
            if len > 0 && self.pes.len() >= 6 + len {
                let pes = std::mem::take(&mut self.pes);
                self.pes(&pes[..6 + len]);
                self.in_pes = false;
            }
        }
    }

    /// A PES packet with EBU teletext data (EN 300 472).
    pub fn pes(&mut self, pes: &[u8]) {
        if pes.len() < 10 || pes[..3] != [0, 0, 1] || pes[3] != 0xbd {
            return;
        }
        let mut pos = 9 + pes[8] as usize;
        // data identifier: EBU data
        if !pes.get(pos).is_some_and(|&id| (0x10..=0x1f).contains(&id)) {
            return;
        }
        pos += 1;
        while pos + 2 <= pes.len() {
            let (id, len) = (pes[pos], pes[pos + 1] as usize);
            let unit = pos + 2;
            pos = unit + len;
            if pos > pes.len() {
                break;
            }
            // EBU teletext (subtitle or not), framing code 0xe4
            if matches!(id, 0x02 | 0x03) && len == 44 && pes[unit + 1] == 0xe4 {
                let mut line = [0u8; 42];
                for (d, s) in line.iter_mut().zip(&pes[unit + 2..unit + 44]) {
                    *d = s.reverse_bits();
                }
                self.packet(&line);
            }
        }
    }

    /// A teletext packet: the 42 bytes after the framing code, the bit sent first being the
    /// least significant.
    pub fn packet(&mut self, d: &[u8; 42]) {
        let (Some(a), Some(b)) = (ham84(d[0]), ham84(d[1])) else {
            self.stats.hamming_errors += 1;
            return;
        };
        self.stats.packets += 1;
        let v = a | b << 4;
        let (mag, y) = ((v & 7) as usize, (v >> 3) as usize);
        if y == 0 {
            return self.page_header(mag, d);
        }
        if y == 29 {
            // magazine related: character set of all its pages
            if ham84(d[2]) == Some(0)
                && let Some(t) = ham2418(&d[3..6])
            {
                self.mag_region[mag] = ((t >> 10) & 0x0f) as u8;
            }
            return;
        }
        let Some(p) = self.current[mag].as_mut() else { return };
        match y {
            1..=24 => {
                for (c, &b) in p.rows[y].iter_mut().zip(&d[2..]) {
                    match parity(b) {
                        Some(v) => *c = v,
                        None => self.stats.parity_errors += 1,
                    }
                }
                p.received |= 1 << y;
            }
            26 => {
                let Some(designation) = ham84(d[2]) else {
                    self.stats.hamming_errors += 1;
                    return;
                };
                let mut triplets = [u32::MAX; 13];
                for (t, b) in triplets.iter_mut().zip(d[3..].as_chunks::<3>().0) {
                    match ham2418(b) {
                        Some(v) => *t = v,
                        None => self.stats.triplet_errors += 1,
                    }
                }
                match p.enhancements.iter_mut().find(|e| e.0 == designation) {
                    Some(e) => e.1 = triplets,
                    None => {
                        p.enhancements.push((designation, triplets));
                        p.enhancements.sort_by_key(|e| e.0);
                    }
                }
            }
            27 if ham84(d[2]) == Some(0) => {
                for (i, l) in d[3..39].as_chunks::<6>().0.iter().enumerate() {
                    let mut h = [0u8; 6];
                    for (h, &b) in h.iter_mut().zip(l) {
                        let Some(v) = ham84(b) else { return };
                        *h = v;
                    }
                    let m = mag ^ ((h[3] >> 3) | (h[5] >> 2 & 1) << 1 | (h[5] >> 3) << 2) as usize;
                    let number = (if m == 0 { 8 } else { m as u16 }) << 8 | (h[1] as u16) << 4 | h[0] as u16;
                    let subcode = h[2] as u16 | ((h[3] & 7) as u16) << 4 | (h[4] as u16) << 8 | ((h[5] & 3) as u16) << 12;
                    p.links[i] = (h[0] <= 9 && h[1] <= 9).then_some((number, subcode));
                }
            }
            28 if ham84(d[2]) == Some(0) => match ham2418(&d[3..6]) {
                // format 1 for a basic level 1 page: its character set
                Some(t) if t & 0x0f == 0 => p.region = ((t >> 10) & 0x0f) as u8,
                Some(_) => {}
                None => self.stats.triplet_errors += 1,
            },
            _ => {}
        }
    }

    fn page_header(&mut self, mag: usize, d: &[u8; 42]) {
        let mut h = [0u8; 8];
        let mut ok = true;
        for (h, &b) in h.iter_mut().zip(&d[2..10]) {
            match ham84(b) {
                Some(v) => *h = v,
                None => ok = false,
            }
        }
        // a header ends the page of its magazine, or of every magazine in serial mode (C11)
        if !ok || h[7] & 1 != 0 {
            (0..8).for_each(|m| self.commit(m));
        } else {
            self.commit(mag);
        }
        if !ok {
            self.stats.hamming_errors += 1;
            return;
        }
        for (c, &b) in self.header.iter_mut().zip(&d[10..]) {
            if let Some(v) = parity(b) {
                *c = v;
            }
        }
        // page FF is a time filling header; other pages with hexadecimal digits carry data
        if h[0] > 9 || h[1] > 9 {
            return;
        }
        let number = (if mag == 0 { 8 } else { mag as u16 }) << 8 | (h[1] as u16) << 4 | h[0] as u16;
        let subcode = h[2] as u16 | ((h[3] & 7) as u16) << 4 | (h[4] as u16) << 8 | ((h[5] & 3) as u16) << 12;
        let flags = Flags {
            erase: h[3] & 8 != 0,
            newsflash: h[5] & 4 != 0,
            subtitle: h[5] & 8 != 0,
            suppress_header: h[6] & 1 != 0,
            update: h[6] & 2 != 0,
            inhibit_display: h[6] & 8 != 0,
        };
        // without the erase flag the rows not sent again stay
        let previous = if flags.erase { None } else { self.pages.get(&number).and_then(|e| e.subs.get(&Page::sub_key(subcode))) };
        let mut p = previous.cloned().unwrap_or_else(|| Page::blank(number));
        p.subcode = subcode;
        p.flags = flags;
        p.national = (h[7] >> 1 & 1) << 2 | (h[7] >> 2 & 1) << 1 | h[7] >> 3;
        p.region = self.mag_region[mag];
        for (c, &b) in p.rows[0][8..].iter_mut().zip(&d[10..]) {
            match parity(b) {
                Some(v) => *c = v,
                None => self.stats.parity_errors += 1,
            }
        }
        p.received |= 1;
        self.current[mag] = Some(p);
    }

    fn commit(&mut self, mag: usize) {
        let Some(mut p) = self.current[mag].take() else { return };
        self.version += 1;
        self.stats.pages += 1;
        p.seq = self.version;
        let key = Page::sub_key(p.subcode);
        let e = self.pages.entry(p.number).or_default();
        // a page is either a set of sub-pages or a single page
        if key == 0 {
            e.subs.clear();
        } else {
            e.subs.remove(&0);
        }
        e.latest = key;
        e.subs.insert(key, p);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn odd(c: u8) -> u8 {
        if c.count_ones() & 1 == 0 { c | 0x80 } else { c }
    }

    pub fn ham2418_encode(data: u32) -> [u8; 3] {
        let mut v = ((data & 1) << 2) | ((data >> 1) & 7) << 4 | ((data >> 4) & 0x7f) << 8 | ((data >> 11) & 0x7f) << 16;
        for i in 0..5 {
            let mask = (1..=23u32).filter(|pos| pos & (1 << i) != 0).fold(0u32, |m, pos| m | 1 << (pos - 1));
            if (v & mask).count_ones() & 1 == 0 {
                v |= 1 << ((1 << i) - 1);
            }
        }
        if v.count_ones() & 1 == 0 {
            v |= 1 << 23;
        }
        [v as u8, (v >> 8) as u8, (v >> 16) as u8]
    }

    fn address(mag: u8, y: u8) -> [u8; 2] {
        let v = (mag & 7) | y << 3;
        [ham84_encode(v & 0x0f), ham84_encode(v >> 4)]
    }

    /// Header packet of page `number` (0x100..) with sub-code and control bits C4..C14
    /// (bit 0 = C4).
    pub fn header(number: u16, subcode: u16, control: u16, text: &str) -> [u8; 42] {
        let mut d = [odd(0x20); 42];
        d[..2].copy_from_slice(&address((number >> 8) as u8, 0));
        let c = |i: u16| ((control >> (i - 4)) & 1) as u8;
        let h = [
            (number & 0x0f) as u8,
            ((number >> 4) & 0x0f) as u8,
            (subcode & 0x0f) as u8,
            ((subcode >> 4) & 7) as u8 | c(4) << 3,
            ((subcode >> 8) & 0x0f) as u8,
            ((subcode >> 12) & 3) as u8 | c(5) << 2 | c(6) << 3,
            c(7) | c(8) << 1 | c(9) << 2 | c(10) << 3,
            c(11) | c(12) << 1 | c(13) << 2 | c(14) << 3,
        ];
        for (d, h) in d[2..10].iter_mut().zip(h) {
            *d = ham84_encode(h);
        }
        for (d, b) in d[10..].iter_mut().zip(text.bytes()) {
            *d = odd(b);
        }
        d
    }

    pub fn row(mag: u8, y: u8, content: &[u8]) -> [u8; 42] {
        let mut d = [odd(0x20); 42];
        d[..2].copy_from_slice(&address(mag, y));
        for (d, &b) in d[2..].iter_mut().zip(content) {
            *d = odd(b);
        }
        d
    }

    pub fn triplets(mag: u8, y: u8, designation: u8, t: &[(u8, u8, u8)]) -> [u8; 42] {
        let mut d = [0u8; 42];
        d[..2].copy_from_slice(&address(mag, y));
        d[2] = ham84_encode(designation);
        for i in 0..13 {
            // unused triplets: termination marker
            let (addr, mode, data) = t.get(i).copied().unwrap_or((63, 31, 0));
            d[3 + 3 * i..6 + 3 * i].copy_from_slice(&ham2418_encode(addr as u32 | (mode as u32) << 6 | (data as u32) << 11));
        }
        d
    }

    /// Teletext packets as a PES packet in transport stream packets.
    fn ts(lines: &[[u8; 42]], cc: &mut u8) -> Vec<[u8; 188]> {
        let mut pes = vec![0, 0, 1, 0xbd, 0, 0, 0x84, 0x80, 0x24];
        pes.resize(45, 0xff);
        pes.push(0x10);
        for l in lines {
            pes.extend([0x02, 0x2c, 0xe7, 0xe4]);
            pes.extend(l.iter().map(|b| b.reverse_bits()));
        }
        while pes.len() % 184 != 0 {
            pes.extend([0xff, 0x2c]);
            pes.extend([0xff; 44]);
        }
        let len = pes.len() - 6;
        pes[4..6].copy_from_slice(&(len as u16).to_be_bytes());
        pes.chunks(184)
            .enumerate()
            .map(|(i, c)| {
                let mut p = [0xffu8; 188];
                p[..4].copy_from_slice(&[0x47, if i == 0 { 0x40 } else { 0 } | 0x10, 0x00, 0x10 | *cc]);
                *cc = (*cc + 1) & 0x0f;
                p[4..4 + c.len()].copy_from_slice(c);
                p
            })
            .collect()
    }

    #[test]
    fn hamming() {
        // EN 300 706 table 3
        let codes = [0x15, 0x02, 0x49, 0x5e, 0x64, 0x73, 0x38, 0x2f, 0xd0, 0xc7, 0x8c, 0x9b, 0xa1, 0xb6, 0xfd, 0xea];
        for (d, &c) in codes.iter().enumerate() {
            assert_eq!(ham84_encode(d as u8), c);
            assert_eq!(ham84(c), Some(d as u8));
            for bit in 0..8 {
                assert_eq!(ham84(c ^ 1 << bit), Some(d as u8));
                assert_eq!(ham84(c ^ 1 << bit ^ 1 << ((bit + 3) % 8)), None);
            }
        }
        for data in [0u32, 1, 0x2aaaa, 0x15555, 0x3ffff, 0x12345] {
            let c = ham2418_encode(data);
            assert_eq!(ham2418(&c), Some(data));
            for bit in 0..24 {
                let mut e = c;
                e[bit / 8] ^= 1 << (bit % 8);
                assert_eq!(ham2418(&e), Some(data), "bit {bit}");
                e[(bit + 5) % 24 / 8] ^= 1 << ((bit + 5) % 24 % 8);
                assert_eq!(ham2418(&e), None, "bits {bit}, {}", (bit + 5) % 24);
            }
        }
        assert_eq!(parity(0xc1), Some(0x41));
        assert_eq!(parity(0x41), None);
    }

    #[test]
    fn pages_from_transport_stream() {
        let mut lines = vec![header(0x100, 0, 0x81, "TEST 100 Mon 16 Nov    \x0312:34:56")];
        lines.push(row(1, 1, b"\x01Red \x02green\x1d\x04blue on green"));
        lines.push(row(1, 24, b"\x01News \x02Sport \x03Weather \x06Index"));
        // links of the coloured keys: 101, 102, 103, 104; none; index 100
        let mut l = [ham84_encode(0); 42];
        l[..2].copy_from_slice(&address(1, 27));
        for (i, page) in [0x01u8, 0x02, 0x03, 0x04, 0xff, 0x00].iter().enumerate() {
            l[3 + 6 * i] = ham84_encode(page & 0x0f);
            l[4 + 6 * i] = ham84_encode(page >> 4);
        }
        lines.push(l);
        // page 888 in magazine 8: a subtitle
        lines.push(header(0x088, 0, 0x85, ""));
        lines.push(row(0, 22, b"    \x0b\x0bHello\x0a\x0a"));
        // two sub-pages of 200, then a time filling header ends the last page
        lines.push(header(0x200, 1, 0x81, ""));
        lines.push(row(2, 1, b"first"));
        lines.push(header(0x200, 2, 0x81, ""));
        lines.push(row(2, 1, b"second"));
        lines.push(header(0x2ff, 0, 0x80, "TEST     Mon 16 Nov    \x0312:34:57"));

        let mut d = Decoder::new();
        let mut cc = 3;
        for chunk in lines.chunks(4) {
            for p in ts(chunk, &mut cc) {
                d.ts_packet(&p);
            }
        }
        assert_eq!(d.stats().packets, lines.len() as u64);
        assert_eq!(d.stats().hamming_errors + d.stats().parity_errors + d.stats().ts_errors, 0);
        assert_eq!(d.pages(), vec![0x100, 0x200, 0x888]);
        assert_eq!(d.neighbour(0x100, true), Some(0x200));
        assert_eq!(d.neighbour(0x100, false), Some(0x888));
        assert_eq!(d.subpages(0x200), vec![1, 2]);
        assert_eq!(d.subpages(0x100), vec![]);

        let p = d.page(0x100, None).unwrap();
        assert_eq!(p.links, [Some((0x101, 0)), Some((0x102, 0)), Some((0x103, 0)), Some((0x104, 0)), None, Some((0x100, 0))]);
        let s = d.screen(0x100, None, false);
        let text = s.text();
        // the clock runs on with the headers of other pages
        assert_eq!(text[0], "P100    TEST 100 Mon 16 Nov     12:34:57");
        assert_eq!(text[1], " Red  green  blue on green");
        assert_eq!((s.cell(1, 1).fg, s.cell(1, 6).fg, s.cell(1, 6).bg), (1, 2, 0));
        assert_eq!((s.cell(1, 13).fg, s.cell(1, 13).bg, s.cell(1, 39).bg), (4, 2, 2));
        assert!(!s.overlay && s.found);

        let s = d.screen(0x888, None, false);
        assert!(s.overlay);
        assert_eq!(s.text()[22], "      Hello");
        assert!(s.cell(22, 6).boxed && !s.cell(22, 3).boxed && !s.cell(22, 12).boxed);
        assert_eq!(s.text()[0], "");

        assert_eq!(d.screen(0x200, None, false).text()[1], "second");
        assert_eq!(d.screen(0x200, Some(1), false).text()[1], "first");
        // a page not received: the rolling header
        let s = d.screen(0x300, None, false);
        assert!(!s.found);
        assert_eq!(s.text()[0], "P300    TEST     Mon 16 Nov     12:34:57");
    }

    #[test]
    fn lost_transport_packets() {
        let lines = [header(0x100, 0, 1, ""), row(1, 1, b"one"), row(1, 2, b"two"), row(1, 3, b"three"), row(1, 4, b"four"), header(0x1ff, 0, 0, "")];
        let mut cc = 0;
        let packets = ts(&lines, &mut cc);
        assert!(packets.len() > 1);
        let mut d = Decoder::new();
        // the second packet is lost: the PES packet is dropped, the next one decodes
        for (i, p) in packets.iter().enumerate() {
            if i != 1 {
                d.ts_packet(p);
            }
        }
        for p in ts(&lines, &mut cc) {
            d.ts_packet(&p);
        }
        assert_eq!(d.stats().ts_errors, 1);
        assert_eq!(d.stats().packets, lines.len() as u64);
        assert_eq!(d.screen(0x100, None, false).text()[4], "four");
    }
}
