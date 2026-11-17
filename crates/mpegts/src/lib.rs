//! MPEG transport stream service information (ISO/IEC 13818-1, EN 300 468): the programs of a
//! multiplex (PAT, PMT), their names (SDT) and current and next events (EIT present/following),
//! plus per-PID packet statistics.

use std::collections::{BTreeMap, HashMap};

pub const PACKET: usize = 188;

/// Elementary stream of a program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stream {
    pub pid: u16,
    pub stream_type: u8,
    /// ISO 639 language (audio, subtitles), if signalled.
    pub language: Option<String>,
    /// Descriptor tags of the ES_info loop (to tell AC-3, subtitles, teletext in private data).
    pub descriptors: Vec<u8>,
    /// Pages announced by the teletext descriptor (initial page, subtitle pages).
    pub teletext: Vec<TeletextPage>,
}

/// An entry of the teletext descriptor (EN 300 468, 6.2.43).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeletextPage {
    pub language: String,
    /// 1 initial page, 2 subtitles, 3 additional information, 4 programme schedule,
    /// 5 subtitles for the hearing impaired.
    pub kind: u8,
    /// Page number as shown: three hexadecimal digits, magazine 1 to 8 first (0x888).
    pub page: u16,
}

impl TeletextPage {
    pub fn is_subtitle(&self) -> bool {
        matches!(self.kind, 2 | 5)
    }
}

impl Stream {
    /// Short description of the stream kind.
    pub fn kind(&self) -> &'static str {
        match self.stream_type {
            0x01 | 0x02 => "MPEG-2 video",
            0x1b => "H.264 video",
            0x24 => "HEVC video",
            0x03 | 0x04 => "MPEG audio",
            0x0f => "AAC audio",
            0x11 => "HE-AAC audio",
            0x81 => "AC-3 audio",
            0x06 if self.descriptors.contains(&0x6a) => "AC-3 audio",
            0x06 if self.descriptors.contains(&0x7a) => "E-AC-3 audio",
            0x06 if self.descriptors.contains(&0x59) => "subtitles",
            0x06 if self.descriptors.contains(&0x56) => "teletext",
            0x05 | 0x0b | 0x0d => "data",
            _ => "other",
        }
    }

    pub fn is_video(&self) -> bool {
        self.kind().ends_with("video")
    }

    pub fn is_audio(&self) -> bool {
        self.kind().ends_with("audio")
    }

    pub fn is_teletext(&self) -> bool {
        self.kind() == "teletext"
    }
}

/// Current or next event of a service.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Event {
    pub name: String,
    pub text: String,
    /// Start (UTC, "YYYY-MM-DD HH:MM") and duration in seconds.
    pub start: String,
    pub duration: u32,
}

/// A program (service) of the multiplex.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Program {
    pub number: u16,
    pub pmt_pid: u16,
    pub pcr_pid: u16,
    pub streams: Vec<Stream>,
    /// From the SDT.
    pub name: String,
    pub provider: String,
    pub service_type: u8,
    pub scrambled: bool,
    pub now: Option<Event>,
    pub next: Option<Event>,
}

impl Program {
    /// TV service (by SDT service type, or by the presence of video before the SDT is seen).
    pub fn is_tv(&self) -> bool {
        match self.service_type {
            0 => self.streams.iter().any(Stream::is_video),
            t => matches!(t, 0x01 | 0x11 | 0x16 | 0x19 | 0x1f | 0x20),
        }
    }

    pub fn is_radio(&self) -> bool {
        matches!(self.service_type, 0x02 | 0x0a)
    }

    pub fn label(&self) -> String {
        if self.name.is_empty() { format!("program {}", self.number) } else { self.name.clone() }
    }
}

/// Packet statistics of one PID.
#[derive(Clone, Copy, Debug, Default)]
pub struct PidStats {
    pub packets: u64,
    pub cc_errors: u64,
    pub tei: u64,
    pub scrambled: u64,
    last_cc: Option<u8>,
}

/// Accumulates service information from a transport stream.
#[derive(Default)]
pub struct Demux {
    programs: BTreeMap<u16, Program>,
    pub pids: HashMap<u16, PidStats>,
    pub transport_stream_id: Option<u16>,
    pub network_name: String,
    pub packets: u64,
    pub sync_errors: u64,
    /// Sections dropped for a CRC error.
    pub crc_errors: u64,
    sections: HashMap<u16, Vec<u8>>,
    /// Bytes of an incomplete packet from the previous push.
    carry: Vec<u8>,
    version: u64,
}

impl Demux {
    pub fn new() -> Demux {
        Demux::default()
    }

    /// Programs in number order (without the NIT entry).
    pub fn programs(&self) -> Vec<Program> {
        self.programs.values().filter(|p| p.number != 0).cloned().collect()
    }

    pub fn program(&self, number: u16) -> Option<&Program> {
        self.programs.get(&number)
    }

    /// Increments whenever the program list or its information changes.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Feeds transport stream bytes (any split; resynchronises on 0x47).
    pub fn push(&mut self, mut data: &[u8]) {
        if !self.carry.is_empty() {
            let need = PACKET - self.carry.len();
            let take = need.min(data.len());
            self.carry.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.carry.len() < PACKET {
                return;
            }
            let p = std::mem::take(&mut self.carry);
            self.packet(&p);
        }
        while data.len() >= PACKET {
            if data[0] != 0x47 {
                self.sync_errors += 1;
                let skip = data[1..].iter().position(|&b| b == 0x47).map_or(data.len(), |i| i + 1);
                data = &data[skip..];
                continue;
            }
            self.packet(&data[..PACKET]);
            data = &data[PACKET..];
        }
        self.carry.extend_from_slice(data);
    }

    fn packet(&mut self, p: &[u8]) {
        self.packets += 1;
        let tei = p[1] & 0x80 != 0;
        let pusi = p[1] & 0x40 != 0;
        let pid = u16::from_be_bytes([p[1] & 0x1f, p[2]]);
        let scrambling = p[3] >> 6;
        let afc = (p[3] >> 4) & 3;
        let cc = p[3] & 0x0f;
        let st = self.pids.entry(pid).or_default();
        st.packets += 1;
        if tei {
            st.tei += 1;
            return;
        }
        if scrambling != 0 {
            st.scrambled += 1;
        }
        if afc & 1 != 0 && pid != 0x1fff {
            if let Some(last) = st.last_cc
                && cc != (last + 1) & 0x0f
                && cc != last
            {
                st.cc_errors += 1;
            }
            st.last_cc = Some(cc);
        }
        if afc & 1 == 0 || scrambling != 0 {
            return;
        }
        let mut pay = &p[4..];
        if afc & 2 != 0 {
            let l = pay[0] as usize + 1;
            if l >= pay.len() {
                return;
            }
            pay = &pay[l..];
        }
        if !self.is_psi_pid(pid) {
            return;
        }
        if pusi {
            let ptr = pay[0] as usize;
            if 1 + ptr > pay.len() {
                return;
            }
            // tail of the previous section, then new sections
            if let Some(buf) = self.sections.get_mut(&pid) {
                buf.extend_from_slice(&pay[1..1 + ptr]);
                let b = std::mem::take(buf);
                self.sections_in(pid, &b);
            }
            self.sections.insert(pid, pay[1 + ptr..].to_vec());
        } else if let Some(buf) = self.sections.get_mut(&pid) {
            buf.extend_from_slice(pay);
        }
        // complete sections at the start of the buffer
        if let Some(buf) = self.sections.get(&pid).cloned() {
            let used = self.sections_in(pid, &buf);
            if let Some(b) = self.sections.get_mut(&pid) {
                b.drain(..used.min(b.len()));
            }
        }
    }

    fn is_psi_pid(&self, pid: u16) -> bool {
        matches!(pid, 0x00 | 0x10 | 0x11 | 0x12) || self.programs.values().any(|p| p.pmt_pid == pid)
    }

    /// Parses the complete sections at the start of `buf`; returns the bytes consumed.
    fn sections_in(&mut self, pid: u16, buf: &[u8]) -> usize {
        let mut pos = 0;
        while pos + 3 <= buf.len() {
            if buf[pos] == 0xff {
                return buf.len(); // stuffing
            }
            let len = 3 + (u16::from_be_bytes([buf[pos + 1] & 0x0f, buf[pos + 2]]) as usize);
            if pos + len > buf.len() {
                break;
            }
            let s = &buf[pos..pos + len];
            if s[1] & 0x80 != 0 && crc32(s) != 0 {
                self.crc_errors += 1;
            } else {
                self.section(pid, s);
            }
            pos += len;
        }
        pos
    }

    fn section(&mut self, pid: u16, s: &[u8]) {
        if s.len() < 12 {
            return;
        }
        let table = s[0];
        let body = &s[8..s.len() - 4];
        let ext = u16::from_be_bytes([s[3], s[4]]);
        let before = (self.programs.clone(), self.network_name.clone());
        match (pid, table) {
            (0x00, 0x00) => {
                self.transport_stream_id = Some(ext);
                for e in body.as_chunks::<4>().0 {
                    let number = u16::from_be_bytes([e[0], e[1]]);
                    let pmt_pid = u16::from_be_bytes([e[2] & 0x1f, e[3]]);
                    let p = self.programs.entry(number).or_default();
                    p.number = number;
                    p.pmt_pid = pmt_pid;
                }
            }
            (_, 0x02) => {
                let Some(p) = self.programs.get_mut(&ext) else { return };
                if body.len() < 4 {
                    return;
                }
                p.pcr_pid = u16::from_be_bytes([body[0] & 0x1f, body[1]]);
                let info = (u16::from_be_bytes([body[2] & 0x0f, body[3]]) as usize).min(body.len() - 4);
                let mut r = &body[4 + info..];
                let mut streams = Vec::new();
                while r.len() >= 5 {
                    let stream_type = r[0];
                    let spid = u16::from_be_bytes([r[1] & 0x1f, r[2]]);
                    let l = (u16::from_be_bytes([r[3] & 0x0f, r[4]]) as usize).min(r.len() - 5);
                    let d = &r[5..5 + l];
                    let mut language = None;
                    let mut descriptors = Vec::new();
                    let mut teletext = Vec::new();
                    for (tag, v) in descriptors_of(d) {
                        descriptors.push(tag);
                        if tag == 0x56 {
                            teletext.extend(v.as_chunks::<5>().0.iter().map(|e| TeletextPage {
                                language: String::from_utf8_lossy(&e[..3]).into_owned(),
                                kind: e[3] >> 3,
                                page: (if e[3] & 7 == 0 { 8 } else { (e[3] & 7) as u16 }) << 8 | e[4] as u16,
                            }));
                        }
                        if matches!(tag, 0x0a | 0x59 | 0x56) && v.len() >= 3 && language.is_none() {
                            language = Some(String::from_utf8_lossy(&v[..3]).into_owned());
                        }
                    }
                    streams.push(Stream { pid: spid, stream_type, language, descriptors, teletext });
                    r = &r[5 + l..];
                }
                p.streams = streams;
            }
            (0x11, 0x42) => {
                // SDT actual: service loop after original_network_id and a reserved byte
                if Some(ext) != self.transport_stream_id && self.transport_stream_id.is_some() {
                    return;
                }
                let mut r = body.get(3..).unwrap_or(&[]);
                while r.len() >= 5 {
                    let sid = u16::from_be_bytes([r[0], r[1]]);
                    let scrambled = r[3] & 0x10 != 0;
                    let l = (u16::from_be_bytes([r[3] & 0x0f, r[4]]) as usize).min(r.len() - 5);
                    let p = self.programs.entry(sid).or_default();
                    p.number = sid;
                    p.scrambled = scrambled;
                    for (tag, v) in descriptors_of(&r[5..5 + l]) {
                        if tag == 0x48 && v.len() >= 3 {
                            p.service_type = v[0];
                            let pl = v[1] as usize;
                            if 2 + pl < v.len() {
                                p.provider = dvb_string(&v[2..2 + pl]);
                                let nl = (v[2 + pl] as usize).min(v.len() - 3 - pl);
                                p.name = dvb_string(&v[3 + pl..3 + pl + nl]);
                            }
                        }
                    }
                    r = &r[5 + l..];
                }
            }
            (0x10, 0x40) => {
                if body.len() >= 2 {
                    let l = (u16::from_be_bytes([body[0] & 0x0f, body[1]]) as usize).min(body.len() - 2);
                    for (tag, v) in descriptors_of(&body[2..2 + l]) {
                        if tag == 0x40 {
                            self.network_name = dvb_string(v);
                        }
                    }
                }
            }
            (0x12, 0x4e) => {
                // EIT present/following, actual TS: section 0 is the current event, 1 the next
                let Some(p) = self.programs.get_mut(&ext) else { return };
                let section_number = s[6];
                let mut r = body.get(6..).unwrap_or(&[]);
                if r.len() < 12 {
                    if section_number <= 1 {
                        *(if section_number == 0 { &mut p.now } else { &mut p.next }) = None;
                    }
                    return;
                }
                let l = (u16::from_be_bytes([r[10] & 0x0f, r[11]]) as usize).min(r.len() - 12);
                let mut ev = Event { start: mjd_utc(&r[2..7]), duration: bcd_duration(&r[7..10]), ..Default::default() };
                for (tag, v) in descriptors_of(&r[12..12 + l]) {
                    if tag == 0x4d && v.len() >= 5 {
                        let nl = (v[3] as usize).min(v.len() - 4);
                        ev.name = dvb_string(&v[4..4 + nl]);
                        if 4 + nl < v.len() {
                            let tl = (v[4 + nl] as usize).min(v.len() - 5 - nl);
                            ev.text = dvb_string(&v[5 + nl..5 + nl + tl]);
                        }
                    }
                }
                r = &r[12 + l..];
                let _ = r;
                match section_number {
                    0 => p.now = Some(ev),
                    1 => p.next = Some(ev),
                    _ => {}
                }
            }
            _ => {}
        }
        if (self.programs.clone(), self.network_name.clone()) != before {
            self.version += 1;
        }
    }
}

/// Passes the packets of one program (its PMT, PCR and elementary streams) with a PAT that
/// lists only that program: a single program transport stream for a player.
pub struct ProgramFilter {
    program: u16,
    demux: Demux,
    pids: Vec<u16>,
    pat_cc: u8,
    carry: Vec<u8>,
}

impl ProgramFilter {
    pub fn new(program: u16) -> ProgramFilter {
        ProgramFilter { program, demux: Demux::new(), pids: Vec::new(), pat_cc: 0, carry: Vec::new() }
    }

    /// Filters transport stream bytes (any split), appending to `out`.
    pub fn push(&mut self, data: &[u8], out: &mut Vec<u8>) {
        self.demux.push(data);
        if let Some(p) = self.demux.program(self.program) {
            let mut pids: Vec<u16> = p.streams.iter().map(|s| s.pid).collect();
            pids.extend([p.pmt_pid, p.pcr_pid]);
            pids.sort_unstable();
            pids.dedup();
            self.pids = pids;
        }
        self.carry.extend_from_slice(data);
        let mut pos = 0;
        while pos + PACKET <= self.carry.len() {
            if self.carry[pos] != 0x47 {
                pos += 1;
                continue;
            }
            let pk = &self.carry[pos..pos + PACKET];
            let pid = u16::from_be_bytes([pk[1] & 0x1f, pk[2]]);
            if pid == 0 {
                // a new PAT at every PAT carrying the start of a section
                if pk[1] & 0x40 != 0
                    && let Some(pmt) = self.demux.program(self.program).map(|p| p.pmt_pid)
                {
                    out.extend_from_slice(&self.pat(pmt));
                }
            } else if self.pids.binary_search(&pid).is_ok() {
                out.extend_from_slice(pk);
            }
            pos += PACKET;
        }
        self.carry.drain(..pos);
    }

    fn pat(&mut self, pmt_pid: u16) -> [u8; PACKET] {
        let tsid = self.demux.transport_stream_id.unwrap_or(1);
        let mut sec = vec![0x00, 0xb0, 13, (tsid >> 8) as u8, tsid as u8, 0xc1, 0, 0];
        sec.extend([(self.program >> 8) as u8, self.program as u8, 0xe0 | (pmt_pid >> 8) as u8, pmt_pid as u8]);
        let crc = crc32(&sec);
        sec.extend(crc.to_be_bytes());
        let mut p = [0xffu8; PACKET];
        p[..5].copy_from_slice(&[0x47, 0x40, 0x00, 0x10 | self.pat_cc, 0x00]);
        p[5..5 + sec.len()].copy_from_slice(&sec);
        self.pat_cc = (self.pat_cc + 1) & 0x0f;
        p
    }
}

fn descriptors_of(mut d: &[u8]) -> Vec<(u8, &[u8])> {
    let mut out = Vec::new();
    while d.len() >= 2 {
        let l = (d[1] as usize).min(d.len() - 2);
        out.push((d[0], &d[2..2 + l]));
        d = &d[2 + l..];
    }
    out
}

/// DVB text (EN 300 468 annex A): UTF-8 (0x15) or the default table / ISO 8859 parts, read as
/// Latin-1 (exact for ASCII and the common Western European letters).
pub fn dvb_string(b: &[u8]) -> String {
    let (table, text) = match b.first() {
        Some(&0x15) => (0x15, &b[1..]),
        Some(&0x10) if b.len() >= 3 => (0x10, &b[3..]),
        Some(&c) if c < 0x20 => (c, &b[1..]),
        _ => (0, b),
    };
    let s: String = if table == 0x15 {
        String::from_utf8_lossy(text).into_owned()
    } else {
        text.iter().map(|&c| c as char).collect()
    };
    // control codes: 0x8a line break, 0x86/0x87 emphasis
    s.chars()
        .filter_map(|c| match c as u32 {
            0x8a => Some(' '),
            0x80..=0x9f => None,
            _ => Some(c),
        })
        .collect()
}

fn mjd_utc(b: &[u8]) -> String {
    let mjd = u16::from_be_bytes([b[0], b[1]]) as f64;
    let yp = ((mjd - 15078.2) / 365.25).floor();
    let mp = ((mjd - 14956.1 - (yp * 365.25).floor()) / 30.6001).floor();
    let day = mjd - 14956.0 - (yp * 365.25).floor() - (mp * 30.6001).floor();
    let k = if mp == 14.0 || mp == 15.0 { 1.0 } else { 0.0 };
    let (y, m) = (1900.0 + yp + k, mp - 1.0 - k * 12.0);
    format!("{y:.0}-{m:02.0}-{day:02.0} {:02x}:{:02x}", b[2], b[3])
}

fn bcd_duration(b: &[u8]) -> u32 {
    let d = |x: u8| (x >> 4) as u32 * 10 + (x & 0x0f) as u32;
    d(b[0]) * 3600 + d(b[1]) * 60 + d(b[2])
}

/// MPEG-2 CRC-32 (0 over a section including its CRC).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04c1_1db7 } else { crc << 1 };
        }
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wraps a section (without CRC) into TS packets.
    fn packets(pid: u16, mut sec: Vec<u8>, cc: &mut u8) -> Vec<u8> {
        let len = sec.len() + 4 - 3;
        sec[1] = (sec[1] & 0xf0) | ((len >> 8) as u8 & 0x0f);
        sec[2] = len as u8;
        let c = crc32(&sec);
        sec.extend_from_slice(&c.to_be_bytes());
        let mut data = vec![0u8];
        data.extend(sec);
        let mut out = Vec::new();
        for (i, chunk) in data.chunks(184).enumerate() {
            let mut p = vec![0x47, ((pid >> 8) as u8) | if i == 0 { 0x40 } else { 0 }, pid as u8, 0x10 | *cc];
            *cc = (*cc + 1) & 0x0f;
            p.extend_from_slice(chunk);
            p.resize(PACKET, 0xff);
            out.extend(p);
        }
        out
    }

    #[test]
    fn pat_pmt_sdt() {
        let mut cc = 0;
        let mut ts = packets(0, vec![0x00, 0xb0, 0, 0x12, 0x34, 0xc1, 0, 0, 0x00, 0x01, 0xe1, 0x00], &mut cc);
        // PMT of program 1: PCR 0x101, HEVC 0x101, AC-3 0x102 (dut)
        ts.extend(packets(
            0x100,
            vec![
                0x02, 0xb0, 0, 0x00, 0x01, 0xc1, 0, 0, 0xe1, 0x01, 0xf0, 0x00, 0x24, 0xe1, 0x01, 0xf0, 0x00, 0x06, 0xe1,
                0x02, 0xf0, 0x09, 0x6a, 0x01, 0x00, 0x0a, 0x04, b'd', b'u', b't', 0x00,
            ],
            &mut cc,
        ));
        let name = b"\x15NPO 1 HD";
        let mut sdt = vec![0x42, 0xf0, 0, 0x12, 0x34, 0xc1, 0, 0, 0x20, 0x08, 0xff];
        let desc_len = 2 + 1 + 1 + 3 + 1 + name.len();
        sdt.extend([0x00, 0x01, 0xfc, 0x80 | ((desc_len >> 8) as u8), desc_len as u8]);
        sdt.extend([0x48, (desc_len - 2) as u8, 0x19, 3, b'N', b'P', b'O', name.len() as u8]);
        sdt.extend_from_slice(name);
        ts.extend(packets(0x11, sdt, &mut cc));
        let mut d = Demux::new();
        // split at odd places
        for c in ts.chunks(100) {
            d.push(c);
        }
        let p = d.programs();
        assert_eq!(p.len(), 1, "{p:?}");
        assert_eq!(p[0].name, "NPO 1 HD");
        assert_eq!(p[0].provider, "NPO");
        assert!(p[0].is_tv());
        assert_eq!(p[0].streams.len(), 2);
        assert_eq!(p[0].streams[0].kind(), "HEVC video");
        assert_eq!(p[0].streams[1].kind(), "AC-3 audio");
        assert_eq!(p[0].streams[1].language.as_deref(), Some("dut"));
        assert_eq!(d.crc_errors, 0);
    }

    #[test]
    fn program_filter() {
        let mut cc = 0;
        let mut ts = packets(0, vec![0x00, 0xb0, 0, 0x12, 0x34, 0xc1, 0, 0, 0x00, 0x01, 0xe1, 0x00, 0x00, 0x02, 0xe2, 0x00], &mut cc);
        ts.extend(packets(0x100, vec![0x02, 0xb0, 0, 0x00, 0x01, 0xc1, 0, 0, 0xe1, 0x01, 0xf0, 0x00, 0x24, 0xe1, 0x01, 0xf0, 0x00], &mut cc));
        ts.extend(packets(0x200, vec![0x02, 0xb0, 0, 0x00, 0x02, 0xc1, 0, 0, 0xe2, 0x01, 0xf0, 0x00, 0x24, 0xe2, 0x01, 0xf0, 0x00], &mut cc));
        for pid in [0x101u16, 0x201, 0x101] {
            let mut p = vec![0x47, (pid >> 8) as u8, pid as u8, 0x10];
            p.resize(PACKET, 0);
            ts.extend(p);
        }
        ts.extend(packets(0, vec![0x00, 0xb0, 0, 0x12, 0x34, 0xc1, 0, 0, 0x00, 0x01, 0xe1, 0x00, 0x00, 0x02, 0xe2, 0x00], &mut cc));
        let mut f = ProgramFilter::new(1);
        let mut out = Vec::new();
        f.push(&ts, &mut out);
        let pids: Vec<u16> = out.chunks(PACKET).map(|p| u16::from_be_bytes([p[1] & 0x1f, p[2]])).collect();
        assert_eq!(pids, vec![0, 0x100, 0x101, 0x101, 0]);
        // the new PAT lists program 1 only
        let mut d = Demux::new();
        d.push(&out);
        let progs = d.programs();
        assert_eq!(progs.len(), 1);
        assert_eq!((progs[0].number, progs[0].pmt_pid), (1, 0x100));
        assert_eq!(d.crc_errors, 0);
    }

    #[test]
    fn mjd() {
        // EN 300 468 annex C example: 93/10/13 12:45:00 = 0xC079124500
        assert_eq!(mjd_utc(&[0xc0, 0x79, 0x12, 0x45, 0x00]), "1993-10-13 12:45");
    }
}
