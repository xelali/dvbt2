//! Baseband frames: descrambling, BBHEADER and transport stream reassembly (EN 302 755, 5.1).

/// BB scrambler sequence (1 + x^14 + x^15, init 100101010000000), packed MSB first.
pub(crate) fn bb_scrambler(bytes: usize) -> Vec<u8> {
    let mut sr: u32 = 0x4a80;
    (0..bytes)
        .map(|_| {
            let mut v = 0u8;
            for i in 0..8 {
                let b = (sr ^ (sr >> 1)) & 1;
                sr >>= 1;
                if b != 0 {
                    sr |= 0x4000;
                }
                v |= (b as u8) << (7 - i);
            }
            v
        })
        .collect()
}

/// BBFRAME mode, from the CRC-8 of the header (EN 302 755, 5.1.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Normal mode: sync byte position and ISSY in the user packets.
    Normal,
    /// High efficiency mode: no sync byte, ISSY in the BBHEADER.
    HighEfficiency,
}

/// BBHEADER fields (EN 302 755, 5.1.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BbHeader {
    /// TS/GS: 3 transport stream, 0 generic packetized, 1 generic continuous, 2 GSE.
    pub ts_gs: u8,
    /// SIS/MIS: single input stream.
    pub sis: bool,
    /// CCM/ACM: constant coding and modulation.
    pub ccm: bool,
    /// ISSYI: input stream synchronisation indicator present.
    pub issyi: bool,
    /// NPD: null packet deletion active.
    pub npd: bool,
    /// EXT: reserved (T2: extension field).
    pub ext: u8,
    /// ISI (MATYPE-2): input stream identifier.
    pub isi: u8,
    /// UPL: user packet length (bits).
    pub upl: u16,
    /// DFL: data field length (bits).
    pub dfl: u16,
    /// SYNC: user packet sync byte.
    pub sync: u8,
    /// SYNCD: distance (bits) from the start of the data field to the first user packet (0xffff: none starts in this frame).
    pub syncd: u16,
    /// Mode, from the header CRC.
    pub mode: Mode,
    /// ISSY field of the high efficiency mode (UPL + SYNC positions).
    pub issy: u32,
}

/// CRC-8 of the BBHEADER (DVB-S2 polynomial, bit serial as in EN 302 307 5.1.4).
pub(crate) fn crc8(bytes: &[u8]) -> u8 {
    let mut crc: u8 = 0;
    for &b in bytes {
        for i in 0..8 {
            let bit = (b >> (7 - i)) & 1;
            let fb = bit ^ (crc & 1);
            crc >>= 1;
            if fb != 0 {
                crc ^= 0xab;
            }
        }
    }
    crc
}

impl BbHeader {
    /// Parses the 10 header bytes; `None` on a CRC error.
    pub fn parse(h: &[u8]) -> Option<BbHeader> {
        let mode = match crc8(&h[..10]) {
            0 => Mode::Normal,
            0xab => Mode::HighEfficiency,
            _ => return None,
        };
        Some(BbHeader {
            ts_gs: h[0] >> 6,
            sis: h[0] & 0x20 != 0,
            ccm: h[0] & 0x10 != 0,
            issyi: h[0] & 0x08 != 0,
            npd: h[0] & 0x04 != 0,
            ext: h[0] & 0x03,
            isi: h[1],
            upl: u16::from_be_bytes([h[2], h[3]]),
            dfl: u16::from_be_bytes([h[4], h[5]]),
            sync: h[6],
            syncd: u16::from_be_bytes([h[7], h[8]]),
            mode,
            issy: ((h[2] as u32) << 16) | ((h[3] as u32) << 8) | h[6] as u32,
        })
    }
}

/// Transport stream reassembly statistics.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct TsStats {
    /// BBFRAMEs received (decoded or not).
    pub bbframes: u64,
    /// BBFRAMEs whose header failed its CRC or was inconsistent.
    pub bb_crc_errors: u64,
    /// TS packets output.
    pub packets: u64,
    /// TS packets output with the transport error indicator (from frames FEC could not correct).
    pub error_packets: u64,
    /// Packets lost to a discontinuity between BBFRAMEs.
    pub resyncs: u64,
    /// Reinserted null packets (included in `packets`).
    pub null_packets: u64,
}

/// Reassembles MPEG-TS packets (188 bytes, sync 0x47) from the data fields of BB frames.
///
/// The data field is handled as a bit stream: DFL and SYNCD need not be multiples of 8. User
/// packets in the data field (EN 302 755, 5.1):
/// - normal mode: sync byte position (CRC-8 of the previous packet), 187 bytes, ISSY (2 or 3
///   bytes, if ISSYI), DNP (1 byte, if NPD); UPL covers all of it
/// - high efficiency mode: 187 bytes, DNP (if NPD); the ISSY is carried in the BBHEADER
///
/// Null packets removed by the modulator (DNP: deleted before the packet) are reinserted.
pub struct TsAssembler {
    /// Bits of the current user packet, MSB first (`partial_bits` valid bits).
    partial: Vec<u8>,
    partial_bits: usize,
    have_partial: bool,
    partial_bad: bool,
    /// Statistics so far.
    pub stats: TsStats,
    /// The last valid BBHEADER.
    pub header: Option<BbHeader>,
    /// Reinsert deleted null packets (default true).
    pub reinsert_nulls: bool,
}

const TS_LEN: usize = 188;

/// Appends `n` bits of `src` starting at bit `from` to `dst` (holding `dst_bits` bits).
fn append_bits(dst: &mut Vec<u8>, dst_bits: &mut usize, src: &[u8], from: usize, n: usize) {
    if n == 0 {
        return;
    }
    if from.is_multiple_of(8) && dst_bits.is_multiple_of(8) {
        let a = from / 8;
        let nb = n.div_ceil(8);
        dst.truncate(*dst_bits / 8);
        dst.extend_from_slice(&src[a..a + nb]);
        if !n.is_multiple_of(8) {
            let last = dst.len() - 1;
            dst[last] &= 0xff << (8 - n % 8);
        }
        *dst_bits += n;
        return;
    }
    for i in from..from + n {
        let b = (src[i / 8] >> (7 - i % 8)) & 1;
        if dst_bits.is_multiple_of(8) {
            dst.truncate(*dst_bits / 8);
            dst.push(0);
        }
        let last = dst.len() - 1;
        dst[last] |= b << (7 - *dst_bits % 8);
        *dst_bits += 1;
    }
}

impl TsAssembler {
    /// A reassembler with null packet reinsertion.
    pub fn new() -> TsAssembler {
        TsAssembler {
            partial: Vec::with_capacity(256),
            partial_bits: 0,
            have_partial: false,
            partial_bad: false,
            stats: TsStats::default(),
            header: None,
            reinsert_nulls: true,
        }
    }

    /// User packet length in bits and the offset of the 187 packet bytes after the sync byte.
    fn layout(h: &BbHeader) -> Option<(usize, usize)> {
        match h.mode {
            Mode::HighEfficiency => Some((8 * (TS_LEN - 1 + h.npd as usize), 0)),
            Mode::Normal => {
                let upl = h.upl as usize;
                if upl < 8 * TS_LEN || !upl.is_multiple_of(8) {
                    return None;
                }
                Some((upl, 1))
            }
        }
    }

    /// A BBFRAME that was not decoded (skipped): a packet in progress cannot be completed.
    pub fn lost(&mut self) {
        self.stats.bbframes += 1;
        self.have_partial = false;
    }

    /// Processes one descrambled BBFRAME (`bb`: K_bch/8 bytes). `ok`: the FEC decoded it
    /// (packets of a frame with residual errors get the transport error indicator).
    pub fn push(&mut self, bb: &[u8], ok: bool, out: &mut Vec<u8>) {
        self.stats.bbframes += 1;
        let Some(h) = bb.get(..10).and_then(BbHeader::parse) else {
            self.stats.bb_crc_errors += 1;
            self.have_partial = false;
            return;
        };
        self.header = Some(h);
        if h.ts_gs != 3 {
            return;
        }
        let dfl = h.dfl as usize;
        let Some((up_bits, lead)) = Self::layout(&h) else {
            self.have_partial = false;
            return;
        };
        if 80 + dfl > 8 * bb.len() {
            self.stats.bb_crc_errors += 1;
            self.have_partial = false;
            return;
        }
        let data = &bb[10..];
        let syncd = if h.syncd == 0xffff { dfl } else { h.syncd as usize };
        if syncd > dfl {
            self.stats.bb_crc_errors += 1;
            self.have_partial = false;
            return;
        }
        // complete the packet started in an earlier frame
        if self.have_partial {
            let need = up_bits.saturating_sub(self.partial_bits);
            if h.syncd == 0xffff {
                // no packet starts in this frame: all of it continues the current one
                if dfl > need {
                    self.stats.resyncs += 1;
                    self.have_partial = false;
                } else {
                    append_bits(&mut self.partial, &mut self.partial_bits, data, 0, dfl);
                    self.partial_bad |= !ok;
                }
                return;
            }
            if syncd == need {
                append_bits(&mut self.partial, &mut self.partial_bits, data, 0, syncd);
                let p = std::mem::take(&mut self.partial);
                let bad = self.partial_bad || !ok;
                self.emit(&p, lead, h, bad, out);
                self.partial = p;
            } else {
                self.stats.resyncs += 1;
            }
        }
        self.have_partial = false;
        if h.syncd == 0xffff {
            return;
        }
        let mut pos = syncd;
        let mut pk = Vec::with_capacity(up_bits / 8);
        while pos + up_bits <= dfl {
            let mut n = 0;
            pk.clear();
            append_bits(&mut pk, &mut n, data, pos, up_bits);
            self.emit(&pk, lead, h, !ok, out);
            pos += up_bits;
        }
        if pos < dfl {
            self.partial.clear();
            self.partial_bits = 0;
            append_bits(&mut self.partial, &mut self.partial_bits, data, pos, dfl - pos);
            self.have_partial = true;
            self.partial_bad = !ok;
        }
    }

    /// Emits one user packet `up` (whole packet as laid out in the data field, `lead` bytes
    /// before the 187 bytes following the sync byte), preceded by the null packets deleted
    /// before it.
    fn emit(&mut self, up: &[u8], lead: usize, h: BbHeader, bad: bool, out: &mut Vec<u8>) {
        if up.len() < lead + TS_LEN - 1 {
            return;
        }
        // a DNP from a frame with errors is unreliable (up to 255 nulls from noise)
        if h.npd && self.reinsert_nulls && !bad {
            let dnp = up[up.len() - 1];
            for _ in 0..dnp {
                out.extend_from_slice(&[0x47, 0x1f, 0xff, 0x10]);
                out.extend(std::iter::repeat_n(0, TS_LEN - 4));
                self.stats.packets += 1;
                self.stats.null_packets += 1;
            }
        }
        let start = out.len();
        out.push(0x47);
        out.extend_from_slice(&up[lead..lead + TS_LEN - 1]);
        if bad {
            out[start + 1] |= 0x80;
            self.stats.error_packets += 1;
        }
        self.stats.packets += 1;
    }
}

impl Default for TsAssembler {
    fn default() -> Self {
        Self::new()
    }
}
