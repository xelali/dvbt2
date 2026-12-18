//! Vectorised layered min-sum decoder exploiting the quasi-cyclic structure of the DVB-T2
//! LDPC codes.
//!
//! With the checks reordered as c = s q + r (row group r, position s) and the parity bits in
//! the transmitted (parity interleaved) order u[K + 360 r + s] = p[s q + r], every block of the
//! parity check matrix is a cyclic shift of the 360x360 identity. The 360 checks of a row
//! group are independent and processed together, lane s being check (r, s).
//!
//! LLRs are in transmitted bit order: information bits, then parity interleaved parity bits.

use crate::tables::ldpc_tables::LdpcTable;

const Z: usize = 360;

#[derive(Clone, Copy, Debug)]
struct Edge {
    /// Bit group (360 bits) of the codeword.
    group: u32,
    /// Lane s reads bit (s + shift) mod 360 of the group.
    shift: u32,
    /// Lane 0 is not connected (first check of the parity accumulator).
    masked: bool,
}

const STALL_LIMIT: usize = 30;

pub struct QcLdpc {
    pub n: usize,
    pub k: usize,
    layers: Vec<Vec<Edge>>,
    edges: usize,
}

/// Scratch space of the decoder.
#[derive(Default)]
pub struct QcScratch {
    msg: Vec<f32>,
    q: Vec<f32>,
    /// Variable to check messages of the previous iteration (self-correction), per edge.
    prev: Vec<f32>,
}

impl QcLdpc {
    pub fn new(table: &'static LdpcTable) -> QcLdpc {
        let n = table.n;
        let k = table.k;
        let m = n - k;
        let q = m / Z;
        let mut layers: Vec<Vec<Edge>> = vec![Vec::new(); q];
        let mut pos = table.pos.iter();
        let mut group = 0u32;
        for (&deg, &len) in table.deg.iter().zip(table.len.iter()) {
            for _ in 0..len {
                for _ in 0..deg {
                    let x = *pos.next().unwrap() as usize;
                    // bit (group, t) -> check (x + t q) mod M = row group x mod q, position x / q + t
                    let (r, a) = (x % q, x / q);
                    layers[r].push(Edge { group, shift: ((Z - a % Z) % Z) as u32, masked: false });
                }
                group += 1;
            }
        }
        let pg = (k / Z) as u32;
        for (r, layer) in layers.iter_mut().enumerate() {
            // p[s q + r] in parity group r, position s
            layer.push(Edge { group: pg + r as u32, shift: 0, masked: false });
            // p[s q + r - 1]
            if r > 0 {
                layer.push(Edge { group: pg + r as u32 - 1, shift: 0, masked: false });
            } else {
                layer.push(Edge { group: pg + q as u32 - 1, shift: (Z - 1) as u32, masked: true });
            }
        }
        let edges = layers.iter().map(|l| l.len()).sum::<usize>();
        QcLdpc { n, k, layers, edges }
    }

    /// The edges of every layer: bit group, shift, lane 0 not connected.
    pub(crate) fn layer_edges(&self) -> impl Iterator<Item = impl Iterator<Item = (usize, usize, bool)>> {
        self.layers.iter().map(|l| l.iter().map(|e| (e.group as usize, e.shift as usize, e.masked)))
    }

    /// Natural codeword order (parity p[0..M]) to transmitted order.
    pub fn natural_to_tx(&self, natural: &[u8]) -> Vec<u8> {
        let q = (self.n - self.k) / Z;
        let mut out = natural.to_vec();
        for c in 0..self.n - self.k {
            out[self.k + Z * (c % q) + c / q] = natural[self.k + c];
        }
        out
    }

    fn syndrome_ok(&self, llr: &[f32]) -> bool {
        let mut rot = [0u32; Z];
        for layer in &self.layers {
            let mut par = [0u32; Z];
            for e in layer {
                let g = &llr[e.group as usize * Z..(e.group as usize + 1) * Z];
                let sh = e.shift as usize;
                for (r, x) in rot[..Z - sh].iter_mut().zip(&g[sh..]) {
                    *r = x.to_bits();
                }
                for (r, x) in rot[Z - sh..].iter_mut().zip(&g[..sh]) {
                    *r = x.to_bits();
                }
                if e.masked {
                    rot[0] = 0;
                }
                for (p, r) in par.iter_mut().zip(&rot) {
                    *p ^= r;
                }
            }
            if par.iter().fold(0u32, |a, p| a | p) & 0x8000_0000 != 0 {
                return false;
            }
        }
        true
    }

    /// All parity checks satisfied by the hard decisions of fixed point LLRs.
    fn syndrome_ok_fixed(&self, app: &[i16]) -> bool {
        let mut rot = [0i16; Z];
        for layer in &self.layers {
            let mut par = [0i16; Z];
            for e in layer {
                let g = &app[e.group as usize * Z..(e.group as usize + 1) * Z];
                let sh = e.shift as usize;
                rot[..Z - sh].copy_from_slice(&g[sh..]);
                rot[Z - sh..].copy_from_slice(&g[..sh]);
                if e.masked {
                    rot[0] = 0;
                }
                for (p, r) in par.iter_mut().zip(&rot) {
                    *p ^= r;
                }
            }
            if par.iter().fold(0i16, |a, p| a | p) < 0 {
                return false;
            }
        }
        true
    }

    /// Layered normalised min-sum decoding in place. Returns the iterations used when a
    /// codeword was found.
    pub fn decode(&self, llr: &mut [f32], scratch: &mut QcScratch, max_iter: usize, alpha: f32) -> Option<usize> {
        assert_eq!(llr.len(), self.n);
        if self.syndrome_ok(llr) {
            return Some(0);
        }
        scratch.msg.clear();
        scratch.msg.resize(self.edges * Z, 0.0);
        scratch.prev.clear();
        scratch.prev.resize(self.edges * Z, 0.0);
        let dmax = self.layers.iter().map(|l| l.len()).max().unwrap_or(0);
        scratch.q.resize(dmax * Z, 0.0);
        const BIG: f32 = 1.0e30;
        for it in 1..=max_iter {
            let mut eoff = 0;
            // parity of the hard decisions of every check, seen by the gather of this pass
            // (a posteriori values as they are when the layer is processed)
            let mut unsatisfied = 0u32;
            for layer in &self.layers {
                let d = layer.len();
                let msg = &mut scratch.msg[eoff * Z..(eoff + d) * Z];
                let prev = &mut scratch.prev[eoff * Z..(eoff + d) * Z];
                let qv = &mut scratch.q[..d * Z];
                let mut par = [0u32; Z];
                // gather (rotated) and form the variable to check messages
                for (i, e) in layer.iter().enumerate() {
                    let g = &llr[e.group as usize * Z..(e.group as usize + 1) * Z];
                    let sh = e.shift as usize;
                    let dst = &mut qv[i * Z..(i + 1) * Z];
                    dst[..Z - sh].copy_from_slice(&g[sh..]);
                    dst[Z - sh..].copy_from_slice(&g[..sh]);
                    let m = &msg[i * Z..(i + 1) * Z];
                    let p = &mut prev[i * Z..(i + 1) * Z];
                    let lane0 = dst[0].to_bits();
                    for (pa, x) in par.iter_mut().zip(dst.iter()) {
                        *pa ^= x.to_bits();
                    }
                    if e.masked {
                        // lane 0 is not connected
                        par[0] ^= lane0;
                    }
                    for ((x, &r), pv) in dst.iter_mut().zip(m).zip(p.iter_mut()) {
                        let v = *x - r;
                        // self-corrected min-sum: a message that changed its sign since the
                        // last iteration is unreliable and erased
                        let flip = (v.to_bits() ^ pv.to_bits()) & 0x8000_0000 != 0 && *pv != 0.0;
                        let v = if flip { 0.0 } else { v };
                        *pv = v;
                        *x = v;
                    }
                    if e.masked {
                        dst[0] = BIG;
                    }
                }
                unsatisfied |= par.iter().fold(0u32, |a, p| a | p) & 0x8000_0000;
                // min-sum check update, lane-wise
                let mut min1 = [BIG; Z];
                let mut min2 = [BIG; Z];
                let mut imin = [0u8; Z];
                let mut sign = [0u32; Z];
                for i in 0..d {
                    let x = &qv[i * Z..(i + 1) * Z];
                    for s in 0..Z {
                        let a = x[s].abs();
                        let lt1 = a < min1[s];
                        let lt2 = a < min2[s];
                        min2[s] = if lt1 { min1[s] } else if lt2 { a } else { min2[s] };
                        min1[s] = if lt1 { a } else { min1[s] };
                        imin[s] = if lt1 { i as u8 } else { imin[s] };
                        sign[s] ^= x[s].to_bits() & 0x8000_0000;
                    }
                }
                for s in 0..Z {
                    min1[s] *= alpha;
                    min2[s] *= alpha;
                }
                // new check to variable messages; the a posteriori LLRs get the change of the
                // message added (not overwritten: a column group can connect to a row group
                // twice, with two shifts, and both updates must count)
                for (i, e) in layer.iter().enumerate() {
                    let x = &mut qv[i * Z..(i + 1) * Z];
                    let m = &mut msg[i * Z..(i + 1) * Z];
                    for s in 0..Z {
                        let mag = if imin[s] as usize == i { min2[s] } else { min1[s] };
                        let sg = sign[s] ^ (x[s].to_bits() & 0x8000_0000);
                        let r = f32::from_bits(mag.to_bits() | sg);
                        x[s] = r - m[s];
                        m[s] = r;
                    }
                    if e.masked {
                        // lane 0 is not connected
                        x[0] = 0.0;
                        m[0] = 0.0;
                    }
                    let g = &mut llr[e.group as usize * Z..(e.group as usize + 1) * Z];
                    let sh = e.shift as usize;
                    for (v, &dv) in g[sh..].iter_mut().zip(&x[..Z - sh]) {
                        *v += dv;
                    }
                    for (v, &dv) in g[..sh].iter_mut().zip(&x[Z - sh..]) {
                        *v += dv;
                    }
                }
                eoff += d;
            }
            // all checks were satisfied during this pass: the decisions of the previous one
            // form a codeword unless this pass changed them; confirm with a full syndrome
            if unsatisfied == 0 && self.syndrome_ok(llr) {
                return Some(it);
            }
        }
        if self.syndrome_ok(llr) {
            return Some(max_iter);
        }
        None
    }
}

/// Scratch space of the fixed point decoder.
#[derive(Default)]
pub struct QcScratch16 {
    /// Check state per check (row group, lane): two smallest magnitudes, position of the
    /// smallest, sign product of the variable to check messages.
    min1: Vec<i16>,
    min2: Vec<i16>,
    imin: Vec<i16>,
    sign: Vec<i16>,
    /// Sign (-1, 0, 1) of the last variable to check message of every edge.
    prev: Vec<i8>,
    /// Variable to check messages and old check to variable messages of the current layer.
    v: Vec<i16>,
    r_old: Vec<i16>,
}

/// Fixed point LLR units per unit LLR of the fixed point decoder.
pub const FIXED_SCALE: f32 = 16.0;

const BIG: i16 = i16::MAX;

impl QcLdpc {
    /// As `decode` with alpha 1, in 16 bit fixed point (1/16 LLR resolution, saturating).
    /// Check to variable messages are kept compressed (per check: two minima, position,
    /// sign product; per edge: the sign of its last variable to check message), which keeps
    /// the decoder state of a block in the L2 cache. `llr` receives the a posteriori LLRs.
    /// Iterations without a 10% drop of the unsatisfied checks after which `decode_fixed` gives
    /// up. Blocks that did converge stalled for up to 21 (over ~60000 blocks near threshold,
    /// after lost samples and in weak captures); undecodable ones stall from about the 4th
    /// iteration on, and stop at about 34 instead of the maximum of 50.
    pub fn decode_fixed(&self, llr: &mut [f32], sc: &mut QcScratch16, max_iter: usize) -> Option<usize> {
        assert_eq!(llr.len(), self.n);
        if self.syndrome_ok(llr) {
            return Some(0);
        }
        let mut app: Vec<i16> = llr.iter().map(|&l| (l * FIXED_SCALE).round().clamp(-32767.0, 32767.0) as i16).collect();
        let checks = self.layers.len() * Z;
        for v in [&mut sc.min1, &mut sc.min2, &mut sc.imin, &mut sc.sign] {
            v.clear();
            v.resize(checks, 0);
        }
        sc.prev.clear();
        sc.prev.resize(self.edges * Z, 0);
        let dmax = self.layers.iter().map(|l| l.len()).max().unwrap_or(0);
        sc.v.resize(dmax * Z, 0);
        sc.r_old.resize(dmax * Z, 0);
        let mut result = None;
        // fewest unsatisfied checks so far (improvements of at least 10%) and when
        let (mut best, mut best_it) = (usize::MAX, 0usize);
        for it in 1..=max_iter {
            let mut eoff = 0;
            let mut unsatisfied = 0usize;
            for (li, layer) in self.layers.iter().enumerate() {
                let d = layer.len();
                let old = OldCheck {
                    min1: (&sc.min1[li * Z..(li + 1) * Z]).try_into().unwrap(),
                    min2: (&sc.min2[li * Z..(li + 1) * Z]).try_into().unwrap(),
                    imin: (&sc.imin[li * Z..(li + 1) * Z]).try_into().unwrap(),
                    sign: (&sc.sign[li * Z..(li + 1) * Z]).try_into().unwrap(),
                };
                // the rotated a posteriori values of the layer's edges
                for (i, e) in layer.iter().enumerate() {
                    let g = &app[e.group as usize * Z..(e.group as usize + 1) * Z];
                    let sh = e.shift as usize;
                    let x = &mut sc.v[i * Z..(i + 1) * Z];
                    x[..Z - sh].copy_from_slice(&g[sh..]);
                    x[Z - sh..].copy_from_slice(&g[..sh]);
                    if e.masked {
                        // lane 0 is not connected: positive, no parity or sign contribution
                        x[0] = BIG;
                    }
                }
                let mut st = CheckState { par: [0; Z], min1: [BIG; Z], min2: [BIG; Z], imin: [0; Z], sign: [0; Z] };
                let pv = &mut sc.prev[eoff * Z..(eoff + d) * Z];
                fx_gather_layer(&mut sc.v[..d * Z], pv, &mut sc.r_old[..d * Z], d, &old, &mut st);
                if layer[d - 1].masked {
                    // lane 0 is not connected: no parity, no messages (the masked edge is the
                    // layer's last, so the state over all edges is recomputed)
                    let pl: &mut [i8; Z] = (&mut pv[(d - 1) * Z..d * Z]).try_into().unwrap();
                    lane0_unconnected(&mut sc.v, &mut sc.r_old, pl, d - 1, &mut st);
                }
                unsatisfied += st.par.iter().filter(|&&p| p < 0).count();
                // x becomes the change of the a posteriori value (a column group can connect to
                // a row group twice: both updates must count)
                fx_update_layer(&mut sc.v[..d * Z], &sc.prev[eoff * Z..(eoff + d) * Z], &sc.r_old[..d * Z], d, &st);
                for (i, e) in layer.iter().enumerate() {
                    let x = &mut sc.v[i * Z..(i + 1) * Z];
                    if e.masked {
                        x[0] = 0;
                    }
                    let g = &mut app[e.group as usize * Z..(e.group as usize + 1) * Z];
                    let sh = e.shift as usize;
                    for (v, &dv) in g[sh..].iter_mut().zip(&x[..Z - sh]) {
                        *v = v.saturating_add(dv);
                    }
                    for (v, &dv) in g[..sh].iter_mut().zip(&x[Z - sh..]) {
                        *v = v.saturating_add(dv);
                    }
                }
                sc.min1[li * Z..(li + 1) * Z].copy_from_slice(&st.min1);
                sc.min2[li * Z..(li + 1) * Z].copy_from_slice(&st.min2);
                sc.imin[li * Z..(li + 1) * Z].copy_from_slice(&st.imin);
                sc.sign[li * Z..(li + 1) * Z].copy_from_slice(&st.sign);
                eoff += d;
            }
            // few checks failed during the pass: the decisions may form a codeword now (the
            // pass itself sees them only one iteration late)
            if unsatisfied <= 64 && self.syndrome_ok_fixed(&app) {
                result = Some(it);
                break;
            }
            if (unsatisfied as f64) < 0.9 * best as f64 {
                (best, best_it) = (unsatisfied, it);
            } else if it - best_it >= STALL_LIMIT {
                // no progress for long: a block this stuck has not been seen to converge
                break;
            }
        }
        for (l, &a) in llr.iter_mut().zip(&app) {
            *l = a as f32 / FIXED_SCALE;
        }
        if result.is_none() && self.syndrome_ok(llr) {
            result = Some(max_iter);
        }
        result
    }
}

/// Parity, two smallest magnitudes, position of the smallest and sign product of the
/// variable to check messages of one check lane.
struct CheckState {
    par: [i16; Z],
    min1: [i16; Z],
    min2: [i16; Z],
    imin: [i16; Z],
    sign: [i16; Z],
}

/// The check state of a layer from the previous iteration.
struct OldCheck<'a> {
    min1: &'a [i16; Z],
    min2: &'a [i16; Z],
    imin: &'a [i16; Z],
    sign: &'a [i16; Z],
}

/// Check to variable message of edge `i` from a check state and the sign of the edge's
/// variable to check message (the product of the other signs).
#[inline(always)]
fn message(min1: i16, min2: i16, imin: i16, sign: i16, i: i16, pv: i8) -> i16 {
    let eq = ((imin == i) as i16).wrapping_neg();
    let mag = (min2 & eq) | (min1 & !eq);
    let neg = (sign ^ ((pv as i16) & i16::MIN)) >> 15;
    (mag ^ neg).wrapping_sub(neg)
}


/// For all `d` edges of a layer (`v`, `pv`, `ro`: Z lanes per edge): rebuilds the old check
/// to variable message of every edge into `ro`, forms the variable to check message from the
/// rotated a posteriori values in `v` (self-corrected: a message that changed sign since the
/// last iteration is erased), records its sign and folds it into the new check state. A block
/// of lanes at a time: the check state of the block stays in registers over the edges instead of
/// going through memory at every edge.
#[inline(never)]
fn fx_gather_layer(v: &mut [i16], pv: &mut [i8], ro: &mut [i16], d: usize, old: &OldCheck, st: &mut CheckState) {
    let mut s0 = 0;
    while s0 + 16 <= Z {
        gather_lanes::<16>(v, pv, ro, d, old, st, s0);
        s0 += 16;
    }
    if s0 < Z {
        gather_lanes::<8>(v, pv, ro, d, old, st, s0);
    }
}

#[inline(always)]
fn gather_lanes<const L: usize>(v: &mut [i16], pv: &mut [i8], ro: &mut [i16], d: usize, old: &OldCheck, st: &mut CheckState, s0: usize) {
    let lanes = s0..s0 + L;
    let o1: [i16; L] = old.min1[lanes.clone()].try_into().unwrap();
    let o2: [i16; L] = old.min2[lanes.clone()].try_into().unwrap();
    let oi: [i16; L] = old.imin[lanes.clone()].try_into().unwrap();
    let os: [i16; L] = old.sign[lanes.clone()].try_into().unwrap();
    let (mut par, mut m1, mut m2, mut im, mut sg) = ([0i16; L], [BIG; L], [BIG; L], [0i16; L], [0i16; L]);
    for i in 0..d {
        let at = i * Z + s0;
        let x: &mut [i16; L] = (&mut v[at..at + L]).try_into().unwrap();
        let p: &mut [i8; L] = (&mut pv[at..at + L]).try_into().unwrap();
        let r_old: &mut [i16; L] = (&mut ro[at..at + L]).try_into().unwrap();
        let ii = i as i16;
        for s in 0..L {
            par[s] ^= x[s];
            let r = message(o1[s], o2[s], oi[s], os[s], ii, p[s]);
            r_old[s] = r;
            // symmetric range: abs and negation cannot overflow
            let vv = x[s].saturating_sub(r).max(-i16::MAX);
            let pp = p[s] as i16;
            let keep = (((vv ^ pp) >= 0) | (pp == 0)) as i16;
            let vv = vv & keep.wrapping_neg();
            p[s] = ((vv > 0) as i8) - ((vv < 0) as i8);
            x[s] = vv;
            let a = vv.abs();
            let lt1 = ((a < m1[s]) as i16).wrapping_neg();
            m2[s] = m2[s].min(a.max(m1[s]));
            m1[s] = m1[s].min(a);
            im[s] = (ii & lt1) | (im[s] & !lt1);
            sg[s] ^= vv;
        }
    }
    st.par[lanes.clone()].copy_from_slice(&par);
    st.min1[lanes.clone()].copy_from_slice(&m1);
    st.min2[lanes.clone()].copy_from_slice(&m2);
    st.imin[lanes.clone()].copy_from_slice(&im);
    st.sign[lanes].copy_from_slice(&sg);
}

/// For all `d` edges of a layer: the new check to variable message minus the old one, into
/// `v`, a block of lanes at a time.
#[inline(never)]
fn fx_update_layer(v: &mut [i16], pv: &[i8], ro: &[i16], d: usize, st: &CheckState) {
    let mut s0 = 0;
    while s0 + 16 <= Z {
        update_lanes::<16>(v, pv, ro, d, st, s0);
        s0 += 16;
    }
    if s0 < Z {
        update_lanes::<8>(v, pv, ro, d, st, s0);
    }
}

#[inline(always)]
fn update_lanes<const L: usize>(v: &mut [i16], pv: &[i8], ro: &[i16], d: usize, st: &CheckState, s0: usize) {
    let lanes = s0..s0 + L;
    let m1: [i16; L] = st.min1[lanes.clone()].try_into().unwrap();
    let m2: [i16; L] = st.min2[lanes.clone()].try_into().unwrap();
    let im: [i16; L] = st.imin[lanes.clone()].try_into().unwrap();
    let sg: [i16; L] = st.sign[lanes].try_into().unwrap();
    for i in 0..d {
        let at = i * Z + s0;
        let x: &mut [i16; L] = (&mut v[at..at + L]).try_into().unwrap();
        let p: &[i8; L] = (&pv[at..at + L]).try_into().unwrap();
        let r_old: &[i16; L] = (&ro[at..at + L]).try_into().unwrap();
        for s in 0..L {
            x[s] = message(m1[s], m2[s], im[s], sg[s], i as i16, p[s]).saturating_sub(r_old[s]);
        }
    }
}

/// Removes lane 0 of the unconnected edge `i` (gathered as BIG) from the check state,
/// recomputed over the edges so far, and gives it no messages.
#[cold]
fn lane0_unconnected(v: &mut [i16], r_old: &mut [i16], pv: &mut [i8; Z], i: usize, st: &mut CheckState) {
    v[i * Z] = BIG;
    r_old[i * Z] = 0;
    pv[0] = 0;
    let (mut m1, mut m2, mut im, mut sg) = (BIG, BIG, 0i16, 0i16);
    for j in 0..=i {
        let x = v[j * Z];
        let a = if x == BIG { BIG } else { x.abs() };
        if a < m1 {
            m2 = m1;
            m1 = a;
            im = j as i16;
        } else if a < m2 {
            m2 = a;
        }
        if x != BIG {
            sg ^= x;
        }
    }
    st.min1[0] = m1;
    st.min2[0] = m2;
    st.imin[0] = im;
    st.sign[0] = sg;
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::ldpc::{table, LdpcCode};
    use crate::params::{CodeRate, FecType};

    #[test]
    fn qc_matches_encoder() {
        for rate in [CodeRate::R3_5, CodeRate::R2_3, CodeRate::R1_2] {
            let t = table(FecType::Normal, rate).unwrap();
            let code = LdpcCode::new(t);
            let qc = QcLdpc::new(t);
            let mut seed = 99u64;
            let mut cw = vec![0u8; code.n];
            for b in cw[..code.k].iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (seed >> 63) as u8;
            }
            code.encode(&mut cw);
            let tx = qc.natural_to_tx(&cw);
            // noisy BPSK
            let sigma = 0.7f32;
            let mut llr: Vec<f32> = tx
                .iter()
                .map(|&b| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u1 = ((seed >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                    let n = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
                    let s = if b == 0 { 1.0 } else { -1.0 };
                    2.0 * (s + sigma * n) / (sigma * sigma)
                })
                .collect();
            let mut sc = QcScratch::default();
            let it = qc.decode(&mut llr, &mut sc, 50, 0.8);
            assert!(it.is_some(), "rate {rate:?} did not converge");
            let errors = llr.iter().zip(&tx).filter(|(l, b)| (**l < 0.0) != (**b != 0)).count();
            assert_eq!(errors, 0);
        }
    }
}
