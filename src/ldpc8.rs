//! Layered min-sum LDPC decoder in 8 bit fixed point, 16 checks per vector.
//!
//! Like `ldpc_qc` it works on the quasi-cyclic form of the code (a row group of 360
//! independent checks at a time), with messages and a posteriori LLRs in saturating 8 bit
//! integers. Check to variable messages are offset min-sum, min(|.|) - 1/4 LLR, at most
//! `MAX_MSG`: without this bound the saturated a posteriori values leave an error floor.
//! Against the 16 bit decoder: the same sensitivity within 0.1 dB (AWGN, 256-QAM 3/5), fewer iterations.
//!
//! Bit groups are stored `STRIDE` bytes apart, so that whole vectors can be read and written past
//! the 360 lanes of a group.

use crate::ldpc_qc::QcLdpc;
use crate::simd::I8x16;

const Z: usize = 360;
/// Distance of the bit groups in the LLR array (a multiple of 64, at least Z + 15).
pub const STRIDE: usize = 384;
/// Vectors processed together (in order cores: hides the latency of the arithmetic).
const U: usize = 2;
const BLOCK: usize = 16 * U;
const BLOCKS: usize = STRIDE / BLOCK;
/// LLR units per unit LLR.
pub const SCALE: f32 = 4.0;
/// Largest message magnitude (before the offset).
const MAX_MSG: i8 = 48;
/// Iterations without a 10% drop of the unsatisfied checks after which decoding is given up.
const STALL_LIMIT: usize = 20;

#[derive(Clone, Copy)]
struct Edge {
    /// Offset of the bit group in the LLR array.
    at: usize,
    /// Lane s reads bit (s + shift) mod 360 of the group.
    shift: usize,
}

struct Layer {
    /// The edges; those from `dup` on connect a group a second time.
    edges: Vec<Edge>,
    dup: usize,
    /// Edge whose lane 0 is not connected (first check of the parity accumulator).
    masked: Option<usize>,
}

/// Decoder for one code.
pub struct Ldpc8 {
    groups: usize,
    layers: Vec<Layer>,
    edges: usize,
    dmax: usize,
}

/// Working memory of the decoder.
#[derive(Default)]
pub struct Scratch8 {
    /// Check to variable messages: per layer, block of lanes, edge.
    msg: Vec<i8>,
    /// Rotated a posteriori LLRs / variable to check messages of the current layer.
    v: Vec<i8>,
}

impl Ldpc8 {
    /// The decoder of the code of `qc`.
    pub fn new(qc: &QcLdpc) -> Ldpc8 {
        let layers: Vec<Layer> = qc
            .layer_edges()
            .map(|l| {
                let (mut once, mut again) = (Vec::new(), Vec::new());
                let mut seen = Vec::new();
                for (group, shift, masked) in l {
                    let e = (Edge { at: group * STRIDE, shift }, masked);
                    if seen.contains(&group) { again.push(e) } else { once.push(e) }
                    seen.push(group);
                }
                let dup = once.len();
                once.extend(again);
                Layer { masked: once.iter().position(|e| e.1), edges: once.into_iter().map(|e| e.0).collect(), dup }
            })
            .collect();
        let edges = layers.iter().map(|l| l.edges.len()).sum();
        let dmax = layers.iter().map(|l| l.edges.len()).max().unwrap_or(0);
        Ldpc8 { groups: qc.n / Z, layers, edges, dmax }
    }

    /// Length of the LLR array: bit b of group g at g STRIDE + b.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.groups * STRIDE
    }

    /// The first `bytes` bytes of the hard decisions, packed MSB first.
    pub fn hard_bytes(&self, app: &[i8], bytes: usize) -> Vec<u8> {
        app.as_chunks::<STRIDE>()
            .0
            .iter()
            .flat_map(|g| g[..Z].as_chunks::<8>().0)
            .take(bytes)
            .map(|b| {
                // the sign bits of 8 LLRs gathered in the top byte, the first one highest
                let x = u64::from_le_bytes(b.map(|v| v as u8 >> 7));
                (x.wrapping_mul(0x8040_2010_0804_0201) >> 56) as u8
            })
            .collect()
    }

    /// Decodes `app` (LLRs, positive: 0) in place. Returns the iterations used when a codeword
    /// was found.
    pub fn decode(&self, app: &mut [i8], sc: &mut Scratch8, max_iter: usize) -> Option<usize> {
        assert_eq!(app.len(), self.len());
        sc.msg.resize(self.edges * STRIDE, 0);
        sc.v.resize(self.dmax * STRIDE, 0);
        let (mut best, mut best_it) = (usize::MAX, 0);
        for it in 1..=max_iter {
            // the first iteration has no messages yet
            let unsatisfied = if it == 1 { self.iterate::<true>(app, sc) } else { self.iterate::<false>(app, sc) };
            // few checks failed during the pass: the decisions may form a codeword now
            if unsatisfied <= 512 && self.is_codeword(app) {
                return Some(it);
            }
            if unsatisfied * 10 < best.saturating_mul(9) {
                (best, best_it) = (unsatisfied, it);
            } else if it - best_it >= STALL_LIMIT {
                break;
            }
        }
        None
    }

    /// One pass over all layers; returns the checks the decisions did not satisfy when their
    /// layer was processed.
    fn iterate<const FIRST: bool>(&self, app: &mut [i8], sc: &mut Scratch8) -> usize {
        let mut unsatisfied = 0;
        let mut par = [0i8; STRIDE];
        let mut msgs = &mut sc.msg[..];
        for layer in &self.layers {
            let d = layer.edges.len();
            let (msg, rest) = std::mem::take(&mut msgs).split_at_mut(d * STRIDE);
            msgs = rest;
            let v = &mut sc.v[..d * STRIDE];
            for (e, x) in layer.edges.iter().zip(v.as_chunks_mut::<STRIDE>().0) {
                rotate_in(group(app, e.at), e.shift, x);
            }
            let lane0 = layer.masked.map(|m| std::mem::replace(&mut v[m * STRIDE], i8::MAX));
            check_layer::<FIRST>(v, msg, d, layer.dup, &mut par);
            unsatisfied += par[..Z].iter().map(|&p| (p as u8 >> 7) as usize).sum::<usize>();
            if let (Some(m), Some(l)) = (layer.masked, lane0) {
                // not connected: value unchanged, no message
                v[m * STRIDE] = l;
                msg[m * BLOCK] = 0;
            }
            for (i, (e, x)) in layer.edges.iter().zip(v.as_chunks::<STRIDE>().0).enumerate() {
                let g = group_mut(app, e.at);
                if i < layer.dup {
                    rotate_out(x, e.shift, g);
                } else {
                    // the group was written by its other edge already: add the change
                    for (a, &dv) in g[e.shift..Z].iter_mut().zip(x) {
                        *a = a.saturating_add(dv);
                    }
                    for (a, &dv) in g[..e.shift].iter_mut().zip(&x[Z - e.shift..]) {
                        *a = a.saturating_add(dv);
                    }
                }
            }
        }
        unsatisfied
    }

    /// All parity checks satisfied by the signs of `app`.
    pub fn is_codeword(&self, app: &[i8]) -> bool {
        let mut x = [0i8; STRIDE];
        self.layers.iter().all(|layer| {
            let mut par = [0i8; STRIDE];
            for (i, e) in layer.edges.iter().enumerate() {
                rotate_in(group(app, e.at), e.shift, &mut x);
                if layer.masked == Some(i) {
                    x[0] = 0;
                }
                for (p, &r) in par.iter_mut().zip(&x) {
                    *p ^= r;
                }
            }
            par[..Z].iter().fold(0i8, |a, &p| a | p) >= 0
        })
    }
}

#[inline(always)]
fn group(app: &[i8], at: usize) -> &[i8; STRIDE] {
    app[at..at + STRIDE].try_into().unwrap()
}

#[inline(always)]
fn group_mut(app: &mut [i8], at: usize) -> &mut [i8; STRIDE] {
    (&mut app[at..at + STRIDE]).try_into().unwrap()
}

/// `x[s]` = `g[(s + shift) mod Z]` for s < Z; whole vectors, the lanes from Z on are arbitrary.
#[inline(always)]
fn rotate_in(g: &[i8; STRIDE], shift: usize, x: &mut [i8; STRIDE]) {
    debug_assert!(shift < Z);
    let first = Z - shift;
    // SAFETY: reads end below shift + first + 16 <= STRIDE and shift + 16 <= STRIDE, writes
    // below first + shift + 16 = Z + 16 <= STRIDE
    unsafe {
        let (g, x) = (g.as_ptr(), x.as_mut_ptr());
        copy16(g.add(shift), x, first);
        copy16(g, x.add(first), shift);
    }
}

/// Inverse of `rotate_in`: `g[(s + shift) mod Z]` = `x[s]` for s < Z.
#[inline(always)]
fn rotate_out(x: &[i8; STRIDE], shift: usize, g: &mut [i8; STRIDE]) {
    debug_assert!(shift < Z);
    let first = Z - shift;
    // SAFETY: as in `rotate_in`. The excess of the first copy falls on lanes the second writes
    unsafe {
        let (x, g) = (x.as_ptr(), g.as_mut_ptr());
        copy16(x.add(first), g, shift);
        copy16(x, g.add(shift), first);
    }
}

/// Copies `n` bytes rounded up to whole vectors.
#[inline(always)]
unsafe fn copy16(from: *const i8, to: *mut i8, n: usize) {
    let mut i = 0;
    while i + 64 <= n {
        unsafe {
            let v: [I8x16; 4] = std::array::from_fn(|l| I8x16::load(from.add(i + 16 * l)));
            v.into_iter().enumerate().for_each(|(l, v)| v.store(to.add(i + 16 * l)));
        }
        i += 64;
    }
    while i < n {
        unsafe { I8x16::load(from.add(i)).store(to.add(i)) };
        i += 16;
    }
}

/// The check update of a layer of `d` edges: `v` holds the rotated a posteriori LLRs per edge
/// and receives the new ones (edges from `dup` on: the change only), `msg` the messages. `par`
/// receives the parity (sign) of the decisions.
#[inline(never)]
fn check_layer<const FIRST: bool>(v: &mut [i8], msg: &mut [i8], d: usize, dup: usize, par: &mut [i8; STRIDE]) {
    assert!(v.len() >= d * STRIDE && msg.len() >= d * STRIDE);
    for b in 0..BLOCKS {
        // SAFETY: edge i < d, lanes b BLOCK .. (b + 1) BLOCK <= STRIDE
        unsafe {
            let vp = v.as_mut_ptr().add(b * BLOCK);
            let mp = msg.as_mut_ptr().add(b * d * BLOCK);
            let (zero, one) = (I8x16::splat(0), I8x16::splat(1));
            let big = I8x16::splat(MAX_MSG);
            let (mut p, mut sg, mut m1, mut m2) = ([zero; U], [zero; U], [big; U], [big; U]);
            for i in 0..d {
                for u in 0..U {
                    let x = vp.add(i * STRIDE + 16 * u);
                    let a = I8x16::load(x);
                    p[u] = p[u].xor(a);
                    let q = if FIRST { a } else { a.subs(I8x16::load(mp.add(i * BLOCK + 16 * u))) };
                    if !FIRST {
                        q.store(x);
                    }
                    let m = q.abs();
                    sg[u] = sg[u].xor(q);
                    m2[u] = m2[u].min(m.max(m1[u]));
                    m1[u] = m1[u].min(m);
                }
            }
            let (mut n1, mut n2) = ([zero; U], [zero; U]);
            for u in 0..U {
                p[u].store(par.as_mut_ptr().add(b * BLOCK + 16 * u));
                n1[u] = m1[u].subs_unsigned(one);
                n2[u] = m2[u].subs_unsigned(one);
            }
            // the message of the variable to check message at `x`
            let message = |x: *const i8, u: usize| {
                let q = I8x16::load(x);
                // (equal minima: both values are the same)
                (q, q.abs().select_eq(m1[u], n2[u], n1[u]).neg_where(q.xor(sg[u])))
            };
            for i in 0..dup {
                let (x, m) = (vp.add(i * STRIDE), mp.add(i * BLOCK));
                let qr: [_; U] = std::array::from_fn(|u| message(x.add(16 * u), u));
                for (u, (q, r)) in qr.into_iter().enumerate() {
                    q.adds(r).store(x.add(16 * u));
                    r.store(m.add(16 * u));
                }
            }
            for i in dup..d {
                for u in 0..U {
                    let (x, m) = (vp.add(i * STRIDE + 16 * u), mp.add(i * BLOCK + 16 * u));
                    let (_, r) = message(x, u);
                    let change = if FIRST { r } else { r.subs(I8x16::load(m)) };
                    change.store(x);
                    r.store(m);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ldpc::{table, LdpcCode};
    use crate::params::{CodeRate, FecType};

    /// Noisy codewords of every code decode to the codeword sent.
    #[test]
    fn decodes_all_codes() {
        use CodeRate::*;
        let mut seed = 99u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 + 1.0) / (1u64 << 53) as f64
        };
        for (fec, rate) in [R1_2, R3_5, R2_3, R3_4, R4_5, R5_6].iter().flat_map(|&r| [(FecType::Normal, r), (FecType::Short, r)]) {
            let t = table(fec, rate).unwrap();
            let code = LdpcCode::new(t);
            let qc = QcLdpc::new(t);
            let dec = Ldpc8::new(&qc);
            let mut cw = vec![0u8; code.n];
            cw[..code.k].iter_mut().for_each(|b| *b = (rnd() > 0.5) as u8);
            code.encode(&mut cw);
            let tx = qc.natural_to_tx(&cw);
            // BPSK at an SNR with margin for the highest rate
            let sigma = 0.45f64;
            let mut app = vec![0i8; dec.len()];
            for (i, &b) in tx.iter().enumerate() {
                let n = (-2.0 * rnd().ln()).sqrt() * (2.0 * std::f64::consts::PI * rnd()).cos();
                let l = 2.0 * (1.0 - 2.0 * b as f64 + sigma * n) / (sigma * sigma);
                app[i / Z * STRIDE + i % Z] = (l * 4.0).clamp(-48.0, 48.0) as i8;
            }
            assert!(!dec.is_codeword(&app));
            let it = dec.decode(&mut app, &mut Scratch8::default(), 50);
            assert!(it.is_some(), "{fec:?} {rate:?} did not converge");
            let bytes = dec.hard_bytes(&app, code.k / 8);
            assert!((0..code.k).all(|i| bytes[i / 8] >> (7 - i % 8) & 1 == tx[i]), "{fec:?} {rate:?}");
            assert!(tx.iter().enumerate().all(|(i, &b)| (app[i / Z * STRIDE + i % Z] < 0) as u8 == b), "{fec:?} {rate:?}");
        }
    }
}
