//! BCH outer code (EN 302 755, 6.1.1): t = 12 (or 10) error correcting BCH over GF(2^16)
//! for 64800 bit frames and GF(2^14) for 16200 bit frames.
//!
//! Bits are handled packed MSB first; bit 0 of the frame is the coefficient of x^(n-1).

/// Galois field GF(2^m) with log/antilog tables.
struct Gf {
    order: usize,
    exp: Vec<u16>,
    log: Vec<u16>,
}

impl Gf {
    fn new(m: usize, poly: u32) -> Gf {
        let order = (1usize << m) - 1;
        let mut exp = vec![0u16; 2 * order];
        let mut log = vec![0u16; order + 1];
        let mut x: u32 = 1;
        for i in 0..order {
            exp[i] = x as u16;
            log[x as usize] = i as u16;
            x <<= 1;
            if x & (1 << m) != 0 {
                x ^= poly;
            }
        }
        for i in order..2 * order {
            exp[i] = exp[i - order];
        }
        Gf { order, exp, log }
    }
    fn mul(&self, a: u16, b: u16) -> u16 {
        if a == 0 || b == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
        }
    }
    fn pow_alpha(&self, e: usize) -> u16 {
        self.exp[e % self.order]
    }
    fn inv(&self, a: u16) -> u16 {
        self.exp[(self.order - self.log[a as usize] as usize) % self.order]
    }
}

pub struct Bch {
    gf: Gf,
    t: usize,
    /// Number of parity bits (degree of the generator).
    pub parity: usize,
    /// Generator coefficients, gen[i] = coefficient of x^i.
    table: Vec<[u64; 3]>,
}

/// Outcome of decoding one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BchResult {
    Clean,
    Corrected(usize),
    Failed,
}

impl Bch {
    /// BCH code for 64800 bit (normal) or 16200 bit (short) FEC frames with `t` corrections.
    pub fn new(normal: bool, t: usize) -> Bch {
        let (m, poly) = if normal { (16, 0x1002D) } else { (14, 0x402B) };
        let gf = Gf::new(m, poly);
        // generator: product of the minimal polynomials of alpha^1, alpha^3, ..., alpha^(2t-1)
        let mut g: Vec<u8> = vec![1];
        let mut done = vec![false; gf.order];
        for i in (1..2 * t).step_by(2) {
            if done[i] {
                continue;
            }
            // conjugacy class of alpha^i
            let mut class = Vec::new();
            let mut e = i;
            loop {
                class.push(e);
                done[e] = true;
                e = (e * 2) % gf.order;
                if e == i {
                    break;
                }
            }
            // minimal polynomial prod (x + alpha^e), coefficients in GF(2^m) (end up binary)
            let mut mp: Vec<u16> = vec![1];
            for &e in &class {
                let a = gf.pow_alpha(e);
                let mut next = vec![0u16; mp.len() + 1];
                for (j, &c) in mp.iter().enumerate() {
                    next[j + 1] ^= c;
                    next[j] ^= gf.mul(c, a);
                }
                mp = next;
            }
            assert!(mp.iter().all(|&c| c <= 1));
            let mut prod = vec![0u8; g.len() + mp.len() - 1];
            for (a, &ga) in g.iter().enumerate() {
                if ga != 0 {
                    for (b, &mb) in mp.iter().enumerate() {
                        prod[a + b] ^= mb as u8;
                    }
                }
            }
            g = prod;
        }
        let parity = g.len() - 1;
        assert!(parity <= 192);
        // byte-wise remainder table, register left aligned in 192 bits
        let poly = to_reg(&g[..parity], parity);
        let table = (0..256u32)
            .map(|b| {
                let mut r = [0u64; 3];
                r[0] = (b as u64) << 56;
                for _ in 0..8 {
                    let top = r[0] >> 63 != 0;
                    shl1(&mut r);
                    if top {
                        for w in 0..3 {
                            r[w] ^= poly[w];
                        }
                    }
                }
                r
            })
            .collect();
        Bch { gf, t, parity, table }
    }

    /// Remainder of m(x) x^parity mod g(x) for the packed message bytes (left aligned register).
    fn remainder(&self, msg: &[u8]) -> [u64; 3] {
        let mut r = [0u64; 3];
        for &b in msg {
            let idx = ((r[0] >> 56) as u8 ^ b) as usize;
            r[0] = (r[0] << 8) | (r[1] >> 56);
            r[1] = (r[1] << 8) | (r[2] >> 56);
            r[2] <<= 8;
            let t = &self.table[idx];
            r[0] ^= t[0];
            r[1] ^= t[1];
            r[2] ^= t[2];
        }
        r
    }

    /// Parity bits (packed MSB first, `parity / 8` bytes) of the packed message.
    #[allow(dead_code)] // the L1 encoder (tests)
    pub fn encode(&self, msg: &[u8]) -> Vec<u8> {
        let r = self.remainder(msg);
        let mut out = Vec::with_capacity(self.parity / 8);
        for i in 0..self.parity / 8 {
            out.push((r[i / 8] >> (56 - 8 * (i % 8))) as u8);
        }
        out
    }

    /// Decode a packed frame (message bytes followed by parity bytes) in place.
    pub fn decode(&self, frame: &mut [u8]) -> BchResult {
        let pb = self.parity / 8;
        let k = frame.len() - pb;
        let parity_rx = to_reg_bytes(&frame[k..]);
        let r = self.remainder(&frame[..k]);
        let rem = [r[0] ^ parity_rx[0], r[1] ^ parity_rx[1], r[2] ^ parity_rx[2]];
        if rem == [0, 0, 0] {
            return BchResult::Clean;
        }
        // remainder bits: bit j (from the top of the register) is the coefficient of x^(parity-1-j)
        let gf = &self.gf;
        let mut syn = vec![0u16; 2 * self.t + 1];
        for (j, s) in syn.iter_mut().enumerate().skip(1) {
            let mut acc = 0u16;
            for bit in 0..self.parity {
                if (rem[bit / 64] >> (63 - bit % 64)) & 1 != 0 {
                    let deg = self.parity - 1 - bit;
                    acc ^= gf.pow_alpha(deg * j);
                }
            }
            *s = acc;
        }
        // Berlekamp-Massey
        let t2 = 2 * self.t;
        let mut lambda = vec![0u16; t2 + 1];
        let mut b = vec![0u16; t2 + 1];
        lambda[0] = 1;
        b[0] = 1;
        let mut l = 0usize;
        let mut mshift = 1usize;
        let mut bb = 1u16;
        for n in 0..t2 {
            let mut d = syn[n + 1];
            for i in 1..=l {
                d ^= gf.mul(lambda[i], syn[n + 1 - i]);
            }
            if d == 0 {
                mshift += 1;
            } else if 2 * l <= n {
                let tmp = lambda.clone();
                let coef = gf.mul(d, gf.inv(bb));
                for i in 0..(t2 + 1).saturating_sub(mshift) {
                    lambda[i + mshift] ^= gf.mul(coef, b[i]);
                }
                l = n + 1 - l;
                b = tmp;
                bb = d;
                mshift = 1;
            } else {
                let coef = gf.mul(d, gf.inv(bb));
                for i in 0..(t2 + 1).saturating_sub(mshift) {
                    lambda[i + mshift] ^= gf.mul(coef, b[i]);
                }
                mshift += 1;
            }
        }
        if l > self.t {
            return BchResult::Failed;
        }
        // Chien search over the degrees of the (shortened) code: error at degree p when
        // lambda(alpha^-p) = 0
        let n_bits = frame.len() * 8;
        let mut found = Vec::with_capacity(l);
        // terms lambda_i alpha^(-p i) in the log domain, stepped by -i per position
        let ord = gf.order;
        let mut terms: Vec<(usize, usize)> = lambda[..=l]
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != 0)
            .map(|(i, &c)| (gf.log[c as usize] as usize % ord, i % ord))
            .collect();
        for p in 0..n_bits {
            let mut sum = 0u16;
            for (e, step) in terms.iter_mut() {
                sum ^= gf.exp[*e];
                *e = if *e >= *step { *e - *step } else { *e + ord - *step };
            }
            if sum == 0 {
                found.push(p);
                if found.len() == l {
                    break;
                }
            }
        }
        if found.len() != l {
            return BchResult::Failed;
        }
        for &p in &found {
            let bit = n_bits - 1 - p;
            frame[bit / 8] ^= 0x80 >> (bit % 8);
        }
        BchResult::Corrected(l)
    }
}

/// Generator coefficients g[0..parity) (x^parity implicit) as a left aligned register
/// whose first bit is the coefficient of x^(parity-1).
fn to_reg(g: &[u8], parity: usize) -> [u64; 3] {
    let mut r = [0u64; 3];
    for j in 0..parity {
        if g[parity - 1 - j] != 0 {
            r[j / 64] |= 1u64 << (63 - j % 64);
        }
    }
    r
}

fn to_reg_bytes(b: &[u8]) -> [u64; 3] {
    let mut r = [0u64; 3];
    for (i, &v) in b.iter().enumerate() {
        r[i / 8] |= (v as u64) << (56 - 8 * (i % 8));
    }
    r
}

fn shl1(r: &mut [u64; 3]) {
    r[0] = (r[0] << 1) | (r[1] >> 63);
    r[1] = (r[1] << 1) | (r[2] >> 63);
    r[2] <<= 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bch_correct() {
        for (normal, t, k_bytes) in [(true, 12, 38688 / 8), (true, 10, 43040 / 8), (false, 12, 7032 / 8)] {
            let bch = Bch::new(normal, t);
            assert_eq!(bch.parity, if normal { 16 * t } else { 14 * t });
            let mut seed = 12345u32;
            let mut msg: Vec<u8> = (0..k_bytes)
                .map(|_| {
                    seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                    (seed >> 16) as u8
                })
                .collect();
            let par = bch.encode(&msg);
            msg.extend_from_slice(&par);
            let orig = msg.clone();
            assert_eq!(bch.decode(&mut msg), BchResult::Clean);
            for (i, pos) in [5usize, 999, 3000, 17, 250, 4000, 7, 1234, 2222, 3333, 111, 4444].iter().take(t).enumerate() {
                let bit = (pos * 8 + i) % (msg.len() * 8);
                msg[bit / 8] ^= 0x80 >> (bit % 8);
            }
            assert_eq!(bch.decode(&mut msg), BchResult::Corrected(t));
            assert_eq!(msg, orig);
        }
    }
}
