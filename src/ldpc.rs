//! LDPC codes of DVB-T2 (EN 302 755, 6.1.2): encoder and layered belief propagation decoder.
//!
//! Bits are in natural codeword order: K information bits followed by N-K parity bits
//! (i.e. before parity interleaving). LLRs are log(P(0)/P(1)): positive means bit 0.

use crate::params::{CodeRate, FecType};
use crate::tables::ldpc_tables::{self, LdpcTable};

/// Parity check matrix in compressed form (checks in natural order).
pub struct LdpcCode {
    pub n: usize,
    pub k: usize,
    /// Edges of check c: vars[offs[c]..offs[c+1]] (information bits, then the parity bits).
    offs: Vec<u32>,
    vars: Vec<u32>,
    table: &'static LdpcTable,
}

pub fn table(fec: FecType, rate: CodeRate) -> Option<&'static LdpcTable> {
    use CodeRate::*;
    Some(match (fec, rate) {
        (FecType::Normal, R1_2) => &ldpc_tables::NORMAL_C1_2,
        (FecType::Normal, R3_5) => &ldpc_tables::NORMAL_C3_5,
        (FecType::Normal, R2_3) => &ldpc_tables::NORMAL_C2_3,
        (FecType::Normal, R3_4) => &ldpc_tables::NORMAL_C3_4,
        (FecType::Normal, R4_5) => &ldpc_tables::NORMAL_C4_5,
        (FecType::Normal, R5_6) => &ldpc_tables::NORMAL_C5_6,
        (FecType::Short, R1_2) => &ldpc_tables::SHORT_C1_2,
        (FecType::Short, R3_5) => &ldpc_tables::SHORT_C3_5,
        (FecType::Short, R2_3) => &ldpc_tables::SHORT_C2_3,
        (FecType::Short, R3_4) => &ldpc_tables::SHORT_C3_4,
        (FecType::Short, R4_5) => &ldpc_tables::SHORT_C4_5,
        (FecType::Short, R5_6) => &ldpc_tables::SHORT_C5_6,
        (FecType::Short, R1_3) => &ldpc_tables::B8,
        (FecType::Short, R2_5) => &ldpc_tables::B9,
        _ => return None,
    })
}

/// Check node update rule.
#[derive(Clone, Copy, Debug)]
pub enum CheckRule {
    /// Normalised min-sum with factor alpha.
    MinSum(f32),
    /// Exact sum-product (tanh rule), for heavily punctured / shortened codes.
    SumProduct,
}

impl LdpcCode {
    pub fn new(table: &'static LdpcTable) -> LdpcCode {
        let n = table.n;
        let k = table.k;
        let m = n - k;
        let q = m / 360;
        let mut rows: Vec<Vec<u32>> = vec![Vec::new(); m];
        let mut pos = table.pos.iter();
        let mut group = 0;
        for (&deg, &len) in table.deg.iter().zip(table.len.iter()) {
            for _ in 0..len {
                let addrs: Vec<usize> = (0..deg).map(|_| *pos.next().unwrap() as usize).collect();
                for j in 0..360 {
                    let bit = (group * 360 + j) as u32;
                    for &x in &addrs {
                        rows[(x + j * q) % m].push(bit);
                    }
                }
                group += 1;
            }
        }
        let mut offs = Vec::with_capacity(m + 1);
        let mut vars = Vec::new();
        offs.push(0);
        for (c, row) in rows.iter_mut().enumerate() {
            row.sort_unstable();
            vars.extend_from_slice(row);
            if c > 0 {
                vars.push((k + c - 1) as u32);
            }
            vars.push((k + c) as u32);
            offs.push(vars.len() as u32);
        }
        LdpcCode { n, k, offs, vars, table }
    }

    pub fn edges(&self) -> usize {
        self.vars.len()
    }

    /// Systematic encoding: `cw[..k]` holds the information bits, the parity is written to `cw[k..]`.
    pub fn encode(&self, cw: &mut [u8]) {
        let (n, k) = (self.n, self.k);
        let m = n - k;
        let q = m / 360;
        let mut par = vec![0u8; m];
        let mut pos = self.table.pos.iter();
        let mut group = 0;
        for (&deg, &len) in self.table.deg.iter().zip(self.table.len.iter()) {
            for _ in 0..len {
                let addrs: Vec<usize> = (0..deg).map(|_| *pos.next().unwrap() as usize).collect();
                for j in 0..360 {
                    if cw[group * 360 + j] & 1 != 0 {
                        for &x in &addrs {
                            par[(x + j * q) % m] ^= 1;
                        }
                    }
                }
                group += 1;
            }
        }
        for i in 1..m {
            par[i] ^= par[i - 1];
        }
        cw[k..n].copy_from_slice(&par);
    }

    /// True when the hard decisions of `llr` satisfy all parity checks.
    pub fn check(&self, llr: &[f32]) -> bool {
        (0..self.n - self.k).all(|c| {
            let e = &self.vars[self.offs[c] as usize..self.offs[c + 1] as usize];
            !e.iter().fold(false, |p, &v| p ^ (llr[v as usize] < 0.0))
        })
    }

    /// Layered decoding in place: `llr` holds channel LLRs on input and a posteriori LLRs on
    /// output. `msg` is scratch space of `edges()` entries. Returns the number of iterations
    /// used when a codeword was found.
    pub fn decode(&self, llr: &mut [f32], msg: &mut Vec<f32>, max_iter: usize, rule: CheckRule) -> Option<usize> {
        msg.clear();
        msg.resize(self.vars.len(), 0.0);
        if self.check(llr) {
            return Some(0);
        }
        let m = self.n - self.k;
        let mut q = Vec::with_capacity(64);
        for it in 1..=max_iter {
            for c in 0..m {
                let (b, e) = (self.offs[c] as usize, self.offs[c + 1] as usize);
                let vars = &self.vars[b..e];
                let r = &mut msg[b..e];
                q.clear();
                match rule {
                    CheckRule::MinSum(alpha) => {
                        let mut min1 = f32::MAX;
                        let mut min2 = f32::MAX;
                        let mut imin = 0;
                        let mut sign = false;
                        for (i, (&v, &ri)) in vars.iter().zip(r.iter()).enumerate() {
                            let x = llr[v as usize] - ri;
                            q.push(x);
                            sign ^= x < 0.0;
                            let a = x.abs();
                            if a < min1 {
                                min2 = min1;
                                min1 = a;
                                imin = i;
                            } else if a < min2 {
                                min2 = a;
                            }
                        }
                        let (m1, m2) = (alpha * min1, alpha * min2);
                        for (i, (&v, ri)) in vars.iter().zip(r.iter_mut()).enumerate() {
                            let x = q[i];
                            let mag = if i == imin { m2 } else { m1 };
                            let s = sign ^ (x < 0.0);
                            let nr = if s { -mag } else { mag };
                            *ri = nr;
                            llr[v as usize] = x + nr;
                        }
                    }
                    CheckRule::SumProduct => {
                        let mut sum_phi = 0.0f32;
                        let mut sign = false;
                        for (&v, &ri) in vars.iter().zip(r.iter()) {
                            let x = llr[v as usize] - ri;
                            q.push(x);
                            sign ^= x < 0.0;
                            sum_phi += phi(x.abs());
                        }
                        for (i, (&v, ri)) in vars.iter().zip(r.iter_mut()).enumerate() {
                            let x = q[i];
                            let mag = phi((sum_phi - phi(x.abs())).max(0.0));
                            let s = sign ^ (x < 0.0);
                            let nr = if s { -mag } else { mag };
                            *ri = nr;
                            llr[v as usize] = x + nr;
                        }
                    }
                }
            }
            if self.check(llr) {
                return Some(it);
            }
        }
        None
    }
}

/// phi(x) = -log(tanh(x/2)), its own inverse.
fn phi(x: f32) -> f32 {
    let x = x.clamp(1.0e-7, 30.0);
    -(0.5 * x).tanh().ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn encode_decode_awgn() {
        let code = LdpcCode::new(table(FecType::Normal, CodeRate::R3_5).unwrap());
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut cw = vec![0u8; code.n];
        for b in cw[..code.k].iter_mut() {
            *b = (prng(&mut seed) & 1) as u8;
        }
        code.encode(&mut cw);
        // BPSK over AWGN at Eb/N0 ~ 2 dB
        let sigma = 0.72f32;
        let mut llr: Vec<f32> = cw
            .iter()
            .map(|&b| {
                let s = if b == 0 { 1.0 } else { -1.0 };
                let u1 = (prng(&mut seed) % 1_000_000) as f32 / 1e6 + 1e-7;
                let u2 = (prng(&mut seed) % 1_000_000) as f32 / 1e6;
                let n = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
                2.0 * (s + sigma * n) / (sigma * sigma)
            })
            .collect();
        let raw_errors = llr.iter().zip(&cw).filter(|(l, b)| (**l < 0.0) != (**b != 0)).count();
        assert!(raw_errors > 100);
        let mut msg = Vec::new();
        let it = code.decode(&mut llr, &mut msg, 50, CheckRule::MinSum(0.75));
        assert!(it.is_some());
        let errors = llr.iter().zip(&cw).filter(|(l, b)| (**l < 0.0) != (**b != 0)).count();
        assert_eq!(errors, 0);
    }
}
