//! Received cells in four bytes.

use num_complex::Complex32;

/// An equalised cell with its reliability, packed into four bytes: the cells of a frame are
/// streamed, and picked in random order, through small caches several times.
///
/// Bits 31..22 and 21..12: real and imaginary part (two's complement, units of 1 / `SCALE`; the
/// rounding noise is 52 dB below the constellation, the range 3.2 leaves room for noisy
/// cells). Bits 11..0: noise variance relative to the unfaded channel (1 / |H|^2), 6 bits of
/// exponent and 6 of mantissa.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cell(u32);

/// Float bits (after `VAR_SHIFT`) of the smallest variance, 2^-32.
const VAR_BASE: i32 = (127 - 32) << 6;
const VAR_SHIFT: u32 = 17;

impl Cell {
    /// Units of the components per unit of the constellation.
    pub(crate) const SCALE: f32 = 160.0;
    /// Largest component, in units.
    pub(crate) const LIMIT: f32 = 511.0;

    /// A cell from its equalised value and channel state |H|^2.
    #[inline(always)]
    pub fn new(value: Complex32, csi: f32) -> Cell {
        let part = |v: f32| (v * Self::SCALE).round().clamp(-Self::LIMIT, Self::LIMIT) as i32;
        Cell::pack(part(value.re), part(value.im), 1.0 / csi.max(1e-6))
    }

    /// From components within `LIMIT` in units and a positive variance.
    #[inline(always)]
    pub(crate) fn pack(re: i32, im: i32, var: f32) -> Cell {
        let v = ((var.to_bits() as i32).wrapping_add(1 << (VAR_SHIFT - 1)) >> VAR_SHIFT) - VAR_BASE;
        Cell(((re as u32) << 22) | ((im as u32 & 0x3ff) << 12) | v.clamp(0, 0xfff) as u32)
    }

    /// Real and imaginary part in units.
    #[inline(always)]
    pub(crate) fn parts(self) -> (f32, f32) {
        ((self.0 as i32 >> 22) as f32, ((self.0 << 10) as i32 >> 22) as f32)
    }

    /// 1 / |H|^2.
    #[inline(always)]
    pub(crate) fn var(self) -> f32 {
        f32::from_bits((((self.0 & 0xfff) as i32 + VAR_BASE) << VAR_SHIFT) as u32)
    }

    /// The same value with another variance.
    #[inline(always)]
    pub(crate) fn with_var(self, var: f32) -> Cell {
        Cell((self.0 & !0xfff) | Cell::pack(0, 0, var).0)
    }

    /// The equalised value.
    #[inline(always)]
    pub fn value(self) -> Complex32 {
        let (re, im) = self.parts();
        Complex32::new(re, im) / Self::SCALE
    }

    /// Channel state information |H|^2.
    #[inline(always)]
    pub fn csi(self) -> f32 {
        1.0 / self.var()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs() {
        for (re, im, csi) in [(0.3, -1.2, 1.0), (-1.59, 1.59, 1e-5), (0.0, 0.7, 3e4), (-0.001, -0.5, 0.037)] {
            let c = Cell::new(Complex32::new(re, im), csi);
            assert!((c.value() - Complex32::new(re, im)).norm() < 0.006, "{c:?}");
            assert!((c.csi() / csi - 1.0).abs() < 0.01, "{} {csi}", c.csi());
            let d = c.with_var(c.var() * 2.0);
            assert!(d.value() == c.value() && (d.csi() * 2.0 / csi - 1.0).abs() < 0.02);
        }
        // out of range
        assert!(Cell::new(Complex32::new(9.0, -9.0), 0.0).value().re > 3.1);
        assert!(Cell::new(Complex32::new(9.0, -9.0), 0.0).value().im < -3.1);
    }
}
