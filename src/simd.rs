//! Vector helpers: NEON on aarch64, arrays elsewhere.

/// Four floats.
#[derive(Clone, Copy)]
pub struct F32x4(#[cfg(target_arch = "aarch64")] std::arch::aarch64::float32x4_t, #[cfg(not(target_arch = "aarch64"))] [f32; 4]);

#[cfg(target_arch = "aarch64")]
// SAFETY (all): NEON is part of the baseline; the references hold the floats accessed
impl F32x4 {
    #[inline(always)]
    pub fn splat(v: f32) -> F32x4 {
        unsafe { F32x4(std::arch::aarch64::vdupq_n_f32(v)) }
    }
    #[inline(always)]
    pub fn add(self, o: F32x4) -> F32x4 {
        unsafe { F32x4(std::arch::aarch64::vaddq_f32(self.0, o.0)) }
    }
    #[inline(always)]
    pub fn sub(self, o: F32x4) -> F32x4 {
        unsafe { F32x4(std::arch::aarch64::vsubq_f32(self.0, o.0)) }
    }
    #[inline(always)]
    pub fn mul(self, o: F32x4) -> F32x4 {
        unsafe { F32x4(std::arch::aarch64::vmulq_f32(self.0, o.0)) }
    }
    /// self + a b
    #[inline(always)]
    pub fn add_mul(self, a: F32x4, b: F32x4) -> F32x4 {
        unsafe { F32x4(std::arch::aarch64::vfmaq_f32(self.0, a.0, b.0)) }
    }
    /// self - a b
    #[inline(always)]
    pub fn sub_mul(self, a: F32x4, b: F32x4) -> F32x4 {
        unsafe { F32x4(std::arch::aarch64::vfmsq_f32(self.0, a.0, b.0)) }
    }
    /// Even and odd elements of eight floats (real and imaginary parts of complex numbers).
    #[inline(always)]
    pub fn load2(x: &[[f32; 2]; 4]) -> (F32x4, F32x4) {
        unsafe {
            let v = std::arch::aarch64::vld2q_f32(x.as_ptr().cast());
            (F32x4(v.0), F32x4(v.1))
        }
    }
    /// Inverse of `load2`.
    #[inline(always)]
    pub fn store2(re: F32x4, im: F32x4, x: &mut [[f32; 2]; 4]) {
        unsafe { std::arch::aarch64::vst2q_f32(x.as_mut_ptr().cast(), std::arch::aarch64::float32x4x2_t(re.0, im.0)) }
    }
    /// Rows to columns.
    #[inline(always)]
    pub fn transpose(m: [F32x4; 4]) -> [F32x4; 4] {
        use std::arch::aarch64::*;
        unsafe {
            let [a, b, c, d] = m.map(|r| r.0);
            let pair = |a, b| (vreinterpretq_f64_f32(vzip1q_f32(a, b)), vreinterpretq_f64_f32(vzip2q_f32(a, b)));
            let ((ab0, ab1), (cd0, cd1)) = (pair(a, b), pair(c, d));
            [vzip1q_f64(ab0, cd0), vzip2q_f64(ab0, cd0), vzip1q_f64(ab1, cd1), vzip2q_f64(ab1, cd1)].map(|v| F32x4(vreinterpretq_f32_f64(v)))
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
impl F32x4 {
    #[inline(always)]
    fn zip(self, o: F32x4, f: impl Fn(f32, f32) -> f32) -> F32x4 {
        F32x4(std::array::from_fn(|i| f(self.0[i], o.0[i])))
    }
    #[inline(always)]
    pub fn splat(v: f32) -> F32x4 {
        F32x4([v; 4])
    }
    #[inline(always)]
    pub fn add(self, o: F32x4) -> F32x4 {
        self.zip(o, |a, b| a + b)
    }
    #[inline(always)]
    pub fn sub(self, o: F32x4) -> F32x4 {
        self.zip(o, |a, b| a - b)
    }
    #[inline(always)]
    pub fn mul(self, o: F32x4) -> F32x4 {
        self.zip(o, |a, b| a * b)
    }
    /// self + a b
    #[inline(always)]
    pub fn add_mul(self, a: F32x4, b: F32x4) -> F32x4 {
        self.add(a.mul(b))
    }
    /// self - a b
    #[inline(always)]
    pub fn sub_mul(self, a: F32x4, b: F32x4) -> F32x4 {
        self.sub(a.mul(b))
    }
    /// Even and odd elements of eight floats (real and imaginary parts of complex numbers).
    #[inline(always)]
    pub fn load2(x: &[[f32; 2]; 4]) -> (F32x4, F32x4) {
        (F32x4(x.map(|v| v[0])), F32x4(x.map(|v| v[1])))
    }
    /// Inverse of `load2`.
    #[inline(always)]
    pub fn store2(re: F32x4, im: F32x4, x: &mut [[f32; 2]; 4]) {
        *x = std::array::from_fn(|i| [re.0[i], im.0[i]]);
    }
    /// Rows to columns.
    #[inline(always)]
    pub fn transpose(m: [F32x4; 4]) -> [F32x4; 4] {
        std::array::from_fn(|c| F32x4(std::array::from_fn(|r| m[r].0[c])))
    }
}

/// Complex numbers as pairs of floats.
#[inline(always)]
pub fn pairs(x: &[num_complex::Complex32]) -> &[[f32; 2]] {
    // SAFETY: Complex32 is repr(C) with two f32
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
}

/// Complex numbers as pairs of floats.
#[inline(always)]
pub fn pairs_mut(x: &mut [num_complex::Complex32]) -> &mut [[f32; 2]] {
    // SAFETY: Complex32 is repr(C) with two f32
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), x.len()) }
}
