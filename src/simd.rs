//! 16 lanes of 8 bit integers and four floats: NEON on aarch64, arrays elsewhere, with the
//! same results (of the floats, but for the rounding).

#[cfg(target_arch = "aarch64")]
mod imp {
    use std::arch::aarch64::*;

    /// 16 signed bytes.
    #[derive(Clone, Copy)]
    pub struct I8x16(int8x16_t);

    // SAFETY (all): NEON is part of the aarch64 baseline; `load` and `store` check the length
    impl I8x16 {
        #[inline(always)]
        pub fn splat(v: i8) -> Self {
            unsafe { I8x16(vdupq_n_s8(v)) }
        }
        #[inline(always)]
        pub unsafe fn load(p: *const i8) -> Self {
            unsafe { I8x16(vld1q_s8(p)) }
        }
        #[inline(always)]
        pub unsafe fn store(self, p: *mut i8) {
            unsafe { vst1q_s8(p, self.0) }
        }
        #[inline(always)]
        pub fn adds(self, o: Self) -> Self {
            unsafe { I8x16(vqaddq_s8(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn subs(self, o: Self) -> Self {
            unsafe { I8x16(vqsubq_s8(self.0, o.0)) }
        }
        /// Difference of the lanes as unsigned integers, 0 at least.
        #[inline(always)]
        pub fn subs_unsigned(self, o: Self) -> Self {
            unsafe { I8x16(vreinterpretq_s8_u8(vqsubq_u8(vreinterpretq_u8_s8(self.0), vreinterpretq_u8_s8(o.0)))) }
        }
        /// Saturating absolute value (|-128| = 127).
        #[inline(always)]
        pub fn abs(self) -> Self {
            unsafe { I8x16(vqabsq_s8(self.0)) }
        }
        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            unsafe { I8x16(vminq_s8(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            unsafe { I8x16(vmaxq_s8(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn xor(self, o: Self) -> Self {
            unsafe { I8x16(veorq_s8(self.0, o.0)) }
        }
        /// `a` in the lanes where self == o, else `b`.
        #[inline(always)]
        pub fn select_eq(self, o: Self, a: Self, b: Self) -> Self {
            unsafe { I8x16(vbslq_s8(vceqq_s8(self.0, o.0), a.0, b.0)) }
        }
        /// Negated in the lanes where `s` is negative.
        #[inline(always)]
        pub fn neg_where(self, s: Self) -> Self {
            unsafe {
                let m = vshrq_n_s8::<7>(s.0);
                I8x16(vsubq_s8(veorq_s8(self.0, m), m))
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod imp {
    /// 16 signed bytes.
    #[derive(Clone, Copy)]
    pub struct I8x16([i8; 16]);

    impl I8x16 {
        #[inline(always)]
        fn zip(self, o: Self, f: impl Fn(i8, i8) -> i8) -> Self {
            let mut r = [0i8; 16];
            for i in 0..16 {
                r[i] = f(self.0[i], o.0[i]);
            }
            I8x16(r)
        }
        #[inline(always)]
        pub fn splat(v: i8) -> Self {
            I8x16([v; 16])
        }
        #[inline(always)]
        pub unsafe fn load(p: *const i8) -> Self {
            unsafe { I8x16(p.cast::<[i8; 16]>().read_unaligned()) }
        }
        #[inline(always)]
        pub unsafe fn store(self, p: *mut i8) {
            unsafe { p.cast::<[i8; 16]>().write_unaligned(self.0) }
        }
        #[inline(always)]
        pub fn adds(self, o: Self) -> Self {
            self.zip(o, i8::saturating_add)
        }
        #[inline(always)]
        pub fn subs(self, o: Self) -> Self {
            self.zip(o, i8::saturating_sub)
        }
        /// Difference of the lanes as unsigned integers, 0 at least.
        #[inline(always)]
        pub fn subs_unsigned(self, o: Self) -> Self {
            self.zip(o, |a, b| (a as u8).saturating_sub(b as u8) as i8)
        }
        /// Saturating absolute value (|-128| = 127).
        #[inline(always)]
        pub fn abs(self) -> Self {
            self.zip(self, |a, _| a.max(0i8.saturating_sub(a)))
        }
        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            self.zip(o, i8::min)
        }
        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            self.zip(o, i8::max)
        }
        #[inline(always)]
        pub fn xor(self, o: Self) -> Self {
            self.zip(o, |a, b| a ^ b)
        }
        /// `a` in the lanes where self == o, else `b`.
        #[inline(always)]
        pub fn select_eq(self, o: Self, a: Self, b: Self) -> Self {
            let mut r = [0i8; 16];
            for i in 0..16 {
                r[i] = if self.0[i] == o.0[i] { a.0[i] } else { b.0[i] };
            }
            I8x16(r)
        }
        /// Negated in the lanes where `s` is negative.
        #[inline(always)]
        pub fn neg_where(self, s: Self) -> Self {
            self.zip(s, |a, s| (a ^ (s >> 7)).wrapping_sub(s >> 7))
        }
    }
}

pub use imp::I8x16;

/// x = k / x (to about 16 bits).
#[inline(always)]
pub fn recip(x: &mut [f32], k: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let (quads, tail) = x.as_chunks_mut::<4>();
        for q in quads {
            // SAFETY: NEON is part of the baseline; q holds four floats. One Newton step.
            unsafe {
                let v = vld1q_f32(q.as_ptr());
                let e = vrecpeq_f32(v);
                vst1q_f32(q.as_mut_ptr(), vmulq_f32(vmulq_n_f32(e, k), vrecpsq_f32(v, e)));
            }
        }
        tail.iter_mut().for_each(|v| *v = k / *v);
    }
    #[cfg(not(target_arch = "aarch64"))]
    x.iter_mut().for_each(|v| *v = k / *v);
}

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
