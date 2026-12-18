//! Vector helpers.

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
