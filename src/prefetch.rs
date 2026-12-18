//! Software prefetch for loops that update per carrier tables in the pseudo-random order the
//! interleavers leave the cells in. On the in-order cores of small ARM systems (Cortex-A53: a
//! cache miss stalls everything behind it, and the second level cache is a few hundred
//! kilobytes) announcing the accesses a few iterations ahead lets the misses overlap. A hint
//! only: no effect on the results, and nothing on other architectures, whose out-of-order
//! cores overlap the misses themselves.

/// Announces a write to `slice[index]` (nothing when out of range).
#[inline(always)]
pub(crate) fn write<T>(slice: &[T], index: usize) {
    #[cfg(target_arch = "aarch64")]
    if index < slice.len() {
        // SAFETY: the address is within the slice; prfm does not fault and changes no state
        unsafe {
            std::arch::asm!("prfm pstl1keep, [{p}]", p = in(reg) slice.as_ptr().add(index), options(nostack, preserves_flags, readonly));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (slice, index);
}

/// Announces a read of `slice[index]` (nothing when out of range).
#[inline(always)]
pub(crate) fn read<T>(slice: &[T], index: usize) {
    #[cfg(target_arch = "aarch64")]
    if index < slice.len() {
        // SAFETY: as in `write`
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) slice.as_ptr().add(index), options(nostack, preserves_flags, readonly));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (slice, index);
}
