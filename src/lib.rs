//! DVB-T2 receiver (ETSI EN 302 755): complex baseband I/Q samples in, MPEG transport stream
//! out.
//!
//! Two stages:
//! - [`Demodulator`]: synchronisation, L1 signalling, channel estimation and equalisation.
//!   Takes samples at any rate (resampled internally to the T2 rate of the channel bandwidth)
//!   and produces the equalised cells of every T2 frame ([`FrameCells`]).
//! - [`PlpDecoder`]: one PLP of those frames through deinterleaving, demapping, LDPC and BCH
//!   decoding to transport stream packets.
//!
//! ```no_run
//! use dvbt2::{DemodConfig, Demodulator, FecConfig, PlpDecoder};
//! use dvbt2::io::{SampleFormat, StreamSource};
//!
//! # fn main() -> Result<(), dvbt2::Error> {
//! // 16 bit I/Q at 10 MS/s from stdin, 8 MHz channel at 570 MHz
//! let mut src = StreamSource::new(std::io::stdin(), SampleFormat::Cs16, 10e6, Some(570e6));
//! let mut demod = Demodulator::new(10e6, Some(570e6), DemodConfig::default())?;
//! let mut plp = PlpDecoder::new(FecConfig::default());
//! let mut ts = Vec::new();
//! demod.run(&mut src, &mut |frame| {
//!     ts.clear();
//!     plp.frame(&frame, &mut ts).ok();
//!     // ts: 188 byte packets of the first data PLP
//! })?;
//! # Ok(())
//! # }
//! ```
//!
//! [`Demodulator::run`] pulls samples from a [`io::SampleSource`] and calls back for every
//! frame; [`PushDemodulator`] takes samples pushed by the caller instead (a receive callback
//! of an SDR driver). [`Demodulator::stop_handle`] stops a running demodulator from another
//! thread.
//!
//! Diagnostics go through the [`log`] crate: acquisition and configuration changes at `info`,
//! per frame details at `debug`, LDPC diagnostics (slow) at `trace` (target `dvbt2::ldpc`).
//!
//! Threads: the demodulator runs a second pipeline stage (channel estimation) on its own
//! thread; both stages and the PLP decoder parallelise with rayon, in the global pool or in
//! the pool given in [`DemodConfig::thread_pool`] / [`FecConfig::thread_pool`].
//!
//! Modules not shown in the documentation are internal and may change without notice.

#![warn(missing_docs)]
// indexed loops read closer to the standard in the DSP code
#![allow(clippy::needless_range_loop)]

pub mod bbframe;
pub mod demod;
pub mod error;
pub mod fec;
pub mod io;
pub mod l1;
pub mod params;

mod bch;
mod cell;
mod push;
mod chanest;
mod demap8;
mod freq_deint;
mod pilots;
mod prefetch;
mod simd;
mod urgent;
mod tables;

// internal building blocks, public for the examples and benchmarks only
#[doc(hidden)]
pub mod demap;
#[doc(hidden)]
pub mod dsp;
#[doc(hidden)]
pub mod fft;
#[doc(hidden)]
pub mod ldpc;
#[doc(hidden)]
pub mod ldpc8;
#[doc(hidden)]
pub mod ldpc_qc;
#[doc(hidden)]
pub mod p1;
#[doc(hidden)]
pub mod plp;
#[doc(hidden)]
pub mod testsignal;

#[cfg(test)]
mod robustness;

pub use cell::Cell;
pub use demod::{DemodConfig, DemodStats, Demodulator, FrameCells, Profile, StopHandle};
pub use error::Error;
pub use fec::{FecConfig, FecStats, PlpDecoder};
pub use params::{t2_sample_rate, Effort, T2_SAMPLE_RATE};
pub use push::PushDemodulator;
/// The thread pool type of [`DemodConfig::thread_pool`] and [`FecConfig::thread_pool`].
pub use rayon;
