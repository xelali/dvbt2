//! Errors of the receiver.

use std::fmt;
use std::io;

/// Errors returned by the demodulator and the PLP decoder.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The sample source failed.
    Io(io::Error),
    /// A parameter is out of range (sample rate, bandwidth, ...).
    InvalidArgument(String),
    /// A processing stage failed unexpectedly (a bug). The demodulator stops; a new one can be
    /// started on the same input. The PLP decoder recovers with the next frame.
    Internal(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "input: {e}"),
            Error::InvalidArgument(s) => write!(f, "invalid argument: {s}"),
            Error::Internal(s) => write!(f, "internal error: {s}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

/// Message of a caught panic.
pub(crate) fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic".to_string()
    }
}
