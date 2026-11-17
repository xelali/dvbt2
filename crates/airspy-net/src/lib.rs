//! Client for `tools/airspy_tcp`: interleaved int16 I/Q samples (cs16) over TCP, and the
//! tuning commands the server accepts while it streams.
//!
//! The server sends one text line on connect,
//! `AIRSPY cs16 rate=<Hz> freq=<Hz>`, then samples until the client disconnects. Commands are
//! text lines in the other direction: `f <Hz>`, `g <gain>`, `b 0|1`.

use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Stream parameters announced by the server.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    pub format: String,
    pub sample_rate: f64,
    pub frequency: f64,
}

impl Header {
    pub fn parse(line: &str) -> Option<Header> {
        let mut it = line.split_whitespace();
        if it.next()? != "AIRSPY" {
            return None;
        }
        let format = it.next()?.to_string();
        let (mut rate, mut freq) = (None, None);
        for kv in it {
            match kv.split_once('=') {
                Some(("rate", v)) => rate = v.parse().ok(),
                Some(("freq", v)) => freq = v.parse().ok(),
                _ => {}
            }
        }
        Some(Header { format, sample_rate: rate?, frequency: freq? })
    }
}

/// Airspy gain setting (as libairspy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gain {
    /// Linearity preset 0..=21.
    Linearity(u8),
    /// Sensitivity preset 0..=21.
    Sensitivity(u8),
    /// LNA, mixer and VGA gain 0..=15 each.
    Manual { lna: u8, mixer: u8, vga: u8 },
    /// LNA and mixer AGC.
    Agc,
}

impl Gain {
    fn command(self) -> String {
        match self {
            Gain::Linearity(g) => format!("g l{}", g.min(21)),
            Gain::Sensitivity(g) => format!("g s{}", g.min(21)),
            Gain::Manual { lna, mixer, vga } => format!("g m{},{},{}", lna.min(15), mixer.min(15), vga.min(15)),
            Gain::Agc => "g agc".into(),
        }
    }
}

/// Sends tuning commands on the connection (cloneable, usable from any thread).
#[derive(Clone)]
pub struct Control {
    stream: Arc<Mutex<TcpStream>>,
}

impl Control {
    fn send(&self, cmd: &str) -> io::Result<()> {
        let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        s.write_all(format!("{cmd}\n").as_bytes())
    }

    pub fn set_frequency(&self, hz: f64) -> io::Result<()> {
        self.send(&format!("f {hz:.0}"))
    }

    pub fn set_gain(&self, g: Gain) -> io::Result<()> {
        self.send(&g.command())
    }

    pub fn set_bias_tee(&self, on: bool) -> io::Result<()> {
        self.send(&format!("b {}", on as u8))
    }
}

/// An open connection: the sample byte stream (after the header) and its control.
pub struct Connection {
    pub header: Header,
    pub samples: TcpStream,
    pub control: Control,
}

/// Connects to an `airspy_tcp` server (`host:port`).
pub fn connect(addr: &str) -> io::Result<Connection> {
    let a = addr
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("{addr}: no address")))?;
    let mut s = TcpStream::connect_timeout(&a, Duration::from_secs(5))?;
    s.set_nodelay(true).ok();
    // header line, read byte by byte so that no sample bytes are consumed
    let mut line = Vec::new();
    let mut b = [0u8];
    while line.len() < 256 {
        s.read_exact(&mut b)?;
        if b[0] == b'\n' {
            break;
        }
        line.push(b[0]);
    }
    let text = String::from_utf8_lossy(&line);
    let header = Header::parse(&text)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("not an airspy_tcp server: {text:?}")))?;
    if header.format != "cs16" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsupported sample format {}", header.format)));
    }
    let control = Control { stream: Arc::new(Mutex::new(s.try_clone()?)) };
    Ok(Connection { header, samples: s, control })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header() {
        let h = Header::parse("AIRSPY cs16 rate=10000000 freq=570000000").unwrap();
        assert_eq!(h, Header { format: "cs16".into(), sample_rate: 10e6, frequency: 570e6 });
        assert!(Header::parse("RTL0 x").is_none());
        assert_eq!(Gain::Manual { lna: 20, mixer: 3, vga: 9 }.command(), "g m15,3,9");
    }
}
