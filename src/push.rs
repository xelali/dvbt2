//! Push interface: the caller hands samples in as they arrive (an SDR driver's receive
//! callback) and collects the frames, instead of the demodulator pulling from a source.

use num_complex::Complex32;
use std::io;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::demod::{DemodStats, Demodulator, FrameCells, StopHandle};
use crate::error::Error;
use crate::io::SampleSource;

/// Sample chunks queued for the demodulator before [`PushDemodulator::push`] blocks.
const QUEUE_CHUNKS: usize = 64;

/// A [`Demodulator`] on its own thread, fed with pushed samples.
///
/// ```no_run
/// # use dvbt2::{DemodConfig, Demodulator, FecConfig, PlpDecoder, PushDemodulator};
/// # use num_complex::Complex32;
/// # fn receive() -> Option<Vec<Complex32>> { None }
/// # fn main() -> Result<(), dvbt2::Error> {
/// let mut demod = PushDemodulator::new(Demodulator::new(10e6, None, DemodConfig::default())?)?;
/// let mut plp = PlpDecoder::new(FecConfig::default());
/// let mut ts = Vec::new();
/// while let Some(samples) = receive() {
///     demod.push(samples)?;
///     for frame in demod.frames() {
///         plp.frame(&frame, &mut ts).ok();
///     }
/// }
/// let (rest, _stats) = demod.finish()?;
/// for frame in rest {
///     plp.frame(&frame, &mut ts).ok();
/// }
/// # Ok(())
/// # }
/// ```
///
/// Frames come out with a latency of one to two T2 frames plus the processing time, so they
/// arrive between pushes; collect them regularly ([`frames`](Self::frames)), they queue
/// without limit. Samples must be contiguous: a gap in the input (dropped buffers) is
/// detected and demodulated around, at the cost of the symbols it hits.
///
/// The cells are not bit identical to [`Demodulator::run`] over the same samples: the front
/// end applies its frequency and clock corrections from where the input has been read, which
/// depends on the sizes of the pieces. The decoded stream is the same unless the signal is at
/// the threshold.
pub struct PushDemodulator {
    input: Option<SyncSender<Vec<Complex32>>>,
    frames: Receiver<FrameCells>,
    stop: StopHandle,
    worker: Option<JoinHandle<(Result<(), Error>, DemodStats)>>,
}

impl PushDemodulator {
    /// Starts `demod` on a new thread.
    pub fn new(mut demod: Demodulator) -> Result<PushDemodulator, Error> {
        let (input, rx) = mpsc::sync_channel(QUEUE_CHUNKS);
        let (ftx, frames) = mpsc::channel();
        let stop = demod.stop_handle();
        let (fs, rf) = demod.input_rate();
        let mut src = ChannelSource { rx, fs, rf, chunk: Vec::new(), pos: 0, stop: stop.clone() };
        let worker = std::thread::Builder::new().name("dvbt2-demod".into()).spawn(move || {
            let r = demod.run(&mut src, &mut |f| {
                let _ = ftx.send(f);
            });
            (r, demod.stats().clone())
        })?;
        Ok(PushDemodulator { input: Some(input), frames, stop, worker: Some(worker) })
    }

    /// Queues samples, waiting while the demodulator is behind by more than a few chunks.
    /// An error means the demodulator has stopped (its error, or none after
    /// [`StopHandle::stop`]: `Ok` is then returned and the samples are dropped).
    pub fn push(&mut self, samples: Vec<Complex32>) -> Result<(), Error> {
        if samples.is_empty() {
            return Ok(());
        }
        let Some(input) = &self.input else { return Ok(()) };
        if input.send(samples).is_err() {
            return self.stopped();
        }
        Ok(())
    }

    /// Queues samples without waiting (for a receive callback that must not block). Returns
    /// false when the queue is full and the samples were dropped, which the demodulator handles
    /// as lost samples.
    pub fn try_push(&mut self, samples: Vec<Complex32>) -> Result<bool, Error> {
        if samples.is_empty() {
            return Ok(true);
        }
        let Some(input) = &self.input else { return Ok(false) };
        match input.try_send(samples) {
            Ok(()) => Ok(true),
            Err(TrySendError::Full(_)) => Ok(false),
            Err(TrySendError::Disconnected(_)) => self.stopped().map(|_| false),
        }
    }

    /// The frames demodulated so far.
    pub fn frames(&self) -> impl Iterator<Item = FrameCells> + '_ {
        self.frames.try_iter()
    }

    /// The next frame, waiting up to `timeout` for it.
    pub fn next_frame(&self, timeout: Duration) -> Option<FrameCells> {
        self.frames.recv_timeout(timeout).ok()
    }

    /// A handle that stops the demodulator.
    pub fn stop_handle(&self) -> StopHandle {
        self.stop.clone()
    }

    /// Ends the input: the queued samples are demodulated, and the remaining frames returned
    /// with the final statistics.
    pub fn finish(mut self) -> Result<(Vec<FrameCells>, DemodStats), Error> {
        self.input = None;
        let (res, stats) = self.join();
        res?;
        Ok((self.frames.try_iter().collect(), stats))
    }

    /// The input was disconnected: the demodulator ended, with its error if any.
    fn stopped(&mut self) -> Result<(), Error> {
        self.input = None;
        self.join().0
    }

    fn join(&mut self) -> (Result<(), Error>, DemodStats) {
        match self.worker.take().map(|w| w.join()) {
            Some(Ok(r)) => r,
            Some(Err(_)) => (Err(Error::Internal("demodulator thread".into())), DemodStats::default()),
            None => (Ok(()), DemodStats::default()),
        }
    }
}

impl Drop for PushDemodulator {
    fn drop(&mut self) {
        self.stop.stop();
        self.input = None;
        let _ = self.join();
    }
}

/// The demodulator's end of the sample queue.
struct ChannelSource {
    rx: Receiver<Vec<Complex32>>,
    fs: f64,
    rf: Option<f64>,
    chunk: Vec<Complex32>,
    pos: usize,
    stop: StopHandle,
}

impl SampleSource for ChannelSource {
    fn read(&mut self, out: &mut Vec<Complex32>, max: usize) -> io::Result<usize> {
        while self.pos >= self.chunk.len() {
            match self.rx.recv_timeout(Duration::from_millis(100)) {
                Ok(c) => {
                    self.chunk = c;
                    self.pos = 0;
                }
                Err(RecvTimeoutError::Timeout) if !self.stop.is_stopped() => {}
                Err(_) => return Ok(0),
            }
        }
        let n = max.min(self.chunk.len() - self.pos);
        out.extend_from_slice(&self.chunk[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn sample_rate(&self) -> f64 {
        self.fs
    }

    fn frequency(&self) -> Option<f64> {
        self.rf
    }
}
