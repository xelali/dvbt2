//! Jobs that go before the other work of the thread pool.
//!
//! The demodulator waits for the front end jobs of a frame while the pool decodes the frame
//! before. A thread of the pool takes new jobs only when all work split off from the running
//! ones is done: a whole frame of FEC blocks. So the loops over blocks and symbols look here
//! before every item. (One queue for the process: with several thread pools, a thread may run a
//! job of another one.)

use std::collections::VecDeque;
use std::sync::Mutex;

type Job = Box<dyn FnOnce() + Send>;

static QUEUE: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());

/// Has the thread pool run `job` (which must not panic) soon.
pub(crate) fn spawn(job: impl FnOnce() + Send + 'static) {
    QUEUE.lock().unwrap().push_back(Box::new(job));
    // one look at the queue for every job: none is left behind
    rayon::spawn_fifo(|| {
        run_one();
    });
}

/// Runs the jobs waiting.
pub(crate) fn run_all() {
    while run_one() {}
}

fn run_one() -> bool {
    let job = QUEUE.lock().unwrap().pop_front();
    job.map(|j| j()).is_some()
}

/// Runs `f` on a thread of the pool, soon, and waits for it. The parallel loops of `f` then
/// compete with the others in the pool; those of a thread outside come after them.
pub(crate) fn install<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    if rayon::current_thread_index().is_some() {
        return f();
    }
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    spawn(move || {
        let _ = tx.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)));
    });
    match rx.recv() {
        Ok(Ok(r)) => r,
        Ok(Err(panic)) => std::panic::resume_unwind(panic),
        Err(_) => unreachable!("the job always sends its result"),
    }
}
