//! Background decoding of NV12 side-by-side frames from an ffmpeg pipe.

use std::io::Read;
use std::os::fd::AsRawFd;
use std::process::{Child, ChildStdout, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use ext360_core::insv::InsvInfo;

use crate::{command, decode_command, HwAccel};

const F_SETPIPE_SZ: i32 = 1031;

extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

/// One decoded side-by-side frame.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Source frame number.
    pub index: u64,
    pub lens_px: u32,
    /// NV12, (2*lens_px) x lens_px.
    pub data: Vec<u8>,
}

/// [`FrameReader::get`] timed out before a frame (or end of stream) arrived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeout;

impl std::fmt::Display for Timeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("timed out waiting for a decoded frame")
    }
}

impl std::error::Error for Timeout {}

/// Decodes frames from `start_index` on a background thread into a small bounded queue.
///
/// End of stream is signalled by [`get`](Self::get) returning `Ok(None)` (the
/// channel is closed); after that [`error`](Self::error) holds ffmpeg's last
/// stderr line if it failed.
pub struct FrameReader {
    rx: Option<Receiver<Frame>>,
    error: Arc<Mutex<String>>,
    stop: Arc<AtomicBool>,
    proc: Arc<Mutex<Child>>,
    thread: Option<JoinHandle<()>>,
}

impl FrameReader {
    /// Start decoding, buffering up to `queue_size` frames.
    pub fn new(
        info: &InsvInfo,
        start_index: u64,
        lens_px: u32,
        hw: HwAccel,
        frames: Option<u64>,
        queue_size: usize,
        accurate: bool,
    ) -> std::io::Result<Self> {
        let frame_bytes = 2 * lens_px as usize * lens_px as usize * 3 / 2;
        let start = info.frame_to_time(start_index);
        // Seek half a frame early so rounding never skips the requested frame.
        let seek = if start_index > 0 { (start - 0.5 * info.frame_duration()).max(0.0) } else { 0.0 };
        let cmd = decode_command(info, seek, lens_px, hw, frames, accurate);
        let mut child = command(&cmd).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
        let stdout = child.stdout.take().expect("piped stdout");
        let mut stderr = child.stderr.take().expect("piped stderr");
        // Bigger pipe: one preview frame is ~1-20 MB. Failure (e.g. a limit) is harmless.
        unsafe {
            fcntl(stdout.as_raw_fd(), F_SETPIPE_SZ, 1i32 << 20);
        }
        // Drain stderr concurrently so a chatty ffmpeg can never block on a full pipe.
        let stderr_thread = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr.read_to_end(&mut buf);
            buf
        });
        let (tx, rx) = sync_channel(queue_size.max(1));
        let error = Arc::new(Mutex::new(String::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let proc = Arc::new(Mutex::new(child));
        let worker = Worker {
            out: stdout,
            tx,
            idx: start_index,
            lens_px,
            frame_bytes,
            stop: stop.clone(),
            proc: proc.clone(),
            error: error.clone(),
            stderr_thread,
        };
        let thread = std::thread::Builder::new().name("ext360-decode".into()).spawn(move || worker.run())?;
        Ok(FrameReader {
            rx: Some(rx),
            error,
            stop,
            proc,
            thread: Some(thread),
        })
    }

    /// Next frame, or `Ok(None)` at end of stream. `timeout: None` waits forever.
    pub fn get(&self, timeout: Option<Duration>) -> Result<Option<Frame>, Timeout> {
        let Some(rx) = &self.rx else { return Ok(None) };
        match timeout {
            None => Ok(rx.recv().ok()),
            Some(t) => match rx.recv_timeout(t) {
                Ok(f) => Ok(Some(f)),
                Err(RecvTimeoutError::Disconnected) => Ok(None),
                Err(RecvTimeoutError::Timeout) => Err(Timeout),
            },
        }
    }

    /// Last line of ffmpeg's stderr if it exited with an error (set before end of stream).
    pub fn error(&self) -> String {
        self.error.lock().unwrap().clone()
    }

    /// Stop decoding: kill ffmpeg and join the reader thread. Idempotent.
    pub fn close(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        {
            let mut p = self.proc.lock().unwrap();
            let _ = p.kill();
            let _ = p.wait();
        }
        // Dropping the receiver unblocks a reader stuck on a full queue.
        self.rx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for FrameReader {
    fn drop(&mut self) {
        self.close();
    }
}

struct Worker {
    out: ChildStdout,
    tx: SyncSender<Frame>,
    idx: u64,
    lens_px: u32,
    frame_bytes: usize,
    stop: Arc<AtomicBool>,
    proc: Arc<Mutex<Child>>,
    error: Arc<Mutex<String>>,
    stderr_thread: JoinHandle<Vec<u8>>,
}

impl Worker {
    fn run(mut self) {
        while !self.stop.load(Ordering::SeqCst) {
            let mut buf = vec![0u8; self.frame_bytes];
            if read_full(&mut self.out, &mut buf) < self.frame_bytes {
                break;
            }
            let frame = Frame { index: self.idx, lens_px: self.lens_px, data: buf };
            if self.tx.send(frame).is_err() {
                break; // receiver gone: closed
            }
            self.idx += 1;
        }
        drop(self.out);
        if !self.stop.load(Ordering::SeqCst) {
            let err = self.stderr_thread.join().unwrap_or_default();
            let status = self.proc.lock().unwrap().wait();
            let err = String::from_utf8_lossy(&err);
            let err = err.trim();
            if status.is_ok_and(|s| !s.success()) && !err.is_empty() {
                *self.error.lock().unwrap() = err.lines().last().unwrap_or("").to_string();
            }
        }
        // Dropping `tx` closes the channel: the end-of-stream marker.
    }
}

/// Read until `buf` is full or EOF/error; returns the bytes read.
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> usize {
    let mut got = 0;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    got
}
