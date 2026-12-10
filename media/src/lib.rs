//! ffmpeg plumbing: hardware detection, frame decoding to pipes, encoding, audio
//!
//! Video is always decoded into one *side-by-side* NV12 frame of size (2*S) x S,
//! lens 0 on the left and lens 1 on the right, where S is the per-lens size the
//! caller asks for (full resolution for export, smaller for interactive preview).
//!
//! Every command builder returns the full argv (`argv[0]` is the ffmpeg binary)
//! as `Vec<String>`; [`command`] turns one into a [`std::process::Command`].

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

mod decode;
mod encode;
mod reader;

pub use decode::*;
pub use encode::*;
pub use reader::*;

/// A `Command` for an argv built by this crate.
pub fn command(argv: &[String]) -> Command {
    let mut c = Command::new(&argv[0]);
    c.args(&argv[1..]);
    c
}

/// Lossy string form of a path, for argv building.
pub(crate) fn path_str(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// First `/dev/dri/renderD*` node (sorted), if any.
pub fn render_node() -> Option<String> {
    let mut nodes: Vec<String> = std::fs::read_dir("/dev/dri")
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("renderD"))
        .map(|n| format!("/dev/dri/{n}"))
        .collect();
    nodes.sort();
    nodes.into_iter().next()
}

/// Run a probe command: true if it exits 0 within `timeout` and prints no "rror" to stderr.
pub(crate) fn run_ok(argv: &[String], timeout: Duration) -> bool {
    let Ok(mut child) = command(argv).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn() else {
        return false;
    };
    let mut stderr = child.stderr.take().unwrap();
    let errs = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let err = errs.join().unwrap_or_default();
    status.is_some_and(|s| s.success()) && !err.windows(4).any(|w| w == b"rror")
}

/// Run to completion with output captured; error (with ffmpeg's stderr) on a non-zero exit.
pub(crate) fn run_checked(argv: &[String]) -> anyhow::Result<()> {
    let out = command(argv)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| anyhow::anyhow!("running {}: {e}", argv[0]))?;
    if !out.status.success() {
        anyhow::bail!("{} failed ({}): {}", argv[0], out.status, String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
