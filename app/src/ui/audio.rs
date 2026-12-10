//! Preview audio: ffmpeg decodes the source's audio to PCM, cpal plays it.

use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

struct Running {
    _stream: cpal::Stream,
    proc: Child,
    stop: Arc<AtomicBool>,
}

#[derive(Default)]
pub struct AudioPlayer {
    pub muted: bool,
    running: Option<Running>,
}

impl AudioPlayer {
    /// Play the file's first audio track from `t` seconds. Failures are silent:
    /// preview audio is a convenience, never a reason to stop playback.
    pub fn start(&mut self, path: &Path, t: f64) {
        self.stop();
        if self.muted {
            return;
        }
        if let Err(e) = self.try_start(path, t) {
            eprintln!("ext360: no preview audio ({e})");
        }
    }

    fn try_start(&mut self, path: &Path, t: f64) -> anyhow::Result<()> {
        let host = cpal::default_host();
        let dev = host.default_output_device().ok_or_else(|| anyhow::anyhow!("no audio output device"))?;
        let def = dev.default_output_config()?;
        let rate = def.sample_rate().0;
        let channels = def.channels().max(1);
        let config = cpal::StreamConfig { channels, sample_rate: cpal::SampleRate(rate), buffer_size: cpal::BufferSize::Default };

        let mut proc = Command::new("ffmpeg")
            .args(["-hide_banner", "-nostdin", "-v", "error", "-ss", &format!("{:.6}", t.max(0.0)), "-i"])
            .arg(path)
            .args(["-map", "0:a:0", "-vn", "-f", "f32le", "-ac", &channels.to_string(), "-ar", &rate.to_string(), "pipe:1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut out = proc.stdout.take().unwrap();
        let buf: Arc<Mutex<VecDeque<f32>>> = Arc::default();
        let stop = Arc::new(AtomicBool::new(false));
        let max = (rate * channels as u32) as usize; // about one second ahead
        {
            let buf = buf.clone();
            let stop = stop.clone();
            thread::spawn(move || {
                let mut chunk = vec![0u8; 16384];
                let mut carry = Vec::new();
                while !stop.load(Ordering::Relaxed) {
                    if buf.lock().unwrap().len() > max {
                        thread::sleep(Duration::from_millis(20));
                        continue;
                    }
                    let n = match out.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    carry.extend_from_slice(&chunk[..n]);
                    let whole = carry.len() / 4 * 4;
                    let mut b = buf.lock().unwrap();
                    b.extend(carry[..whole].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
                    carry.drain(..whole);
                }
            });
        }
        let stream = dev.build_output_stream(
            &config,
            move |data: &mut [f32], _| {
                let mut b = buf.lock().unwrap();
                for s in data.iter_mut() {
                    *s = b.pop_front().unwrap_or(0.0);
                }
            },
            |e| eprintln!("ext360: audio stream error: {e}"),
            None,
        )?;
        stream.play()?;
        self.running = Some(Running { _stream: stream, proc, stop });
        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some(mut r) = self.running.take() {
            r.stop.store(true, Ordering::Relaxed);
            let _ = r.proc.kill();
            let _ = r.proc.wait();
        }
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if muted {
            self.stop();
        }
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}
