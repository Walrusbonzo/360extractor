"""Preview audio: ffmpeg decodes the source's audio to PCM, Qt plays it."""

from __future__ import annotations

import subprocess
import threading
import time

from PySide6.QtCore import QObject, QTimer
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices

from ..media import FFMPEG

RATE = 48000
BYTES_PER_SEC = RATE * 2 * 2


class AudioPlayer(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.muted = False
        self.sink: QAudioSink | None = None
        self.io = None
        self.proc: subprocess.Popen | None = None
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.timer = QTimer(self)
        self.timer.setInterval(10)
        self.timer.timeout.connect(self._pump)

    def start(self, path: str, t: float) -> None:
        self.stop()
        if self.muted:
            return
        fmt = QAudioFormat()
        fmt.setSampleRate(RATE)
        fmt.setChannelCount(2)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        dev = QMediaDevices.defaultAudioOutput()
        if dev.isNull():
            return
        self.sink = QAudioSink(dev, fmt, self)
        self.sink.setBufferSize(BYTES_PER_SEC // 8)
        self.io = self.sink.start()
        self.stop_evt = threading.Event()
        self.buf = bytearray()
        self.proc = subprocess.Popen(
            [FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-ss", f"{max(0.0, t):.6f}", "-i", path,
             "-map", "0:a:0", "-vn", "-f", "s16le", "-ac", "2", "-ar", str(RATE), "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        threading.Thread(target=self._read, args=(self.proc, self.stop_evt), daemon=True).start()
        self.timer.start()

    def _read(self, proc, stop_evt) -> None:
        while not stop_evt.is_set():
            with self.lock:
                full = len(self.buf) > BYTES_PER_SEC
            if full:
                time.sleep(0.02)
                continue
            chunk = proc.stdout.read(16384)
            if not chunk:
                break
            with self.lock:
                self.buf += chunk

    def _pump(self) -> None:
        if not self.sink or not self.io:
            return
        free = self.sink.bytesFree()
        if free <= 0:
            return
        with self.lock:
            n = min(free, len(self.buf)) & ~3
            data = bytes(self.buf[:n])
            del self.buf[:n]
        if data:
            self.io.write(data)

    def stop(self) -> None:
        self.timer.stop()
        self.stop_evt.set()
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc.stdout.close()
            self.proc = None
        if self.sink:
            if self.sink.state() != QAudio.State.StoppedState:
                self.sink.stop()
            self.sink.deleteLater()
            self.sink = None
            self.io = None

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            self.stop()
