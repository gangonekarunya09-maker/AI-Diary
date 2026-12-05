"""Microphone recording to a 16 kHz mono WAV file.

The recorder is deliberately framework-free: the UI polls ``level`` and
``elapsed`` on a timer instead of receiving Qt signals from the audio thread.
"""

from __future__ import annotations

import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config import Settings

try:  # PortAudio may be missing on a bare machine.
    import sounddevice as _sd
except Exception:  # pragma: no cover - environment dependent
    _sd = None


class RecorderError(RuntimeError):
    pass


class Recorder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._stream = None
        self._chunks: list[np.ndarray] = []
        self._level = 0.0
        self._started_at: float | None = None
        self._paused = False
        self._paused_total = 0.0
        self._paused_at: float | None = None
        self._target: Path | None = None

    @property
    def available(self) -> bool:
        return _sd is not None

    @property
    def error(self) -> str | None:
        if _sd is None:
            return (
                "sounddevice/PortAudio is not available. Install the requirements "
                "and check that a microphone is connected."
            )
        return None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._stream is not None

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def level(self) -> float:
        with self._lock:
            return self._level

    @property
    def elapsed(self) -> float:
        with self._lock:
            if self._started_at is None:
                return 0.0
            paused = self._paused_total
            if self._paused and self._paused_at is not None:
                paused += time.monotonic() - self._paused_at
            return max(0.0, time.monotonic() - self._started_at - paused)

    def start(self) -> None:
        if _sd is None:
            raise RecorderError(self.error or "microphone unavailable")
        with self._lock:
            if self._stream is not None:
                return
            self._chunks = []
            self._level = 0.0
            self._paused = False
            self._paused_total = 0.0
            self._paused_at = None
            self.settings.recordings_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self._target = self.settings.recordings_dir / f"recording-{stamp}.wav"
            try:
                self._stream = _sd.InputStream(
                    samplerate=self.settings.sample_rate,
                    channels=1,
                    dtype="float32",
                    callback=self._callback,
                    blocksize=0,
                )
                self._stream.start()
            except Exception as exc:  # PortAudio raises various types
                self._stream = None
                raise RecorderError(f"could not open the microphone: {exc}") from exc
            self._started_at = time.monotonic()

    def pause(self) -> None:
        with self._lock:
            if self._stream is None or self._paused:
                return
            self._paused = True
            self._paused_at = time.monotonic()
            self._level = 0.0

    def resume(self) -> None:
        with self._lock:
            if self._stream is None or not self._paused:
                return
            if self._paused_at is not None:
                self._paused_total += time.monotonic() - self._paused_at
            self._paused = False
            self._paused_at = None

    def finish(self) -> Path | None:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._started_at = None
            self._paused = False
            self._level = 0.0
            target = self._target
            chunks = self._chunks
            self._chunks = []
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        if target is None or not chunks:
            return None
        audio = np.concatenate(chunks).reshape(-1)
        _write_wav(target, audio, self.settings.sample_rate)
        return target

    def cancel(self) -> None:
        target = self.finish()
        if target and target.exists():
            try:
                target.unlink()
            except OSError:
                pass

    # -- audio callback ------------------------------------------------
    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            pass  # overflows are non-fatal for a diary recording
        with self._lock:
            if self._stream is None or self._paused:
                return
            block = indata.copy().reshape(-1)
            self._chunks.append(block)
            if block.size:
                rms = float(np.sqrt(np.mean(np.square(block))))
                # Smooth the meter so it does not flicker.
                self._level = 0.65 * self._level + 0.35 * min(1.0, rms * 8.0)


def _write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def load_wav(path: str | Path, target_rate: int | None = None) -> np.ndarray:
    """Read a PCM WAV file as mono float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        audio = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128.0) / 128.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if target_rate and target_rate != rate and audio.size:
        # Linear resampling is enough for VAD analysis; transcription reads the
        # original file through faster-whisper's own decoder.
        duration = audio.size / float(rate)
        target_count = int(duration * target_rate)
        if target_count > 0:
            positions = np.linspace(0, audio.size - 1, target_count)
            audio = np.interp(positions, np.arange(audio.size), audio).astype(
                np.float32
            )
    return audio.astype(np.float32)
