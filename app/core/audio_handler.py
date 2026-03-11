"""
audio_handler.py — Microphone recording via sounddevice.

AudioRecorder captures audio on a background thread, exposes a real-time
level meter, and returns the full recording as a NumPy array on stop().
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

# ─── Constants ─────────────────────────────────────────────────────────────────

DEFAULT_SAMPLE_RATE = 16_000   # Hz — Whisper's native sample rate
DEFAULT_CHANNELS    = 1        # mono
CHUNK_FRAMES        = 1_024    # frames per callback chunk


# ─── AudioRecorder ────────────────────────────────────────────────────────────

class AudioRecorder:
    """
    Thread-safe microphone recorder.

    Usage
    -----
    rec = AudioRecorder()
    rec.start(level_callback=my_fn)
    ...
    audio, sr = rec.stop()  # returns (np.ndarray float32, sample_rate)
    """

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels

        self._stream = None
        self._frames: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._recording = False
        self._level: float = 0.0
        self._elapsed: float = 0.0
        self._start_time: float = 0.0
        self._level_cb: Callable[[float], None] | None = None

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def level(self) -> float:
        """RMS level 0.0–1.0 for VU meter display."""
        return self._level

    @property
    def elapsed(self) -> float:
        """Seconds elapsed since recording started."""
        if self._recording:
            return time.perf_counter() - self._start_time
        return self._elapsed

    def start(self, level_callback: Callable[[float], None] | None = None) -> None:
        """Start recording from the default microphone."""
        if self._recording:
            return

        import sounddevice as sd

        self._frames = []
        self._level = 0.0
        self._recording = True
        self._start_time = time.perf_counter()
        self._level_cb = level_callback

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=CHUNK_FRAMES,
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self) -> tuple[np.ndarray, int]:
        """
        Stop recording and return (audio_array, sample_rate).
        audio_array is float32, shape (n_samples,).
        """
        if not self._recording:
            return np.zeros(0, dtype=np.float32), self.sample_rate

        self._recording = False
        self._elapsed = time.perf_counter() - self._start_time

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        with self._lock:
            if self._frames:
                audio = np.concatenate(self._frames, axis=0).flatten()
            else:
                audio = np.zeros(0, dtype=np.float32)

        return audio, self.sample_rate

    def get_waveform_chunk(self, max_samples: int = 4096) -> np.ndarray:
        """
        Return a downsampled snapshot of the recorded audio so far.
        Used to update the live waveform display without copying everything.
        """
        with self._lock:
            if not self._frames:
                return np.zeros(max_samples, dtype=np.float32)
            data = np.concatenate(self._frames, axis=0).flatten()

        if len(data) <= max_samples:
            return data
        # Downsample by averaging blocks
        step = len(data) // max_samples
        return data[::step][:max_samples]

    # ── Internal callback ──────────────────────────────────────────────────────

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        if not self._recording:
            return

        chunk = indata.copy()
        with self._lock:
            self._frames.append(chunk)

        # RMS level
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        self._level = min(1.0, rms * 6.0)   # scale for display

        if self._level_cb is not None:
            try:
                self._level_cb(self._level)
            except Exception:
                pass


# ─── Utilities ────────────────────────────────────────────────────────────────

def list_input_devices() -> list[dict]:
    """Return available input devices as list of {index, name, channels}."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        return [
            {"index": i, "name": d["name"], "channels": d["max_input_channels"]}
            for i, d in enumerate(devices)
            if d["max_input_channels"] > 0
        ]
    except Exception:
        return []


def load_audio_file(path: str, target_sr: int = 16_000) -> tuple[np.ndarray, int]:
    """
    Load any audio file supported by soundfile / pydub.
    Returns (float32 mono array, sample_rate).
    Falls back to pydub → soundfile pipeline for MP3/MP4/M4A etc.
    """
    import soundfile as sf

    try:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        # Fall back to pydub for formats soundfile can't read
        from pydub import AudioSegment
        import io
        seg = AudioSegment.from_file(path)
        seg = seg.set_frame_rate(target_sr).set_channels(1).set_sample_width(2)
        raw = np.frombuffer(seg.raw_data, dtype=np.int16).astype(np.float32) / 32768.0
        return raw, target_sr

    # Convert stereo → mono
    if data.ndim > 1:
        data = data.mean(axis=1)

    # Resample if needed (lightweight linear interpolation)
    if sr != target_sr:
        import math
        n_out = int(len(data) * target_sr / sr)
        x_old = np.linspace(0, 1, len(data))
        x_new = np.linspace(0, 1, n_out)
        data = np.interp(x_new, x_old, data).astype(np.float32)
        sr = target_sr

    return data, sr


def get_audio_duration(path: str) -> float:
    """Return audio duration in seconds without full decode."""
    try:
        import soundfile as sf
        info = sf.info(path)
        return info.duration
    except Exception:
        try:
            from pydub import AudioSegment
            seg = AudioSegment.from_file(path)
            return len(seg) / 1000.0
        except Exception:
            return 0.0
