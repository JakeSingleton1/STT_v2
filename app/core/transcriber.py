"""
transcriber.py — faster-whisper engine wrapper.

Manages model lifecycle (load / unload / switch) and exposes a thread-safe
transcribe API that streams segment results back via a callback so the UI can
update progressively without polling.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Generator, Literal

# ─── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class Segment:
    index: int
    start: float          # seconds
    end: float            # seconds
    text: str
    words: list[dict] = field(default_factory=list)   # word-level timestamps
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class TranscriptionResult:
    segments: list[Segment]
    language: str
    language_probability: float
    duration: float               # seconds of audio processed
    model_size: str
    elapsed: float                # wall-clock seconds


# ─── Progress / event types ────────────────────────────────────────────────────

ProgressCallback = Callable[[float, str], None]   # (0.0–1.0, message)
SegmentCallback  = Callable[[Segment], None]


# ─── Transcriber ──────────────────────────────────────────────────────────────

LANGUAGE_OPTIONS = [
    "auto", "en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru",
    "zh", "ja", "ko", "ar", "hi", "tr", "sv", "da", "fi", "no",
    "uk", "cs", "ro", "hu", "he", "id", "ms", "th", "vi",
]


class Transcriber:
    """Thread-safe wrapper around faster-whisper WhisperModel."""

    MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]

    def __init__(self) -> None:
        self._model = None
        self._model_size: str | None = None
        self._device: str = "cpu"
        self._compute_type: str = "int8"
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()

    # ── Model management ──────────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def loaded_model(self) -> str | None:
        return self._model_size

    def load_model(
        self,
        model_size: str,
        device: str = "cpu",
        compute_type: str = "int8",
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        """Load (or reload) a Whisper model. Blocks until complete."""
        from faster_whisper import WhisperModel

        if progress_cb:
            progress_cb(0.05, f"Loading model '{model_size}' …")

        with self._lock:
            # Release previous model
            if self._model is not None:
                del self._model
                self._model = None

            if progress_cb:
                progress_cb(0.15, "Downloading / verifying weights …")

            self._model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                download_root=None,   # use default HuggingFace cache
                local_files_only=False,
            )
            self._model_size = model_size
            self._device = device
            self._compute_type = compute_type

        if progress_cb:
            progress_cb(1.0, f"Model '{model_size}' ready on {device.upper()}")

    def unload_model(self) -> None:
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
                self._model_size = None

    # ── Transcription ─────────────────────────────────────────────────────────

    def cancel(self) -> None:
        """Signal the current transcription to stop after the current segment."""
        self._cancel_event.set()

    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        language: str | None = None,
        task: Literal["transcribe", "translate"] = "transcribe",
        beam_size: int = 5,
        vad_filter: bool = True,
        word_timestamps: bool = False,
        progress_cb: ProgressCallback | None = None,
        segment_cb: SegmentCallback | None = None,
    ) -> TranscriptionResult:
        """
        Transcribe an audio file.  Streams segments back via segment_cb as they
        arrive; progress_cb receives (fraction, message) updates.
        """
        return self._run_transcription(
            source=str(audio_path),
            language=language,
            task=task,
            beam_size=beam_size,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            progress_cb=progress_cb,
            segment_cb=segment_cb,
        )

    def transcribe_array(
        self,
        audio: "np.ndarray",
        sample_rate: int,
        *,
        language: str | None = None,
        task: Literal["transcribe", "translate"] = "transcribe",
        beam_size: int = 5,
        vad_filter: bool = True,
        word_timestamps: bool = False,
        progress_cb: ProgressCallback | None = None,
        segment_cb: SegmentCallback | None = None,
    ) -> TranscriptionResult:
        """Transcribe a numpy audio array (from live recording)."""
        import numpy as np
        import soundfile as sf
        import tempfile, os

        # faster-whisper accepts file paths; write array to a temp WAV
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            # Ensure float32, mono
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            sf.write(tmp_path, arr, sample_rate)
            return self._run_transcription(
                source=tmp_path,
                language=language,
                task=task,
                beam_size=beam_size,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
                progress_cb=progress_cb,
                segment_cb=segment_cb,
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # ── Internal ──────────────────────────────────────────────────────────────

    def _run_transcription(
        self,
        source: str,
        language: str | None,
        task: str,
        beam_size: int,
        vad_filter: bool,
        word_timestamps: bool,
        progress_cb: ProgressCallback | None,
        segment_cb: SegmentCallback | None,
    ) -> TranscriptionResult:
        if self._model is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        self._cancel_event.clear()

        if progress_cb:
            progress_cb(0.02, "Analysing audio …")

        lang_arg = None if language in (None, "auto", "") else language
        t0 = time.perf_counter()

        with self._lock:
            segments_gen, info = self._model.transcribe(
                source,
                language=lang_arg,
                task=task,
                beam_size=beam_size,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
            )

        collected: list[Segment] = []
        audio_duration = info.duration if info.duration else 1.0

        for i, raw_seg in enumerate(segments_gen):
            if self._cancel_event.is_set():
                break

            words = []
            if word_timestamps and hasattr(raw_seg, "words") and raw_seg.words:
                words = [
                    {"word": w.word, "start": w.start, "end": w.end, "prob": w.probability}
                    for w in raw_seg.words
                ]

            seg = Segment(
                index=i + 1,
                start=raw_seg.start,
                end=raw_seg.end,
                text=raw_seg.text,
                words=words,
                avg_logprob=raw_seg.avg_logprob,
                no_speech_prob=raw_seg.no_speech_prob,
            )
            collected.append(seg)

            if segment_cb:
                segment_cb(seg)

            # Estimate progress from timestamp vs total duration
            frac = min(0.98, raw_seg.end / audio_duration)
            if progress_cb:
                progress_cb(frac, f"Transcribing … {frac*100:.0f}%")

        elapsed = time.perf_counter() - t0

        if progress_cb:
            progress_cb(1.0, f"Done — {len(collected)} segments in {elapsed:.1f}s")

        return TranscriptionResult(
            segments=collected,
            language=info.language,
            language_probability=info.language_probability,
            duration=info.duration,
            model_size=self._model_size or "unknown",
            elapsed=elapsed,
        )
