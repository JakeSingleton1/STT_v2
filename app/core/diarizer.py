"""
diarizer.py — Speaker diarization engine using pyannote.audio directly.

Requires:
    pip install pyannote.audio torch torchaudio

    A HuggingFace access token with accepted user conditions for:
        pyannote/speaker-diarization-community-1
    Accept the agreement at huggingface.co/pyannote/speaker-diarization-community-1
    Generate a token at huggingface.co/settings/tokens, then enter it in
    Settings → Speaker Diarization.  All inference runs locally after the
    one-time model download — no data leaves the machine at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np


# ─── Types ─────────────────────────────────────────────────────────────────────

class SegmentLike(Protocol):
    index: int
    start: float
    end: float
    text: str


DiarizationCallback = Callable[[str], None]


# ─── Output dataclass ──────────────────────────────────────────────────────────

@dataclass
class DiarizedSegment:
    index: int
    start: float
    end: float
    text: str
    speaker: str       # "SPEAKER_00", "SPEAKER_01", …
    speaker_idx: int   # 0-based integer


# ─── Diarizer ──────────────────────────────────────────────────────────────────

class Diarizer:
    """
    Assign speaker labels to faster-whisper segments using pyannote.audio.

    Parameters
    ----------
    n_speakers : int | None
        Fixed speaker count, or None / 0 to auto-detect (recommended).
    hf_token : str | None
        HuggingFace access token for pyannote gated models.
        Required — set via Settings → Speaker Diarization.
    device : str
        "cpu" or "cuda" — mirrors the transcription engine device setting.
    """

    def __init__(
        self,
        n_speakers: int | None = None,
        hf_token: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.n_speakers = n_speakers
        self.hf_token   = hf_token
        self.device     = device
        self._pipeline  = None   # loaded lazily via load() or diarize()

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, hf_token: str | None = None, progress_cb: DiarizationCallback | None = None) -> None:
        """
        Explicitly load the pyannote pipeline.  Call this from Settings so the
        user gets immediate feedback rather than waiting until transcription.

        Raises on bad token or unaccepted model agreements.
        """
        import torch
        from pyannote.audio import Pipeline

        token = hf_token or self.hf_token
        if not token:
            raise ValueError(
                "A HuggingFace token is required for speaker diarization.\n"
                "Go to Settings → Speaker Diarization to enter your token."
            )

        if progress_cb:
            progress_cb("Loading pyannote/speaker-diarization-community-1 …")

        self._pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=token,
        )

        device = torch.device("cuda" if self.device == "cuda" else "cpu")
        self._pipeline = self._pipeline.to(device)

        if hf_token:
            self.hf_token = hf_token

    def unload(self) -> None:
        """Release the pipeline and free GPU memory."""
        self._pipeline = None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @staticmethod
    def validate_token(hf_token: str) -> None:
        """
        Attempt to load the pipeline with the given token to verify it works.
        Raises an informative exception on failure (bad token, unaccepted
        model agreement, network error on first download, etc.).
        """
        from pyannote.audio import Pipeline
        Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=hf_token,
        )

    def diarize(
        self,
        audio: np.ndarray,
        sample_rate: int,
        segments: list[SegmentLike],
        progress_cb: DiarizationCallback | None = None,
    ) -> list[DiarizedSegment]:
        """
        Parameters
        ----------
        audio       : float32 mono numpy array
        sample_rate : sample rate of `audio`
        segments    : ordered faster-whisper segments (.start, .end, .text)
        progress_cb : optional progress message callback

        Returns
        -------
        List of DiarizedSegment in the same order as `segments`.
        """
        if not segments:
            return []

        if not self.hf_token:
            raise ValueError(
                "A HuggingFace token is required for speaker diarization.\n"
                "Go to Settings → Speaker Diarization to enter your token."
            )

        # Load pipeline on first use if not already loaded
        if self._pipeline is None:
            self.load(progress_cb=progress_cb)

        if progress_cb:
            progress_cb("Diarization: preparing audio …")

        audio = self._prepare_audio(audio, sample_rate)

        if progress_cb:
            progress_cb("Diarization: running speaker segmentation …")

        timeline = self._run_pipeline(audio)

        if progress_cb:
            progress_cb("Diarization: assigning speakers to segments …")

        result = self._assign_speakers(segments, timeline)

        if progress_cb:
            n_unique = len({r.speaker for r in result})
            progress_cb(f"Diarization complete — {n_unique} speaker(s) identified.")

        return result

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _prepare_audio(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Ensure float32 mono at 16 kHz."""
        audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sample_rate != 16_000:
            n_out = int(len(audio) * 16_000 / sample_rate)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, n_out),
                np.arange(len(audio)),
                audio,
            ).astype(np.float32)
        return audio

    def _run_pipeline(self, audio: np.ndarray) -> list[tuple[float, float, str]]:
        """
        Run the pyannote pipeline and return a list of (start, end, speaker) tuples.
        """
        import torch

        # pyannote expects a dict with waveform tensor (1, samples) + sample_rate
        waveform = torch.from_numpy(audio).unsqueeze(0)
        audio_dict = {"waveform": waveform, "sample_rate": 16_000}

        kwargs: dict = {}
        if self.n_speakers and self.n_speakers > 0:
            kwargs["num_speakers"] = self.n_speakers

        diarization = self._pipeline(audio_dict, **kwargs)

        # pyannote.audio ≥4.0 returns a DiarizeOutput dataclass;
        # earlier versions return a bare Annotation.
        annotation = getattr(diarization, "speaker_diarization", diarization)

        return [
            (turn.start, turn.end, speaker)
            for turn, _, speaker in annotation.itertracks(yield_label=True)
        ]

    def _assign_speakers(
        self,
        segments: list[SegmentLike],
        timeline: list[tuple[float, float, str]],
    ) -> list[DiarizedSegment]:
        """
        Match each whisper segment to the pyannote speaker with the greatest
        temporal overlap.  Falls back to SPEAKER_00 when no overlap exists.
        """
        # Stable speaker label → int index (order of first appearance)
        speaker_to_idx: dict[str, int] = {}
        for _, _, spk in timeline:
            if spk not in speaker_to_idx:
                speaker_to_idx[spk] = len(speaker_to_idx)

        result: list[DiarizedSegment] = []
        for seg in segments:
            best_speaker = "SPEAKER_00"
            best_overlap = -1.0
            for (t_start, t_end, spk) in timeline:
                overlap = min(seg.end, t_end) - max(seg.start, t_start)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = spk

            result.append(DiarizedSegment(
                index=seg.index,
                start=seg.start,
                end=seg.end,
                text=seg.text,
                speaker=best_speaker,
                speaker_idx=speaker_to_idx.get(best_speaker, 0),
            ))

        return result
