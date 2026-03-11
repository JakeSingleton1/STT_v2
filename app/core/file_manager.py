"""
file_manager.py — Export helpers and session history persistence.

Handles all file-system I/O: exporting transcriptions in multiple formats and
managing the per-session history JSON store.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.core.transcriber import Segment, TranscriptionResult

# ─── Supported audio extensions ───────────────────────────────────────────────

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".mp4", ".m4a", ".flac",
    ".ogg", ".opus", ".aac", ".wma", ".webm",
}


def is_audio_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in AUDIO_EXTENSIONS


# ─── Timestamp formatting ─────────────────────────────────────────────────────

def _fmt_hms(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def _fmt_srt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    ms = int((s % 1) * 1000)
    return f"{h:02d}:{m:02d}:{int(s):02d},{ms:03d}"


def _fmt_vtt(seconds: float) -> str:
    return _fmt_srt(seconds).replace(",", ".")


# ─── Export functions ─────────────────────────────────────────────────────────

def export_txt(
    segments: list["Segment"],
    output_path: str | Path,
    show_timestamps: bool = True,
    timestamp_format: str = "hms",
) -> Path:
    """Export plain-text transcription."""
    lines: list[str] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if show_timestamps:
            ts = _fmt_hms(seg.start)
            lines.append(f"[{ts}]  {text}")
        else:
            lines.append(text)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_srt(
    segments: list["Segment"],
    output_path: str | Path,
) -> Path:
    """Export SRT subtitle file."""
    blocks: list[str] = []
    idx = 1
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        block = (
            f"{idx}\n"
            f"{_fmt_srt(seg.start)} --> {_fmt_srt(seg.end)}\n"
            f"{text}\n"
        )
        blocks.append(block)
        idx += 1

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(blocks), encoding="utf-8")
    return out


def export_vtt(
    segments: list["Segment"],
    output_path: str | Path,
) -> Path:
    """Export WebVTT subtitle file."""
    lines = ["WEBVTT", ""]
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        lines.append(f"{_fmt_vtt(seg.start)} --> {_fmt_vtt(seg.end)}")
        lines.append(text)
        lines.append("")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def export_json(
    result: "TranscriptionResult",
    output_path: str | Path,
) -> Path:
    """Export full result with metadata and optional word-level timestamps."""
    payload = {
        "metadata": {
            "language": result.language,
            "language_probability": round(result.language_probability, 4),
            "duration_seconds": round(result.duration, 3),
            "model": result.model_size,
            "elapsed_seconds": round(result.elapsed, 3),
            "exported_at": datetime.datetime.now().isoformat(),
        },
        "segments": [
            {
                "index": seg.index,
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
                "avg_logprob": round(seg.avg_logprob, 4),
                "no_speech_prob": round(seg.no_speech_prob, 4),
                **({"words": seg.words} if seg.words else {}),
            }
            for seg in result.segments
        ],
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# ─── Auto-naming ──────────────────────────────────────────────────────────────

def auto_filename(source_name: str, extension: str) -> str:
    """
    Generate an output filename from the source audio name + timestamp.
    e.g.  "interview_2024.mp3"  →  "interview_2024_20240315_143022.txt"
    """
    stem = re.sub(r"[^\w\-]", "_", Path(source_name).stem)
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    ext  = extension if extension.startswith(".") else f".{extension}"
    return f"{stem}_{ts}{ext}"


# ─── Session history ──────────────────────────────────────────────────────────

def build_history_entry(
    source_name: str,
    result: "TranscriptionResult",
    export_paths: list[str],
) -> dict:
    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "source": source_name,
        "language": result.language,
        "language_probability": round(result.language_probability, 4),
        "duration": round(result.duration, 2),
        "segments": len(result.segments),
        "model": result.model_size,
        "elapsed": round(result.elapsed, 2),
        "exports": export_paths,
        "preview": (result.segments[0].text.strip()[:120] if result.segments else ""),
    }
