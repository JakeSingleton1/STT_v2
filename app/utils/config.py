"""
config.py — Persistent application configuration backed by a JSON file.

Config is a singleton loaded once at startup and flushed to disk on every change.
All UI panels read from and write to this object directly.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

# ─── Default values ────────────────────────────────────────────────────────────

_DEFAULTS: dict[str, Any] = {
    # Transcription engine
    "model_size":    "base",         # tiny | base | small | medium | large-v3
    "device":        "cpu",          # cpu | cuda
    "compute_type":  "int8",         # int8 | int8_float16 | float16 | float32
    "beam_size":     5,
    "language":      "auto",         # ISO-639-1 code or "auto"
    "task":          "transcribe",   # transcribe | translate
    "vad_filter":    True,           # voice-activity detection filter

    # Hardware auto-detection (populated once on first launch)
    "hardware_detected": False,      # True after first auto-detect run
    "hardware_label":    "",         # Human-readable description of detected hardware

    # Speaker diarization
    "enable_diarization": True,      # toggle speaker diarization
    "n_speakers":         0,         # 0 = auto-detect, >0 = fixed speaker count
    "hf_token":           "",        # HuggingFace token for whisperX / pyannote

    # Intelligence vocabulary (user-defined terms merged with built-ins)
    # keys: "important" | "threat" | "slang" | "codeword"
    "custom_vocab":       {},

    # Output
    "output_dir":        str(Path.home() / "Documents" / "STT_v2.0_Exports"),
    "show_timestamps":   True,
    "timestamp_format":  "hms",      # hms = HH:MM:SS | seconds
    "word_timestamps":   False,

    # GUI
    "window_width":  1280,
    "window_height": 780,
    "sidebar_width": 60,
    "theme":         "dark",

    # Session
    "recent_files":  [],             # list[str] — last 20 file paths
    "history":       [],             # list[dict] — transcription history records
}

# ─── Config file location ──────────────────────────────────────────────────────

_CONFIG_DIR  = Path.home() / ".config" / "stt_v2"
_CONFIG_FILE = _CONFIG_DIR / "settings.json"

# ─── Singleton ─────────────────────────────────────────────────────────────────

_instance: "Config | None" = None
_lock = threading.Lock()


def get_config() -> "Config":
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = Config()
    return _instance


# ─── Config class ─────────────────────────────────────────────────────────────

class Config:
    def __init__(self) -> None:
        self._data: dict[str, Any] = dict(_DEFAULTS)
        self._file = _CONFIG_FILE
        self._load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._file.exists():
            try:
                stored = json.loads(self._file.read_text(encoding="utf-8"))
                # Merge stored values on top of defaults (forward-compatible)
                self._data.update(
                    {k: v for k, v in stored.items() if k in _DEFAULTS}
                )
            except (json.JSONDecodeError, OSError):
                pass  # corrupt config → use defaults silently

    def save(self) -> None:
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(
                json.dumps(self._data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    # ── Attribute access ──────────────────────────────────────────────────────

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"Config has no key '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            super().__setattr__(name, value)
        else:
            self._data[name] = value
            self.save()

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self.save()

    # ── Recent files ─────────────────────────────────────────────────────────

    def add_recent_file(self, path: str) -> None:
        recent: list[str] = list(self._data.get("recent_files", []))
        if path in recent:
            recent.remove(path)
        recent.insert(0, path)
        self._data["recent_files"] = recent[:20]
        self.save()

    # ── History ──────────────────────────────────────────────────────────────

    def add_history_entry(self, entry: dict) -> None:
        history: list[dict] = list(self._data.get("history", []))
        history.insert(0, entry)
        self._data["history"] = history[:100]
        self.save()

    def clear_history(self) -> None:
        self._data["history"] = []
        self.save()

    # ── Helpers ───────────────────────────────────────────────────────────────

    @property
    def output_path(self) -> Path:
        p = Path(self._data["output_dir"])
        p.mkdir(parents=True, exist_ok=True)
        return p

    def reset_to_defaults(self) -> None:
        self._data = dict(_DEFAULTS)
        self.save()

    def as_dict(self) -> dict:
        return dict(self._data)
