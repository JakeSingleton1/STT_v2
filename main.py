"""
STT v2.0 — Local Speech-to-Text Transcription Suite
====================================================
Entry point.  Run with:

    python main.py

All processing is fully local — no cloud services, no telemetry.
Designed for law-enforcement and privacy-sensitive environments.
"""

import sys
import os

# ─── macOS: set process name early (cosmetic, best-effort) ────────────────────
if sys.platform == "darwin":
    try:
        from Foundation import NSBundle  # type: ignore[import]
        NSBundle.mainBundle().infoDictionary()["CFBundleName"] = "STT v2.0"
    except Exception:
        pass

# ─── Matplotlib backend must be set before any GUI import ─────────────────────
import matplotlib
matplotlib.use("TkAgg")

# ─── Suppress noisy third-party warnings ──────────────────────────────────────
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ─── Launch ───────────────────────────────────────────────────────────────────
from app.gui.main_window import App


def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
