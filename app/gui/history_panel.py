"""
history_panel.py — Session history browser.

Shows past transcription sessions stored in config with preview, metadata,
and quick-access export paths.
"""

from __future__ import annotations

import customtkinter as ctk

from app.utils.config import get_config
from app.utils.themes import COLORS, FONTS, make_button, make_frame, make_label


class HistoryPanel(ctk.CTkFrame):

    def __init__(self, parent, **kwargs) -> None:
        super().__init__(
            parent,
            fg_color=COLORS["bg_primary"],
            corner_radius=0,
            **kwargs,
        )
        self._cfg = get_config()
        self._build()

    # ── Build ──────────────────────────────────────────────────────────────────

    def _build(self) -> None:
        # Header
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=24, pady=(20, 0))
        make_label(hdr, "Transcription History", style="heading").pack(side="left")
        make_button(
            hdr, "Clear All", style="ghost",
            command=self._clear_history, width=100
        ).pack(side="right")
        make_button(
            hdr, "Refresh", style="secondary",
            command=self._refresh, width=90
        ).pack(side="right", padx=(0, 8))

        make_label(
            self, "Recent transcription sessions — stored locally on this device.",
            style="small", text_color=COLORS["text_muted"]
        ).pack(anchor="w", padx=24, pady=(4, 12))

        ctk.CTkFrame(
            self, height=1, fg_color=COLORS["border_muted"]
        ).pack(fill="x", padx=24, pady=(0, 8))

        # Scrollable list
        self._list = ctk.CTkScrollableFrame(
            self,
            fg_color=COLORS["bg_primary"],
            scrollbar_button_color=COLORS["bg_tertiary"],
            scrollbar_button_hover_color=COLORS["border"],
        )
        self._list.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        self._refresh()

    # ── Populate ──────────────────────────────────────────────────────────────

    def _refresh(self) -> None:
        for child in self._list.winfo_children():
            child.destroy()

        history = self._cfg.get("history", [])
        if not history:
            make_label(
                self._list,
                "No sessions yet.\nTranscribe an audio file to see it here.",
                style="body",
                text_color=COLORS["text_muted"],
            ).pack(pady=40)
            return

        for entry in history:
            self._add_entry_card(entry)

    def _add_entry_card(self, entry: dict) -> None:
        card = make_frame(self._list, level=1)
        card.pack(fill="x", padx=4, pady=4)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=16, pady=12)

        # ── Top row: source name + timestamp ──────────────────────────────
        top = ctk.CTkFrame(inner, fg_color="transparent")
        top.pack(fill="x")

        source = entry.get("source", "unknown")
        ts_raw = entry.get("timestamp", "")
        ts_display = ts_raw[:19].replace("T", "  ") if ts_raw else "—"

        make_label(top, f"🎵  {source}", style="body_bold",
                   text_color=COLORS["text_primary"]).pack(side="left")
        make_label(top, ts_display, style="caption",
                   text_color=COLORS["text_muted"]).pack(side="right")

        # ── Middle row: metadata chips ──────────────────────────────────
        mid = ctk.CTkFrame(inner, fg_color="transparent")
        mid.pack(fill="x", pady=(6, 0))

        lang = entry.get("language", "?").upper()
        lp   = entry.get("language_probability", 0) * 100
        dur  = entry.get("duration", 0)
        segs = entry.get("segments", 0)
        model = entry.get("model", "?")
        elapsed = entry.get("elapsed", 0)

        m, s = divmod(int(dur), 60)
        dur_str = f"{m:02d}:{s:02d}"

        chips = [
            (f"🌐 {lang} ({lp:.0f}%)", COLORS["info"]),
            (f"⏱ {dur_str}", COLORS["text_muted"]),
            (f"📝 {segs} segs", COLORS["text_muted"]),
            (f"⚡ {model}", COLORS["text_muted"]),
            (f"🕐 {elapsed:.1f}s", COLORS["text_muted"]),
        ]
        for text, color in chips:
            chip = ctk.CTkFrame(mid, fg_color=COLORS["bg_tertiary"],
                                corner_radius=4)
            chip.pack(side="left", padx=(0, 6))
            make_label(chip, text, style="caption",
                       text_color=color).pack(padx=8, pady=2)

        # ── Preview text ──────────────────────────────────────────────────
        preview = entry.get("preview", "")
        if preview:
            prev_frame = ctk.CTkFrame(inner, fg_color=COLORS["bg_primary"],
                                      corner_radius=6)
            prev_frame.pack(fill="x", pady=(8, 0))
            make_label(
                prev_frame,
                f'"{preview}…"' if len(preview) >= 119 else f'"{preview}"',
                style="small",
                text_color=COLORS["text_secondary"],
            ).pack(anchor="w", padx=12, pady=6)

        # ── Export paths ──────────────────────────────────────────────────
        exports = entry.get("exports", [])
        if exports:
            exp_row = ctk.CTkFrame(inner, fg_color="transparent")
            exp_row.pack(fill="x", pady=(8, 0))
            make_label(exp_row, "Exports:", style="caption",
                       text_color=COLORS["text_muted"]).pack(side="left")
            for path in exports[:3]:
                from pathlib import Path
                make_label(
                    exp_row, Path(path).name, style="mono_sm",
                    text_color=COLORS["accent"]
                ).pack(side="left", padx=(8, 0))

    # ── Actions ───────────────────────────────────────────────────────────────

    def _clear_history(self) -> None:
        self._cfg.clear_history()
        self._refresh()
