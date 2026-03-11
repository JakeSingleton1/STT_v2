"""
main_window.py — Root application window.

Layout
------
  ┌── Sidebar (collapsible) ──┬── Content area ──────────────────┐
  │  ◈  STT v2.0              │  ┌── Top bar ─────────────────┐  │
  │  ─────────────────────    │  │  Page title    Model status │  │
  │  ⚡ Transcribe            │  └────────────────────────────┘  │
  │  🕐 History               │  (active panel fills this area)  │
  │  ⚙  Settings             │                                  │
  │                           │                                  │
  │  v2.0                     │                                  │
  └───────────────────────────┴──────────────────────────────────┘
  ┌── Status bar ──────────────────────────────────────────────────┐
  │  Status: Ready  ·  Model: base  ·  Device: CPU  ·  🔒 Local  │
  └────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import platform
import sys

import customtkinter as ctk

from app.core.transcriber import Transcriber
from app.gui.components.sidebar import Sidebar
from app.gui.history_panel import HistoryPanel
from app.gui.settings_panel import SettingsPanel
from app.gui.transcription_panel import TranscriptionPanel
from app.utils.config import get_config
from app.utils.themes import COLORS, FONTS, apply_theme, make_label


class App(ctk.CTk):
    """Root application window."""

    APP_TITLE   = "STT v2.0 — Local Speech-to-Text"
    MIN_WIDTH   = 960
    MIN_HEIGHT  = 640

    def __init__(self) -> None:
        apply_theme()
        super().__init__()

        self._cfg = get_config()
        self._transcriber = Transcriber()

        self._setup_window()
        self._build_layout()
        self._navigate("transcribe")

        # Auto-detect hardware on first launch (runs in background, non-blocking)
        if not self._cfg.get("hardware_detected", False):
            self.after(500, self._auto_detect_hardware)

    # ── Hardware auto-detection ───────────────────────────────────────────────

    def _auto_detect_hardware(self) -> None:
        """
        Probe available compute hardware and update config with recommended
        device / compute_type / model_size.  Runs on a background thread so
        it never blocks the UI.  Only executes once (hardware_detected flag).
        """
        import threading

        def _detect():
            try:
                from app.core.hardware import detect_hardware
                hw = detect_hardware()
                # Push update back to main thread
                self.after(0, lambda: self._apply_hardware(hw))
            except Exception:
                pass  # detection failure is non-fatal

        threading.Thread(target=_detect, daemon=True).start()

    def _apply_hardware(self, hw: dict) -> None:
        self._cfg.set("device",            hw["device"])
        self._cfg.set("compute_type",      hw["compute_type"])
        self._cfg.set("model_size",        hw["recommended_model"])
        self._cfg.set("hardware_detected", True)
        self._cfg.set("hardware_label",    hw["label"])

        # Refresh the model badge to show detected hardware
        device_str = hw["device"].upper()
        self._model_badge_lbl.configure(
            text=f"{hw['recommended_model']}  ·  {device_str}  (auto)",
            text_color=COLORS["info"],
        )
        self._statusbar_lbl.configure(
            text=f"Hardware detected: {hw['label']}  ·  "
                 f"Model set to '{hw['recommended_model']}'"
        )

    # ── Window setup ──────────────────────────────────────────────────────────

    def _setup_window(self) -> None:
        self.title(self.APP_TITLE)
        w = self._cfg.get("window_width", 1280)
        h = self._cfg.get("window_height", 780)
        self.geometry(f"{w}x{h}")
        self.minsize(self.MIN_WIDTH, self.MIN_HEIGHT)
        self.configure(fg_color=COLORS["bg_primary"])

        # Centre on screen
        self.update_idletasks()
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x  = (sw - w) // 2
        y  = (sh - h) // 2
        self.geometry(f"{w}x{h}+{x}+{y}")

        # macOS title-bar tint
        if platform.system() == "Darwin":
            try:
                self.wm_attributes("-transparent", False)
            except Exception:
                pass

        # Save window size on close
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Window icon (Unicode workaround — no PNG required)
        try:
            self.iconbitmap("")
        except Exception:
            pass

    # ── Layout ────────────────────────────────────────────────────────────────

    def _build_layout(self) -> None:
        # ── Root grid: sidebar | content ─────────────────────────────────
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)   # status bar
        self.grid_columnconfigure(0, weight=0)  # sidebar
        self.grid_columnconfigure(1, weight=1)  # content

        # Sidebar
        self._sidebar = Sidebar(
            self,
            on_navigate=self._navigate,
            collapsed_width=56,
            expanded_width=180,
        )
        self._sidebar.grid(row=0, column=0, sticky="nsew")

        # Content wrapper
        content_wrapper = ctk.CTkFrame(
            self,
            fg_color=COLORS["bg_primary"],
            corner_radius=0,
        )
        content_wrapper.grid(row=0, column=1, sticky="nsew")
        content_wrapper.grid_rowconfigure(0, weight=0)   # top bar
        content_wrapper.grid_rowconfigure(1, weight=1)   # panel
        content_wrapper.grid_columnconfigure(0, weight=1)

        # ── Top bar ───────────────────────────────────────────────────────
        self._topbar = ctk.CTkFrame(
            content_wrapper,
            fg_color=COLORS["bg_secondary"],
            corner_radius=0,
            height=48,
            border_width=0,
        )
        self._topbar.grid(row=0, column=0, sticky="ew")
        self._topbar.grid_propagate(False)

        self._page_title_lbl = make_label(
            self._topbar, "Transcribe", style="subheading",
            text_color=COLORS["text_primary"]
        )
        self._page_title_lbl.pack(side="left", padx=20, pady=12)

        # Right-side status indicators
        right = ctk.CTkFrame(self._topbar, fg_color="transparent")
        right.pack(side="right", padx=16)

        # Privacy badge
        priv_frame = ctk.CTkFrame(
            right,
            fg_color="#0E2A1F",
            corner_radius=4,
        )
        priv_frame.pack(side="right", padx=(8, 0))
        make_label(
            priv_frame, "🔒 Local  ·  No cloud",
            style="caption", text_color=COLORS["success"]
        ).pack(padx=10, pady=4)

        # Model indicator
        self._model_badge = ctk.CTkFrame(
            right,
            fg_color=COLORS["bg_tertiary"],
            corner_radius=4,
        )
        self._model_badge.pack(side="right", padx=(0, 0))
        self._model_badge_lbl = make_label(
            self._model_badge, "No model",
            style="caption", text_color=COLORS["text_secondary"]
        )
        self._model_badge_lbl.pack(padx=10, pady=4)

        # ── Panel container ────────────────────────────────────────────────
        self._panel_container = ctk.CTkFrame(
            content_wrapper,
            fg_color=COLORS["bg_primary"],
            corner_radius=0,
        )
        self._panel_container.grid(row=1, column=0, sticky="nsew")
        self._panel_container.grid_rowconfigure(0, weight=1)
        self._panel_container.grid_columnconfigure(0, weight=1)

        # Instantiate all panels (hidden until navigated to)
        self._panels: dict[str, ctk.CTkFrame] = {}

        tp = TranscriptionPanel(self._panel_container, self._transcriber)
        tp.grid(row=0, column=0, sticky="nsew")
        self._panels["transcribe"] = tp

        hp = HistoryPanel(self._panel_container)
        hp.grid(row=0, column=0, sticky="nsew")
        self._panels["history"] = hp

        sp = SettingsPanel(self._panel_container, self._transcriber)
        sp.grid(row=0, column=0, sticky="nsew")
        self._panels["settings"] = sp

        # ── Status bar ────────────────────────────────────────────────────
        self._statusbar = ctk.CTkFrame(
            self,
            fg_color=COLORS["bg_sidebar"],
            corner_radius=0,
            height=28,
        )
        self._statusbar.grid(row=1, column=0, columnspan=2, sticky="ew")
        self._statusbar.grid_propagate(False)

        status_inner = ctk.CTkFrame(self._statusbar, fg_color="transparent")
        status_inner.pack(fill="both", expand=True, padx=12)

        self._statusbar_lbl = make_label(
            status_inner, "Ready",
            style="caption", text_color=COLORS["text_muted"]
        )
        self._statusbar_lbl.pack(side="left")

        # Divider + version on right
        make_label(
            status_inner,
            f"STT v2.0  ·  Python {sys.version.split()[0]}",
            style="caption", text_color=COLORS["text_muted"]
        ).pack(side="right")

        # Poll transcriber model changes for badge
        self._poll_model_badge()

    # ── Navigation ────────────────────────────────────────────────────────────

    _PAGE_TITLES = {
        "transcribe": "Transcription Workspace",
        "history":    "Session History",
        "settings":   "Settings",
    }

    def _navigate(self, key: str) -> None:
        for k, panel in self._panels.items():
            if k == key:
                panel.tkraise()

        self._sidebar.set_active(key)
        title = self._PAGE_TITLES.get(key, key.capitalize())
        self._page_title_lbl.configure(text=title)

        # Refresh history when navigating to it
        if key == "history":
            self._panels["history"]._refresh()  # type: ignore[attr-defined]

    # ── Live badge updates ────────────────────────────────────────────────────

    def _poll_model_badge(self) -> None:
        if self._transcriber.is_loaded:
            self._model_badge_lbl.configure(
                text=f"⚡ {self._transcriber.loaded_model}  ·  {self._cfg.device.upper()}",
                text_color=COLORS["success"],
            )
        else:
            hw_label = self._cfg.get("hardware_label", "")
            if hw_label:
                self._model_badge_lbl.configure(
                    text=f"No model  ·  {self._cfg.device.upper()}",
                    text_color=COLORS["text_muted"],
                )
            else:
                self._model_badge_lbl.configure(
                    text="No model loaded",
                    text_color=COLORS["text_muted"],
                )
        self.after(2000, self._poll_model_badge)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def _on_close(self) -> None:
        try:
            self._cfg.set("window_width",  self.winfo_width())
            self._cfg.set("window_height", self.winfo_height())
        except Exception:
            pass
        try:
            self._transcriber.unload_model()
        except Exception:
            pass
        self.destroy()
