"""
waveform.py — Waveform canvas + integrated audio player bar.

Modes
-----
  Static  — render full audio file waveform; exposes play / pause / seek.
  Live    — scrolling animation during microphone recording (no playback bar).

Player bar (static mode only)
  [ ▶/⏸ ] [ ■ ]   mm:ss ─────[slider]───── mm:ss (total)
"""

from __future__ import annotations

import threading
from collections import deque

import customtkinter as ctk
import numpy as np

# Matplotlib backend must be set before any other matplotlib import
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from app.utils.themes import COLORS, FONTS


# ─── WaveformDisplay ──────────────────────────────────────────────────────────

class WaveformDisplay(ctk.CTkFrame):
    """
    CustomTkinter frame embedding a matplotlib waveform canvas plus an
    audio player bar (play/pause, stop, seek slider, mm:ss timestamps).

    Parameters
    ----------
    parent       : parent widget
    height       : pixel height of the waveform canvas
    live_window  : seconds of audio shown during live-recording mode
    on_seek      : optional callback(position_sec) fired when user seeks
    """

    _FIG_BG   = COLORS["waveform_bg"]
    _LINE_CLR = COLORS["waveform_line"]
    _FILL_CLR = "#1F6FEB33"
    _GRID_CLR = COLORS["waveform_grid"]
    _REC_CLR  = COLORS["rec_active"]

    def __init__(
        self,
        parent,
        height: int = 120,
        live_window: float = 8.0,
        on_seek=None,
        **kwargs,
    ) -> None:
        super().__init__(
            parent,
            fg_color=self._FIG_BG,
            corner_radius=8,
            **kwargs,
        )
        self._height      = height
        self._live_window = live_window
        self._on_seek_cb  = on_seek   # external callback(pos_sec)

        # Live-recording state
        self._sample_rate  = 16_000
        self._live_mode    = False
        self._live_buf: deque[float] = deque(
            maxlen=int(live_window * self._sample_rate)
        )
        self._anim_running = False
        self._lock         = threading.Lock()

        # Playback state
        self._pb_audio:  np.ndarray | None = None
        self._pb_sr:     int   = 16_000
        self._duration:  float = 0.0
        self._playing:   bool  = False
        self._play_start_offset: float = 0.0   # seconds — where current play started
        self._playback_cursor: list[int] = [0]  # [sample_index] — shared with callback
        self._sd_stream  = None                  # sounddevice OutputStream
        self._seek_after_id = None
        self._cursor_lines: list = []

        self._build_canvas()
        self._build_player_bar()
        self._set_controls_enabled(False)

    # ══════════════════════════════════════════════════════════════════════════
    # Build
    # ══════════════════════════════════════════════════════════════════════════

    def _build_canvas(self) -> None:
        dpi   = 96
        fig_h = self._height / dpi

        self._fig = Figure(figsize=(8, fig_h), dpi=dpi, facecolor=self._FIG_BG)
        self._ax  = self._fig.add_subplot(111)
        self._configure_axes()

        # Placeholder flat line
        self._ax.plot([0, 1], [0, 0], color=self._LINE_CLR, linewidth=1.0, alpha=0.3)
        self._fig.tight_layout(pad=0.4)

        self._mpl_canvas = FigureCanvasTkAgg(self._fig, master=self)
        cw = self._mpl_canvas.get_tk_widget()
        cw.configure(bg=self._FIG_BG, highlightthickness=0)
        cw.pack(fill="both", expand=True, padx=0, pady=0)
        self._mpl_canvas.draw()

        # Click-to-seek on the canvas
        self._mpl_canvas.mpl_connect("button_press_event", self._on_canvas_click)

    def _build_player_bar(self) -> None:
        """Player controls packed directly below the matplotlib canvas."""
        bar = ctk.CTkFrame(
            self,
            fg_color=COLORS["bg_secondary"],
            corner_radius=0,
            height=36,
        )
        bar.pack(fill="x", padx=0, pady=0)
        bar.pack_propagate(False)

        # Play / Pause button
        self._play_btn = ctk.CTkButton(
            bar,
            text="▶",
            width=34,
            height=26,
            corner_radius=6,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            text_color="#FFFFFF",
            font=FONTS["small"],
            command=self._toggle_play,
            state="disabled",
        )
        self._play_btn.pack(side="left", padx=(6, 2), pady=5)

        # Stop button
        self._stop_btn = ctk.CTkButton(
            bar,
            text="■",
            width=30,
            height=26,
            corner_radius=6,
            fg_color=COLORS["bg_tertiary"],
            hover_color=COLORS["border"],
            text_color=COLORS["text_secondary"],
            font=FONTS["small"],
            command=self._stop_playback,
            state="disabled",
        )
        self._stop_btn.pack(side="left", padx=2, pady=5)

        # Current-position label
        self._pos_lbl = ctk.CTkLabel(
            bar,
            text="00:00",
            font=FONTS["mono_sm"],
            text_color=COLORS["text_secondary"],
            width=40,
        )
        self._pos_lbl.pack(side="left", padx=(6, 0))

        # Seek slider
        self._seek_slider = ctk.CTkSlider(
            bar,
            from_=0,
            to=1,
            number_of_steps=1000,
            fg_color=COLORS["bg_tertiary"],
            progress_color=COLORS["accent"],
            button_color=COLORS["accent"],
            button_hover_color=COLORS["accent_hover"],
            height=14,
            command=self._on_slider_move,
            state="disabled",
        )
        self._seek_slider.set(0)
        self._seek_slider.pack(side="left", fill="x", expand=True, padx=6, pady=5)

        # Total-duration label
        self._dur_lbl = ctk.CTkLabel(
            bar,
            text="00:00",
            font=FONTS["mono_sm"],
            text_color=COLORS["text_muted"],
            width=40,
        )
        self._dur_lbl.pack(side="left", padx=(0, 6))

    # ══════════════════════════════════════════════════════════════════════════
    # Static mode — audio file
    # ══════════════════════════════════════════════════════════════════════════

    def display_file(
        self,
        audio: np.ndarray,
        sample_rate: int = 16_000,
        duration: float | None = None,
    ) -> None:
        """Render the waveform of a loaded audio file (no playback yet)."""
        self._live_mode = False
        self._stop_live_animation()

        n   = len(audio)
        dur = duration or (n / max(sample_rate, 1))

        # Downsample for display
        max_pts = 4_000
        if n > max_pts:
            step    = n // max_pts
            display = audio[::step][:max_pts]
        else:
            display = audio

        t = np.linspace(0, dur, len(display))

        self._fig.clf()
        self._ax = self._fig.add_subplot(111)
        self._configure_axes()
        self._ax.set_xlim(0, dur)
        self._ax.fill_between(t, display, 0, color=self._FILL_CLR, linewidth=0)
        self._ax.plot(t, display, color=self._LINE_CLR, linewidth=0.8)
        self._ax.set_xlabel("seconds", color=COLORS["text_muted"], fontsize=7)
        self._fig.tight_layout(pad=0.4)
        self._mpl_canvas.draw_idle()

    def set_audio_for_playback(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> None:
        """
        Load audio data for playback.  Call after display_file() to activate
        the player controls.
        """
        self._pb_audio          = audio.astype(np.float32)
        self._pb_sr             = sample_rate
        self._duration          = len(audio) / max(sample_rate, 1)
        self._play_start_offset = 0.0
        self._playing           = False

        self._dur_lbl.configure(text=self._fmt_time(self._duration))
        self._pos_lbl.configure(text="00:00")
        self._seek_slider.set(0)
        self._play_btn.configure(text="▶")
        self._set_controls_enabled(True)

    # ══════════════════════════════════════════════════════════════════════════
    # Live mode — recording
    # ══════════════════════════════════════════════════════════════════════════

    def start_live(self, sample_rate: int = 16_000) -> None:
        """Switch to live-recording mode and start animation."""
        self._sample_rate = sample_rate
        self._live_buf    = deque(maxlen=int(self._live_window * sample_rate))
        self._live_mode   = True
        self._anim_running = True
        self._set_controls_enabled(False)

        self._fig.clf()
        self._ax = self._fig.add_subplot(111)
        self._configure_axes()
        self._ax.set_xlabel("seconds (live)", color=COLORS["text_muted"], fontsize=7)
        self._fig.tight_layout(pad=0.4)
        self._mpl_canvas.draw()

        self._animate_live()

    def push_live_chunk(self, chunk: np.ndarray) -> None:
        if not self._live_mode:
            return
        flat = chunk.flatten()
        with self._lock:
            self._live_buf.extend(flat)

    def stop_live(self) -> None:
        self._live_mode = False
        self._stop_live_animation()

    def _animate_live(self) -> None:
        if not self._anim_running:
            return

        with self._lock:
            data = np.array(self._live_buf, dtype=np.float32)

        if len(data) > 0:
            t = np.linspace(0, self._live_window, len(data))
            self._ax.cla()
            self._configure_axes()
            self._ax.set_xlabel("seconds (live)", color=COLORS["text_muted"], fontsize=7)
            self._ax.fill_between(t, data, 0, color=self._FILL_CLR, linewidth=0)
            self._ax.plot(t, data, color=self._REC_CLR, linewidth=0.9)
            self._ax.set_xlim(0, self._live_window)
            self._mpl_canvas.draw_idle()

        if self._anim_running:
            self.after(80, self._animate_live)

    def _stop_live_animation(self) -> None:
        self._anim_running = False

    # ══════════════════════════════════════════════════════════════════════════
    # Playback controls
    # ══════════════════════════════════════════════════════════════════════════
    #
    # Uses sd.OutputStream with a streaming callback instead of sd.play().
    # Benefits:
    #   • Audio is delivered in small chunks (blocksize samples) — no buffering
    #     artefacts or OS-scheduling glitches that caused choppiness.
    #   • Position is tracked by the actual sample counter written so far,
    #     not by wall-clock time — perfectly accurate.
    #   • Seeking while playing only updates _playback_cursor[0]; the stream
    #     continues without any stop/restart gap.

    _BLOCKSIZE = 4096   # samples per callback (~256 ms at 16 kHz)

    def _toggle_play(self) -> None:
        if self._playing:
            self._pause_playback()
        else:
            self._start_playback()

    def _start_playback(self) -> None:
        if self._pb_audio is None:
            return

        import sounddevice as sd

        self._close_stream()

        # Clamp start position
        start_sample = int(max(0.0, min(self._play_start_offset, self._duration)) * self._pb_sr)
        if start_sample >= len(self._pb_audio):
            start_sample = 0
            self._play_start_offset = 0.0

        self._playback_cursor[0] = start_sample
        self._playing = True
        self._play_btn.configure(text="⏸")

        # Capture references so the callback closure is self-contained
        audio   = self._pb_audio
        cursor  = self._playback_cursor   # mutable list — shared with callback
        blk     = self._BLOCKSIZE

        def _callback(outdata, frames, time_info, status):
            pos       = cursor[0]
            remaining = len(audio) - pos
            if remaining <= 0:
                outdata[:] = 0.0
                raise sd.CallbackStop()
            n = min(frames, remaining)
            outdata[:n, 0]  = audio[pos : pos + n]
            if n < frames:
                outdata[n:] = 0.0
            cursor[0] = pos + n

        def _on_finished():
            # Called from the sounddevice thread — schedule UI update on main thread
            self.after(0, self._on_playback_ended)

        self._sd_stream = sd.OutputStream(
            samplerate=self._pb_sr,
            channels=1,
            dtype="float32",
            blocksize=blk,
            callback=_callback,
            finished_callback=_on_finished,
        )
        self._sd_stream.start()
        self._poll_playback()

    def _pause_playback(self) -> None:
        pos = self._get_position()
        self._close_stream()
        self._playing           = False
        self._play_start_offset = pos
        self._play_btn.configure(text="▶")

    def _stop_playback(self) -> None:
        self._close_stream()
        self._playing             = False
        self._play_start_offset   = 0.0
        self._playback_cursor[0]  = 0
        self._play_btn.configure(text="▶")
        self._seek_slider.set(0)
        self._pos_lbl.configure(text="00:00")
        self.draw_cursor(0.0, self._duration)

    def _on_playback_ended(self) -> None:
        """Called on main thread when the stream finishes naturally."""
        if not self._playing:
            return
        self._close_stream()
        self._playing             = False
        self._play_start_offset   = 0.0
        self._playback_cursor[0]  = 0
        self._play_btn.configure(text="▶")
        self._seek_slider.set(0)
        self._pos_lbl.configure(text="00:00")
        self.draw_cursor(0.0, self._duration)

    def _close_stream(self) -> None:
        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None

    def _get_position(self) -> float:
        """Current playback position in seconds (sample-accurate)."""
        return self._playback_cursor[0] / max(self._pb_sr, 1)

    def _poll_playback(self) -> None:
        if not self._playing:
            return

        pos  = self._get_position()
        frac = pos / self._duration if self._duration > 0 else 0.0
        self._seek_slider.set(min(frac, 1.0))
        self._pos_lbl.configure(text=self._fmt_time(pos))
        self.draw_cursor(pos, self._duration)

        self.after(80, self._poll_playback)   # ~12 fps UI refresh

    # ── Seek ──────────────────────────────────────────────────────────────────

    def _on_slider_move(self, value: float) -> None:
        """Called continuously as slider is dragged."""
        target_sec = float(value) * self._duration
        self._pos_lbl.configure(text=self._fmt_time(target_sec))
        self.draw_cursor(target_sec, self._duration)

        # Debounce: commit seek 150 ms after last drag event
        if self._seek_after_id is not None:
            try:
                self.after_cancel(self._seek_after_id)
            except Exception:
                pass
        self._seek_after_id = self.after(150, lambda: self._do_seek(target_sec))

    def _do_seek(self, target_sec: float) -> None:
        """
        Seek to target_sec.  When playing, the stream cursor is updated
        atomically — no stop/restart, so playback is seamless.
        """
        target_sample = int(max(0.0, min(target_sec, self._duration)) * self._pb_sr)
        self._play_start_offset  = target_sec
        self._playback_cursor[0] = target_sample   # atomic for CPython GIL

        self._pos_lbl.configure(text=self._fmt_time(target_sec))
        self.draw_cursor(target_sec, self._duration)

        if self._on_seek_cb:
            try:
                self._on_seek_cb(target_sec)
            except Exception:
                pass

    def _on_canvas_click(self, event) -> None:
        """Click on the waveform itself to seek."""
        if event.inaxes != self._ax or self._duration <= 0 or self._live_mode:
            return
        pos  = float(event.xdata)
        frac = max(0.0, min(pos / self._duration, 1.0))
        self._seek_slider.set(frac)
        self._do_seek(pos)

    # ══════════════════════════════════════════════════════════════════════════
    # External API — cursor drawing
    # ══════════════════════════════════════════════════════════════════════════

    def draw_cursor(self, position: float, total: float) -> None:
        """Draw a vertical playback cursor at `position` seconds."""
        if self._live_mode or total <= 0:
            return
        for line in self._cursor_lines:
            try:
                line.remove()
            except Exception:
                pass
        self._cursor_lines = [
            self._ax.axvline(
                x=position,
                color="#FFFFFF",
                linewidth=0.8,
                alpha=0.7,
                zorder=5,
            )
        ]
        self._mpl_canvas.draw_idle()

    # ══════════════════════════════════════════════════════════════════════════
    # Clear / reset
    # ══════════════════════════════════════════════════════════════════════════

    def clear(self) -> None:
        """Reset to blank state and disable player controls."""
        self._close_stream()
        self._stop_live_animation()
        self._live_mode           = False
        self._live_buf.clear()
        self._playing             = False
        self._pb_audio            = None
        self._duration            = 0.0
        self._play_start_offset   = 0.0
        self._playback_cursor[0]  = 0
        self._cursor_lines        = []

        self._fig.clf()
        self._ax = self._fig.add_subplot(111)
        self._configure_axes()
        self._ax.plot([0, 1], [0, 0], color=self._LINE_CLR, linewidth=1.0, alpha=0.3)
        self._fig.tight_layout(pad=0.4)
        self._mpl_canvas.draw_idle()

        self._play_btn.configure(text="▶")
        self._seek_slider.set(0)
        self._pos_lbl.configure(text="00:00")
        self._dur_lbl.configure(text="00:00")
        self._set_controls_enabled(False)

    # ══════════════════════════════════════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════════════════════════════════════

    def _configure_axes(self) -> None:
        ax = self._ax
        ax.set_facecolor(self._FIG_BG)
        ax.tick_params(colors=COLORS["text_muted"], labelsize=7)
        ax.yaxis.set_visible(False)
        for spine in ax.spines.values():
            spine.set_color(COLORS["border_muted"])
            spine.set_linewidth(0.5)
        ax.grid(axis="x", color=self._GRID_CLR, linewidth=0.4, alpha=0.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1.0, 1.0)

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self._play_btn.configure(state=state)
        self._stop_btn.configure(state=state)
        self._seek_slider.configure(state=state)

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        """Format seconds as mm:ss."""
        s = max(0, int(seconds))
        m, s = divmod(s, 60)
        return f"{m:02d}:{s:02d}"
