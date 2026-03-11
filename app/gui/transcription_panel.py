"""
transcription_panel.py — Primary workspace panel.

Layout
------
  ┌── Drop Zone / File Info ─────────────────────────────────────┐
  │  Drag-and-drop or Browse  ·  or  ·  Record                  │
  └──────────────────────────────────────────────────────────────┘
  ┌── Waveform + Audio Player ────────────────────────────────────┐
  │  [waveform]                                                  │
  │  ▶ ■  00:15 ──────────────────────── 01:23                  │
  └──────────────────────────────────────────────────────────────┘
  ┌── Controls ──────────────────────────────────────────────────┐
  │  Model ▼  Language ▼  Task ▼  [Timestamps]  [Diarization]  │
  │  [⚡ Transcribe]  [Cancel]  ████░░░░  25%                   │
  └──────────────────────────────────────────────────────────────┘
  ┌── Transcription Output ──────────────────────[Edit]──────────┐
  │  [SPEAKER_01] 00:01  text…                                   │
  └──────────────────────────────────────────────────────────────┘
  ┌── Intelligence Analysis ─────────────────────────────────────┐
  │  Threat language · Slang · Location references · …          │
  └──────────────────────────────────────────────────────────────┘
  [Export TXT]  [Export SRT]  [Export JSON]  [Copy All]
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from collections import defaultdict
from pathlib import Path
from tkinter import filedialog
from typing import TYPE_CHECKING

import customtkinter as ctk
import numpy as np

from app.core.analyzer import (
    AnalysisResult, CATEGORY_LABELS, CATEGORY_ORDER, TextAnalyzer,
)
from app.core.audio_handler import AudioRecorder, get_audio_duration, load_audio_file
from app.core.diarizer import Diarizer, DiarizedSegment
from app.core.file_manager import (
    AUDIO_EXTENSIONS,
    auto_filename,
    export_json,
    export_srt,
    export_txt,
    build_history_entry,
)
from app.core.transcriber import Segment, TranscriptionResult, Transcriber, LANGUAGE_OPTIONS
from app.gui.components.waveform import WaveformDisplay
from app.utils.config import get_config
from app.utils.themes import COLORS, FONTS, make_button, make_frame, make_label


# ── Speaker color palette (dark-theme accessible) ─────────────────────────────
SPEAKER_COLORS = [
    "#58A6FF",  # 00 blue
    "#3FB950",  # 01 green
    "#D29922",  # 02 amber
    "#F85149",  # 03 red
    "#BC8CFF",  # 04 purple
    "#79C0FF",  # 05 sky
    "#FFA657",  # 06 orange
    "#56D364",  # 07 mint
]

# ── Flag category color mapping ───────────────────────────────────────────────
FLAG_COLORS: dict[str, str] = {
    "threat":    "#F85149",   # red
    "important": "#D29922",   # amber
    "codeword":  "#BC8CFF",   # purple
    "slang":     "#FFA657",   # orange
    "location":  "#58A6FF",   # blue
    "time":      "#56D364",   # green
    "numeric":   "#3FB950",   # green
}

FLAG_ICONS: dict[str, str] = {
    "threat":    "⚠",
    "important": "!",
    "codeword":  "◆",
    "slang":     "~",
    "location":  "⌖",
    "time":      "◷",
    "numeric":   "#",
}


# ─── TranscriptionPanel ───────────────────────────────────────────────────────

class TranscriptionPanel(ctk.CTkFrame):

    def __init__(self, parent, transcriber: "Transcriber", **kwargs) -> None:
        super().__init__(
            parent,
            fg_color=COLORS["bg_primary"],
            corner_radius=0,
            **kwargs,
        )
        self._transcriber = transcriber
        self._cfg = get_config()

        # State
        self._audio_path: str | None = None
        self._audio_data: np.ndarray | None = None
        self._audio_sr: int = 16_000
        self._audio_duration: float = 0.0
        self._result: TranscriptionResult | None = None
        self._segments: list[Segment] = []
        self._diarized: list[DiarizedSegment] = []
        self._recording = False
        self._recorder = AudioRecorder()
        self._rec_timer_id = None
        self._rec_elapsed = 0
        self._ui_queue: queue.Queue = queue.Queue()
        self._source_name = "untitled"

        self._build()
        self._poll_ui_queue()

    # ── Build ──────────────────────────────────────────────────────────────────

    def _build(self) -> None:
        self._scroll = ctk.CTkScrollableFrame(
            self,
            fg_color=COLORS["bg_primary"],
            scrollbar_button_color=COLORS["bg_tertiary"],
            scrollbar_button_hover_color=COLORS["border"],
        )
        self._scroll.pack(fill="both", expand=True, padx=0, pady=0)

        content = self._scroll

        # ── Header ────────────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(content, fg_color="transparent")
        hdr.pack(fill="x", padx=24, pady=(20, 0))

        make_label(hdr, "Transcription Workspace", style="heading").pack(side="left")

        self._status_lbl = make_label(
            hdr, "Ready", style="small",
            text_color=COLORS["text_muted"]
        )
        self._status_lbl.pack(side="right")

        # ── Drop Zone ─────────────────────────────────────────────────────────
        self._drop_card = make_frame(content, level=1)
        self._drop_card.pack(fill="x", padx=24, pady=(12, 0))

        drop_inner = ctk.CTkFrame(self._drop_card, fg_color="transparent")
        drop_inner.pack(fill="x", padx=20, pady=16)

        # File info row (hidden until file loaded)
        self._file_info_row = ctk.CTkFrame(drop_inner, fg_color="transparent")

        self._file_icon_lbl = make_label(self._file_info_row, "🎵", style="heading")
        self._file_icon_lbl.pack(side="left", padx=(0, 10))

        file_meta = ctk.CTkFrame(self._file_info_row, fg_color="transparent")
        file_meta.pack(side="left", fill="x", expand=True)
        self._file_name_lbl = make_label(
            file_meta, "", style="body_bold",
            text_color=COLORS["text_primary"]
        )
        self._file_name_lbl.pack(anchor="w")
        self._file_dur_lbl = make_label(
            file_meta, "", style="small",
            text_color=COLORS["text_secondary"]
        )
        self._file_dur_lbl.pack(anchor="w")

        self._file_clear_btn = ctk.CTkButton(
            self._file_info_row,
            text="✕",
            width=28, height=28,
            corner_radius=14,
            fg_color=COLORS["bg_tertiary"],
            hover_color=COLORS["danger"],
            text_color=COLORS["text_secondary"],
            font=FONTS["body"],
            command=self._clear_file,
        )
        self._file_clear_btn.pack(side="right", padx=(8, 0))

        # Drop zone prompt
        self._drop_prompt = ctk.CTkFrame(drop_inner, fg_color="transparent")
        self._drop_prompt.pack(fill="x")

        prompt_icon = make_label(
            self._drop_prompt, "⬆", style="display",
            text_color=COLORS["text_muted"]
        )
        prompt_icon.pack()
        make_label(
            self._drop_prompt,
            "Drop an audio file here  ·  or  ·  Browse",
            style="body",
            text_color=COLORS["text_secondary"],
        ).pack(pady=(4, 12))

        btn_row = ctk.CTkFrame(drop_inner, fg_color="transparent")
        btn_row.pack()

        make_button(btn_row, "  Browse File", style="ghost",
                    command=self._browse_file, width=140).pack(side="left", padx=6)
        self._rec_btn = make_button(
            btn_row, "⏺  Record", style="secondary",
            command=self._toggle_record, width=140
        )
        self._rec_btn.pack(side="left", padx=6)

        self._rec_elapsed_lbl = make_label(
            btn_row, "", style="mono",
            text_color=COLORS["rec_active"]
        )
        self._rec_elapsed_lbl.pack(side="left", padx=(12, 0))

        for w in (self._drop_prompt, prompt_icon):
            w.bind("<Button-1>", lambda _: self._browse_file())
            w.configure(cursor="hand2")

        # ── Waveform + Player ─────────────────────────────────────────────────
        wf_card = make_frame(content, level=1)
        wf_card.pack(fill="x", padx=24, pady=(12, 0))
        self._waveform = WaveformDisplay(
            wf_card,
            height=110,
            on_seek=self._on_player_seek,
        )
        self._waveform.pack(fill="x", padx=4, pady=4)

        # ── Controls ──────────────────────────────────────────────────────────
        ctrl_card = make_frame(content, level=1)
        ctrl_card.pack(fill="x", padx=24, pady=(12, 0))

        ctrl_inner = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        ctrl_inner.pack(fill="x", padx=16, pady=12)

        # Row 1 — selectors + toggles
        row1 = ctk.CTkFrame(ctrl_inner, fg_color="transparent")
        row1.pack(fill="x", pady=(0, 10))

        self._model_var = ctk.StringVar(value=self._cfg.model_size)
        self._lang_var  = ctk.StringVar(value=self._cfg.language)
        self._task_var  = ctk.StringVar(value=self._cfg.task)

        self._add_selector(row1, "Model", self._model_var,
                           Transcriber.MODEL_SIZES, width=110)
        self._add_selector(row1, "Language", self._lang_var,
                           LANGUAGE_OPTIONS, width=130)
        self._add_selector(row1, "Task", self._task_var,
                           ["transcribe", "translate"], width=110)

        # Timestamps toggle
        self._ts_var = ctk.BooleanVar(value=self._cfg.show_timestamps)
        ctk.CTkCheckBox(
            row1,
            text="Timestamps",
            variable=self._ts_var,
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            border_color=COLORS["border"],
            checkmark_color=COLORS["text_primary"],
        ).pack(side="left", padx=(16, 0))

        # Word timestamps toggle
        self._word_ts_var = ctk.BooleanVar(value=self._cfg.word_timestamps)
        ctk.CTkCheckBox(
            row1,
            text="Word timestamps",
            variable=self._word_ts_var,
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            border_color=COLORS["border"],
            checkmark_color=COLORS["text_primary"],
        ).pack(side="left", padx=(12, 0))

        # Diarization toggle
        self._diarize_var = ctk.BooleanVar(
            value=bool(self._cfg.get("enable_diarization", False))
        )
        ctk.CTkCheckBox(
            row1,
            text="Diarization",
            variable=self._diarize_var,
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            border_color=COLORS["border"],
            checkmark_color=COLORS["text_primary"],
            command=lambda: self._cfg.set("enable_diarization", self._diarize_var.get()),
        ).pack(side="left", padx=(12, 0))

        # Row 2 — transcribe button + progress
        row2 = ctk.CTkFrame(ctrl_inner, fg_color="transparent")
        row2.pack(fill="x")

        self._transcribe_btn = make_button(
            row2, "⚡  Transcribe", style="primary",
            command=self._start_transcription, width=160
        )
        self._transcribe_btn.pack(side="left")

        self._cancel_btn = make_button(
            row2, "Cancel", style="ghost",
            command=self._cancel_transcription, width=90
        )
        self._cancel_btn.pack(side="left", padx=(8, 0))
        self._cancel_btn.configure(state="disabled")

        self._progress_bar = ctk.CTkProgressBar(
            row2,
            height=6,
            corner_radius=3,
            fg_color=COLORS["bg_tertiary"],
            progress_color=COLORS["accent"],
        )
        self._progress_bar.set(0)
        self._progress_bar.pack(side="left", fill="x", expand=True, padx=(16, 0))

        self._progress_lbl = make_label(
            row2, "", style="small",
            text_color=COLORS["text_muted"]
        )
        self._progress_lbl.pack(side="right", padx=(8, 0))

        # ── Transcription Output ───────────────────────────────────────────────
        out_hdr = ctk.CTkFrame(content, fg_color="transparent")
        out_hdr.pack(fill="x", padx=24, pady=(16, 0))

        make_label(out_hdr, "Transcription Output", style="subheading").pack(side="left")

        self._edit_mode_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            out_hdr,
            text="Edit mode",
            variable=self._edit_mode_var,
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["bg_tertiary"],
            progress_color=COLORS["accent"],
            button_color=COLORS["text_primary"],
            command=self._toggle_edit_mode,
        ).pack(side="right")

        self._seg_count_lbl = make_label(
            out_hdr, "", style="small",
            text_color=COLORS["text_muted"]
        )
        self._seg_count_lbl.pack(side="right", padx=(0, 16))

        out_card = make_frame(content, level=1)
        out_card.pack(fill="both", padx=24, pady=(8, 0), ipady=4)

        self._output_txt = ctk.CTkTextbox(
            out_card,
            font=FONTS["mono"],
            text_color=COLORS["text_primary"],
            fg_color=COLORS["bg_primary"],
            scrollbar_button_color=COLORS["bg_tertiary"],
            scrollbar_button_hover_color=COLORS["border"],
            height=280,
            wrap="word",
            state="disabled",
            border_width=0,
        )
        self._output_txt.pack(fill="both", expand=True, padx=8, pady=8)

        # Configure speaker color tags in output box
        for i, color in enumerate(SPEAKER_COLORS):
            self._output_txt.tag_config(f"speaker_{i}", foreground=color)
        self._output_txt.tag_config(
            "timestamp", foreground=COLORS["text_muted"]
        )

        # ── Intelligence Analysis ──────────────────────────────────────────────
        intel_hdr = ctk.CTkFrame(content, fg_color="transparent")
        intel_hdr.pack(fill="x", padx=24, pady=(16, 0))

        make_label(intel_hdr, "Intelligence Analysis", style="subheading").pack(side="left")
        self._intel_count_lbl = make_label(
            intel_hdr, "", style="small",
            text_color=COLORS["text_muted"]
        )
        self._intel_count_lbl.pack(side="right")

        intel_card = make_frame(content, level=1)
        intel_card.pack(fill="both", padx=24, pady=(8, 0), ipady=4)

        self._intel_txt = ctk.CTkTextbox(
            intel_card,
            font=FONTS["mono"],
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["bg_primary"],
            scrollbar_button_color=COLORS["bg_tertiary"],
            scrollbar_button_hover_color=COLORS["border"],
            height=180,
            wrap="word",
            state="disabled",
            border_width=0,
        )
        self._intel_txt.pack(fill="both", expand=True, padx=8, pady=8)

        # Configure category color tags
        for cat, color in FLAG_COLORS.items():
            self._intel_txt.tag_config(f"cat_{cat}", foreground=color)
        self._intel_txt.tag_config("dim", foreground=COLORS["text_muted"])
        self._intel_txt.tag_config("bold", foreground=COLORS["text_primary"])

        # ── Export buttons ─────────────────────────────────────────────────────
        export_row = ctk.CTkFrame(content, fg_color="transparent")
        export_row.pack(fill="x", padx=24, pady=(12, 24))

        self._export_txt_btn = make_button(
            export_row, "↗ Export TXT", style="ghost",
            command=lambda: self._export("txt"), width=130
        )
        self._export_txt_btn.pack(side="left", padx=(0, 8))

        self._export_srt_btn = make_button(
            export_row, "↗ Export SRT", style="ghost",
            command=lambda: self._export("srt"), width=130
        )
        self._export_srt_btn.pack(side="left", padx=(0, 8))

        self._export_json_btn = make_button(
            export_row, "↗ Export JSON", style="ghost",
            command=lambda: self._export("json"), width=130
        )
        self._export_json_btn.pack(side="left", padx=(0, 8))

        self._copy_btn = make_button(
            export_row, "⧉ Copy All", style="secondary",
            command=self._copy_all, width=110
        )
        self._copy_btn.pack(side="left")

        for btn in (self._export_txt_btn, self._export_srt_btn,
                    self._export_json_btn, self._copy_btn):
            btn.configure(state="disabled")

        self._setup_drop()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _add_selector(
        self, parent, label: str, var: ctk.StringVar,
        values: list[str], width: int = 120
    ) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(side="left", padx=(0, 12))
        make_label(frame, label, style="caption",
                   text_color=COLORS["text_muted"]).pack(anchor="w")
        ctk.CTkOptionMenu(
            frame,
            values=values,
            variable=var,
            width=width,
            height=30,
            font=FONTS["small"],
            fg_color=COLORS["bg_tertiary"],
            button_color=COLORS["bg_tertiary"],
            button_hover_color=COLORS["border"],
            dropdown_fg_color=COLORS["bg_secondary"],
            dropdown_hover_color=COLORS["bg_tertiary"],
            text_color=COLORS["text_primary"],
            dropdown_text_color=COLORS["text_primary"],
            corner_radius=6,
        ).pack()

    def _setup_drop(self) -> None:
        try:
            self._drop_card.drop_target_register("DND_Files")  # type: ignore[attr-defined]
            self._drop_card.dnd_bind("<<Drop>>", self._on_drop)  # type: ignore[attr-defined]
        except Exception:
            pass

    def _on_drop(self, event) -> None:
        path = event.data.strip().strip("{}")
        if path:
            self._load_file(path)

    # ── File operations ───────────────────────────────────────────────────────

    def _browse_file(self) -> None:
        ext_list = " ".join(f"*{e}" for e in sorted(AUDIO_EXTENSIONS))
        path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio files", ext_list), ("All files", "*.*")],
        )
        if path:
            self._load_file(path)

    def _load_file(self, path: str) -> None:
        self._audio_path = path
        self._source_name = Path(path).name
        dur = get_audio_duration(path)
        self._audio_duration = dur

        m, s = divmod(int(dur), 60)
        h, m = divmod(m, 60)
        dur_str = f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

        self._file_name_lbl.configure(text=Path(path).name)
        self._file_dur_lbl.configure(
            text=f"{dur_str}  ·  {Path(path).suffix.lstrip('.').upper()}"
        )
        self._drop_prompt.pack_forget()
        self._file_info_row.pack(fill="x")
        self._set_status(f"Loaded: {Path(path).name}")
        self._cfg.add_recent_file(path)

        # Load waveform + activate player in background
        def _load_wf():
            try:
                audio, sr = load_audio_file(path)
                self._audio_data = audio
                self._audio_sr   = sr
                self._ui_queue.put(("waveform_file", (audio, sr, dur)))
            except Exception as e:
                self._ui_queue.put(("status", f"Waveform error: {e}"))

        threading.Thread(target=_load_wf, daemon=True).start()

    def _clear_file(self) -> None:
        self._audio_path     = None
        self._audio_data     = None
        self._audio_duration = 0.0
        self._source_name    = "untitled"
        self._file_info_row.pack_forget()
        self._drop_prompt.pack(fill="x")
        self._waveform.clear()
        self._set_status("Ready")

    # ── Recording ──────────────────────────────────────────────────────────────

    def _toggle_record(self) -> None:
        if self._recording:
            self._stop_record()
        else:
            self._start_record()

    def _start_record(self) -> None:
        self._recording = True
        self._rec_elapsed = 0
        self._rec_btn.configure(
            text="■  Stop",
            fg_color=COLORS["danger"],
            hover_color=COLORS["danger_hover"],
        )
        self._waveform.start_live()
        self._recorder.start(level_callback=self._on_record_level)
        self._update_rec_timer()
        self._set_status("Recording …")

    def _stop_record(self) -> None:
        self._recording = False
        if self._rec_timer_id:
            self.after_cancel(self._rec_timer_id)
        self._rec_timer_id = None
        self._rec_elapsed_lbl.configure(text="")

        audio, sr = self._recorder.stop()
        self._waveform.stop_live()
        self._rec_btn.configure(
            text="⏺  Record",
            fg_color=COLORS["bg_tertiary"],
            hover_color=COLORS["border"],
        )

        if len(audio) < sr:
            self._set_status("Recording too short — discarded")
            return

        self._audio_data     = audio
        self._audio_sr       = sr
        self._audio_path     = None
        self._source_name    = f"recording_{int(time.time())}"
        self._audio_duration = len(audio) / sr

        self._waveform.display_file(audio, sr, self._audio_duration)
        self._waveform.set_audio_for_playback(audio, sr)

        dur = len(audio) / sr
        m, s = divmod(int(dur), 60)
        self._file_name_lbl.configure(text=f"🎙  Live Recording  ({m:02d}:{s:02d})")
        self._file_dur_lbl.configure(text="Microphone capture · WAV 16 kHz")
        self._drop_prompt.pack_forget()
        self._file_info_row.pack(fill="x")
        self._set_status(f"Recording captured — {m:02d}:{s:02d}")

    def _on_record_level(self, level: float) -> None:
        chunk = self._recorder.get_waveform_chunk(2048)
        self._waveform.push_live_chunk(chunk)

    def _update_rec_timer(self) -> None:
        if not self._recording:
            return
        elapsed = self._recorder.elapsed
        m, s = divmod(int(elapsed), 60)
        self._rec_elapsed_lbl.configure(text=f"⏱  {m:02d}:{s:02d}")
        self._rec_timer_id = self.after(500, self._update_rec_timer)

    # ── Player seek callback ───────────────────────────────────────────────────

    def _on_player_seek(self, position_sec: float) -> None:
        """Highlight the segment closest to the seek position in the output box."""
        if not self._segments:
            return
        # Find segment that contains or is nearest to position_sec
        best = min(
            self._segments,
            key=lambda s: abs(s.start - position_sec),
        )
        # Scroll output to that segment (line ~= segment index)
        try:
            line = str(best.index)
            self._output_txt.see(f"{line}.0")
        except Exception:
            pass

    # ── Transcription ─────────────────────────────────────────────────────────

    def _start_transcription(self) -> None:
        if self._audio_path is None and self._audio_data is None:
            self._set_status("No audio loaded. Browse a file or record first.")
            return

        if not self._transcriber.is_loaded:
            self._set_status(
                f"Loading model '{self._model_var.get()}' — please wait …"
            )

        self._transcribe_btn.configure(state="disabled")
        self._cancel_btn.configure(state="normal")
        self._progress_bar.set(0)
        self._clear_output()
        self._segments  = []
        self._diarized  = []
        self._result    = None

        lang = self._lang_var.get()
        if lang == "auto":
            lang = None

        def _run() -> None:
            try:
                desired = self._model_var.get()
                if (not self._transcriber.is_loaded
                        or self._transcriber.loaded_model != desired):
                    self._transcriber.load_model(
                        desired,
                        device=self._cfg.device,
                        compute_type=self._cfg.compute_type,
                        progress_cb=self._progress_cb,
                    )

                def _seg_cb(seg: Segment) -> None:
                    self._ui_queue.put(("segment", seg))

                if self._audio_path:
                    result = self._transcriber.transcribe_file(
                        self._audio_path,
                        language=lang,
                        task=self._task_var.get(),
                        beam_size=self._cfg.beam_size,
                        vad_filter=self._cfg.vad_filter,
                        word_timestamps=self._word_ts_var.get(),
                        progress_cb=self._progress_cb,
                        segment_cb=_seg_cb,
                    )
                else:
                    result = self._transcriber.transcribe_array(
                        self._audio_data,
                        self._audio_sr,
                        language=lang,
                        task=self._task_var.get(),
                        beam_size=self._cfg.beam_size,
                        vad_filter=self._cfg.vad_filter,
                        word_timestamps=self._word_ts_var.get(),
                        progress_cb=self._progress_cb,
                        segment_cb=_seg_cb,
                    )
                self._ui_queue.put(("done", result))
            except Exception as e:
                self._ui_queue.put(("error", str(e)))

        threading.Thread(target=_run, daemon=True).start()

    def _cancel_transcription(self) -> None:
        self._transcriber.cancel()
        self._set_status("Cancelled")
        self._transcribe_btn.configure(state="normal")
        self._cancel_btn.configure(state="disabled")

    def _progress_cb(self, fraction: float, message: str) -> None:
        self._ui_queue.put(("progress", (fraction, message)))

    # ── Diarization ───────────────────────────────────────────────────────────

    def _run_diarization(
        self,
        segments: list[Segment],
        audio: np.ndarray | None,
        sr: int,
        audio_path: str | None = None,
    ) -> None:
        """Run diarization in a background thread.
        Falls back to loading from audio_path if audio array is not yet available."""
        def _run():
            try:
                local_audio = audio
                local_sr    = sr
                if local_audio is None and audio_path:
                    self._ui_queue.put(("status", "Diarization: loading audio …"))
                    local_audio, local_sr = load_audio_file(audio_path)
                    self._audio_data = local_audio
                    self._audio_sr   = local_sr

                if local_audio is None or len(local_audio) == 0:
                    self._ui_queue.put(("status", "No audio available for diarization."))
                    self._ui_queue.put(("diarization_done", []))
                    return

                n_spk = int(self._cfg.get("n_speakers", 0))
                d = Diarizer(
                    n_speakers=n_spk if n_spk > 0 else None,
                    hf_token=self._cfg.get("hf_token", "") or None,
                    device=self._cfg.get("device", "cpu"),
                )
                result = d.diarize(
                    local_audio, local_sr, segments,
                    progress_cb=lambda msg: self._ui_queue.put(("status", msg)),
                )
                self._ui_queue.put(("diarization_done", result))
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._ui_queue.put(("status", f"Diarization error: {e}"))
                self._ui_queue.put(("diarization_done", []))

        threading.Thread(target=_run, daemon=True).start()

    def _run_analysis(self, segments: list) -> None:
        """Run text analysis in a background thread."""
        def _run():
            try:
                extra = self._cfg.get("custom_vocab", {})
                result = TextAnalyzer(extra_keywords=extra).analyze(segments)
                self._ui_queue.put(("analysis_done", result))
            except Exception as e:
                self._ui_queue.put(("status", f"Analysis error: {e}"))

        threading.Thread(target=_run, daemon=True).start()

    # ── UI queue ──────────────────────────────────────────────────────────────

    def _poll_ui_queue(self) -> None:
        try:
            while True:
                msg_type, payload = self._ui_queue.get_nowait()
                try:
                    self._handle_ui_msg(msg_type, payload)
                except Exception:
                    import traceback
                    traceback.print_exc()
        except queue.Empty:
            pass
        self.after(50, self._poll_ui_queue)

    def _handle_ui_msg(self, msg_type: str, payload) -> None:

        if msg_type == "progress":
            frac, msg = payload
            self._progress_bar.set(frac)
            self._progress_lbl.configure(text=msg)
            self._set_status(msg)

        elif msg_type == "segment":
            seg: Segment = payload
            self._segments.append(seg)
            self._append_segment_to_output(seg, speaker=None)
            self._seg_count_lbl.configure(
                text=f"{len(self._segments)} segments"
            )

        elif msg_type == "waveform_file":
            audio, sr, dur = payload
            self._waveform.display_file(audio, sr, dur)
            self._waveform.set_audio_for_playback(audio, sr)

        elif msg_type == "done":
            result: TranscriptionResult = payload
            self._result = result
            self._transcribe_btn.configure(state="normal")
            self._cancel_btn.configure(state="disabled")
            self._progress_bar.set(1.0)
            elapsed = result.elapsed
            lang    = result.language.upper()
            lp      = result.language_probability * 100
            self._set_status(
                f"Done — {len(result.segments)} segments  ·  "
                f"Lang: {lang} ({lp:.0f}%)  ·  {elapsed:.1f}s"
            )
            for btn in (self._export_txt_btn, self._export_srt_btn,
                        self._export_json_btn, self._copy_btn):
                btn.configure(state="normal")
            self._cfg.add_history_entry(
                build_history_entry(self._source_name, result, [])
            )

            # Kick off diarization or go straight to analysis
            if self._diarize_var.get():
                self._set_status("Running speaker diarization …")
                self._run_diarization(
                    result.segments,
                    self._audio_data,
                    self._audio_sr,
                    audio_path=self._audio_path,
                )
            else:
                self._run_analysis(result.segments)

        elif msg_type == "diarization_done":
            diarized: list[DiarizedSegment] = payload
            self._diarized = diarized
            if diarized:
                self._redraw_with_speakers(diarized)
            # Run analysis on diarized (or fall back to plain segments)
            segs_for_analysis = diarized if diarized else self._segments
            self._run_analysis(segs_for_analysis)

        elif msg_type == "analysis_done":
            analysis: AnalysisResult = payload
            self._update_intelligence_panel(analysis)

        elif msg_type == "error":
            self._set_status(f"Error: {payload}")
            self._transcribe_btn.configure(state="normal")
            self._cancel_btn.configure(state="disabled")

        elif msg_type == "status":
            self._set_status(payload)

    # ── Output text ───────────────────────────────────────────────────────────

    def _append_segment_to_output(
        self,
        seg,
        speaker: str | None = None,
        speaker_idx: int | None = None,
    ) -> None:
        self._output_txt.configure(state="normal")

        # Speaker label
        if speaker is not None:
            spk_tag = f"speaker_{(speaker_idx or 0) % len(SPEAKER_COLORS)}"
            self._output_txt.insert("end", f"[{speaker}] ", spk_tag)

        # Timestamp
        if self._ts_var.get():
            h = int(seg.start // 3600)
            m = int((seg.start % 3600) // 60)
            s = seg.start % 60
            ts = f"[{h:02d}:{m:02d}:{s:05.2f}]  " if h else f"[{m:02d}:{s:05.2f}]  "
            self._output_txt.insert("end", ts, "timestamp")

        self._output_txt.insert("end", seg.text.strip() + "\n")
        self._output_txt.configure(state="disabled")
        self._output_txt.see("end")

    def _redraw_with_speakers(self, diarized: list[DiarizedSegment]) -> None:
        """Clear and re-render all output lines with speaker labels."""
        self._output_txt.configure(state="normal")
        self._output_txt.delete("1.0", "end")
        for dseg in diarized:
            self._append_segment_to_output(
                dseg,
                speaker=dseg.speaker,
                speaker_idx=dseg.speaker_idx,
            )
        self._output_txt.configure(state="disabled")

    def _clear_output(self) -> None:
        self._output_txt.configure(state="normal")
        self._output_txt.delete("1.0", "end")
        self._output_txt.configure(state="disabled")
        self._seg_count_lbl.configure(text="")
        self._clear_intelligence()
        for btn in (self._export_txt_btn, self._export_srt_btn,
                    self._export_json_btn, self._copy_btn):
            btn.configure(state="disabled")

    def _toggle_edit_mode(self) -> None:
        state = "normal" if self._edit_mode_var.get() else "disabled"
        self._output_txt.configure(state=state)

    # ── Intelligence panel ────────────────────────────────────────────────────

    def _update_intelligence_panel(self, analysis: AnalysisResult) -> None:
        self._intel_txt.configure(state="normal")
        self._intel_txt.delete("1.0", "end")

        if not analysis.flags:
            self._intel_txt.insert("end", "No significant patterns detected.")
            self._intel_count_lbl.configure(text="0 flags")
            self._intel_txt.configure(state="disabled")
            return

        self._intel_count_lbl.configure(
            text=f"{len(analysis.flags)} flag(s)"
        )

        # Group flags by category for a clean layout
        by_cat: dict[str, list] = defaultdict(list)
        for f in analysis.flags:
            by_cat[f.category].append(f)

        first_cat = True
        for cat in CATEGORY_ORDER:
            flags = by_cat.get(cat)
            if not flags:
                continue

            if not first_cat:
                self._intel_txt.insert("end", "\n")
            first_cat = False

            icon  = FLAG_ICONS.get(cat, "•")
            label = CATEGORY_LABELS.get(cat, cat)
            color = FLAG_COLORS.get(cat, COLORS["text_secondary"])
            tag   = f"cat_{cat}"

            # Category header
            self._intel_txt.insert("end", f"{icon} {label.upper()}\n", tag)

            for f in flags:
                # Matched term
                self._intel_txt.insert("end", f"  [{f.matched}]  ", tag)
                # Context snippet
                ctx = f.context[:100].replace("\n", " ")
                self._intel_txt.insert("end", f"… {ctx}\n", "dim")

        self._intel_txt.configure(state="disabled")

    def _clear_intelligence(self) -> None:
        self._intel_txt.configure(state="normal")
        self._intel_txt.delete("1.0", "end")
        self._intel_txt.configure(state="disabled")
        self._intel_count_lbl.configure(text="")

    # ── Export ────────────────────────────────────────────────────────────────

    def _export(self, fmt: str) -> None:
        if not self._segments:
            self._set_status("Nothing to export yet.")
            return

        ext_map      = {"txt": ".txt", "srt": ".srt", "json": ".json"}
        default_name = auto_filename(self._source_name, ext_map.get(fmt, ".txt"))
        out_dir      = str(self._cfg.output_path)

        path = filedialog.asksaveasfilename(
            title=f"Export {fmt.upper()}",
            initialdir=out_dir,
            initialfile=default_name,
            defaultextension=ext_map.get(fmt, ".txt"),
            filetypes=[(f"{fmt.upper()} files", f"*{ext_map.get(fmt, '.txt')}"),
                       ("All files", "*.*")],
        )
        if not path:
            return

        try:
            if fmt == "txt":
                out = export_txt(
                    self._segments, path,
                    show_timestamps=self._ts_var.get()
                )
            elif fmt == "srt":
                out = export_srt(self._segments, path)
            elif fmt == "json" and self._result:
                out = export_json(self._result, path)
            else:
                self._set_status("Export format not available.")
                return
            self._set_status(f"Exported → {Path(out).name}")
        except Exception as e:
            self._set_status(f"Export failed: {e}")

    def _copy_all(self) -> None:
        text = self._output_txt.get("1.0", "end").strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self._set_status("Copied to clipboard ✓")

    # ── Status ────────────────────────────────────────────────────────────────

    def _set_status(self, msg: str) -> None:
        try:
            self._status_lbl.configure(text=msg)
        except Exception:
            pass
