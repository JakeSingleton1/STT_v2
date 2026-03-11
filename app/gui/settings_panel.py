"""
settings_panel.py — Model, device, output, UI, diarization, and vocabulary preferences.
"""

from __future__ import annotations

import threading
from tkinter import filedialog

import customtkinter as ctk

from app.core.diarizer import Diarizer
from app.core.transcriber import Transcriber, LANGUAGE_OPTIONS
from app.utils.config import get_config
from app.utils.themes import COLORS, FONTS, make_button, make_frame, make_label

# Maps human-readable category labels → config/analyzer key
_VOCAB_CATEGORIES: dict[str, str] = {
    "Urgency / Priority": "important",
    "Threat Language":    "threat",
    "Drug Slang":         "slang",
    "Gang Codewords":     "codeword",
}


class SettingsPanel(ctk.CTkFrame):

    def __init__(self, parent, transcriber: Transcriber, **kwargs) -> None:
        super().__init__(
            parent,
            fg_color=COLORS["bg_primary"],
            corner_radius=0,
            **kwargs,
        )
        self._cfg = get_config()
        self._transcriber = transcriber
        self._build()

    # ── Build ──────────────────────────────────────────────────────────────────

    def _build(self) -> None:
        scroll = ctk.CTkScrollableFrame(
            self,
            fg_color=COLORS["bg_primary"],
            scrollbar_button_color=COLORS["bg_tertiary"],
            scrollbar_button_hover_color=COLORS["border"],
        )
        scroll.pack(fill="both", expand=True)
        c = scroll

        make_label(c, "Settings", style="heading").pack(
            anchor="w", padx=24, pady=(20, 4)
        )
        make_label(
            c, "Changes apply to the next transcription.",
            style="small", text_color=COLORS["text_muted"]
        ).pack(anchor="w", padx=24, pady=(0, 16))

        # ── Transcription Engine ────────────────────────────────────────────
        self._section(c, "⚡  Transcription Engine")
        card = make_frame(c, level=1)
        card.pack(fill="x", padx=24, pady=(6, 0))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=20, pady=16)

        self._model_var   = ctk.StringVar(value=self._cfg.model_size)
        self._device_var  = ctk.StringVar(value=self._cfg.device)
        self._compute_var = ctk.StringVar(value=self._cfg.compute_type)
        self._beam_var    = ctk.IntVar(value=self._cfg.beam_size)
        self._vad_var     = ctk.BooleanVar(value=self._cfg.vad_filter)

        grid = ctk.CTkFrame(inner, fg_color="transparent")
        grid.pack(fill="x")
        grid.columnconfigure((0, 1, 2), weight=1, pad=8)

        self._option_field(grid, 0, 0, "Whisper Model",
            self._model_var, Transcriber.MODEL_SIZES)
        self._option_field(grid, 0, 1, "Device",
            self._device_var, ["cpu", "cuda"])
        self._option_field(grid, 0, 2, "Compute Type",
            self._compute_var, ["int8", "int8_float16", "float16", "float32"])

        beam_row = ctk.CTkFrame(inner, fg_color="transparent")
        beam_row.pack(fill="x", pady=(12, 0))
        make_label(beam_row, "Beam size", style="small",
                   text_color=COLORS["text_muted"]).pack(side="left")
        self._beam_slider = ctk.CTkSlider(
            beam_row,
            from_=1, to=10,
            number_of_steps=9,
            variable=self._beam_var,
            width=200,
            progress_color=COLORS["accent"],
            button_color=COLORS["accent"],
            button_hover_color=COLORS["accent_hover"],
            fg_color=COLORS["bg_tertiary"],
        )
        self._beam_slider.pack(side="left", padx=(12, 8))
        self._beam_lbl = make_label(
            beam_row, str(self._cfg.beam_size), style="mono",
            text_color=COLORS["text_secondary"]
        )
        self._beam_lbl.pack(side="left")
        self._beam_var.trace_add("write", self._update_beam_label)

        vad_row = ctk.CTkFrame(inner, fg_color="transparent")
        vad_row.pack(fill="x", pady=(10, 0))
        ctk.CTkCheckBox(
            vad_row,
            text="Voice Activity Detection (VAD) filter  —  skips silent regions",
            variable=self._vad_var,
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            border_color=COLORS["border"],
            checkmark_color=COLORS["text_primary"],
        ).pack(side="left")

        btn_row = ctk.CTkFrame(inner, fg_color="transparent")
        btn_row.pack(fill="x", pady=(14, 0))
        make_button(
            btn_row, "Load / Reload Model", style="primary",
            command=self._load_model, width=180
        ).pack(side="left")
        self._model_status_lbl = make_label(
            btn_row, self._model_loaded_text(),
            style="small", text_color=COLORS["text_muted"]
        )
        self._model_status_lbl.pack(side="left", padx=(14, 0))

        # ── Output ─────────────────────────────────────────────────────────
        self._section(c, "📁  Output")
        out_card = make_frame(c, level=1)
        out_card.pack(fill="x", padx=24, pady=(6, 0))
        out_inner = ctk.CTkFrame(out_card, fg_color="transparent")
        out_inner.pack(fill="x", padx=20, pady=16)

        self._outdir_var = ctk.StringVar(value=self._cfg.output_dir)
        make_label(out_inner, "Export directory", style="small",
                   text_color=COLORS["text_muted"]).pack(anchor="w")
        dir_entry_row = ctk.CTkFrame(out_inner, fg_color="transparent")
        dir_entry_row.pack(fill="x", pady=(4, 0))
        ctk.CTkEntry(
            dir_entry_row,
            textvariable=self._outdir_var,
            font=FONTS["small"],
            fg_color=COLORS["bg_tertiary"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"],
            height=32,
        ).pack(side="left", fill="x", expand=True)
        make_button(
            dir_entry_row, "Browse", style="ghost",
            command=self._browse_outdir, width=80
        ).pack(side="left", padx=(8, 0))

        # ── Default Transcription Options ───────────────────────────────────
        self._section(c, "🔧  Default Transcription Options")
        opt_card = make_frame(c, level=1)
        opt_card.pack(fill="x", padx=24, pady=(6, 0))
        opt_inner = ctk.CTkFrame(opt_card, fg_color="transparent")
        opt_inner.pack(fill="x", padx=20, pady=16)

        self._lang_var = ctk.StringVar(value=self._cfg.language)
        self._task_var = ctk.StringVar(value=self._cfg.task)
        self._ts_var   = ctk.BooleanVar(value=self._cfg.show_timestamps)
        self._wts_var  = ctk.BooleanVar(value=self._cfg.word_timestamps)

        opt_grid = ctk.CTkFrame(opt_inner, fg_color="transparent")
        opt_grid.pack(fill="x")
        self._option_field(opt_grid, 0, 0, "Default Language",
                           self._lang_var, LANGUAGE_OPTIONS)
        self._option_field(opt_grid, 0, 1, "Default Task",
                           self._task_var, ["transcribe", "translate"])

        cb_row = ctk.CTkFrame(opt_inner, fg_color="transparent")
        cb_row.pack(fill="x", pady=(10, 0))
        for text, var in [
            ("Show timestamps in output", self._ts_var),
            ("Word-level timestamps",     self._wts_var),
        ]:
            ctk.CTkCheckBox(
                cb_row, text=text, variable=var,
                font=FONTS["small"],
                text_color=COLORS["text_secondary"],
                fg_color=COLORS["accent"],
                hover_color=COLORS["accent_hover"],
                border_color=COLORS["border"],
                checkmark_color=COLORS["text_primary"],
            ).pack(side="left", padx=(0, 20))

        # ── Speaker Diarization ─────────────────────────────────────────────
        self._section(c, "🎙  Speaker Diarization")
        dia_card = make_frame(c, level=1)
        dia_card.pack(fill="x", padx=24, pady=(6, 0))
        dia_inner = ctk.CTkFrame(dia_card, fg_color="transparent")
        dia_inner.pack(fill="x", padx=20, pady=16)

        # HF token
        make_label(dia_inner, "HuggingFace Token", style="small",
                   text_color=COLORS["text_muted"]).pack(anchor="w")
        make_label(
            dia_inner,
            "Required for pyannote.audio.  Generate a token at huggingface.co/settings/tokens\n"
            "and accept the user agreement at huggingface.co/pyannote/speaker-diarization-community-1.",
            style="caption",
            text_color=COLORS["text_muted"],
        ).pack(anchor="w", pady=(2, 6))

        self._hf_token_var = ctk.StringVar(value=self._cfg.get("hf_token", ""))
        token_entry_row = ctk.CTkFrame(dia_inner, fg_color="transparent")
        token_entry_row.pack(fill="x")
        ctk.CTkEntry(
            token_entry_row,
            textvariable=self._hf_token_var,
            placeholder_text="hf_xxxxxxxxxxxxxxxxxxxx",
            show="*",
            font=FONTS["small"],
            fg_color=COLORS["bg_tertiary"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"],
            height=32,
        ).pack(side="left", fill="x", expand=True)
        make_button(
            token_entry_row, "Test Token", style="ghost",
            command=self._test_hf_token, width=100
        ).pack(side="left", padx=(8, 0))

        # Token test status
        self._token_status_lbl = make_label(
            dia_inner, "", style="small", text_color=COLORS["text_muted"]
        )
        self._token_status_lbl.pack(anchor="w", pady=(4, 0))

        # Load diarization model button + status
        dia_btn_row = ctk.CTkFrame(dia_inner, fg_color="transparent")
        dia_btn_row.pack(fill="x", pady=(10, 0))
        make_button(
            dia_btn_row, "Load Diarization Model", style="secondary",
            command=self._load_diarization_model, width=200
        ).pack(side="left")
        self._dia_status_lbl = make_label(
            dia_btn_row, "Not loaded", style="small",
            text_color=COLORS["text_muted"]
        )
        self._dia_status_lbl.pack(side="left", padx=(14, 0))

        # Speaker count
        spk_row = ctk.CTkFrame(dia_inner, fg_color="transparent")
        spk_row.pack(fill="x", pady=(12, 0))
        make_label(spk_row, "Speaker count", style="small",
                   text_color=COLORS["text_muted"]).pack(side="left")
        self._n_speakers_var = ctk.StringVar(
            value=str(self._cfg.get("n_speakers", 0))
        )
        ctk.CTkEntry(
            spk_row,
            textvariable=self._n_speakers_var,
            placeholder_text="0",
            width=60,
            font=FONTS["small"],
            fg_color=COLORS["bg_tertiary"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"],
            height=28,
        ).pack(side="left", padx=(10, 0))
        make_label(spk_row, "0 = auto-detect", style="caption",
                   text_color=COLORS["text_muted"]).pack(side="left", padx=(8, 0))

        # ── Intelligence Vocabulary ─────────────────────────────────────────
        self._section(c, "🔬  Intelligence Vocabulary")
        vocab_card = make_frame(c, level=1)
        vocab_card.pack(fill="x", padx=24, pady=(6, 0))
        vocab_inner = ctk.CTkFrame(vocab_card, fg_color="transparent")
        vocab_inner.pack(fill="x", padx=20, pady=16)

        make_label(
            vocab_inner,
            "Custom terms are merged with built-in keyword sets at analysis time.",
            style="caption", text_color=COLORS["text_muted"],
        ).pack(anchor="w", pady=(0, 10))

        # Category selector
        cat_row = ctk.CTkFrame(vocab_inner, fg_color="transparent")
        cat_row.pack(fill="x", pady=(0, 8))
        make_label(cat_row, "Category", style="small",
                   text_color=COLORS["text_muted"]).pack(side="left")
        self._vocab_cat_var = ctk.StringVar(
            value=list(_VOCAB_CATEGORIES.keys())[0]
        )
        ctk.CTkOptionMenu(
            cat_row,
            values=list(_VOCAB_CATEGORIES.keys()),
            variable=self._vocab_cat_var,
            width=200,
            font=FONTS["small"],
            fg_color=COLORS["bg_tertiary"],
            button_color=COLORS["bg_tertiary"],
            button_hover_color=COLORS["border"],
            dropdown_fg_color=COLORS["bg_secondary"],
            dropdown_hover_color=COLORS["bg_tertiary"],
            text_color=COLORS["text_primary"],
            dropdown_text_color=COLORS["text_primary"],
            height=30,
            corner_radius=6,
            command=lambda _: self._refresh_vocab_display(),
        ).pack(side="left", padx=(10, 0))

        # Add term
        add_row = ctk.CTkFrame(vocab_inner, fg_color="transparent")
        add_row.pack(fill="x", pady=(0, 6))
        make_label(add_row, "Add term", style="small",
                   text_color=COLORS["text_muted"]).pack(side="left")
        self._vocab_add_var = ctk.StringVar()
        ctk.CTkEntry(
            add_row,
            textvariable=self._vocab_add_var,
            placeholder_text="e.g. burner phone",
            font=FONTS["small"],
            fg_color=COLORS["bg_tertiary"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"],
            height=28,
        ).pack(side="left", fill="x", expand=True, padx=(10, 8))
        make_button(add_row, "+ Add", style="primary",
                    command=self._add_vocab_term, width=70).pack(side="left")

        # Remove term
        rem_row = ctk.CTkFrame(vocab_inner, fg_color="transparent")
        rem_row.pack(fill="x", pady=(0, 8))
        make_label(rem_row, "Remove term", style="small",
                   text_color=COLORS["text_muted"]).pack(side="left")
        self._vocab_rem_var = ctk.StringVar()
        ctk.CTkEntry(
            rem_row,
            textvariable=self._vocab_rem_var,
            placeholder_text="exact term to remove",
            font=FONTS["small"],
            fg_color=COLORS["bg_tertiary"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"],
            height=28,
        ).pack(side="left", fill="x", expand=True, padx=(10, 8))
        make_button(rem_row, "Remove", style="ghost",
                    command=self._remove_vocab_term, width=80).pack(side="left")

        # Current terms display
        make_label(vocab_inner, "Custom terms for selected category:",
                   style="caption", text_color=COLORS["text_muted"]).pack(anchor="w")
        disp_row = ctk.CTkFrame(vocab_inner, fg_color="transparent")
        disp_row.pack(fill="x", pady=(4, 0))
        self._vocab_display = ctk.CTkTextbox(
            disp_row,
            font=FONTS["mono_sm"],
            text_color=COLORS["text_secondary"],
            fg_color=COLORS["bg_tertiary"],
            height=80,
            wrap="word",
            state="disabled",
            border_width=0,
        )
        self._vocab_display.pack(side="left", fill="x", expand=True)
        make_button(disp_row, "Clear All", style="ghost",
                    command=self._clear_vocab_terms, width=80).pack(
            side="left", padx=(8, 0), anchor="n"
        )
        self._refresh_vocab_display()

        # ── Save / Reset ────────────────────────────────────────────────────
        action_row = ctk.CTkFrame(c, fg_color="transparent")
        action_row.pack(fill="x", padx=24, pady=(20, 24))
        make_button(action_row, "Save Settings", style="primary",
                    command=self._save, width=150).pack(side="left")
        make_button(action_row, "Reset Defaults", style="ghost",
                    command=self._reset, width=140).pack(side="left", padx=(10, 0))
        self._save_lbl = make_label(
            action_row, "", style="small", text_color=COLORS["success"]
        )
        self._save_lbl.pack(side="left", padx=(14, 0))

    # ── Widget helpers ─────────────────────────────────────────────────────────

    def _section(self, parent, title: str) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", padx=24, pady=(20, 0))
        make_label(frame, title, style="subheading",
                   text_color=COLORS["text_secondary"]).pack(side="left")
        ctk.CTkFrame(frame, height=1,
                     fg_color=COLORS["border_muted"]).pack(
            side="left", fill="x", expand=True, padx=(12, 0)
        )

    def _option_field(
        self, parent, row: int, col: int,
        label: str, var: ctk.StringVar, values: list[str]
    ) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=col, sticky="nsew", padx=(0, 12), pady=4)
        make_label(frame, label, style="caption",
                   text_color=COLORS["text_muted"]).pack(anchor="w")
        ctk.CTkOptionMenu(
            frame, values=values, variable=var,
            font=FONTS["small"],
            fg_color=COLORS["bg_tertiary"],
            button_color=COLORS["bg_tertiary"],
            button_hover_color=COLORS["border"],
            dropdown_fg_color=COLORS["bg_secondary"],
            dropdown_hover_color=COLORS["bg_tertiary"],
            text_color=COLORS["text_primary"],
            dropdown_text_color=COLORS["text_primary"],
            height=30, corner_radius=6,
        ).pack(fill="x")

    # ── Vocabulary helpers ─────────────────────────────────────────────────────

    def _current_vocab_key(self) -> str:
        return _VOCAB_CATEGORIES.get(self._vocab_cat_var.get(), "important")

    def _refresh_vocab_display(self) -> None:
        vocab = self._cfg.get("custom_vocab", {})
        terms = vocab.get(self._current_vocab_key(), [])
        self._vocab_display.configure(state="normal")
        self._vocab_display.delete("1.0", "end")
        self._vocab_display.insert(
            "end", "\n".join(terms) if terms else "(none)"
        )
        self._vocab_display.configure(state="disabled")

    def _add_vocab_term(self) -> None:
        term = self._vocab_add_var.get().strip().lower()
        if not term:
            return
        key   = self._current_vocab_key()
        vocab = dict(self._cfg.get("custom_vocab", {}))
        terms = list(vocab.get(key, []))
        if term not in terms:
            terms.append(term)
            vocab[key] = terms
            self._cfg.set("custom_vocab", vocab)
        self._vocab_add_var.set("")
        self._refresh_vocab_display()

    def _remove_vocab_term(self) -> None:
        term = self._vocab_rem_var.get().strip().lower()
        if not term:
            return
        key   = self._current_vocab_key()
        vocab = dict(self._cfg.get("custom_vocab", {}))
        terms = list(vocab.get(key, []))
        if term in terms:
            terms.remove(term)
            vocab[key] = terms
            self._cfg.set("custom_vocab", vocab)
        self._vocab_rem_var.set("")
        self._refresh_vocab_display()

    def _clear_vocab_terms(self) -> None:
        key   = self._current_vocab_key()
        vocab = dict(self._cfg.get("custom_vocab", {}))
        vocab[key] = []
        self._cfg.set("custom_vocab", vocab)
        self._refresh_vocab_display()

    # ── Actions ────────────────────────────────────────────────────────────────

    def _update_beam_label(self, *_) -> None:
        self._beam_lbl.configure(text=str(self._beam_var.get()))

    def _browse_outdir(self) -> None:
        path = filedialog.askdirectory(
            title="Select Export Directory",
            initialdir=self._outdir_var.get(),
        )
        if path:
            self._outdir_var.set(path)

    def _test_hf_token(self) -> None:
        token = self._hf_token_var.get().strip()
        if not token:
            self._token_status_lbl.configure(
                text="Enter a token first.", text_color=COLORS["warning"]
            )
            return
        self._token_status_lbl.configure(
            text="Testing token …", text_color=COLORS["text_muted"]
        )
        self.update_idletasks()

        def _do():
            try:
                Diarizer.validate_token(token)
                self.after(0, lambda: self._token_status_lbl.configure(
                    text="✓ Token valid — model agreements accepted.",
                    text_color=COLORS["success"],
                ))
            except Exception as e:
                msg = str(e)
                if "401" in msg or "credentials" in msg.lower():
                    msg = "Invalid token. Check huggingface.co/settings/tokens."
                elif "403" in msg or "agreement" in msg.lower() or "gated" in msg.lower():
                    msg = "Accept the user agreement at huggingface.co/pyannote/speaker-diarization-community-1."
                else:
                    msg = f"Error: {e}"
                self.after(0, lambda m=msg: self._token_status_lbl.configure(
                    text=m, text_color=COLORS["danger"],
                ))

        threading.Thread(target=_do, daemon=True).start()

    def _load_diarization_model(self) -> None:
        token = self._hf_token_var.get().strip()
        if not token:
            self._dia_status_lbl.configure(
                text="Enter a HuggingFace token first.", text_color=COLORS["warning"]
            )
            return
        self._dia_status_lbl.configure(
            text="Loading …", text_color=COLORS["warning"]
        )
        self.update_idletasks()

        def _do():
            try:
                device = self._device_var.get()
                d = Diarizer(hf_token=token, device=device)
                d.load()
                self.after(0, lambda: self._dia_status_lbl.configure(
                    text="✓ Ready", text_color=COLORS["success"],
                ))
            except Exception as e:
                msg = str(e)
                if "401" in msg or "credentials" in msg.lower():
                    msg = "Invalid token."
                elif "403" in msg or "gated" in msg.lower() or "agreement" in msg.lower():
                    msg = "Accept model agreements on HuggingFace first."
                else:
                    msg = f"Error: {e}"
                self.after(0, lambda m=msg: self._dia_status_lbl.configure(
                    text=m, text_color=COLORS["danger"],
                ))

        threading.Thread(target=_do, daemon=True).start()

    def _load_model(self) -> None:
        size    = self._model_var.get()
        device  = self._device_var.get()
        compute = self._compute_var.get()
        self._model_status_lbl.configure(
            text=f"Loading '{size}' …", text_color=COLORS["warning"]
        )
        self.update_idletasks()

        def _do():
            try:
                self._transcriber.load_model(size, device=device,
                                              compute_type=compute)
                self.after(0, lambda: self._model_status_lbl.configure(
                    text=self._model_loaded_text(),
                    text_color=COLORS["success"],
                ))
            except Exception as e:
                self.after(0, lambda: self._model_status_lbl.configure(
                    text=f"Error: {e}",
                    text_color=COLORS["danger"],
                ))

        threading.Thread(target=_do, daemon=True).start()

    def _save(self) -> None:
        self._cfg.set("model_size",       self._model_var.get())
        self._cfg.set("device",           self._device_var.get())
        self._cfg.set("compute_type",     self._compute_var.get())
        self._cfg.set("beam_size",        self._beam_var.get())
        self._cfg.set("vad_filter",       self._vad_var.get())
        self._cfg.set("output_dir",       self._outdir_var.get())
        self._cfg.set("language",         self._lang_var.get())
        self._cfg.set("task",             self._task_var.get())
        self._cfg.set("show_timestamps",  self._ts_var.get())
        self._cfg.set("word_timestamps",  self._wts_var.get())
        self._cfg.set("hf_token",         self._hf_token_var.get().strip())
        try:
            self._cfg.set("n_speakers",   int(self._n_speakers_var.get()))
        except ValueError:
            self._cfg.set("n_speakers",   0)
        self._save_lbl.configure(text="✓ Saved")
        self.after(2000, lambda: self._save_lbl.configure(text=""))

    def _reset(self) -> None:
        self._cfg.reset_to_defaults()
        self._model_var.set(self._cfg.model_size)
        self._device_var.set(self._cfg.device)
        self._compute_var.set(self._cfg.compute_type)
        self._beam_var.set(self._cfg.beam_size)
        self._vad_var.set(self._cfg.vad_filter)
        self._outdir_var.set(self._cfg.output_dir)
        self._lang_var.set(self._cfg.language)
        self._task_var.set(self._cfg.task)
        self._ts_var.set(self._cfg.show_timestamps)
        self._wts_var.set(self._cfg.word_timestamps)
        self._hf_token_var.set(self._cfg.get("hf_token", ""))
        self._n_speakers_var.set(str(self._cfg.get("n_speakers", 0)))
        self._refresh_vocab_display()
        self._save_lbl.configure(text="✓ Reset to defaults")
        self.after(2000, lambda: self._save_lbl.configure(text=""))

    def _model_loaded_text(self) -> str:
        if self._transcriber.is_loaded:
            return f"✓ '{self._transcriber.loaded_model}' loaded"
        return "No model loaded"
