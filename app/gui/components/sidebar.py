"""
sidebar.py — Collapsible icon navigation sidebar.

Each nav item shows an icon glyph + optional label.  Active state is highlighted
with the accent colour.  Clicking an item fires a callback with the page key.
"""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk
from app.utils.themes import COLORS, FONTS

# ─── Navigation items definition ──────────────────────────────────────────────

NAV_ITEMS = [
    {"key": "transcribe", "icon": "⚡", "label": "Transcribe"},
    {"key": "history",    "icon": "🕐", "label": "History"},
    {"key": "settings",   "icon": "⚙",  "label": "Settings"},
]

# ─── SidebarButton ────────────────────────────────────────────────────────────

class SidebarButton(ctk.CTkFrame):
    """
    A single navigation button with icon, optional label, and active indicator.
    """

    _ICON_FONT  = ("Segoe UI Emoji", 18)
    _LABEL_FONT = FONTS["small"]

    def __init__(
        self,
        parent,
        key: str,
        icon: str,
        label: str,
        on_click: Callable[[str], None],
        **kwargs,
    ) -> None:
        super().__init__(
            parent,
            fg_color="transparent",
            corner_radius=8,
            cursor="hand2",
            **kwargs,
        )
        self.key = key
        self._on_click = on_click
        self._active = False

        # Left accent bar (hidden when inactive)
        self._bar = ctk.CTkFrame(
            self,
            width=3,
            height=36,
            fg_color="transparent",
            corner_radius=2,
        )
        self._bar.pack(side="left", padx=(4, 0), pady=6)

        # Icon
        self._icon_lbl = ctk.CTkLabel(
            self,
            text=icon,
            font=self._ICON_FONT,
            text_color=COLORS["nav_fg"],
            width=36,
            anchor="center",
        )
        self._icon_lbl.pack(side="left", padx=(2, 0))

        # Label (shown when sidebar expanded)
        self._label_lbl = ctk.CTkLabel(
            self,
            text=label,
            font=self._LABEL_FONT,
            text_color=COLORS["nav_fg"],
            anchor="w",
        )
        self._label_lbl.pack(side="left", padx=(4, 8), fill="x", expand=True)

        # Bind clicks on all children
        for widget in (self, self._icon_lbl, self._label_lbl, self._bar):
            widget.bind("<Button-1>", self._click)
            widget.bind("<Enter>", self._hover_on)
            widget.bind("<Leave>", self._hover_off)

    # ── State ──────────────────────────────────────────────────────────────────

    def set_active(self, active: bool) -> None:
        self._active = active
        bar_color  = COLORS["accent"] if active else "transparent"
        bg_color   = COLORS["nav_active_bg"] if active else "transparent"
        text_color = COLORS["nav_active_fg"] if active else COLORS["nav_fg"]
        self._bar.configure(fg_color=bar_color)
        self.configure(fg_color=bg_color)
        self._icon_lbl.configure(text_color=text_color)
        self._label_lbl.configure(text_color=text_color)

    def show_label(self, visible: bool) -> None:
        if visible:
            self._label_lbl.pack(side="left", padx=(4, 8), fill="x", expand=True)
        else:
            self._label_lbl.pack_forget()

    # ── Events ─────────────────────────────────────────────────────────────────

    def _click(self, _event=None) -> None:
        self._on_click(self.key)

    def _hover_on(self, _event=None) -> None:
        if not self._active:
            self.configure(fg_color=COLORS["nav_hover_bg"])

    def _hover_off(self, _event=None) -> None:
        if not self._active:
            self.configure(fg_color="transparent")


# ─── Sidebar ──────────────────────────────────────────────────────────────────

class Sidebar(ctk.CTkFrame):
    """
    Collapsible vertical navigation sidebar.

    Parameters
    ----------
    parent          : parent widget
    on_navigate     : callback(page_key: str)
    collapsed_width : pixel width when collapsed (icon only)
    expanded_width  : pixel width when expanded (icon + label)
    """

    def __init__(
        self,
        parent,
        on_navigate: Callable[[str], None],
        collapsed_width: int = 56,
        expanded_width: int = 180,
        **kwargs,
    ) -> None:
        super().__init__(
            parent,
            fg_color=COLORS["bg_sidebar"],
            corner_radius=0,
            width=collapsed_width,
            **kwargs,
        )
        self._on_navigate   = on_navigate
        self._collapsed_w   = collapsed_width
        self._expanded_w    = expanded_width
        self._expanded      = False
        self._buttons: dict[str, SidebarButton] = {}
        self._active_key: str | None = None

        self.pack_propagate(False)
        self._build()

    # ── Build ──────────────────────────────────────────────────────────────────

    def _build(self) -> None:
        # ── App logo / toggle button ─────────────────────────────────────────
        logo_frame = ctk.CTkFrame(self, fg_color="transparent", height=60)
        logo_frame.pack(fill="x", padx=0, pady=0)
        logo_frame.pack_propagate(False)

        self._logo_lbl = ctk.CTkLabel(
            logo_frame,
            text="◈",
            font=("Segoe UI Emoji", 24),
            text_color=COLORS["accent"],
            cursor="hand2",
        )
        self._logo_lbl.pack(side="left", padx=14, pady=10)
        self._logo_lbl.bind("<Button-1>", lambda _: self.toggle())

        self._app_name_lbl = ctk.CTkLabel(
            logo_frame,
            text="STT v2.0",
            font=FONTS["subheading"],
            text_color=COLORS["text_primary"],
            anchor="w",
        )
        # Hidden by default (collapsed)

        # ── Divider ──────────────────────────────────────────────────────────
        ctk.CTkFrame(
            self, height=1, fg_color=COLORS["border_muted"]
        ).pack(fill="x", padx=8, pady=(0, 8))

        # ── Nav buttons ──────────────────────────────────────────────────────
        for item in NAV_ITEMS:
            btn = SidebarButton(
                self,
                key=item["key"],
                icon=item["icon"],
                label=item["label"],
                on_click=self._handle_click,
            )
            btn.pack(fill="x", padx=4, pady=2)
            btn.show_label(False)
            self._buttons[item["key"]] = btn

        # ── Spacer to push version to bottom ─────────────────────────────────
        ctk.CTkFrame(self, fg_color="transparent").pack(fill="both", expand=True)

        # ── Version label ────────────────────────────────────────────────────
        self._ver_lbl = ctk.CTkLabel(
            self,
            text="v2.0",
            font=FONTS["caption"],
            text_color=COLORS["text_muted"],
        )
        self._ver_lbl.pack(pady=(0, 12))

    # ── Navigation ────────────────────────────────────────────────────────────

    def _handle_click(self, key: str) -> None:
        self.set_active(key)
        self._on_navigate(key)

    def set_active(self, key: str) -> None:
        for k, btn in self._buttons.items():
            btn.set_active(k == key)
        self._active_key = key

    # ── Collapse / expand ─────────────────────────────────────────────────────

    def toggle(self) -> None:
        self._expanded = not self._expanded
        target_w = self._expanded_w if self._expanded else self._collapsed_w

        if self._expanded:
            self.configure(width=target_w)
            self._app_name_lbl.pack(side="left", padx=(0, 8))
            for btn in self._buttons.values():
                btn.show_label(True)
        else:
            for btn in self._buttons.values():
                btn.show_label(False)
            self._app_name_lbl.pack_forget()
            self.configure(width=target_w)
