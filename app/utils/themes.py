"""
themes.py — Colour palette, typography constants, and CustomTkinter theme
configuration for STT v2.0.

Design language: GitHub-dark-inspired professional dark theme with a blue accent.
"""

import customtkinter as ctk

# ─── Colour Palette ────────────────────────────────────────────────────────────

COLORS = {
    # Backgrounds
    "bg_primary":    "#0D1117",   # root window
    "bg_secondary":  "#161B22",   # panels / cards
    "bg_tertiary":   "#21262D",   # input fields, hover states
    "bg_sidebar":    "#010409",   # navigation sidebar

    # Accent
    "accent":        "#1F6FEB",   # buttons, active indicators
    "accent_hover":  "#388BFD",   # button hover
    "accent_active": "#0D4DA1",   # button pressed

    # Destructive / recording
    "danger":        "#F85149",
    "danger_hover":  "#FF7B72",

    # Status
    "success":       "#3FB950",
    "warning":       "#D29922",
    "info":          "#58A6FF",

    # Text
    "text_primary":  "#E6EDF3",
    "text_secondary":"#8B949E",
    "text_muted":    "#484F58",
    "text_inverse":  "#0D1117",

    # Borders / dividers
    "border":        "#30363D",
    "border_muted":  "#21262D",

    # Waveform
    "waveform_line": "#1F6FEB",
    "waveform_fill": "#1F6FEB22",
    "waveform_bg":   "#0D1117",
    "waveform_grid": "#21262D",

    # Recording indicator
    "rec_active":    "#F85149",

    # Sidebar nav
    "nav_active_bg": "#0D2340",
    "nav_active_fg": "#1F6FEB",
    "nav_fg":        "#8B949E",
    "nav_hover_bg":  "#21262D",
}

# ─── Typography ────────────────────────────────────────────────────────────────

# Preferred font stack — falls back gracefully if Inter/JetBrains are absent
_SANS  = "Inter"
_MONO  = "JetBrains Mono"

FONTS = {
    "display":   (_SANS, 22, "bold"),
    "heading":   (_SANS, 16, "bold"),
    "subheading":(_SANS, 13, "bold"),
    "body":      (_SANS, 12, "normal"),
    "body_bold": (_SANS, 12, "bold"),
    "small":     (_SANS, 11, "normal"),
    "caption":   (_SANS, 10, "normal"),
    "mono":      (_MONO, 12, "normal"),
    "mono_sm":   (_MONO, 10, "normal"),
}

# ─── CustomTkinter Theme Application ──────────────────────────────────────────

def apply_theme() -> None:
    """Configure CustomTkinter global appearance before any widget is created."""
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")


def style_scrollbar(widget) -> None:
    """Attempt to set native scrollbar colours on supported platforms."""
    try:
        widget._scrollbar.configure(
            fg_color=COLORS["bg_secondary"],
            button_color=COLORS["bg_tertiary"],
            button_hover_color=COLORS["border"],
        )
    except Exception:
        pass


# ─── Widget Factory Helpers ────────────────────────────────────────────────────

def make_label(parent, text: str, style: str = "body", **kwargs) -> ctk.CTkLabel:
    font = FONTS.get(style, FONTS["body"])
    color = kwargs.pop("text_color", COLORS["text_primary"])
    return ctk.CTkLabel(parent, text=text, font=font, text_color=color, **kwargs)


def make_button(
    parent,
    text: str,
    command=None,
    style: str = "primary",
    width: int = 120,
    **kwargs,
) -> ctk.CTkButton:
    presets = {
        "primary": {
            "fg_color": COLORS["accent"],
            "hover_color": COLORS["accent_hover"],
            "text_color": "#FFFFFF",
        },
        "secondary": {
            "fg_color": COLORS["bg_tertiary"],
            "hover_color": COLORS["border"],
            "text_color": COLORS["text_primary"],
        },
        "danger": {
            "fg_color": COLORS["danger"],
            "hover_color": COLORS["danger_hover"],
            "text_color": "#FFFFFF",
        },
        "ghost": {
            "fg_color": "transparent",
            "hover_color": COLORS["bg_tertiary"],
            "text_color": COLORS["text_secondary"],
            "border_width": 1,
            "border_color": COLORS["border"],
        },
        "success": {
            "fg_color": "#238636",
            "hover_color": "#2EA043",
            "text_color": "#FFFFFF",
        },
    }
    cfg = presets.get(style, presets["primary"])
    cfg.update(kwargs)
    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        width=width,
        font=FONTS["body_bold"],
        corner_radius=6,
        **cfg,
    )


def make_frame(parent, level: int = 1, **kwargs) -> ctk.CTkFrame:
    bg = {1: COLORS["bg_secondary"], 2: COLORS["bg_tertiary"]}.get(
        level, COLORS["bg_secondary"]
    )
    border = kwargs.pop("border_color", COLORS["border"])
    bw = kwargs.pop("border_width", 1)
    return ctk.CTkFrame(
        parent,
        fg_color=bg,
        border_color=border,
        border_width=bw,
        corner_radius=8,
        **kwargs,
    )
