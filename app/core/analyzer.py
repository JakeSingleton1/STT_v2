"""
analyzer.py — Post-transcription text intelligence.

Identifies important statements, potential codewords, slang terms, location
references, time references, and notable numeric patterns in transcribed text.

Fully offline — no external APIs or models required.
Custom terms are injected at construction time via extra_keywords.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

# ─── Types ─────────────────────────────────────────────────────────────────────

Category = Literal["important", "threat", "slang", "codeword", "location", "time", "numeric"]

CATEGORY_LABELS: dict[str, str] = {
    "important": "Urgency / Priority",
    "threat":    "Threat Language",
    "slang":     "Potential Slang",
    "codeword":  "Potential Codeword",
    "location":  "Location Reference",
    "time":      "Time Reference",
    "numeric":   "Significant Number",
}

# Single source of truth for category display/sort order
CATEGORY_ORDER: list[str] = [
    "threat", "important", "codeword", "slang", "location", "time", "numeric"
]

# ─── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class Flag:
    category: Category
    matched: str      # the matched word / phrase
    context: str      # surrounding sentence (truncated)
    seg_index: int    # which segment it came from
    confidence: Literal["high", "medium", "low"]


@dataclass
class AnalysisResult:
    flags: list[Flag] = field(default_factory=list)
    summary: str = ""
    category_counts: dict[str, int] = field(default_factory=dict)


# ─── Built-in keyword sets ─────────────────────────────────────────────────────

_URGENCY: frozenset[str] = frozenset({
    "urgent", "immediately", "asap", "right now", "emergency",
    "critical", "deadline", "final", "last chance",
    "run", "move", "go now", "leave now", "abort", "bail",
    "get out", "clear out", "on the way", "incoming", "heads up",
    "watch out", "be careful", "careful", "five-oh", "po po",
    "twelve", "boys", "jake",
})

_THREAT: frozenset[str] = frozenset({
    "kill", "murder", "hurt", "attack", "jump", "shoot", "stab",
    "threaten", "weapon", "gun", "knife", "blade", "piece",
    "heat", "strap", "banger", "burner", "hammer", "pole",
    "take out", "handle", "deal with", "touch", "see about",
    "put in a box", "body", "catch a body", "smoke", "wet",
    "slump", "drop", "knock off", "off", "hit",
})

_DRUG_SLANG: frozenset[str] = frozenset({
    # Products
    "pack", "work", "soft", "hard", "white", "girl", "boy",
    "snow", "blow", "base", "crack", "rock", "ice", "glass",
    "crystal", "tree", "loud", "gas", "herb", "green", "bud",
    "dope", "horse", "smack", "brown", "tar", "bars", "percs",
    "blues", "zips", "fetty", "fent", "china white", "molly",
    "ecstasy", "rolls", "mdma", "shrooms", "wax", "oil", "dabs",
    # Amounts
    "zip", "eight ball", "half", "qp", "brick", "key",
    "kilo", "bird", "elbow", "dime", "nickel", "twenty sack",
    "eight", "quarter",
    # Actions
    "cook", "cut", "step on", "lace", "serve", "trap", "push",
    "sling", "move", "flip", "run", "hustle", "slang",
})

_GANG_CODEWORD: frozenset[str] = frozenset({
    "set", "hood", "block", "turf", "squad", "crew",
    "homie", "homi", "opp", "op", "beef",
    "slide", "drill", "bang", "represent", "put in work",
    "ride out", "roll out", "spin the block", "the block",
    "our side", "their side", "the ave", "the strip",
    "dropping off", "picking up", "the spot", "the trap",
    "the plug", "the connect", "plug", "connect",
})

# ─── Regex patterns ────────────────────────────────────────────────────────────

_LOCATION_PATS: list[str] = [
    r'\b\d{1,5}\s+\w[\w\s]{0,20}(?:street|st|avenue|ave|boulevard|blvd|road|rd|drive|dr|lane|ln|court|ct|way|place|pl)\b',
    r'\b(?:corner|intersection)\s+of\b',
    r'\b(?:north|south|east|west)\s+side\b',
    r'\b(?:meet(?:ing)?|be)\s+(?:at|on|by|near)\s+the\b',
    r'\bthe\s+(?:spot|location|place|address|block)\b',
]

_TIME_PATS: list[str] = [
    r'\b\d{1,2}:\d{2}\s*(?:am|pm)\b',
    r'\b(?:tonight|tomorrow|last\s+night|this\s+morning|this\s+afternoon|this\s+evening)\b',
    r'\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
    r'\b(?:midnight|noon|sunrise|sunset)\b',
    r'\bin\s+\d+\s+(?:minutes?|hours?|days?)\b',
    r'\b(?:at|around|by)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b',
]

_NUMERIC_PATS: list[str] = [
    r'\$\s*\d[\d,]*(?:\.\d{2})?',                     # dollar amounts
    r'\b\d+\s*(?:hundred|thousand|k|grand|bands)\b',   # large round numbers
    r'\b\d+(?:\.\d+)?\s*(?:grams?|ounces?|oz|lbs?)\b', # weights
]

_CONTEXT_LIMIT = 140  # chars of context stored per flag


# ─── TextAnalyzer ──────────────────────────────────────────────────────────────

class TextAnalyzer:
    """
    Rule-based, fully offline analyzer.

    Parameters
    ----------
    extra_keywords : dict mapping category key → iterable of terms
        Custom terms merged with built-in sets.
        Valid keys: "important", "threat", "slang", "codeword"
    """

    def __init__(
        self,
        extra_keywords: dict[str, list[str]] | None = None,
    ) -> None:
        extras = extra_keywords or {}
        self._urgency_kw   = _URGENCY    | frozenset(extras.get("important", []))
        self._threat_kw    = _THREAT     | frozenset(extras.get("threat", []))
        self._slang_kw     = _DRUG_SLANG | frozenset(extras.get("slang", []))
        self._codeword_kw  = _GANG_CODEWORD | frozenset(extras.get("codeword", []))

    # ── Public API ────────────────────────────────────────────────────────────

    def analyze(self, segments: list) -> AnalysisResult:
        """
        Analyze a list of Segment or DiarizedSegment objects.
        Objects must have `.index` (int) and `.text` (str) attributes.
        """
        all_flags: list[Flag] = []

        for seg in segments:
            raw = seg.text.strip()
            low = raw.lower()
            idx = seg.index

            all_flags.extend(self._kw_flags(low, raw, idx, self._urgency_kw,  "important"))
            all_flags.extend(self._kw_flags(low, raw, idx, self._threat_kw,   "threat"))
            all_flags.extend(self._kw_flags(low, raw, idx, self._slang_kw,    "slang"))
            all_flags.extend(self._kw_flags(low, raw, idx, self._codeword_kw, "codeword"))
            all_flags.extend(self._pat_flags(low, raw, idx, _LOCATION_PATS,   "location"))
            all_flags.extend(self._pat_flags(low, raw, idx, _TIME_PATS,       "time"))
            all_flags.extend(self._pat_flags(low, raw, idx, _NUMERIC_PATS,    "numeric"))

        # Deduplicate (same segment + matched text + category)
        seen: set[tuple] = set()
        flags: list[Flag] = []
        for f in all_flags:
            key = (f.seg_index, f.matched.lower(), f.category)
            if key not in seen:
                seen.add(key)
                flags.append(f)

        priority = {cat: i for i, cat in enumerate(CATEGORY_ORDER)}
        flags.sort(key=lambda f: (priority.get(f.category, 9), f.seg_index))

        counts: dict[str, int] = {}
        for f in flags:
            counts[f.category] = counts.get(f.category, 0) + 1

        summary = self._build_summary(counts) if flags else "No significant patterns detected."
        return AnalysisResult(flags=flags, summary=summary, category_counts=counts)

    # ── Detectors ─────────────────────────────────────────────────────────────

    def _kw_flags(
        self,
        text_low: str,
        text_raw: str,
        idx: int,
        keywords: frozenset[str],
        cat: Category,
    ) -> list[Flag]:
        found: list[Flag] = []
        for kw in keywords:
            pattern = r"(?<!\w)" + re.escape(kw) + r"(?!\w)"
            if re.search(pattern, text_low):
                found.append(Flag(
                    category=cat,
                    matched=kw,
                    context=text_raw[:_CONTEXT_LIMIT],
                    seg_index=idx,
                    confidence="medium",
                ))
        return found

    def _pat_flags(
        self,
        text_low: str,
        text_raw: str,
        idx: int,
        patterns: list[str],
        cat: Category,
    ) -> list[Flag]:
        found: list[Flag] = []
        for pat in patterns:
            for m in re.finditer(pat, text_low, re.IGNORECASE):
                found.append(Flag(
                    category=cat,
                    matched=m.group(0).strip(),
                    context=text_raw[:_CONTEXT_LIMIT],
                    seg_index=idx,
                    confidence="high",
                ))
        return found

    # ── Summary ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_summary(counts: dict[str, int]) -> str:
        parts = []
        for cat in CATEGORY_ORDER:
            if cat in counts:
                parts.append(f"{counts[cat]}x {CATEGORY_LABELS.get(cat, cat)}")
        return f"{sum(counts.values())} flag(s) — " + ", ".join(parts)
