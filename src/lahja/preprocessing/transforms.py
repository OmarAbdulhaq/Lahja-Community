"""Independent character, Unicode and whitespace transformations."""

import re
import unicodedata as ud
from collections.abc import Mapping
from functools import lru_cache
from typing import Literal

from .config import PreprocessingConfig

BIDI = frozenset("\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
ZERO_WIDTH = frozenset("\u200b\u200c\u200d\ufeff")
RUN = re.compile(r"(.)\1+", re.DOTALL)


def is_presentation(c: str) -> bool:
    return 0xFB50 <= ord(c) <= 0xFDFF or 0xFE70 <= ord(c) <= 0xFEFC


def normalize_unicode(text: str, form: Literal["none", "NFC", "NFKC"] = "NFC") -> str:
    """Normalize canonical equivalents; NFKC also folds compatibility forms."""
    return text if form == "none" else ud.normalize(form, text)


def convert_presentation_forms(text: str) -> str:
    """Expand Arabic presentation-form glyphs only."""
    return "".join(ud.normalize("NFKC", c) if is_presentation(c) else c for c in text)


def unwanted_control(c: str) -> bool:
    return ud.category(c) == "Cc" and c not in "\t\n\r"


def clear_controls(text: str) -> str:
    """Replace unwanted controls with separators to retain word boundaries."""
    return "".join(" " if unwanted_control(c) else c for c in text)


def handle_zero_width(text: str, mode: str) -> str:
    if mode == "preserve":
        return text
    if mode not in ("remove", "space"):
        raise ValueError("Unknown zero-width policy")
    return text.translate({ord(c): " " if mode == "space" else None for c in ZERO_WIDTH})


MAPPINGS: dict[str, Mapping[int, int | str | None]] = {
    "normalize_alef": str.maketrans("أإآٱ", "اااا"),
    "normalize_ya": str.maketrans("ى", "ي"),
    "normalize_ta_marbuta": str.maketrans("ة", "ه"),
    "normalize_persian": str.maketrans("کی", "كي"),
    "normalize_hamza": str.maketrans("ؤئ", "وي"),
    "remove_tatweel": str.maketrans("", "", "ـ"),
    "remove_diacritics": dict.fromkeys(range(0x64B, 0x653)),
    "remove_quranic_marks": dict.fromkeys(
        i
        for i in [0x670, *range(0x610, 0x61B), *range(0x6D6, 0x6EE)]
        if ud.category(chr(i)).startswith("M")
    ),
}


def map_arabic(text: str, operation: str) -> str:
    """Apply one named conservative or lossy character mapping."""
    return text.translate(MAPPINGS[operation])


DIGITS = {"western": "0123456789", "arabic_indic": "٠١٢٣٤٥٦٧٨٩", "eastern": "۰۱۲۳۴۵۶۷۸۹"}


def convert_numerals(text: str, target: str) -> str:
    if target == "preserve":
        return text
    return text.translate(str.maketrans("".join(DIGITS.values()), DIGITS[target] * 3))


def whitespace(text: str, config: PreprocessingConfig) -> str:
    """Normalize spaces and optionally keep physical dialogue lines."""
    if config.normalize_tabs:
        text = text.replace("\t", " ")
    if config.preserve_newlines or config.remove_blank_lines:
        lines = re.split(r"\r\n|[\r\n\u2028\u2029]", text)
        if config.remove_blank_lines:
            lines = [line for line in lines if line.strip()]
    else:
        lines = [text]
    if config.collapse_whitespace:
        pattern = r"\s+" if config.normalize_tabs else r"[^\S\t]+"
        lines = [re.sub(pattern, " ", line) for line in lines]
    if config.trim:
        lines = [line.strip() for line in lines]
    return ("\n" if config.preserve_newlines else " ").join(lines)


@lru_cache(maxsize=4096)
def script_letter(c: str) -> str:
    if ud.category(c).startswith(("L", "M")):
        name = ud.name(c, "")
        if "ARABIC" in name:
            return "arabic"
        if "LATIN" in name:
            return "latin"
    return "other"


def reduce_repetition(text: str, max_repeat: int = 2, include_latin: bool = False) -> str:
    """Limit consecutive identical Arabic letters and optionally Latin letters."""
    if max_repeat < 1:
        raise ValueError("max_repeat must be positive")

    def shorten(m: re.Match[str]) -> str:
        c = m[1]
        if c.isalpha() and (
            script_letter(c) == "arabic" or include_latin and script_letter(c) == "latin"
        ):
            return m[0][:max_repeat]
        return m[0]

    return RUN.sub(shorten, text)
