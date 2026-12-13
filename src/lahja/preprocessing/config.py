"""Immutable, validated options and versioned built-in profiles."""

from dataclasses import dataclass, fields
from typing import Literal, get_args, get_type_hints

Mode = Literal["preserve", "remove", "mask"]


@dataclass(frozen=True)
class PreprocessingConfig:
    normalization: Literal["none", "NFC", "NFKC"] = "NFC"
    presentation_forms: bool = False
    remove_controls: bool = True
    zero_width: Literal["preserve", "remove", "space"] = "preserve"
    normalize_nbsp: bool = True
    normalize_alef: bool = False
    normalize_ya: bool = False
    normalize_ta_marbuta: bool = False
    normalize_persian: bool = False
    normalize_hamza: bool = False
    remove_tatweel: bool = False
    remove_diacritics: bool = False
    remove_quranic_marks: bool = False
    numerals: Literal["preserve", "western", "arabic_indic", "eastern"] = "preserve"
    trim: bool = True
    collapse_whitespace: bool = True
    normalize_tabs: bool = True
    preserve_newlines: bool = False
    remove_blank_lines: bool = False
    reduce_repeated_characters: bool = False
    latin_repetition: bool = False
    max_repeat: int = 2
    url: Mode = "preserve"
    email: Mode = "preserve"
    mention: Mode = "preserve"
    hashtag: Literal["preserve", "remove", "mask", "text"] = "preserve"
    emoji: Mode = "preserve"
    punctuation: Mode = "preserve"
    symbol: Mode = "preserve"
    repeated_punctuation: bool = False
    url_placeholder: str = "[URL]"
    email_placeholder: str = "[EMAIL]"
    mention_placeholder: str = "[USER]"
    hashtag_placeholder: str = "[HASHTAG]"
    emoji_placeholder: str = "[EMOJI]"
    punctuation_placeholder: str = "[PUNCT]"
    symbol_placeholder: str = "[SYMBOL]"
    repetition_warning: int = 5
    length_warning: int = 10000

    def __post_init__(self) -> None:
        hints = get_type_hints(type(self))
        for f in fields(self):
            value = getattr(self, f.name)
            kind = hints[f.name]
            choices = get_args(kind)
            if choices and value not in choices:
                raise ValueError(f"{f.name} expects one of {choices}")
            if not choices and type(value) is not kind:
                raise TypeError(f"Invalid type for {f.name}")
            if kind is int and value < 1:
                raise ValueError(f"{f.name} must be positive")
            if f.name.endswith("_placeholder") and not value.strip():
                raise ValueError(f"{f.name} requires a nonempty placeholder")


PROFILES = {
    "minimal": PreprocessingConfig(),
    "dialect_classification": PreprocessingConfig(remove_tatweel=True, url="mask", mention="mask"),
    "dialogue": PreprocessingConfig(preserve_newlines=True),
    "asr": PreprocessingConfig(remove_diacritics=True, punctuation="remove"),
    "aggressive_arabic": PreprocessingConfig(
        normalize_alef=True,
        normalize_ya=True,
        normalize_persian=True,
        remove_tatweel=True,
        remove_diacritics=True,
        reduce_repeated_characters=True,
        punctuation="remove",
    ),
}
PROFILE_VERSION = 1
