"""Heuristic entity and symbol policies; these do not guarantee anonymisation."""

import re
import unicodedata as ud
from functools import lru_cache

from .config import PreprocessingConfig

PATTERNS = {
    "url": r"(?:https?://|www\.)[^\s<>]+",
    "email": r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
    "mention": r"(?<!\w)@[\w]+",
    "hashtag": r"#[\w\u064b-\u0652]+",
    "emoji": r"(?:[\U0001f1e6-\U0001f1ff]{2}|[\U0001f000-\U0001faff\u2600-\u27bf])[\ufe0e\ufe0f]?[\U0001f3fb-\U0001f3ff]?(?:\u200d[\U0001f000-\U0001faff\u2600-\u27bf][\ufe0e\ufe0f]?[\U0001f3fb-\U0001f3ff]?)*",
}
ENTITY = re.compile("|".join(f"(?P<{k}>{v})" for k, v in PATTERNS.items()), re.IGNORECASE)


@lru_cache(maxsize=64)
def _pattern(config: PreprocessingConfig) -> re.Pattern[str]:
    placeholders = sorted(
        {getattr(config, k + "_placeholder") for k in (*PATTERNS, "symbol", "punctuation")},
        key=len,
        reverse=True,
    )
    return re.compile(
        "(?P<protected>"
        + "|".join(map(re.escape, placeholders))
        + ")|"
        + ENTITY.pattern
        + r"|(?P<other>.)",
        re.IGNORECASE | re.DOTALL,
    )


def mask(text: str, config: PreprocessingConfig) -> tuple[str, tuple[str, ...]]:
    """Apply entity policies before punctuation, preserving placeholder tokens."""
    if (
        all(getattr(config, k) == "preserve" for k in (*PATTERNS, "symbol", "punctuation"))
        and not config.repeated_punctuation
    ):
        return text, ()
    changed: dict[str, None] = {}
    output = []
    previous = ""
    for m in _pattern(config).finditer(text):
        token = m[0]
        kind = m.lastgroup
        suffix = ""
        if kind == "url":
            clean = token.rstrip("،؛؟.!?,;:)")
            suffix = token[len(clean) :]
            token = clean
        if kind == "other":
            kind = {"P": "punctuation", "S": "symbol"}.get(ud.category(token)[0], "other")
        if kind == "punctuation" and previous == token and config.repeated_punctuation:
            changed["repeated_punctuation"] = None
            continue
        previous = token
        mode = getattr(config, kind or "", "preserve")
        if mode != "preserve":
            changed[kind or "other"] = None
            token = (
                token[1:]
                if mode == "text"
                else " "
                if mode == "remove"
                else getattr(config, str(kind) + "_placeholder")
            )
        output.append(token)
        if suffix:
            tail, changes = mask(suffix, config)
            output.append(tail)
            changed.update(dict.fromkeys(changes))
    return "".join(output), tuple(changed)
