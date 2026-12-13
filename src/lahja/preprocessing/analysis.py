"""Character statistics and non-destructive validation of input."""

import unicodedata as ud
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .config import PreprocessingConfig
from .transforms import BIDI, RUN, is_presentation, script_letter, unwanted_control


def emoji_base(c: str) -> bool:
    return 0x1F000 <= ord(c) <= 0x1FAFF or 0x2600 <= ord(c) <= 0x27BF


@lru_cache(maxsize=4096)
def category(c: str) -> str:
    script = script_letter(c)
    if script != "other":
        return script
    if c.isdigit():
        return "digit"
    if c.isspace():
        return "whitespace"
    if emoji_base(c):
        return "emoji"
    return {"P": "punctuation", "S": "symbol"}.get(ud.category(c)[0], "other")


@dataclass(frozen=True)
class ScriptStatistics:
    character_count: int
    counts: dict[str, int]
    script: str

    def ratio(self, group: str) -> float:
        return self.counts.get(group, 0) / self.character_count if self.character_count else 0.0

    @property
    def arabic_ratio(self) -> float:
        return self.ratio("arabic")

    @property
    def latin_ratio(self) -> float:
        return self.ratio("latin")


def script_statistics(text: str) -> ScriptStatistics:
    counts = Counter(map(category, text))
    script = "empty" if not text.strip() else "other_script"
    if counts["arabic"] and counts["latin"]:
        script = "mixed_script"
    elif counts["arabic"]:
        script = "arabic_script"
    elif counts["latin"]:
        script = "latin_script"
    return ScriptStatistics(len(text), dict(counts), script)


def validate(
    text: str, config: PreprocessingConfig, stats: ScriptStatistics | None = None
) -> tuple[str, ...]:
    stats = stats or script_statistics(text)
    issues = []
    if not text:
        issues.append("empty")
    elif not text.strip():
        issues.append("whitespace_only")
    if len(text) > config.length_warning:
        issues.append("long_text")
    if any(unwanted_control(c) for c in text):
        issues.append("control")
    if any(c in BIDI for c in text):
        issues.append("bidi_formatting")
    if any(map(is_presentation, text)):
        issues.append("presentation_forms")
    if any(len(m[0]) >= config.repetition_warning for m in RUN.finditer(text)):
        issues.append("repetition")
    if text.strip() and all(
        category(c) in {"whitespace", "emoji", "punctuation", "symbol"} for c in text
    ):
        issues.append("symbols_only")
    return tuple(issues)
