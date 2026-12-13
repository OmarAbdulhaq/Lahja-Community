"""Deterministic text processing with input validation and preserved provenance."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from .analysis import ScriptStatistics, script_statistics, validate
from .config import PROFILE_VERSION, PROFILES, PreprocessingConfig
from .masking import mask
from .transforms import (
    MAPPINGS,
    clear_controls,
    convert_numerals,
    convert_presentation_forms,
    handle_zero_width,
    map_arabic,
    normalize_unicode,
    reduce_repetition,
    whitespace,
)


@dataclass(frozen=True)
class ProcessingResult:
    original_text: str
    text: str
    applied_transformations: tuple[str, ...]
    validation_issues: tuple[str, ...]
    script_statistics: ScriptStatistics
    token_count: int
    profile: str
    version: int


@dataclass(frozen=True)
class ProcessedRecord:
    original: Mapping[str, Any]
    fields: dict[str, ProcessingResult]
    issues: tuple[str, ...]


class TextPreprocessor:
    """Apply a built-in profile or explicit immutable configuration."""

    def __init__(self, profile: str | None = None, *, config: PreprocessingConfig | None = None):
        if profile is not None and config is not None:
            raise ValueError("Specify profile or config")
        self.profile = profile or ("custom" if config is not None else "dialect_classification")
        if config is None and self.profile not in PROFILES:
            raise ValueError(f"Unknown profile {self.profile}")
        self.config = config if config is not None else PROFILES[self.profile]

    def process(self, text: str) -> ProcessingResult:
        if not isinstance(text, str):
            raise TypeError("Expected a Unicode string")
        original = text
        cfg = self.config
        stats = script_statistics(text)
        issues = validate(text, cfg, stats)
        applied = []

        def step(name: str, value: str) -> None:
            nonlocal text
            if value != text:
                applied.append(name)
            text = value

        if cfg.presentation_forms:
            step("presentation_forms", convert_presentation_forms(text))
        step("unicode", normalize_unicode(text, cfg.normalization))
        if cfg.remove_controls:
            step("controls", clear_controls(text))
        step("zero_width", handle_zero_width(text, cfg.zero_width))
        if cfg.normalize_nbsp:
            step("nbsp", text.replace("\xa0", " "))
        for key in MAPPINGS:
            if getattr(cfg, key):
                step(key, map_arabic(text, key))
        step("numerals", convert_numerals(text, cfg.numerals))
        if cfg.reduce_repeated_characters:
            step("repetition", reduce_repetition(text, cfg.max_repeat, cfg.latin_repetition))
        text, changes = mask(text, cfg)
        applied.extend(changes)
        step("whitespace", whitespace(text, cfg))
        return ProcessingResult(
            original,
            text,
            tuple(applied),
            issues,
            stats,
            len(original.split()),
            self.profile,
            PROFILE_VERSION,
        )

    def iter_process(self, texts: Iterable[str]) -> Iterator[ProcessingResult]:
        if isinstance(texts, (str, bytes)):
            raise TypeError("Expected an iterable of strings")
        for text in texts:
            yield self.process(text)

    def process_batch(self, texts: Iterable[str]) -> list[ProcessingResult]:
        return list(self.iter_process(texts))

    def process_record(
        self, record: Mapping[str, Any], fields: Iterable[str], *, dataset_id: str
    ) -> ProcessedRecord:
        """Return results alongside the untouched source mapping, retaining all metadata."""
        issues = (
            ("missing_country",) if dataset_id == "iadd" and record.get("Country") == "NA" else ()
        )
        return ProcessedRecord(record, {k: self.process(record[k]) for k in fields}, issues)
