"""Ordered, offline normalization with protected text and traceable edits."""

import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from functools import cached_property, partial
from itertools import chain
from typing import Any, Literal

from lahja.preprocessing.analysis import ScriptStatistics, script_statistics, validate
from lahja.preprocessing.config import PreprocessingConfig
from lahja.preprocessing.masking import PATTERNS
from lahja.preprocessing.transforms import (
    clear_controls,
    convert_numerals,
    map_arabic,
    normalize_unicode,
    reduce_repetition,
    script_letter,
    whitespace,
)
from lahja.taxonomy import Taxonomy

RULE_SET_VERSION = "1"
Span = tuple[int, int]
Transform = Callable[[str], str]
PUNCTUATION = re.compile(r"([!?؟])\1+")
WORD = r"[\w\u0300-\u036f\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u200c\u200d]+"
TOKENS = re.compile(
    r"(?P<url>(?:https?://|www\.)[^\s<>\x00-\x1f\x7f-\x9f]+)|"
    + rf"(?P<email>(?<![\w.+-]){WORD}(?:[.+-]{WORD})*@[\w.-]+\.[A-Za-z]{{2,}})"
    + rf"|(?P<emoji>{PATTERNS['emoji']})"
    + rf"|(?P<tag>[@\#]{WORD})|(?P<word>{WORD}(?:[-'’.]{WORD})*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NormalizationConfig:
    """Switch individual rules on or off using a named profile as a starting point."""

    nfc: bool = True
    whitespace: bool = True
    controls: bool = True
    tatweel: bool = True
    punctuation: bool = False
    elongation: bool = False
    max_repeat: int = 2
    diacritics: bool = False
    alef: bool = False
    ya: bool = False
    numerals: Literal["preserve", "western", "arabic_indic", "eastern"] = "preserve"

    def __post_init__(self) -> None:
        for key, value in vars(self).items():
            if key not in {"max_repeat", "numerals"} and type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if type(self.max_repeat) is not int or self.max_repeat < 2:
            raise ValueError("max_repeat must be an integer of at least two")
        if self.numerals not in ("preserve", "western", "arabic_indic", "eastern"):
            raise ValueError("Unsupported numeral target")

    @classmethod
    def for_profile(cls, profile: str) -> "NormalizationConfig":
        """Return defaults that can be overridden with dataclasses.replace."""
        try:
            return _PROFILES[profile]
        except KeyError as exc:
            raise ValueError(f"Unknown normalization profile {profile}") from exc


_CONSERVATIVE = NormalizationConfig()
_PROFILES = {
    "conservative": _CONSERVATIVE,
    "orthographic": replace(_CONSERVATIVE, punctuation=True),
    "asr": replace(_CONSERVATIVE, diacritics=True),
    "dialect-specific": _CONSERVATIVE,
}
NORMALIZATION_PROFILES = tuple(_PROFILES)
_VALIDATION = PreprocessingConfig()
_WHITESPACE = replace(_VALIDATION, trim=False)


@dataclass(frozen=True)
class Transformation:
    """One changed rule application within an editable segment."""

    rule_id: str
    before: str
    after: str
    original_span: Span
    normalized_span: Span
    reversible: bool = False


@dataclass(frozen=True)
class ProtectedSpan:
    """An unchanged range with exact input and output coordinates."""

    kind: str
    original_span: Span
    normalized_span: Span


@dataclass(frozen=True)
class NormalizationResult:
    """Normalized text and provenance for one input."""

    original_text: str
    text: str
    profile: str
    config: NormalizationConfig
    dialect: str | None
    rule_set_version: str
    dictionary_version: str | None
    taxonomy_version: str | None
    transformations: tuple[Transformation, ...]
    protected_spans: tuple[ProtectedSpan, ...]
    warnings: tuple[str, ...]
    script_statistics: ScriptStatistics
    provenance_included: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to JSON-compatible fields."""
        result = asdict(self)
        for key in ("transformations", "protected_spans"):
            result[key] = [
                {
                    **row,
                    "original_span": list(row["original_span"]),
                    "normalized_span": list(row["normalized_span"]),
                }
                for row in result[key]
            ]
        result["warnings"] = list(self.warnings)
        return result

    def to_json(self) -> str:
        """Serialize the result as a single Unicode JSON object."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass(frozen=True)
class SpellingRule:
    """A caller-supplied whole-word rule scoped to one canonical dialect."""

    rule_id: str
    dialect: str
    original: str
    normalized: str
    rationale: str
    source: str
    license: str
    review_status: Literal["draft", "reviewed"]
    previous: str | None = None
    following: str | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_.-]*", self.rule_id):
            raise ValueError("Invalid spelling rule identifier")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.dialect, self.rationale, self.source, self.license)
        ):
            raise ValueError("Spelling rules require dialect, rationale, source and license")
        if self.review_status not in ("draft", "reviewed"):
            raise ValueError("Unknown spelling rule review status")
        for word in (self.original, self.normalized, self.previous, self.following):
            if word is not None and (
                not word
                or word != normalize_unicode(word)
                or any(script_letter(c) != "arabic" for c in word)
                or not any(c.isalpha() for c in word)
                or "ـ" in word
            ):
                raise ValueError("Spelling rule forms and neighbors must be NFC Arabic words")
        if not self.original or not self.normalized or self.original == self.normalized:
            raise ValueError("Spelling rules require two distinct Arabic forms")

    def apply(self, text: str) -> str:
        """Replace exact words with optional whitespace-separated neighbors."""
        before = r"(?<![^\s])" if self.previous is None else rf"(?<={re.escape(self.previous)}\s)"
        after = (
            r"(?![^\s])" if self.following is None else rf"(?=\s{re.escape(self.following)}(?!\S))"
        )
        if self.previous is not None:
            before = rf"(?<!\S{re.escape(self.previous)}\s)" + before
        return re.sub(before + re.escape(self.original) + after, self.normalized, text)


@dataclass(frozen=True)
class SpellingDictionary:
    """An independently versioned collection of rules in declared execution order."""

    version: str
    rules: tuple[SpellingRule, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", tuple(self.rules))
        ids = {row.rule_id for row in self.rules}
        if not self.version.strip() or len(ids) != len(self.rules):
            raise ValueError("Dictionary requires a version and unique rule identifiers")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SpellingDictionary":
        """Load the version-1 dictionary schema from decoded JSON."""
        if value.get("schema_version") != 1 or not isinstance(value.get("rules"), list):
            raise ValueError("Expected a schema_version 1 spelling dictionary")
        version = value.get("version")
        if not isinstance(version, str):
            raise ValueError("Expected a spelling dictionary version string")
        return cls(version, tuple(SpellingRule(**rule) for rule in value["rules"]))


def _regions(
    text: str, explicit: Iterable[Span], *, preserve_numerals: bool
) -> Iterator[tuple[int, int, str]]:
    """Merge caller-provided protection with recognized entities and tokens."""
    requested = sorted(explicit)
    end = 0
    for start, stop in requested:
        if not end <= start < stop <= len(text):
            raise ValueError("Protected ranges must be nonempty, disjoint input offsets")
        end = stop
    spans = [(start, stop, "explicit") for start, stop in requested]
    for match in TOKENS.finditer(text):
        kind = match.lastgroup or "word"
        if kind == "word":
            word = match[0]
            has_digit = any(c.isdecimal() for c in word)
            if "_" in word or (has_digit and any(c.isalpha() for c in word)):
                kind = "identifier"
            elif any(c.isalpha() and script_letter(c) != "arabic" for c in word):
                kind = "non_arabic"
            elif has_digit and preserve_numerals:
                kind = "number"
            else:
                continue
        spans.append((*match.span(), kind))
    start, end, kind = 0, 0, ""
    for left, right, label in sorted(spans):
        if left < end:
            end = max(end, right)
            kind = "explicit" if "explicit" in (kind, label) else kind
        else:
            if kind:
                yield start, end, kind
            start, end, kind = left, right, label
    if kind:
        yield start, end, kind


class DialectNormalizer:
    """Normalize text without guessing a dialect or loading a classifier."""

    def __init__(
        self,
        profile: str = "conservative",
        *,
        config: NormalizationConfig | None = None,
        dictionary: SpellingDictionary | None = None,
        provenance: bool = True,
    ) -> None:
        defaults = NormalizationConfig.for_profile(profile)
        self.profile = profile
        self.config = config if config is not None else defaults
        self.dictionary = dictionary
        self.provenance = provenance
        if dictionary is not None:
            for row in dictionary.rules:
                if self._dialect(row.dialect) != row.dialect:
                    raise ValueError("Spelling rule dialect must be canonical")
        cfg = self.config
        self._rules: tuple[tuple[str, Transform], ...] = tuple(
            (name, fn)
            for enabled, name, fn in (
                (cfg.controls, "controls", clear_controls),
                (cfg.tatweel, "tatweel", partial(map_arabic, operation="remove_tatweel")),
                (cfg.nfc, "nfc", normalize_unicode),
                (cfg.whitespace, "whitespace", partial(whitespace, config=_WHITESPACE)),
                (cfg.diacritics, "diacritics", partial(map_arabic, operation="remove_diacritics")),
                (cfg.alef, "alef", partial(map_arabic, operation="normalize_alef")),
                (cfg.ya, "ya", partial(map_arabic, operation="normalize_ya")),
                (
                    cfg.elongation,
                    "elongation",
                    partial(reduce_repetition, max_repeat=cfg.max_repeat),
                ),
                (cfg.punctuation, "punctuation", partial(PUNCTUATION.sub, r"\1")),
                (
                    cfg.numerals != "preserve",
                    "numerals",
                    partial(convert_numerals, target=cfg.numerals),
                ),
            )
            if enabled
        )

    @cached_property
    def _taxonomy(self) -> Taxonomy:
        return Taxonomy.read()

    def _dialect(self, dialect: str) -> str:
        label = self._taxonomy.resolve(dialect)
        if label.kind not in {"region", "country", "subregion", "city"}:
            raise ValueError(f"Expected a geographic dialect identifier, got {dialect}")
        return label.id

    def _selection(
        self, dialect: str | None
    ) -> tuple[str | None, tuple[tuple[str, Transform], ...], tuple[str, ...]]:
        canonical = self._dialect(dialect) if dialect is not None else None
        if self.profile != "dialect-specific":
            return canonical, (), ()
        if canonical is None:
            return None, (), ("dialect_required_for_spelling_rules",)
        rules = (
            tuple(
                (f"spelling:{rule.rule_id}", rule.apply)
                for rule in self.dictionary.rules
                if rule.dialect == canonical and rule.review_status == "reviewed"
            )
            if self.dictionary is not None
            else ()
        )
        return canonical, rules, () if rules else ("no_reviewed_spelling_rules_for_dialect",)

    def _normalize(
        self,
        text: str,
        canonical: str | None,
        spelling: tuple[tuple[str, Transform], ...],
        warnings: tuple[str, ...],
        explicit: Iterable[Span] = (),
    ) -> NormalizationResult:
        output: list[str] = []
        changes: list[Transformation] = []
        protected: list[ProtectedSpan] = []
        original_offset = normalized_offset = 0
        rules = self._rules + spelling
        regions = _regions(text, explicit, preserve_numerals=self.config.numerals == "preserve")
        for start, stop, kind in chain(regions, ((len(text), len(text), ""),)):
            segment = text[original_offset:start]
            current = segment
            edits: list[tuple[str, str, str]] = []
            for name, transform in rules:
                if not current:
                    break
                if name.startswith("spelling:"):
                    # A protected range is a context barrier, not an implicit word boundary.
                    prefix = "\x00" if original_offset else ""
                    suffix = "\x00" if kind else ""
                    bounded = transform(prefix + current + suffix)
                    updated = bounded[len(prefix) : len(bounded) - len(suffix)]
                else:
                    updated = transform(current)
                if self.provenance and updated != current:
                    edits.append((name, current, updated))
                current = updated
            if self.config.whitespace:
                trimmed = whitespace(current, _WHITESPACE) if self.config.diacritics else current
                if original_offset == 0:
                    trimmed = trimmed.lstrip()
                if not kind:
                    trimmed = trimmed.rstrip()
                if self.provenance and trimmed != current:
                    edits.append(("whitespace", current, trimmed))
                current = trimmed
            output.append(current)
            end = normalized_offset + len(current)
            changes.extend(
                Transformation(
                    name, before, after, (original_offset, start), (normalized_offset, end)
                )
                for name, before, after in edits
            )
            if kind:
                output.append(text[start:stop])
                if self.provenance:
                    protected.append(ProtectedSpan(kind, (start, stop), (end, end + stop - start)))
            original_offset, normalized_offset = stop, end + stop - start
        normalized = "".join(output)
        stats = script_statistics(normalized)
        return NormalizationResult(
            text,
            normalized,
            self.profile,
            self.config,
            canonical,
            RULE_SET_VERSION,
            self.dictionary.version if self.dictionary else None,
            self._taxonomy.version if canonical is not None else None,
            tuple(changes),
            tuple(protected),
            warnings + validate(normalized, _VALIDATION, stats),
            stats,
            self.provenance,
        )

    def normalize(
        self, text: str, *, dialect: str | None = None, protected_spans: Iterable[Span] = ()
    ) -> NormalizationResult:
        """Normalize one string and optionally protect additional literal input ranges."""
        return self._normalize(text, *self._selection(dialect), protected_spans)

    def normalize_iter(
        self, texts: Iterable[str], *, dialect: str | None = None
    ) -> Iterator[NormalizationResult]:
        """Yield one result per input in order without buffering the input stream."""
        selection = self._selection(dialect)
        for text in texts:
            yield self._normalize(text, *selection)

    def normalize_batch(
        self, texts: Iterable[str], *, dialect: str | None = None
    ) -> list[NormalizationResult]:
        """Materialize an ordered batch using the streaming implementation."""
        return list(self.normalize_iter(texts, dialect=dialect))
