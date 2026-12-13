"""Offline dialect-to-MSA baselines and verified local sequence generation."""

import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal, Protocol

from lahja.inference.scores import Track
from lahja.model_metadata import ModelEligibility, ModelUse
from lahja.normalization import DialectNormalizer, NormalizationResult
from lahja.taxonomy import Taxonomy

Backend = Literal["identity", "normalization", "word", "phrase", "native"]
Status = Literal["baseline", "partial", "generated", "empty"]
Span = tuple[int, int]
_ARABIC = re.compile(r"[\u0620-\u063f\u0641-\u064a\u066e-\u06d3]")
_NUMBERS = re.compile(r"\d+(?:[.٫,٬:/\-]\d+)*")
_LITERALS = re.compile(
    r"https?://[^\s<>]+|[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*(?:[_.+/-][A-Za-z0-9]+)*"
)
_MEASUREMENTS = re.compile(
    r"\d+(?:[.,٫]\d+)?\s*(?:كغ|كم|سم|مل|كيلوغرام|كيلومتر|متر|kg|km|cm|ml|%)"
    r"(?!\w)",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"(?<!\w)(?:لا|لم|لن|ليس|ليست|لست|ما|مش|مو|ماني|مب|ماشي)(?!\w)")
_BOUNDARY = r"[\w\u064b-\u065f\u0670]"


def has_arabic(text: str) -> bool:
    """Recognize common Arabic-script letters for a coarse script check."""
    return _ARABIC.search(text) is not None


def dialect_id(value: str | None, taxonomy: Taxonomy) -> str | None:
    """Validate an explicitly supplied canonical geographic identifier."""
    if value is None:
        return None
    label = taxonomy.labels.get(value)
    if label is None or label.replacement or label.kind in {"state", "register"}:
        raise ValueError(f"Expected a canonical source dialect identifier, got {value!r}")
    return label.id


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Bound deterministic encoder-decoder generation."""

    max_input_tokens: int = 256
    max_new_tokens: int = 96
    num_beams: int = 1
    no_repeat_ngram_size: int = 0

    def __post_init__(self) -> None:
        for value, lower, upper in (
            (self.max_input_tokens, 2, 1024),
            (self.max_new_tokens, 1, 512),
            (self.num_beams, 1, 8),
            (self.no_repeat_ngram_size, 0, 8),
        ):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError("Generation setting outside supported bounds")


@dataclass(frozen=True, slots=True)
class TranslationRule:
    """A reviewed, rights-documented literal replacement for one source variety."""

    source: str
    target: str
    dialect: str
    provenance: str
    licence: str
    reviewer: str


@dataclass(frozen=True, slots=True)
class PreservationFinding:
    """Mechanical preservation outcome and any potentially missing values."""

    kind: str
    missing: tuple[str, ...]


def _missing(source: Iterable[str], target: Iterable[str]) -> tuple[str, ...]:
    return tuple((Counter(source) - Counter(target)).elements())


def _number_keys(text: str) -> Iterator[str]:
    from unicodedata import decimal

    for match in _NUMBERS.finditer(text):
        yield "".join(str(decimal(c)) if c.isdecimal() else c for c in match[0])


def _literal_values(text: str) -> Iterator[str]:
    for match in _LITERALS.finditer(text):
        yield match[0].rstrip(".,!?;:،؟")


def _span_ranges(text: str, spans: Iterable[Span]) -> tuple[Span, ...]:
    ordered = tuple(sorted(spans))
    end = 0
    for start, stop in ordered:
        if not end <= start < stop <= len(text):
            raise ValueError("Protected spans must be nonoverlapping input offsets")
        end = stop
    return ordered


def preservation_checks(
    source: str, target: str, *, protected_spans: Iterable[Span] = ()
) -> tuple[PreservationFinding, ...]:
    """Check repeated literal values, numeral forms, and selected negation markers."""
    spans = _span_ranges(source, protected_spans)
    literals = [source[start:end] for start, end in spans]
    tests = {
        "numbers": _missing(_number_keys(source), _number_keys(target)),
        "literals": _missing(_literal_values(source), _literal_values(target)),
        "measurements": _missing(
            (m[0] for m in _MEASUREMENTS.finditer(source)),
            (m[0] for m in _MEASUREMENTS.finditer(target)),
        ),
        "protected_spans": tuple(
            value for value, count in Counter(literals).items() if target.count(value) < count
        ),
        "negation": ("selected_marker",)
        if _NEGATION.search(source) and not _NEGATION.search(target)
        else (),
    }
    return tuple(PreservationFinding(kind, missing) for kind, missing in tests.items())


@dataclass(frozen=True, slots=True)
class TranslationResult:
    """One output with provenance and warnings, without semantic confidence."""

    original_text: str
    text: str
    source_dialect: str | None
    normalization: NormalizationResult | None
    status: Status
    backend: Backend
    model_identifier: str
    artifact_revision: str | None
    generation: GenerationConfig | None
    warnings: tuple[str, ...]
    preservation: tuple[PreservationFinding, ...]
    eligibility: ModelEligibility
    generated_tokens: int | None = None
    target: str = "ar-MSA"

    def to_dict(self) -> dict[str, Any]:
        """Encode the structured result as JSON-compatible values."""
        return dict(json.loads(self.to_json()))

    def to_json(self) -> str:
        """Serialize a single result without ASCII escaping."""
        fields = asdict(self)
        fields["normalization"] = self.normalization.to_dict() if self.normalization else None
        fields["eligibility"] = {use.value: self.eligibility.clearance(use) for use in ModelUse}
        return json.dumps(fields, ensure_ascii=False, allow_nan=False)


class _Generator(Protocol):
    def generate(
        self, texts: Sequence[str], dialect: str | None, config: GenerationConfig
    ) -> list[tuple[str, tuple[str, ...], int]]: ...


class DialectTranslator:
    """Translate independent texts using an explicit baseline or local artifact."""

    def __init__(
        self,
        backend: Backend = "identity",
        *,
        normalizer: DialectNormalizer | None = None,
        rules: Iterable[TranslationRule] = (),
        batch_size: int = 16,
    ) -> None:
        if backend not in {"identity", "normalization", "word", "phrase"}:
            raise ValueError("Use from_artifact for the native translation backend")
        if type(batch_size) is not int or not 1 <= batch_size <= 128:
            raise ValueError("Batch size must be between 1 and 128")
        self._backend: Backend = backend
        self._normalizer = normalizer
        if backend == "normalization" and normalizer is None:
            self._normalizer = DialectNormalizer("conservative")
        self._batch_size = batch_size
        self._taxonomy = Taxonomy.read()
        self._generator: _Generator | None = None
        self._model_identifier: str = f"baseline-{backend}"
        self._revision: str | None = None
        self._generation: GenerationConfig | None = None
        self._eligibility = ModelEligibility(
            Track.RESEARCH if backend in {"word", "phrase"} else Track.SYNTHETIC
        )
        self._rules: dict[str, dict[str, str]] = {}
        for rule in rules:
            dialect_id(rule.dialect, self._taxonomy)
            if (
                backend not in {"word", "phrase"}
                or not all(field.strip() for field in asdict(rule).values())
                or not has_arabic(rule.source)
                or not has_arabic(rule.target)
                or rule.source != rule.source.strip()
                or (backend == "word" and len(rule.source.split()) != 1)
            ):
                raise ValueError("Invalid reviewed word or phrase rule")
            replacements = self._rules.setdefault(rule.dialect, {})
            if rule.source in replacements:
                raise ValueError("Duplicate rule within source dialect")
            replacements[rule.source] = rule.target
        self._patterns = {
            key: re.compile(
                rf"(?<!{_BOUNDARY})(?:"
                + "|".join(
                    re.escape(word) for word in sorted(values, key=lambda word: (-len(word), word))
                )
                + rf")(?!{_BOUNDARY})"
            )
            for key, values in self._rules.items()
        }

    @classmethod
    def from_artifact(
        cls,
        folder: str | Path,
        *,
        revision: str,
        backend: Literal["native"] = "native",
        device: Literal["cpu", "cuda"] = "cpu",
        use: ModelUse | str = ModelUse.LOCAL_RESEARCH,
        normalizer: DialectNormalizer | None = None,
        batch_size: int = 16,
    ) -> "DialectTranslator":
        """Verify the pinned local receipt and load an optional native runtime."""
        from lahja.translation.native import load_native

        if backend != "native":
            raise ValueError("Unsupported translation artifact backend")
        result = cls(normalizer=normalizer, batch_size=batch_size)
        native, identity, eligibility, generation = load_native(
            Path(folder), revision, device, use, result._taxonomy
        )
        result._backend = backend
        result._revision = revision
        result._generator = native
        result._model_identifier = identity
        result._eligibility = eligibility
        result._generation = generation
        return result

    def _batch(
        self,
        texts: Sequence[str],
        dialect: str | None,
        generation: GenerationConfig | None,
        protected_spans: tuple[Span, ...] = (),
    ) -> Iterator[TranslationResult]:
        normalized = [
            self._normalizer.normalize(text, dialect=dialect, protected_spans=protected_spans)
            if self._normalizer
            else None
            for text in texts
        ]
        inputs = [item.text if item else text for item, text in zip(normalized, texts, strict=True)]
        active = [text for text in inputs if text.strip()]
        outputs = iter(
            self._generator.generate(active, dialect, generation)
            if self._generator and generation and active
            else ()
        )
        pattern = self._patterns.get(dialect) if dialect is not None else None
        for original, text, normalization in zip(texts, inputs, normalized, strict=True):
            warnings = list(normalization.warnings if normalization else ())
            status: Status = "baseline"
            output = text
            token_count = None
            if self._generator and text.strip():
                output, notes, token_count = next(outputs)
                warnings.extend(notes)
                status = "generated"
            elif self._backend in {"word", "phrase"}:
                status = "partial"
                warnings.append("limited_rule_coverage")
                if pattern is not None and dialect is not None:
                    values = self._rules[dialect]
                    blocked = [(m.start(), m.end()) for m in _LITERALS.finditer(text)]
                    blocked.extend(
                        protected_spans
                        if normalization is None
                        else (span.normalized_span for span in normalization.protected_spans)
                    )
                    output = pattern.sub(
                        lambda m: (
                            m[0]
                            if any(a < m.end() and m.start() < b for a, b in blocked)
                            else values[m[0]]
                        ),
                        text,
                    )
                if output == text:
                    warnings.append("no_rule_applied")
            elif not self._generator:
                warnings.append("baseline_only")
            if not output.strip():
                status = "empty"
                warnings.append("empty_translation")
            elif has_arabic(original) and not has_arabic(output):
                warnings.append("output_has_no_arabic_letters")
            findings = preservation_checks(original, output, protected_spans=protected_spans)
            warnings.extend(
                f"possible_{finding.kind}_loss" for finding in findings if finding.missing
            )
            yield TranslationResult(
                original,
                output,
                dialect,
                normalization,
                status,
                self._backend,
                self._model_identifier,
                self._revision,
                generation,
                tuple(warnings),
                findings,
                self._eligibility,
                token_count,
            )

    def _config(self, generation: GenerationConfig | None) -> GenerationConfig | None:
        if generation is not None and self._generator is None:
            raise ValueError("Generation settings require a native artifact")
        return generation or self._generation

    def translate(
        self,
        text: str,
        *,
        source_dialect: str | None = None,
        protected_spans: Iterable[Span] = (),
        generation: GenerationConfig | None = None,
    ) -> TranslationResult:
        """Translate one text and optionally check exact protected input ranges."""
        return next(
            self._batch(
                [text],
                dialect_id(source_dialect, self._taxonomy),
                self._config(generation),
                _span_ranges(text, protected_spans),
            )
        )

    def translate_iter(
        self,
        texts: Iterable[str],
        *,
        source_dialect: str | None = None,
        generation: GenerationConfig | None = None,
    ) -> Iterator[TranslationResult]:
        """Process at most one configured batch ahead, preserving input order."""
        dialect = dialect_id(source_dialect, self._taxonomy)
        config = self._config(generation)
        source = iter(texts)
        while batch := list(islice(source, self._batch_size)):
            yield from self._batch(batch, dialect, config)

    def translate_batch(
        self,
        texts: Iterable[str],
        *,
        source_dialect: str | None = None,
        generation: GenerationConfig | None = None,
    ) -> list[TranslationResult]:
        """Materialize ordered translation results."""
        return list(
            self.translate_iter(texts, source_dialect=source_dialect, generation=generation)
        )
