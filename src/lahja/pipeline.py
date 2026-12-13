"""Explicit composition of Lahja's offline text engines."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from typing import Any, Literal

from lahja.classifier import DialectClassifier, PredictionResult
from lahja.errors import LahjaError
from lahja.normalization import DialectNormalizer, NormalizationResult
from lahja.preprocessing import ProcessingResult, TextPreprocessor
from lahja.translation import DialectTranslator, GenerationConfig, TranslationResult
from lahja.transliteration import ArabiziTransliterator, TransliterationResult

Engine = (
    ArabiziTransliterator
    | TextPreprocessor
    | DialectNormalizer
    | DialectClassifier
    | DialectTranslator
)
TaskResult = (
    TransliterationResult
    | ProcessingResult
    | NormalizationResult
    | PredictionResult
    | TranslationResult
)
Span = tuple[int, int]
UncertaintyPolicy = Literal["stop", "preserve", "continue"]
FailurePolicy = Literal["raise", "stop", "preserve"]


@dataclass(frozen=True, slots=True)
class PipelineStage:
    """Bind an existing engine and explicit per-call options to a stage."""

    engine: Engine
    dialect: str | None = None
    top_k: int = 1
    on_uncertain: UncertaintyPolicy = "preserve"
    on_error: FailurePolicy = "raise"
    generation: GenerationConfig | None = None

    def __post_init__(self) -> None:
        """Reject settings that would otherwise be ignored."""
        if not isinstance(
            self.engine,
            (
                ArabiziTransliterator,
                TextPreprocessor,
                DialectNormalizer,
                DialectClassifier,
                DialectTranslator,
            ),
        ):
            raise TypeError("Expected a Lahja text engine")
        if self.on_uncertain not in {"stop", "preserve", "continue"}:
            raise ValueError("Invalid uncertainty policy")
        if self.on_error not in {"raise", "stop", "preserve"}:
            raise ValueError("Invalid failure policy")
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(self.engine, DialectClassifier) and self.top_k != 1:
            raise ValueError("top_k requires a classifier")
        if self.dialect is not None and not isinstance(
            self.engine, (ArabiziTransliterator, DialectNormalizer, DialectTranslator)
        ):
            raise ValueError("This engine does not accept a dialect")
        if self.generation is not None and (
            not isinstance(self.engine, DialectTranslator)
            or not isinstance(self.generation, GenerationConfig)
        ):
            raise ValueError("generation requires a translator and GenerationConfig")


@dataclass(frozen=True, slots=True)
class PipelineStageResult:
    """Record a stage input, accepted output and original task result."""

    engine: str
    input_text: str
    output_text: str
    status: Literal["applied", "predicted", "preserved", "stopped", "failed"]
    warnings: tuple[str, ...]
    result: TaskResult | None
    input_spans: tuple[Span, ...]
    output_spans: tuple[Span, ...]
    configuration: dict[str, Any]
    error_code: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the envelope without changing the nested task schema."""
        result = self.result
        payload = None
        if isinstance(result, ProcessingResult):
            payload = asdict(result)
            payload["applied_transformations"] = list(result.applied_transformations)
            payload["validation_issues"] = list(result.validation_issues)
        elif result is not None:
            payload = result.to_dict()
        return {
            "engine": self.engine,
            "input_text": self.input_text,
            "output_text": self.output_text,
            "status": self.status,
            "warnings": list(self.warnings),
            "result": payload,
            "input_spans": [list(span) for span in self.input_spans],
            "output_spans": [list(span) for span in self.output_spans],
            "configuration": self.configuration,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Versioned execution record with warnings attributed to ordered stages."""

    original_text: str
    text: str
    status: Literal["complete", "stopped"]
    stages: tuple[PipelineStageResult, ...]
    protected_spans: tuple[Span, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return schema 1 as JSON-compatible values."""
        return {
            "schema_version": 1,
            "original_text": self.original_text,
            "text": self.text,
            "status": self.status,
            "stages": [stage.to_dict() for stage in self.stages],
            "protected_spans": [list(span) for span in self.protected_spans],
        }

    def to_json(self) -> str:
        """Serialize a single Unicode pipeline result."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)


def _mapped_spans(
    result: TaskResult, spans: tuple[Span, ...], original: str, output: str
) -> tuple[Span, ...] | None:
    """Map only ranges whose unchanged contents have exact provenance."""
    if not spans or output == original:
        return spans
    if isinstance(result, NormalizationResult):
        mappings = [(span.original_span, span.normalized_span) for span in result.protected_spans]
    elif isinstance(result, TransliterationResult):
        mappings = [(span.original_span, span.output_span) for span in result.protected_spans]
    else:
        return None
    mapped = []
    for start, end in spans:
        for (left, right), (out_left, out_right) in mappings:
            if left <= start < end <= right and original[left:right] == output[out_left:out_right]:
                mapped.append((out_left + start - left, out_left + end - left))
                break
        else:
            return None
    return tuple(mapped)


def _run(
    stage: PipelineStage, text: str, spans: tuple[Span, ...]
) -> tuple[TaskResult, str, tuple[str, ...], bool]:
    """Dispatch without deriving downstream options from prior results."""
    engine = stage.engine
    if isinstance(engine, DialectClassifier):
        prediction = engine.predict(text, top_k=stage.top_k)
        warnings = (f"classification_calibration:{prediction.calibration_status}",)
        return prediction, text, warnings, False
    if isinstance(engine, TextPreprocessor):
        processing = engine.process(text)
        return processing, processing.text, processing.validation_issues, False
    if isinstance(engine, DialectNormalizer):
        normalization = engine.normalize(text, dialect=stage.dialect, protected_spans=spans)
        return normalization, normalization.text, normalization.warnings, False
    if isinstance(engine, ArabiziTransliterator):
        transliteration = engine.transliterate(
            text, source_dialect=stage.dialect, protected_spans=spans
        )
        uncertain = (
            transliteration.status == "partial"
            or bool(transliteration.ambiguous_spans)
            or "ambiguous_spelling" in transliteration.warnings
        )
        return transliteration, transliteration.text, transliteration.warnings, uncertain
    translation = engine.translate(
        text, source_dialect=stage.dialect, protected_spans=spans, generation=stage.generation
    )
    uncertain = translation.status != "generated" or any(
        warning.startswith("possible_")
        or warning
        in {
            "input_truncated",
            "output_missing_eos",
            "output_token_limit_reached",
            "output_has_no_arabic_letters",
            "source_dialect_not_used_by_model",
        }
        for warning in translation.warnings
    )
    return translation, translation.text, translation.warnings, uncertain


class TextPipeline:
    """Run configured stages in fixed order with per-record provenance."""

    def __init__(self, stages: Iterable[PipelineStage]) -> None:
        self.stages = tuple(stages)
        if any(not isinstance(stage, PipelineStage) for stage in self.stages):
            raise TypeError("Expected PipelineStage instances")

    def process(self, text: str, *, protected_spans: Iterable[Span] = ()) -> PipelineResult:
        """Process one string with optional disjoint input code-point ranges."""
        if not isinstance(text, str):
            raise TypeError("Expected a Unicode string")
        spans = tuple(sorted(protected_spans))
        end = 0
        for start, stop in spans:
            if (
                type(start) is not int
                or type(stop) is not int
                or not end <= start < stop <= len(text)
            ):
                raise ValueError("Protected ranges must be nonempty, disjoint input offsets")
            end = stop
        original = text
        steps: list[PipelineStageResult] = []
        for stage in self.stages:
            step = self._process_stage(stage, text, spans)
            steps.append(step)
            text, spans = step.output_text, step.output_spans
            if step.status == "stopped":
                return PipelineResult(original, text, "stopped", tuple(steps), spans)
        return PipelineResult(original, text, "complete", tuple(steps), spans)

    @staticmethod
    def _process_stage(
        stage: PipelineStage, text: str, spans: tuple[Span, ...]
    ) -> PipelineStageResult:
        name = type(stage.engine).__name__
        config: dict[str, Any] = {
            "dialect": stage.dialect,
            "top_k": stage.top_k,
            "on_error": stage.on_error,
            "on_uncertain": stage.on_uncertain,
        }
        if isinstance(stage.engine, TextPreprocessor):
            config["preprocessing"] = asdict(stage.engine.config)
        if stage.generation is not None:
            config["generation"] = asdict(stage.generation)
        try:
            result, output, warnings, uncertain = _run(stage, text, spans)
        except Exception as error:
            if stage.on_error == "raise":
                raise
            return PipelineStageResult(
                name,
                text,
                text,
                "stopped" if stage.on_error == "stop" else "failed",
                ("stage_failed",),
                None,
                spans,
                spans,
                config,
                error.code if isinstance(error, LahjaError) else type(error).__name__,
                str(error),
            )
        mapped = _mapped_spans(result, spans, text, output)
        if mapped is None:
            warnings += ("protected_span_mapping_unavailable",)
        if (uncertain or mapped is None) and stage.on_uncertain == "stop":
            return PipelineStageResult(
                name, text, text, "stopped", warnings, result, spans, spans, config
            )
        if mapped is None or (uncertain and stage.on_uncertain == "preserve"):
            return PipelineStageResult(
                name, text, text, "preserved", warnings, result, spans, spans, config
            )
        return PipelineStageResult(
            name,
            text,
            output,
            "predicted" if isinstance(result, PredictionResult) else "applied",
            warnings,
            result,
            spans,
            mapped,
            config,
        )

    def iter_process(self, texts: Iterable[str]) -> Iterator[PipelineResult]:
        """Process inputs lazily in order using bounded per-record execution."""
        for text in texts:
            yield self.process(text)

    def process_batch(self, texts: Iterable[str]) -> list[PipelineResult]:
        """Materialize ordered results using the same semantics as streaming."""
        return list(self.iter_process(texts))
