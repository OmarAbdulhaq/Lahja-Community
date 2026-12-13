"""Typed score semantics for experimental inference without optional dependencies."""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ScoreType(StrEnum):
    PROBABILITY = "model_probability"
    LOGIT = "logit"
    MARGIN = "decision_margin"
    FUSION = "fusion_score"


class Track(StrEnum):
    RESEARCH = "research"
    OPEN = "open"
    SYNTHETIC = "synthetic"


class CalibrationStatus(StrEnum):
    UNCALIBRATED = "uncalibrated"
    SYNTHETIC = "synthetic_fit"
    FITTED = "fit_pending_independent_validation"


def check_hash(value: str) -> None:
    """Require the canonical hexadecimal form of a SHA-256 digest."""
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a SHA-256 digest")


def validate_probability(values: Sequence[float]) -> None:
    """Reject invalid class distributions, tolerating floating-point summation error."""
    if (
        not values
        or not all(0 <= p <= 1 for p in values)
        or not math.isclose(sum(values), 1, rel_tol=0, abs_tol=1e-6)
    ):
        raise ValueError("Expected a probability distribution")


def softmax(values: Sequence[float], temperature: float = 1) -> tuple[float, ...]:
    """Normalize finite logits with stable max subtraction."""
    if not values or not all(map(math.isfinite, values)) or not 0 < temperature < math.inf:
        raise ValueError("Expected finite logits and positive finite temperature")
    maximum = max(values)
    weights = tuple(math.exp((value - maximum) / temperature) for value in values)
    total = sum(weights)
    return tuple(weight / total for weight in weights)


@dataclass(frozen=True, slots=True)
class ScoreSpec:
    """Bind ordered score columns to a task and checkpoint receipt digest."""

    model_identifier: str
    checkpoint_sha256: str
    track: Track
    task: str
    score_type: ScoreType
    class_labels: tuple[str, ...]

    def __post_init__(self) -> None:
        check_hash(self.checkpoint_sha256)
        if (
            not self.model_identifier
            or self.task not in {"country", "region", "register"}
            or not self.class_labels
            or not all(self.class_labels)
            or len(set(self.class_labels)) != len(self.class_labels)
        ):
            raise ValueError("Invalid score vocabulary or model identity")


@dataclass(frozen=True, slots=True)
class ScoreVector:
    """Preserve canonical ordered raw scores and the backend's original top label."""

    spec: ScoreSpec
    raw_scores: tuple[float, ...]
    native_prediction: str | None = None

    def __post_init__(self) -> None:
        if len(self.raw_scores) != len(self.spec.class_labels) or not all(
            map(math.isfinite, self.raw_scores)
        ):
            raise ValueError("Invalid score dimensions or nonfinite scores")
        if (
            self.native_prediction is not None
            and self.native_prediction not in self.spec.class_labels
        ):
            raise ValueError("Native prediction is outside score vocabulary")
        if self.spec.score_type == ScoreType.PROBABILITY:
            validate_probability(self.raw_scores)

    @property
    def probabilities(self) -> tuple[float, ...] | None:
        """Expose native distributions or uncalibrated softmax of transformer logits."""
        if self.spec.score_type == ScoreType.LOGIT:
            return softmax(self.raw_scores)
        return self.raw_scores if self.spec.score_type == ScoreType.PROBABILITY else None


def adapt_scores(spec: ScoreSpec, row: Mapping[str, Any]) -> ScoreVector:
    """Adapt classical, transformer, multi-task and explicit hierarchy fusion rows."""
    head = row.get(spec.task)
    if isinstance(head, Mapping):
        if head.keys() == set(spec.class_labels) and spec.score_type == ScoreType.LOGIT:
            return ScoreVector(
                spec,
                tuple(head[label] for label in spec.class_labels),
                max(spec.class_labels, key=head.__getitem__),
            )
        row = head
    field = {
        ScoreType.MARGIN: "decision_scores",
        ScoreType.PROBABILITY: "probabilities",
        ScoreType.LOGIT: "logits",
        ScoreType.FUSION: "fusion_scores",
    }[spec.score_type]
    values = row.get(field)
    if values is None:
        raise ValueError(f"Backend row has no compatible {field} columns")
    if spec.score_type == ScoreType.MARGIN and isinstance(values, (int, float)):
        if len(spec.class_labels) != 2:
            raise ValueError("Scalar decision scores require two ordered classes")
        values = (-values, values)
    if isinstance(values, Mapping):
        if values.keys() != set(spec.class_labels):
            raise ValueError("Score columns differ from declared vocabulary")
        values = tuple(values[label] for label in spec.class_labels)
    return ScoreVector(spec, tuple(values), row.get("label"))
