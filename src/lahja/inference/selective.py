"""Experimental single-backend selective predictions and optional disagreement."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from lahja.classification.hierarchy import Hierarchy
from lahja.inference.calibration import Calibrator, Method
from lahja.inference.scores import CalibrationStatus, ScoreSpec, ScoreVector, adapt_scores
from lahja.preprocessing.analysis import script_statistics


class Decision(StrEnum):
    ACCEPT = "accept"
    CANDIDATES = "candidates_only"
    FALLBACK = "regional_fallback"
    ABSTAIN = "abstain"
    UNSUPPORTED = "unsupported_input"


@dataclass(frozen=True, slots=True)
class Uncertainty:
    maximum_probability: float | None
    raw_margin: float | None
    entropy: float | None
    normalized_entropy: float | None


@dataclass(frozen=True, slots=True)
class Candidate:
    label: str
    rank: int
    raw_score: float
    probability: float | None
    regions: tuple[str, ...]
    calibration_status: CalibrationStatus


@dataclass(frozen=True, slots=True)
class Head:
    scores: ScoreVector
    prediction: str
    candidates: tuple[Candidate, ...]
    probabilities: tuple[float, ...] | None
    calibrated_probabilities: tuple[float, ...] | None
    uncertainty: Uncertainty
    calibration_status: CalibrationStatus
    calibration_method: Method
    calibration_artifact_id: str | None


def summarize(
    scores: ScoreVector, k: int, hierarchy: Hierarchy, calibrator: Calibrator | None = None
) -> Head:
    """Rank a head and compute probability uncertainty only on valid distributions."""
    labels = scores.spec.class_labels
    if not 1 <= k <= len(labels):
        raise ValueError("Requested k exceeds score vocabulary or is less than one")
    raw = scores.raw_scores
    native = sorted(range(len(labels)), key=lambda i: (-raw[i], labels[i]))
    probabilities = scores.probabilities
    calibrated = calibrator.apply(scores) if calibrator is not None else None
    distribution = calibrated if calibrated is not None else probabilities
    values = distribution if distribution is not None else raw
    order = sorted(range(len(labels)), key=lambda i: (-values[i], labels[i]))
    status = calibrator.status if calibrator else CalibrationStatus.UNCALIBRATED
    entropy = -sum(p * math.log(p) for p in distribution if p) if distribution is not None else None
    return Head(
        scores,
        scores.native_prediction or labels[native[0]],
        tuple(
            Candidate(
                labels[i],
                rank,
                raw[i],
                None if distribution is None else distribution[i],
                tuple(sorted(hierarchy.parents.get(labels[i], ()))),
                status,
            )
            for rank, i in enumerate(order[:k], 1)
        ),
        probabilities,
        calibrated if status != CalibrationStatus.UNCALIBRATED else None,
        Uncertainty(
            max(distribution) if distribution is not None else None,
            raw[native[0]] - raw[native[1]] if len(native) > 1 else None,
            entropy,
            entropy / math.log(len(labels)) if entropy is not None and len(labels) > 1 else entropy,
        ),
        status,
        calibrator.method if calibrator else Method.IDENTITY,
        calibrator.artifact_id if calibrator else None,
    )


@dataclass(frozen=True, slots=True)
class Policy:
    """Optional user-provided heuristics. Defaults expose candidates and abstain."""

    country_min_probability: float | None = None
    country_min_margin: float | None = None
    region_min_probability: float | None = None
    region_min_margin: float | None = None
    fallback_country_depth: int = 2
    reject_latin_only: bool = False
    require_country_agreement: bool = False

    def __post_init__(self) -> None:
        for value in (self.country_min_probability, self.region_min_probability):
            if value is not None and not 0 <= value <= 1:
                raise ValueError("Probability thresholds require [0, 1]")
        for value in (self.country_min_margin, self.region_min_margin):
            if value is not None and not 0 <= value < math.inf:
                raise ValueError("Margin thresholds require a finite nonnegative value")
        if self.fallback_country_depth < 1:
            raise ValueError("Fallback depth must be positive")

    @property
    def identifier(self) -> str:
        """Identify the exact heuristic configuration."""
        return hashlib.sha256(self.payload()).hexdigest()

    def payload(self) -> bytes:
        """Encode a policy configuration separately from classifier artifacts."""
        return json.dumps({"schema": 1, **asdict(self)}, sort_keys=True).encode()


@dataclass(frozen=True, slots=True)
class Prediction:
    model_identifiers: tuple[str, ...]
    taxonomy_version: str
    policy_identifier: str
    input_script: str
    input_flags: tuple[str, ...]
    country: Head | None
    region: Head | None
    register: Head | None
    country_decision: Decision
    region_decision: Decision
    country_output: str | None
    region_output: str | None
    compatible: bool | None
    abstention_reason: str | None
    disagreement: Disagreement | None = None


def _passes(head: Head | None, min_p: float | None, min_margin: float | None) -> bool:
    if head is None or (min_p is None and min_margin is None):
        return False
    u = head.uncertainty
    return (
        min_p is None or (u.maximum_probability is not None and u.maximum_probability >= min_p)
    ) and (min_margin is None or (u.raw_margin is not None and u.raw_margin >= min_margin))


@dataclass(frozen=True, slots=True)
class Disagreement:
    top_one_disagrees: bool
    shared_regions: tuple[str, ...]
    top_k_overlap: float
    jensen_shannon: float | None
    track: str
    task: str


def compare(left: Head, right: Head, hierarchy: Hierarchy) -> Disagreement:
    """Compare same-track rankings and aligned probability distributions when defined."""
    a, b = left.scores.spec, right.scores.spec
    if a.track != b.track or a.task != b.task:
        raise ValueError("Disagreement requires matching task and permission track")
    one, two = ({c.label for c in h.candidates} for h in (left, right))
    regions = hierarchy.parents.get(left.prediction, frozenset()) & hierarchy.parents.get(
        right.prediction, frozenset()
    )
    divergence = None
    p = left.calibrated_probabilities or left.probabilities
    q = right.calibrated_probabilities or right.probabilities
    if p is not None and q is not None and set(a.class_labels) == set(b.class_labels):
        aligned = dict(zip(b.class_labels, q, strict=True))
        divergence = 0.0
        for label, x in zip(a.class_labels, p, strict=True):
            y = aligned[label]
            midpoint = (x + y) / 2
            divergence += sum(v * math.log(v / midpoint) for v in (x, y) if v) / 2
    return Disagreement(
        left.prediction != right.prediction,
        tuple(sorted(regions)),
        len(one & two) / len(one | two),
        divergence,
        a.track,
        a.task,
    )


def _input(text: str, policy: Policy) -> tuple[str, tuple[str, ...], str | None]:
    stats = script_statistics(text)
    flags: tuple[str, ...] = (stats.script,)
    if stats.script != "empty" and len(text.split()) == 1:
        flags += ("single_whitespace_token",)
    if stats.counts.get("arabic") == 1:
        flags += ("one_arabic_letter",)
    if stats.script == "latin_script":
        flags += ("arabizi_or_non_arabic",)
    reason = None
    if stats.script == "empty":
        reason = "empty" if not text else "whitespace_only"
    elif stats.script == "other_script":
        reason = "no_supported_script_letters"
    elif stats.script == "latin_script" and policy.reject_latin_only:
        reason = "latin_excluded_by_policy"
    return stats.script, flags, reason


class Predictor:
    """Apply experimental policy to explicit ordered scores from a local batch backend."""

    def __init__(
        self,
        hierarchy: Hierarchy,
        specs: Sequence[ScoreSpec],
        score_batch: Callable[[Sequence[str]], Sequence[Mapping[str, Any]]],
        *,
        policy: Policy = Policy(),
        calibrators: Sequence[Calibrator] = (),
    ) -> None:
        self.hierarchy, self.specs, self.score_batch, self.policy = (
            hierarchy,
            tuple(specs),
            score_batch,
            policy,
        )
        self.calibrators = {c.spec: c for c in calibrators}
        if not specs or len({s.task for s in specs}) != len(specs):
            raise ValueError("Expected one or more distinct heads")
        if len({s.track for s in specs}) != 1 or any(s not in specs for s in self.calibrators):
            raise ValueError("Incompatible track or calibrator")
        for spec in self.specs:
            allowed = hierarchy.score_labels[spec.task]
            if not set(spec.class_labels) <= allowed:
                raise ValueError("Expected canonical taxonomy labels for declared head")
        self.policy_identifier = policy.identifier
        self.models = tuple(dict.fromkeys(spec.model_identifier for spec in specs))

    def predict_batch(
        self,
        texts: Sequence[str],
        *,
        country_k: int = 1,
        region_k: int = 1,
        disagreement: Sequence[Disagreement | None] | None = None,
    ) -> list[Prediction]:
        """Predict in input order, skipping backend work for unsupported inputs."""
        if isinstance(texts, (str, bytes)) or not all(isinstance(t, str) for t in texts):
            raise TypeError("Expected a sequence of Unicode strings")
        for spec in self.specs:
            k = {"country": country_k, "region": region_k, "register": 1}[spec.task]
            if not 1 <= k <= len(spec.class_labels):
                raise ValueError("Requested k is outside the head vocabulary")
        inputs = [_input(text, self.policy) for text in texts]
        comparisons = [None] * len(texts) if disagreement is None else disagreement
        if len(comparisons) != len(texts) or any(
            item is not None and (item.track != self.specs[0].track or item.task != "country")
            for item in comparisons
        ):
            raise ValueError("Disagreement must match batch size and permission track")
        valid = [t for t, (_, _, reason) in zip(texts, inputs, strict=True) if reason is None]
        rows = self.score_batch(valid) if valid else ()
        if len(rows) != len(valid):
            raise ValueError("Backend returned wrong batch size")
        iterator = iter(rows)
        return [
            self._decide(
                entry,
                next(iterator) if entry[2] is None else None,
                country_k,
                region_k,
                comparison,
            )
            for entry, comparison in zip(inputs, comparisons, strict=True)
        ]

    def _decide(
        self,
        entry: tuple[str, tuple[str, ...], str | None],
        row: Mapping[str, Any] | None,
        country_k: int,
        region_k: int,
        disagreement: Disagreement | None,
    ) -> Prediction:
        script, flags, reason = entry
        common = (self.models, self.hierarchy.version, self.policy_identifier, script, flags)
        if row is None:
            return Prediction(
                *common,
                None,
                None,
                None,
                Decision.UNSUPPORTED,
                Decision.UNSUPPORTED,
                None,
                None,
                None,
                reason,
            )
        heads = {}
        for spec in self.specs:
            k = {"country": country_k, "region": region_k, "register": 1}[spec.task]
            heads[spec.task] = summarize(
                adapt_scores(spec, row),
                k,
                self.hierarchy,
                self.calibrators.get(spec),
            )
        return self._apply_policy(common, heads, country_k, region_k, disagreement)

    def _apply_policy(
        self,
        common: tuple[tuple[str, ...], str, str, str, tuple[str, ...]],
        heads: Mapping[str, Head],
        country_k: int,
        region_k: int,
        disagreement: Disagreement | None,
    ) -> Prediction:
        """Resolve decisions after the input checks and ordered head summaries."""
        p = self.policy
        country, region = heads.get("country"), heads.get("region")
        c = country.candidates[0].label if country else None
        r = region.candidates[0].label if region else None
        compatible = self.hierarchy.compatible(c, r) if c and r else None
        accept_c = _passes(country, p.country_min_probability, p.country_min_margin) and (
            not p.require_country_agreement
            or (disagreement is not None and not disagreement.top_one_disagrees)
        )
        accept_r = _passes(region, p.region_min_probability, p.region_min_margin)
        region_decision = Decision.ACCEPT if accept_r else Decision.ABSTAIN
        if country and not accept_c and accept_r:
            depth = min(p.fallback_country_depth, len(country.scores.spec.class_labels))
            candidates = country.candidates
            if len(candidates) < depth:
                candidates = summarize(
                    country.scores, depth, self.hierarchy, self.calibrators.get(country.scores.spec)
                ).candidates
            if all(r in candidate.regions for candidate in candidates[:depth]):
                region_decision = Decision.FALLBACK
            else:
                accept_r, region_decision = False, Decision.ABSTAIN
        return Prediction(
            *common,
            country,
            region,
            heads.get("register"),
            Decision.ACCEPT
            if accept_c
            else Decision.CANDIDATES
            if country and country_k > 1
            else Decision.ABSTAIN,
            region_decision,
            c if accept_c else None,
            r if accept_r else None,
            compatible,
            None if accept_c and accept_r else "policy_evidence_insufficient_or_head_absent",
            disagreement,
        )

    def predict(self, text: str, *, country_k: int = 1, region_k: int = 1) -> Prediction:
        """Return the same structured result for a single text."""
        return self.predict_batch([text], country_k=country_k, region_k=region_k)[0]
