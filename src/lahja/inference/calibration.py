"""Fit and verify local calibration artifacts from explicitly approved score manifests."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from lahja.inference.scores import (
    CalibrationStatus,
    ScoreSpec,
    ScoreType,
    ScoreVector,
    Track,
    check_hash,
    softmax,
)


class Method(StrEnum):
    IDENTITY = "identity"
    TEMPERATURE = "temperature"
    SIGMOID = "sigmoid"
    ISOTONIC = "isotonic"


def _read(path: Path, expected: str) -> Any:
    check_hash(expected)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Calibration JSON checksum mismatch")
    return json.loads(payload)


def _spec(data: dict[str, Any]) -> ScoreSpec:
    return ScoreSpec(
        data["model_identifier"],
        data["checkpoint_sha256"],
        Track(data["track"]),
        data["task"],
        ScoreType(data["score_type"]),
        tuple(data["class_labels"]),
    )


@dataclass(frozen=True, slots=True)
class Calibrator:
    """A portable transform bound to one ordered model head and approved dataset."""

    spec: ScoreSpec
    method: Method
    dataset_sha256: str
    permission: str
    parameters: tuple[float, ...]

    def __post_init__(self) -> None:
        check_hash(self.dataset_sha256)
        p = self.parameters
        compatible = {
            Method.IDENTITY: not p,
            Method.TEMPERATURE: self.spec.score_type == ScoreType.LOGIT
            and len(p) == 1
            and p[0] > 0,
            Method.SIGMOID: self.spec.score_type == ScoreType.MARGIN and len(p) == 2 and p[0] >= 0,
            Method.ISOTONIC: self.spec.score_type in {ScoreType.MARGIN, ScoreType.PROBABILITY}
            and len(p) >= 4
            and len(p) % 2 == 0
            and all(a < b for a, b in zip(p[::2], p[2::2]))
            and all(0 <= a <= b <= 1 for a, b in zip(p[1::2], p[3::2])),
        }
        if (
            not self.permission
            or not all(map(math.isfinite, p))
            or not compatible[self.method]
            or len(self.spec.class_labels) < 2
            or (
                self.method in {Method.SIGMOID, Method.ISOTONIC}
                and len(self.spec.class_labels) != 2
            )
        ):
            raise ValueError("Invalid or incompatible calibration parameters")

    @property
    def status(self) -> CalibrationStatus:
        """Distinguish a software fixture from a fit awaiting validation."""
        if self.method == Method.IDENTITY:
            return CalibrationStatus.UNCALIBRATED
        if self.spec.track == Track.SYNTHETIC:
            return CalibrationStatus.SYNTHETIC
        return CalibrationStatus.FITTED

    def apply(self, scores: ScoreVector) -> tuple[float, ...] | None:
        """Transform a compatible score vector into its class-ordered distribution."""
        if scores.spec != self.spec:
            raise ValueError("Calibrator model, track, task, score type or label order mismatch")
        if self.method == Method.IDENTITY:
            return scores.probabilities
        if self.method == Method.TEMPERATURE:
            return softmax(scores.raw_scores, self.parameters[0])
        x = scores.raw_scores[1]
        if self.method == Method.SIGMOID:
            z = self.parameters[0] * x + self.parameters[1]
            p = math.exp(-abs(z))
            positive = 1 / (1 + p) if z >= 0 else p / (1 + p)
        else:
            from bisect import bisect_right

            xs, ys = self.parameters[::2], self.parameters[1::2]
            i = bisect_right(xs, x)
            if i == 0 or i == len(xs):
                positive = ys[0] if i == 0 else ys[-1]
            else:
                fraction = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
                positive = ys[i - 1] + fraction * (ys[i] - ys[i - 1])
        return 1 - positive, positive

    def payload(self) -> bytes:
        """Encode portable JSON with a versioned, deterministic representation."""
        return json.dumps({"schema": 1, **asdict(self)}, sort_keys=True, allow_nan=False).encode()

    @property
    def artifact_id(self) -> str:
        """Return the digest of the exact artifact bytes."""
        return hashlib.sha256(self.payload()).hexdigest()

    @classmethod
    def restore(cls, path: Path, expected_sha256: str, spec: ScoreSpec) -> "Calibrator":
        """Verify bytes and require exact model compatibility before restoration."""
        data = _read(path, expected_sha256)
        if data["schema"] != 1 or _spec(data["spec"]) != spec:
            raise ValueError("Incompatible calibrator schema or model")
        artifact = cls(
            spec,
            Method(data["method"]),
            data["dataset_sha256"],
            data["permission"],
            tuple(data["parameters"]),
        )
        if artifact.artifact_id != expected_sha256:
            raise ValueError("Noncanonical calibration artifact")
        return artifact


def fit(
    path: Path,
    *,
    approved_sha256: str,
    spec: ScoreSpec,
    method: Method,
) -> Calibrator:
    """Fit from an audited digest whose manifest contains the exact labelled score rows."""
    data = _read(path, approved_sha256)
    if (
        data.get("schema") != 1
        or data.get("partition") != "calibration"
        or data.get("previously_consulted") is not False
        or data.get("groups_disjoint") is not True
        or not data.get("permission")
        or _spec(data["spec"]) != spec
        or (spec.track == Track.OPEN and data.get("commercial_calibration") is not True)
    ):
        raise ValueError("Calibration requires a separately approved calibration partition")
    rows = data["rows"]
    x = [ScoreVector(spec, tuple(row["scores"])).raw_scores for row in rows]
    index = {label: i for i, label in enumerate(spec.class_labels)}
    if any(row["target"] not in index or not row.get("group") for row in rows):
        raise ValueError("Calibration requires supported explicit targets and group IDs")
    y = [index[row["target"]] for row in rows]
    if set(y) != set(index.values()) or len({row["group"] for row in rows}) < 2:
        raise ValueError("Calibration requires every class and multiple groups")
    parameters = _fit_parameters(method, spec, x, y, rows)
    return Calibrator(spec, method, approved_sha256, data["permission"], parameters)


def _fit_parameters(
    method: Method,
    spec: ScoreSpec,
    x: list[tuple[float, ...]],
    y: list[int],
    rows: list[dict[str, Any]],
) -> tuple[float, ...]:
    if method == Method.IDENTITY:
        return ()
    if method == Method.TEMPERATURE and spec.score_type == ScoreType.LOGIT:
        from scipy.optimize import minimize_scalar

        def loss(log_temperature: float) -> float:
            t = math.exp(log_temperature)
            total = 0.0
            for scores, target in zip(x, y, strict=True):
                peak = max(scores)
                total += math.log(sum(math.exp((s - peak) / t) for s in scores))
                total += (peak - scores[target]) / t
            return total / len(y)

        result = minimize_scalar(loss, bounds=(-5, 5), method="bounded")
        if not result.success or not math.isfinite(result.fun):
            raise ValueError("Temperature optimization failed")
        return (math.exp(result.x),)
    if (
        len(spec.class_labels) == 2
        and method == Method.SIGMOID
        and spec.score_type == ScoreType.MARGIN
    ):
        from scipy.optimize import minimize

        def objective(p: tuple[float, float]) -> float:
            slope, intercept = p
            z = [
                (2 * target - 1) * (slope * row[1] + intercept)
                for row, target in zip(x, y, strict=True)
            ]
            return (
                sum(max(0, -v) + math.log1p(math.exp(-abs(v))) for v in z) / len(y)
                + (slope**2 + intercept**2) * 1e-4
            )

        result = minimize(objective, [0, 0], bounds=[(0, None), (None, None)])
        if not result.success or not math.isfinite(result.fun):
            raise ValueError("Sigmoid optimization failed")
        return float(result.x[0]), float(result.x[1])
    if (
        len(spec.class_labels) == 2
        and method == Method.ISOTONIC
        and spec.score_type in {ScoreType.MARGIN, ScoreType.PROBABILITY}
    ):
        from sklearn.isotonic import IsotonicRegression

        if (
            min(y.count(0), y.count(1)) < 50
            or min(
                len({row["group"] for row in rows if row["target"] == label})
                for label in spec.class_labels
            )
            < 10
            or len({row[1] for row in x}) < 2
        ):
            raise ValueError("Insufficient isotonic support")
        model = IsotonicRegression(out_of_bounds="clip").fit([row[1] for row in x], y)
        return tuple(
            float(v)
            for pair in zip(model.X_thresholds_, model.y_thresholds_, strict=True)
            for v in pair
        )
    raise ValueError("Calibration method is incompatible with score type or vocabulary")
