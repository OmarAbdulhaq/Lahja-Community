"""Model identity and operation-specific eligibility for local inference."""

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from lahja.errors import ErrorCode, LahjaError
from lahja.inference.scores import CalibrationStatus, Track


class ModelUse(StrEnum):
    """Distinct operations that require independent clearance."""

    LOCAL_RESEARCH = "local_research"
    PUBLIC_WEIGHTS = "public_weights"
    COMMERCIAL_USE = "commercial_use"
    COMMERCIAL_HOSTING = "commercial_hosting"
    RAW_DATA_REDISTRIBUTION = "raw_data_redistribution"
    DERIVED_DATA_REDISTRIBUTION = "derived_data_redistribution"


class Clearance(StrEnum):
    """Verified public API disposition for an operation."""

    ALLOWED = "allowed"
    RESTRICTED = "restricted"
    UNREVIEWED = "unreviewed"


@dataclass(frozen=True, slots=True)
class ModelEligibility:
    """Track-specific local disposition, with release gates closed by default."""

    track: Track

    def clearance(self, operation: ModelUse | str) -> Clearance:
        """Return the current disposition of a specific operation."""
        try:
            operation = ModelUse(operation)
        except ValueError as exc:
            raise LahjaError(ErrorCode.INVALID_CONFIGURATION, "Unknown model use.") from exc
        if operation == ModelUse.LOCAL_RESEARCH:
            return Clearance.ALLOWED
        return Clearance.RESTRICTED if self.track == Track.RESEARCH else Clearance.UNREVIEWED

    def require(self, operation: ModelUse | str) -> None:
        """Fail closed unless the exact operation is allowed."""
        if self.clearance(operation) != Clearance.ALLOWED:
            raise LahjaError(
                ErrorCode.INELIGIBLE_MODEL,
                f"The {self.track} artifact has no clearance for {operation}.",
            )


@dataclass(frozen=True, slots=True)
class BackendInfo:
    """A selectable backend configuration and its installation extra."""

    identifier: str
    device: str
    precision: str
    extra: str


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Verified local artifact identity and selected runtime configuration."""

    model_identifier: str
    model_family: str
    artifact_revision: str
    corpus_track: Track
    corpus_version: str | None
    corpus_revision: str | None
    base_model_revision: str | None
    taxonomy_version: str
    backend: BackendInfo
    score_labels: tuple[tuple[str, tuple[str, ...]], ...]
    licences: tuple[str, ...]
    restrictions: tuple[str, ...]
    validation_status: str
    calibration_status: CalibrationStatus
    eligibility: ModelEligibility
    _lineage_json: str

    @property
    def tasks(self) -> tuple[str, ...]:
        """Return the heads supported by this artifact."""
        return tuple(task for task, _ in self.score_labels)

    @property
    def supported_labels(self) -> dict[str, tuple[str, ...]]:
        """Return the exact ordered score vocabularies."""
        return dict(self.score_labels)

    @property
    def lineage(self) -> dict[str, Any]:
        """Return a copy of the complete verified manifest."""
        return dict(json.loads(self._lineage_json))

    def to_dict(self, *, include_lineage: bool = False) -> dict[str, Any]:
        """Encode public metadata, optionally including the private local receipt."""
        from dataclasses import asdict

        fields = asdict(self)
        del fields["_lineage_json"]
        del fields["score_labels"]
        fields["tasks"] = self.tasks
        fields["supported_labels"] = self.supported_labels
        fields["eligibility"] = {use.value: self.eligibility.clearance(use) for use in ModelUse}
        if include_lineage:
            fields["lineage"] = self.lineage
        return fields
