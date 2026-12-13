"""Structured failures for the public Lahja API."""

from enum import StrEnum


class ErrorCode(StrEnum):
    """Machine-readable failure categories shared by the API and CLI."""

    MISSING_DEPENDENCY = "missing_dependency"
    UNSUPPORTED_BACKEND = "unsupported_backend"
    UNSUPPORTED_DEVICE = "unsupported_device"
    MISSING_ARTIFACT = "missing_artifact"
    INVALID_MANIFEST = "invalid_manifest"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    INCOMPATIBLE_TAXONOMY = "incompatible_taxonomy"
    UNSUPPORTED_TASK = "unsupported_task"
    INVALID_CONFIGURATION = "invalid_configuration"
    CALIBRATION_INCOMPATIBLE = "calibration_incompatible"
    INELIGIBLE_MODEL = "ineligible_model"
    BACKEND_FAILURE = "backend_failure"


class LahjaError(ValueError):
    """An actionable API error with a stable category and optional chained cause."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
