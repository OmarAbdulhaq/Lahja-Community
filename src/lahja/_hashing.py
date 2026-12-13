"""Shared local file integrity checks."""

import hashlib
import json
import stat
from pathlib import Path
from typing import Any

MAX_MODEL_JSON_BYTES = 4 * 1024 * 1024


class ModelDigestMismatch(ValueError):
    """The bytes read do not match the trusted model JSON digest."""


def reject_link(path: Path) -> None:
    """Reject symlinks and Windows reparse points at an artifact entry."""
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Linked artifact entry: {path.name}")


def read_model_json(path: Path, expected: str | None = None) -> dict[str, Any]:
    """Read a bounded JSON object and optionally verify the exact bytes parsed."""
    reject_link(path)
    if not path.is_file():
        raise ValueError(f"Expected a regular JSON file: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(MAX_MODEL_JSON_BYTES + 1)
    if len(data) > MAX_MODEL_JSON_BYTES:
        raise ValueError(f"Model JSON exceeds the size limit: {path.name}")
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ModelDigestMismatch(f"Model receipt SHA-256 mismatch for {path.name}")
    try:
        record = json.loads(data)
    except RecursionError as exc:
        raise ValueError("Model JSON is nested too deeply") from exc
    if not isinstance(record, dict):
        raise ValueError("Expected a model JSON object")
    return record


def digest(path: Path) -> str:
    """Return the SHA-256 of a local file using bounded reads."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
