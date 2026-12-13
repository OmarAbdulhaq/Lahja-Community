"""Check and load explicitly trusted local classical research checkpoints."""

import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib

from lahja._hashing import digest, read_model_json, reject_link
from lahja.classification.classical import Model
from lahja.preprocessing.config import PROFILE_VERSION

SCHEMA = 1
RESTRICTION = "Restricted local noncommercial research. No publication or commercial use."


def verify_checkpoint(folder: Path) -> dict[str, Any]:
    """Verify checkpoint schema and all files before loading."""
    reject_link(folder)
    metadata = read_model_json(folder / "checkpoint.json")
    if metadata.get("schema") != SCHEMA or metadata.get("profile_version") != PROFILE_VERSION:
        raise ValueError("Incompatible model schema or preprocessing version")
    if metadata.get("restriction") != RESTRICTION or set(metadata.get("checksums", {})) != {
        "model.joblib",
        "validation.json",
    }:
        raise ValueError("Invalid research checkpoint")
    for name, checksum in metadata["checksums"].items():
        path = folder / name
        reject_link(path)
        if not path.is_file() or digest(path) != checksum:
            raise ValueError(f"Checkpoint checksum mismatch for {name}")
    return dict(metadata)


def load_checkpoint(folder: Path, *, trusted_local: bool) -> tuple[Model, dict[str, Any]]:
    """Load explicitly trusted joblib data after checking metadata and payload digests."""
    if trusted_local is not True:
        raise ValueError("Explicit trust is required for a local joblib checkpoint")
    metadata = verify_checkpoint(folder)
    return _restore_checkpoint(folder, metadata, metadata["dependencies"]), metadata


def _restore_checkpoint(
    folder: Path, metadata: dict[str, Any], dependencies: dict[str, str] | None
) -> Model:
    """Restore an already verified checkpoint from an explicitly trusted source."""
    for name in ("scikit-learn", "numpy", "scipy", "joblib"):
        if dependencies is not None and version(name) != dependencies[name]:
            raise ValueError(f"Incompatible checkpoint dependency {name}")
    model = joblib.load(folder / "model.joblib")
    if (
        not isinstance(model, Model)
        or list(model.labels) != metadata["labels"]
        or json.loads(json.dumps(asdict(model.config))) != metadata["config"]
    ):
        raise ValueError("Inconsistent checkpoint model")
    return model
