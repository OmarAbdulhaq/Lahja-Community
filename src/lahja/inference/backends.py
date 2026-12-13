"""Identity and integrity checks for private, derived inference artifacts."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from lahja._hashing import digest, read_model_json, reject_link
from lahja.classification.hierarchy import Hierarchy
from lahja.inference.scores import CalibrationStatus, ScoreSpec, check_hash
from lahja.inference.selective import Predictor


@dataclass(frozen=True)
class Backend:
    """Bind a loaded scorer and its exact revision to the shared policy layer."""

    name: str
    device: str
    precision: str
    specs: tuple[ScoreSpec, ...]
    score_batch: Callable[[Sequence[str]], list[dict[str, Any]]]

    def predictor(self, hierarchy: Hierarchy) -> Predictor:
        """Apply the default policy with no fitted geographic calibrators."""
        return Predictor(hierarchy, self.specs, self.score_batch)

    @property
    def calibration_status(self) -> CalibrationStatus:
        """Describe the calibration state of this backend."""
        return CalibrationStatus.UNCALIBRATED


def write_receipt(folder: Path, payloads: Sequence[str], metadata: Mapping[str, Any]) -> str:
    """Write a receipt and return the digest to pin in the caller's local inventory."""
    checksums = {name: digest(folder / name) for name in payloads}
    path = folder / "artifact.json"
    path.write_text(
        json.dumps({**metadata, "schema": 1, "checksums": checksums}, ensure_ascii=False, indent=2),
        encoding="utf8",
    )
    return digest(path)


def verify_artifact(folder: Path, expected: str, kind: str, payloads: set[str]) -> dict[str, Any]:
    """Verify a caller-pinned receipt and its fixed file allowlist before loading."""
    check_hash(expected)
    reject_link(folder)
    if any(
        not name
        or name.endswith((".", " "))
        or any(char in name for char in "/\\:")
        or PureWindowsPath(name).is_reserved()
        for name in payloads
    ):
        raise ValueError("Unsafe derived artifact payload name")
    record = read_model_json(folder / "artifact.json", expected)
    if (
        type(record.get("schema")) is not int
        or record["schema"] != 1
        or record.get("kind") != kind
        or not isinstance(record.get("checksums"), dict)
        or set(record.get("checksums", {})) != payloads
        or {p.name for p in folder.iterdir()} != payloads | {"artifact.json"}
    ):
        raise ValueError("Unexpected derived artifact schema or file inventory")
    for name in payloads:
        path = folder / name
        reject_link(path)
        if not path.is_file() or digest(path) != record["checksums"][name]:
            raise ValueError(f"Derived checksum mismatch for {name}")
    return record
