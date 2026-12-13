"""Resolve pinned local receipts before importing any inference dependencies."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from lahja._hashing import ModelDigestMismatch, digest, read_model_json, reject_link
from lahja.classification.hierarchy import Hierarchy
from lahja.errors import ErrorCode, LahjaError
from lahja.inference.onnx_runtime import FILES as ONNX_FILES
from lahja.inference.onnx_runtime import TASKS, TOKENIZER_FILES
from lahja.inference.scores import CalibrationStatus, Track, check_hash
from lahja.model_metadata import BackendInfo, ModelEligibility, ModelMetadata, ModelUse
from lahja.preprocessing.config import PROFILE_VERSION

_BACKENDS = (
    BackendInfo("portable", "cpu", "fp32", "portable"),
    BackendInfo("native-classical", "cpu", "fp32", "ml"),
    BackendInfo("native-transformer", "cpu", "fp32", "transformer"),
    BackendInfo("native-transformer", "cuda", "fp32", "transformer"),
    BackendInfo("onnx-cpu", "cpu", "fp32", "onnx-cpu"),
    BackendInfo("onnx-cuda", "cuda", "fp16", "onnx-cuda"),
)
_ARTIFACTS = {
    "portable": ("portable-logistic", {"parameters.npz", "vocabularies.json"}),
    "native-transformer": (
        "merged-multitask",
        TOKENIZER_FILES | {"config.json", "model.safetensors"},
    ),
    "onnx-cpu": ("multitask-onnx", ONNX_FILES),
    "onnx-cuda": ("multitask-onnx", ONNX_FILES),
}


def backends() -> tuple[BackendInfo, ...]:
    """List supported configurations without importing optional runtimes."""
    return _BACKENDS


def _configuration(backend: str, device: str | None, precision: str | None) -> BackendInfo:
    choices = [item for item in _BACKENDS if item.identifier == backend]
    if not choices:
        raise LahjaError(
            ErrorCode.UNSUPPORTED_BACKEND, "Choose a backend listed by lahja backends."
        )
    actual_device = choices[0].device if device is None else device
    for item in choices:
        if item.device == actual_device:
            classical = backend in {"portable", "native-classical"}
            allowed = {item.precision, "fp64"} if classical else {item.precision}
            if precision is not None and precision not in allowed:
                raise LahjaError(
                    ErrorCode.INVALID_CONFIGURATION,
                    f"{backend} on {actual_device} requires precision {item.precision}.",
                )
            return item
    raise LahjaError(ErrorCode.UNSUPPORTED_DEVICE, f"{backend} cannot run on {actual_device}.")


def _check_file(path: Path, revision: str) -> None:
    check_hash(revision)
    if not path.is_file():
        if path.is_symlink():
            reject_link(path)
        raise LahjaError(ErrorCode.MISSING_ARTIFACT, f"Missing artifact file {path.name}.")
    reject_link(path)
    if digest(path) != revision:
        raise LahjaError(ErrorCode.CHECKSUM_MISMATCH, f"SHA-256 mismatch for {path.name}.")


def _verify(
    folder: Path,
    revision: str,
    selected: BackendInfo,
    hierarchy: Hierarchy,
    use: ModelUse | str,
    precision: str | None = None,
) -> ModelMetadata:
    filename = "checkpoint.json" if selected.identifier == "native-classical" else "artifact.json"
    try:
        check_hash(revision)
    except (TypeError, ValueError) as exc:
        raise LahjaError(
            ErrorCode.INVALID_CONFIGURATION, "Supply a pinned lowercase SHA-256 revision."
        ) from exc
    try:
        reject_link(folder)
        record = read_model_json(folder / filename, revision)
        metadata, checksums = _describe(record, revision, selected, hierarchy)
        if precision is not None and precision != metadata.backend.precision:
            raise LahjaError(
                ErrorCode.INVALID_CONFIGURATION,
                f"The artifact requires precision {metadata.backend.precision}.",
            )
        metadata.eligibility.require(use)
        names = {entry.name for entry in folder.iterdir()}
        if not checksums.keys() <= names or (
            selected.identifier != "native-classical" and names != {*checksums, filename}
        ):
            missing = checksums.keys() - names
            if missing:
                raise LahjaError(
                    ErrorCode.MISSING_ARTIFACT, f"Missing artifact file {sorted(missing)[0]}."
                )
            raise ValueError("Unexpected artifact file inventory")
        for name, checksum in checksums.items():
            _check_file(folder / name, checksum)
        return metadata
    except LahjaError:
        raise
    except ModelDigestMismatch as exc:
        raise LahjaError(ErrorCode.CHECKSUM_MISMATCH, str(exc)) from exc
    except FileNotFoundError as exc:
        raise LahjaError(
            ErrorCode.MISSING_ARTIFACT, f"Supply a local artifact directory containing {filename}."
        ) from exc
    except (ValueError, TypeError, AttributeError, KeyError, OSError) as exc:
        raise LahjaError(
            ErrorCode.INVALID_MANIFEST,
            "Invalid artifact manifest or file inventory. Check the backend and artifact format.",
        ) from exc


def _describe(
    record: dict[str, Any], revision: str, selected: BackendInfo, hierarchy: Hierarchy
) -> tuple[ModelMetadata, dict[str, str]]:
    backend = selected.identifier
    open_legacy = backend == "native-classical" and "identity" in record
    fields = record["identity"] if open_legacy else record
    track = (
        Track.OPEN
        if open_legacy
        else Track(record.get("track", "research"))
        if backend == "native-classical"
        else Track(record["track"])
    )
    taxonomy = fields.get("taxonomy_version", fields.get("taxonomy", "1"))
    if taxonomy != hierarchy.version:
        raise LahjaError(ErrorCode.INCOMPATIBLE_TAXONOMY, "Artifact requires a different taxonomy.")
    if not open_legacy and (
        type(record["schema"]) is not int
        or record["schema"] != 1
        or record["profile_version"] != PROFILE_VERSION
    ):
        raise ValueError("Unsupported artifact schema or preprocessing version")
    if backend == "native-classical":
        checksums = {"model.joblib": record["sha256"]} if open_legacy else record["checksums"]
        kind = fields["config"]["model"]
        labels = {fields["config"]["task"]: record["labels"]}
        if kind not in {"logistic", "svm", "majority", "stratified", "complement", "multinomial"}:
            raise ValueError("Unsupported classical model")
        if open_legacy:
            if (
                fields["initialization"] != "scratch"
                or fields["scope"] != "unvalidated feasibility; training metrics only"
                or kind != "svm"
                or set(labels) != {"region"}
                or set(fields["permissions"]) != {"omnilingual_asr"}
            ):
                raise ValueError("Unknown Open feasibility format")
        elif (
            track != Track.RESEARCH
            or record["restriction"]
            != ("Restricted local noncommercial research. No publication or commercial use.")
            or checksums.keys() != {"model.joblib", "validation.json"}
            or not all(
                isinstance(record["dependencies"][name], str)
                for name in ("numpy", "scipy", "scikit-learn", "joblib")
            )
        ):
            raise ValueError("Invalid native checkpoint inventory")
    else:
        kind, allowed = _ARTIFACTS[backend]
        checksums = record["checksums"]
        if record["kind"] != kind or checksums.keys() != allowed:
            raise ValueError("Backend and artifact kind or inventory mismatch")
        if track not in {Track.RESEARCH, Track.SYNTHETIC}:
            raise ValueError("Unsupported derived artifact lineage")
        if backend.startswith("onnx"):
            if record["device"] != selected.device:
                raise LahjaError(
                    ErrorCode.UNSUPPORTED_DEVICE, "The ONNX artifact targets a different device."
                )
            if record["precision"] != selected.precision:
                raise LahjaError(
                    ErrorCode.INVALID_CONFIGURATION, "The ONNX artifact has a different precision."
                )
            if not 1 <= record["max_length"] <= 512:
                raise ValueError("Invalid ONNX token limit")
        labels = (
            {record["config"]["task"]: record["labels"]}
            if backend == "portable"
            else record["task_labels"]
        )
        if backend != "portable" and set(labels) != set(TASKS):
            raise ValueError("Expected the three multi-task heads")
        if backend == "portable" and (
            record["config"]["model"] != "logistic" or len(record["labels"]) < 3
        ):
            raise ValueError("Expected multiclass logistic regression")
    for task, columns in labels.items():
        if (
            task not in hierarchy.score_labels
            or not isinstance(columns, list)
            or not columns
            or not all(isinstance(label, str) for label in columns)
            or len(set(columns)) != len(columns)
            or not set(columns) <= hierarchy.score_labels[task]
        ):
            raise ValueError("Invalid ordered label vocabulary")
        if backend in {"portable", "native-classical"} and columns != sorted(columns):
            raise ValueError("Classical labels must follow estimator column order")
    if track == Track.RESEARCH and not fields.get("restriction"):
        raise ValueError("Missing research restriction")
    corpus = fields.get("corpus")
    if corpus is None:
        if track != Track.SYNTHETIC:
            raise ValueError("Missing corpus revision")
    else:
        check_hash(corpus)
    model_id = fields.get("model_identifier")
    if model_id is None:
        # Legacy receipts identify the source by digest rather than by its deployment name.
        known_models = {
            "9d2bd8de2a4248a56d00bada80bdb2115443ac959e394cb1c4f0aff5ff4d0668": "research-lite-v1",
            "37c4166d0774fde388ecbd2cdfb0b451ac7d959793d2fff34ee9955366f68d69": "research-base-v2",
        }
        model_id = known_models.get(
            fields.get("source_checkpoint", revision), f"{track}-{kind}-{revision[:12]}"
        )
    if backend in {"portable", "native-classical"}:
        config = fields["config"]
        channels = [config[name] for name in ("character", "word") if config[name] is not None]
        type_names = {channel["dtype"] for channel in channels}
        if not type_names <= {"float32", "float64"}:
            raise ValueError("Invalid classical feature precision")
        precision = "fp64" if config["model"] != "logistic" or "float64" in type_names else "fp32"
        selected = replace(selected, precision=precision)
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Missing model identifier")
    base = fields.get("base", {}).get("source", {})
    licences = ("CC-BY-4.0",) if open_legacy else (base["license"],) if base.get("license") else ()
    restriction = fields.get("restriction", fields.get("scope"))
    known_corpora = {
        "5895adb4d9fbc7f509bb1361a79b556aa423533cac5cc651c014af53f7580c0a": "research-v1",
        "56c1fda8bbfb4ec350e6490b829509fea3656922398f6e40c821c21130a0ecd1": "research-v2",
    }
    corpus_version = "open-v1" if open_legacy else known_corpora.get(corpus or "")
    return ModelMetadata(
        model_id,
        kind,
        revision,
        track,
        corpus_version,
        corpus,
        base.get("revision"),
        taxonomy,
        selected,
        tuple((task, tuple(labels[task])) for task in TASKS if task in labels),
        licences,
        (restriction,) if restriction else (),
        "historical_research" if track == Track.RESEARCH else "unvalidated",
        CalibrationStatus.UNCALIBRATED,
        ModelEligibility(track),
        json.dumps(record, ensure_ascii=False),
    ), checksums
