"""Public classifier and prediction response for verified offline inference."""

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from lahja._artifacts import _configuration, _verify
from lahja.classification.hierarchy import Hierarchy
from lahja.errors import ErrorCode, LahjaError
from lahja.inference.scores import CalibrationStatus, ScoreSpec, ScoreType, Track
from lahja.inference.selective import Candidate, Policy, Prediction, Predictor
from lahja.model_metadata import BackendInfo, ModelMetadata, ModelUse
from lahja.taxonomy import Taxonomy

# Set only after reviewing the exact portable receipt for distribution.
_BUNDLED_REVISION: str | None = None


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Step 11 prediction together with verified model and runtime identity."""

    prediction: Prediction
    model: ModelMetadata
    heuristic_policy: bool

    @property
    def country_candidates(self) -> tuple[Candidate, ...]:
        """Return ranked country alternatives where available."""
        return self.prediction.country.candidates if self.prediction.country else ()

    @property
    def region_candidates(self) -> tuple[Candidate, ...]:
        """Return ranked regional alternatives where available."""
        return self.prediction.region.candidates if self.prediction.region else ()

    @property
    def calibration_status(self) -> CalibrationStatus:
        """Return the model's calibration disposition."""
        return self.model.calibration_status

    def to_json(self) -> str:
        """Encode schema 1 as UTF-8-compatible JSON text."""
        return json.dumps(
            {
                "schema_version": 1,
                **asdict(self.prediction),
                "model": self.model.to_dict(),
                "calibration_status": self.calibration_status,
                "heuristic_policy": self.heuristic_policy,
            },
            ensure_ascii=False,
            allow_nan=False,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert schema 1 to JSON objects, arrays and primitive values."""
        result: dict[str, Any] = json.loads(self.to_json())
        return result


def verify_model(
    path: str | Path,
    *,
    revision: str,
    backend: str,
    device: str | None = None,
    precision: str | None = None,
    use: ModelUse | str = ModelUse.LOCAL_RESEARCH,
) -> ModelMetadata:
    """Check local identity, compatibility, eligibility and file checksums without loading."""
    selected = _configuration(backend, device, precision)
    return _verify(Path(path), revision, selected, Hierarchy(Taxonomy.read()), use, precision)


def _dependencies(metadata: ModelMetadata) -> None:
    """Fail with an installation hint before importing optional libraries."""
    selected = metadata.backend
    packages = {
        "portable": ("numpy", "scipy", "scikit-learn"),
        "native-classical": ("numpy", "scipy", "scikit-learn", "joblib"),
        "native-transformer": ("torch", "transformers", "safetensors"),
        "onnx-cpu": ("onnxruntime", "tokenizers", "numpy"),
        "onnx-cuda": ("onnxruntime-gpu", "tokenizers", "numpy"),
    }[selected.identifier]
    try:
        for package in packages:
            version(package)
    except PackageNotFoundError as exc:
        raise _dependency_error(selected) from exc


def _dependency_error(selected: BackendInfo) -> LahjaError:
    return LahjaError(
        ErrorCode.MISSING_DEPENDENCY, f"Install the {selected.extra} extra from the local project."
    )


def _scorer(
    folder: Path, metadata: ModelMetadata, batch_size: int, trusted_local: bool
) -> tuple[Callable[[Sequence[str]], list[dict[str, Any]]], ScoreType, str]:
    selected = metadata.backend
    manifest = metadata.lineage
    if selected.identifier == "native-classical" and trusted_local is not True:
        raise LahjaError(
            ErrorCode.INVALID_CONFIGURATION,
            "Native classical requires trusted_local=True for a checkpoint you trust to execute.",
        )
    _dependencies(metadata)
    try:
        if selected.identifier == "portable":
            from lahja.inference.portable import SparseScorer, _restore_sparse

            sparse = SparseScorer(_restore_sparse(folder, manifest, metadata.corpus_track))
            return sparse, ScoreType.PROBABILITY, _classical_precision(sparse.model, selected)
        if selected.identifier == "native-classical":
            from lahja.inference.classical import _restore_checkpoint

            dependencies = None
            if metadata.corpus_track == Track.OPEN:
                manifest = {"labels": manifest["labels"], "config": manifest["identity"]["config"]}
            else:
                dependencies = manifest["dependencies"]
            model = _restore_checkpoint(folder, manifest, dependencies)
            kind = ScoreType.MARGIN if metadata.model_family == "svm" else ScoreType.PROBABILITY
            return (
                partial(model.predict_batch, scores=True),
                kind,
                _classical_precision(model, selected),
            )
        if selected.identifier == "native-transformer":
            import torch

            from lahja.inference.merged import _restore_merged

            if selected.device == "cuda" and not torch.cuda.is_available():
                raise LahjaError(
                    ErrorCode.UNSUPPORTED_DEVICE, "PyTorch CUDA is unavailable in this environment."
                )
            transformer = _restore_merged(folder, manifest)
            transformer.to(device=selected.device, dtype=torch.float32)
            return (
                partial(transformer.predict_batch, batch_size=batch_size),
                ScoreType.LOGIT,
                selected.precision,
            )

        from lahja.inference.onnx_runtime import OnnxScorer, runtime

        provider = "CUDAExecutionProvider" if selected.device == "cuda" else "CPUExecutionProvider"
        if provider not in runtime().get_available_providers():
            raise LahjaError(
                ErrorCode.UNSUPPORTED_DEVICE, f"ONNX provider {provider} is unavailable."
            )
        onnx = OnnxScorer._from_verified(
            folder, metadata.artifact_revision, manifest, selected.device, batch_size
        )
        return onnx.score_batch, ScoreType.LOGIT, selected.precision
    except LahjaError:
        raise
    except ImportError as exc:
        raise _dependency_error(selected) from exc
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise LahjaError(
            ErrorCode.INVALID_MANIFEST, "Artifact payloads or runtime versions are incompatible."
        ) from exc
    except Exception as exc:
        raise LahjaError(
            ErrorCode.BACKEND_FAILURE,
            f"{selected.identifier} could not initialize on {selected.device}. Check runtime libraries.",
        ) from exc


def _classical_precision(model: Any, selected: BackendInfo) -> str:
    """Inspect the fitted coefficient dtype when the estimator exposes it."""
    weights = getattr(model.classifier, "coef_", None)
    if weights is not None and weights.dtype.name == "float64":
        return "fp64"
    return selected.precision


class DialectClassifier:
    """Reuse a verified local scorer with the shared selective inference policy."""

    def __init__(self, metadata: ModelMetadata, predictor: Predictor, batch_size: int) -> None:
        self._metadata = metadata
        self._predictor = predictor
        self._batch_size = batch_size
        self._heuristic = predictor.policy != Policy()

    @classmethod
    def load(cls, *, use: ModelUse | str = ModelUse.LOCAL_RESEARCH) -> "DialectClassifier":
        """Load the package-pinned portable CPU model offline (requires the portable extra).

        Raises MISSING_ARTIFACT when this build has no approved default.
        """
        revision = _BUNDLED_REVISION
        if revision is None:
            raise LahjaError(
                ErrorCode.MISSING_ARTIFACT,
                "This build has no bundled classifier. Use from_artifact() with a trusted revision.",
            )
        resource = files("lahja").joinpath("_bundled")
        if not resource.is_dir():
            raise LahjaError(ErrorCode.MISSING_ARTIFACT, "Bundled classifier directory is missing.")
        if isinstance(resource, Path):
            return cls.from_artifact(resource, revision=revision, backend="portable", use=use)
        # Python 3.11 cannot use resources.as_file() on a ZIP directory.
        names = {"artifact.json", "parameters.npz", "vocabularies.json"}
        if {entry.name for entry in resource.iterdir()} != names:
            raise LahjaError(ErrorCode.INVALID_MANIFEST, "Unexpected bundled artifact inventory.")
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in names:
                (folder / name).write_bytes(resource.joinpath(name).read_bytes())
            return cls.from_artifact(folder, revision=revision, backend="portable", use=use)

    @classmethod
    def from_artifact(
        cls,
        path: str | Path,
        *,
        revision: str,
        backend: str,
        device: str | None = None,
        precision: str | None = None,
        batch_size: int = 32,
        use: ModelUse | str = ModelUse.LOCAL_RESEARCH,
        trusted_local: bool = False,
        policy: Policy | None = None,
    ) -> "DialectClassifier":
        """Load one caller-pinned artifact using the explicitly selected backend."""
        if type(batch_size) is not int or not 1 <= batch_size <= 128:
            raise LahjaError(ErrorCode.INVALID_CONFIGURATION, "Batch size must be in 1..128.")
        if policy is not None and not isinstance(policy, Policy):
            raise LahjaError(
                ErrorCode.CALIBRATION_INCOMPATIBLE, "Supply a heuristic Policy or omit policy."
            )
        if policy is not None and policy.require_country_agreement:
            raise LahjaError(
                ErrorCode.INVALID_CONFIGURATION, "Agreement requires more than one model."
            )
        selected = _configuration(backend, device, precision)
        hierarchy = Hierarchy(Taxonomy.read())
        folder = Path(path)
        metadata = _verify(folder, revision, selected, hierarchy, use)
        score, score_type, actual_precision = _scorer(folder, metadata, batch_size, trusted_local)
        if precision is not None and actual_precision != precision:
            raise LahjaError(
                ErrorCode.INVALID_CONFIGURATION, f"The loaded model uses {actual_precision}."
            )
        if metadata.backend.precision != actual_precision:
            metadata = replace(
                metadata, backend=replace(metadata.backend, precision=actual_precision)
            )
        specs = tuple(
            ScoreSpec(
                metadata.model_identifier, revision, metadata.corpus_track, task, score_type, labels
            )
            for task, labels in metadata.score_labels
        )
        predictor = Predictor(hierarchy, specs, score, policy=policy or Policy())
        return cls(metadata, predictor, batch_size)

    @property
    def metadata(self) -> ModelMetadata:
        """Return the model's verified metadata and execution configuration."""
        return self._metadata

    @property
    def backend(self) -> BackendInfo:
        """Return the active backend, device and precision."""
        return self.metadata.backend

    @property
    def supported_tasks(self) -> tuple[str, ...]:
        """Return the model's supported tasks."""
        return self.metadata.tasks

    def supported_labels(self, task: str) -> tuple[str, ...]:
        """Return ordered labels for an available task."""
        try:
            return self.metadata.supported_labels[task]
        except KeyError as exc:
            raise LahjaError(ErrorCode.UNSUPPORTED_TASK, f"Unavailable task {task!r}.") from exc

    def predict(self, text: str, *, top_k: int = 1) -> PredictionResult:
        """Return one prediction using the same policy as batch inference."""
        return self.predict_batch((text,), top_k=top_k)[0]

    def predict_batch(self, texts: Iterable[str], *, top_k: int = 1) -> list[PredictionResult]:
        """Predict in input order, returning a materialized result list."""
        return list(self.predict_iter(texts, top_k=top_k))

    def predict_iter(self, texts: Iterable[str], *, top_k: int = 1) -> Iterator[PredictionResult]:
        """Lazily consume at most the configured batch size per backend call."""
        if type(top_k) is not int or top_k < 1:
            raise LahjaError(ErrorCode.INVALID_CONFIGURATION, "Top-k must be a positive integer.")
        if isinstance(texts, (str, bytes)):
            raise LahjaError(ErrorCode.INVALID_CONFIGURATION, "Supply an iterable of strings.")
        try:
            iterator = iter(texts)
        except TypeError as exc:
            raise LahjaError(
                ErrorCode.INVALID_CONFIGURATION, "Supply an iterable of strings."
            ) from exc
        labels = self.metadata.supported_labels
        country_k = min(top_k, len(labels.get("country", ()))) or 1
        region_k = min(top_k, len(labels.get("region", ()))) or 1
        while batch := list(islice(iterator, self._batch_size)):
            if not all(isinstance(text, str) for text in batch):
                raise LahjaError(
                    ErrorCode.INVALID_CONFIGURATION, "Each input must be a Unicode string."
                )
            try:
                predictions = self._predictor.predict_batch(
                    batch, country_k=country_k, region_k=region_k
                )
            except (ValueError, RuntimeError) as exc:
                raise LahjaError(
                    ErrorCode.BACKEND_FAILURE, "Inference failed for the selected backend."
                ) from exc
            yield from (
                PredictionResult(row, self.metadata, self._heuristic) for row in predictions
            )
