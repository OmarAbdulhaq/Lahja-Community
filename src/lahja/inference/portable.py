"""Portable multiclass logistic inference using the original sklearn feature extraction."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from lahja.classification.classical import Config, Features, Model
from lahja.inference.backends import verify_artifact, write_receipt
from lahja.preprocessing.config import PROFILE_VERSION

FILES = {"parameters.npz", "vocabularies.json"}


class SparseScorer:
    """Reuse an inference-layout coefficient matrix across sparse predictions."""

    def __init__(self, model: Model) -> None:
        if model.config.model != "logistic" or len(model.labels) < 3:
            raise ValueError("Single-pass scoring requires multiclass logistic regression")
        self.model = model
        self.labels = model.labels
        self.weights = np.ascontiguousarray(model.classifier.coef_.T)
        self.intercept = model.classifier.intercept_.copy()

    def forward(self, matrix: Any) -> Any:
        """Multiply existing CSR features by contiguous learned weights."""
        return matrix @ self.weights + self.intercept

    def __call__(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        """Compute margins once and derive labels and native softmax probabilities."""
        prepared = self.model.prepare(texts)
        result: list[dict[str, Any]] = []
        size = self.model.config.batch_size
        for start in range(0, len(prepared), size):
            logits = self.forward(self.model.transform(prepared[start : start + size]))
            columns = logits.argmax(axis=1)
            result.extend(
                {"label": self.labels[column], "decision_scores": row, "probabilities": probability}
                for column, row, probability in zip(
                    columns, logits.tolist(), softmax(logits, axis=1).tolist(), strict=True
                )
            )
        return result


def export_sparse(model: Model, folder: Path, lineage: Mapping[str, Any]) -> str:
    """Serialize fitted TF-IDF vocabularies, IDFs and logistic parameters as data."""
    if (
        model.config.model != "logistic"
        or type(model.classifier) is not LogisticRegression
        or len(model.labels) < 3
    ):
        raise ValueError("Only multiclass logistic checkpoints can be exported")
    if lineage.get("track") not in {"research", "synthetic"}:
        raise ValueError("Expected research or synthetic portable lineage")
    vocabulary = {}
    arrays = {"coef": model.classifier.coef_, "intercept": model.classifier.intercept_}
    if model.vectorizer is None:
        raise ValueError("Expected fitted TF-IDF channels")
    for name, vectorizer in model.vectorizer.transformer_list:
        vocabulary[name] = {token: int(index) for token, index in vectorizer.vocabulary_.items()}
        arrays[name] = vectorizer.idf_
    folder.mkdir(parents=True)
    (folder / "vocabularies.json").write_text(
        json.dumps(vocabulary, ensure_ascii=False, separators=(",", ":")), encoding="utf8"
    )
    np.savez_compressed(folder / "parameters.npz", **arrays)
    return write_receipt(
        folder,
        sorted(FILES),
        {
            **lineage,
            "kind": "portable-logistic",
            "config": asdict(model.config),
            "labels": model.labels,
            "profile_version": PROFILE_VERSION,
            "dependencies": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        },
    )


def load_sparse(folder: Path, expected: str, *, track: str = "research") -> Model:
    """Reconstruct fitted feature extractors and estimator without executable serialization."""
    metadata = verify_artifact(folder, expected, "portable-logistic", FILES)
    return _restore_sparse(folder, metadata, track)


def _restore_sparse(folder: Path, metadata: dict[str, Any], track: str) -> Model:
    """Restore portable data after its receipt and payloads have been verified."""
    if track not in {"research", "synthetic"} or metadata["track"] != track:
        raise ValueError("Portable artifact lineage mismatch")
    if metadata["profile_version"] != PROFILE_VERSION or metadata["dependencies"] != {
        name: version(name) for name in ("numpy", "scipy", "scikit-learn")
    }:
        raise ValueError("Incompatible portable preprocessing or numerical stack")
    config = metadata["config"]
    for name in ("character", "word"):
        if config[name] is not None:
            spec = config[name]
            config[name] = Features(**{**spec, "ngram_range": tuple(spec["ngram_range"])})
    labels = metadata["labels"]
    if (
        config["model"] != "logistic"
        or len(labels) < 3
        or any(not isinstance(label, str) or not label for label in labels)
        or sorted(set(labels)) != labels
    ):
        raise ValueError("Invalid portable classifier")
    model = Model(Config(**config))
    vocabularies = json.loads((folder / "vocabularies.json").read_text(encoding="utf8"))
    if model.vectorizer is None:
        raise ValueError("Missing TF-IDF channels")
    channels = dict(model.vectorizer.transformer_list)
    if set(vocabularies) != set(channels):
        raise ValueError("Invalid feature channels")
    width = 0
    with np.load(folder / "parameters.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != set(channels) | {"coef", "intercept"}:
            raise ValueError("Invalid portable parameter inventory")
        for name, vectorizer in channels.items():
            vocabulary = vocabularies[name]
            idf = arrays[name]
            if (
                not vocabulary
                or sorted(vocabulary.values()) != list(range(len(vocabulary)))
                or idf.shape != (len(vocabulary),)
                or idf.dtype != np.dtype(vectorizer.dtype)
                or not np.all(np.isfinite(idf) & (idf > 0))
            ):
                raise ValueError("Invalid feature vocabulary or IDF")
            vectorizer.set_params(vocabulary=vocabulary)
            vectorizer.idf_ = idf
            width += len(vocabulary)
        coef, intercept = arrays["coef"], arrays["intercept"]
    for array, shape in ((coef, (len(labels), width)), (intercept, (len(labels),))):
        if (
            array.shape != shape
            or array.dtype not in (np.dtype("float32"), np.dtype("float64"))
            or not np.isfinite(array).all()
        ):
            raise ValueError("Invalid logistic parameters")
    model.classifier.classes_ = np.asarray(labels)
    model.classifier.coef_ = coef
    model.classifier.intercept_ = intercept
    model.classifier.n_features_in_ = width
    return model
