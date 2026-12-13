"""Sparse text-only models for restricted local research."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from lahja.preprocessing import TextPreprocessor


@dataclass(frozen=True)
class Features:
    """Independent TF-IDF settings for one Unicode feature channel."""

    analyzer: str = "char"
    ngram_range: tuple[int, int] = (3, 5)
    min_df: int = 5
    max_df: float = 1.0
    max_features: int = 50_000
    sublinear_tf: bool = True
    norm: str | None = "l2"
    dtype: str = "float32"
    lowercase: bool = False

    def build(self) -> Any:
        """Retain Unicode letters and numbers, including single-character words."""
        if self.analyzer not in {"char", "char_wb", "word"}:
            raise ValueError("Unknown feature analyzer")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("Expected float32 or float64")
        return TfidfVectorizer(
            analyzer=self.analyzer,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            max_features=self.max_features,
            sublinear_tf=self.sublinear_tf,
            norm=self.norm,
            dtype=np.dtype(self.dtype).type,
            lowercase=self.lowercase,
            token_pattern=r"(?u)\b[^\W_]+\b" if self.analyzer == "word" else None,
        )


@dataclass(frozen=True)
class Config:
    """Versioned runner inputs with conservative CPU defaults."""

    experiment: str = "multi-source"
    task: str = "country"
    model: str = "svm"
    character: Features | None = Features()
    word: Features | None = None
    character_weight: float = 1.0
    word_weight: float = 1.0
    profile: str = "minimal"
    weighting: str | None = None
    strength: float = 1.0
    alpha: float = 1.0
    max_iter: int = 200
    seed: int = 42
    workers: int = 2
    batch_size: int = 256
    matrix_limit_mib: int = 1024

    def __post_init__(self) -> None:
        if self.task not in {"country", "region", "register"}:
            raise ValueError("Expected a scalar classification task")
        if self.profile not in {"minimal", "dialect_classification"}:
            raise ValueError("Unknown baseline profile")
        if min(self.workers, self.batch_size, self.matrix_limit_mib, self.max_iter) < 1:
            raise ValueError("Resource limits and iteration count must be positive")
        if not all(np.isfinite(w) and w > 0 for w in (self.character_weight, self.word_weight)):
            raise ValueError("Feature weights must be finite and positive")
        if self.weighting and self.model not in {"svm", "logistic", "complement", "multinomial"}:
            raise ValueError("Estimator does not support this weighting experiment")

    def features(self) -> Any:
        """Build a sparse vectorizer or feature union."""
        channels = [
            (name, spec.build())
            for name, spec in (("character", self.character), ("word", self.word))
            if spec is not None
        ]
        if not channels:
            raise ValueError("A learned model requires at least one feature channel")
        return FeatureUnion(
            channels,
            n_jobs=1,
            transformer_weights={name: getattr(self, f"{name}_weight") for name, _ in channels},
        )

    def estimator(self) -> Any:
        """Build the selected sparse classifier or training-label reference."""
        match self.model:
            case "majority" | "stratified":
                strategy = "most_frequent" if self.model == "majority" else "stratified"
                return DummyClassifier(strategy=strategy, random_state=self.seed)
            case "complement":
                return ComplementNB(alpha=self.alpha)
            case "multinomial":
                return MultinomialNB(alpha=self.alpha)
            case "svm":
                return LinearSVC(C=self.strength, random_state=self.seed, max_iter=self.max_iter)
            case "logistic":
                return LogisticRegression(
                    C=self.strength,
                    solver="saga",
                    random_state=self.seed,
                    max_iter=self.max_iter,
                    tol=0.002,
                )
        raise ValueError(f"Unknown estimator {self.model}")


class Model:
    """Fitted feature and classifier pair with canonical string predictions."""

    def __init__(self, config: Config):
        self.config = config
        self.preprocessor = TextPreprocessor(config.profile)
        self.vectorizer = None if config.model in {"majority", "stratified"} else config.features()
        self.classifier = config.estimator()

    @property
    def labels(self) -> tuple[str, ...]:
        """Return canonical labels in estimator score-column order."""
        return tuple(str(label) for label in self.classifier.classes_)

    def prepare(self, texts: Sequence[str]) -> list[str]:
        """Apply the checkpoint profile to an input batch."""
        if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes)):
            raise TypeError("Expected a sequence of Unicode strings")
        minimal = TextPreprocessor("minimal")
        result = [minimal.process(text).text for text in texts]
        if self.config.profile != "minimal":
            result = [self.preprocessor.process(text).text for text in result]
        if any(not text for text in result):
            raise ValueError("Text is empty after preprocessing")
        return result

    def transform(self, texts: Sequence[str]) -> Any:
        """Transform processed text without fitting or densifying sparse features."""
        if self.vectorizer is None:
            return np.zeros((len(texts), 1), dtype=np.float32)
        return self.vectorizer.transform(texts)

    def predict_batch(self, texts: Sequence[str], *, scores: bool = False) -> list[dict[str, Any]]:
        """Return predictions and optional raw margins or model probabilities."""
        prepared = self.prepare(texts)
        result = []
        for start in range(0, len(prepared), self.config.batch_size):
            matrix = self.transform(prepared[start : start + self.config.batch_size])
            rows: list[dict[str, Any]] = [
                {"label": str(label)} for label in self.classifier.predict(matrix)
            ]
            if scores:
                for method, key in (
                    ("decision_function", "decision_scores"),
                    ("predict_proba", "probabilities"),
                ):
                    score = getattr(self.classifier, method, None)
                    if score is not None:
                        for row, value in zip(rows, score(matrix).tolist(), strict=True):
                            row[key] = value
            result.extend(rows)
        return result

    def predict(self, text: str, *, scores: bool = False) -> dict[str, Any]:
        """Predict one original text using the fitted preprocessing profile."""
        return self.predict_batch([text], scores=scores)[0]
