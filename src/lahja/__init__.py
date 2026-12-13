"""Lahja's public offline text processing and inference API."""

from importlib.metadata import version

from lahja._artifacts import backends
from lahja.classifier import DialectClassifier, PredictionResult, verify_model
from lahja.errors import ErrorCode, LahjaError
from lahja.inference.scores import CalibrationStatus, ScoreSpec, ScoreType, ScoreVector, Track
from lahja.inference.selective import Candidate, Decision, Head, Policy, Prediction, Uncertainty
from lahja.model_metadata import BackendInfo, Clearance, ModelEligibility, ModelMetadata, ModelUse
from lahja.normalization import (
    DialectNormalizer,
    NormalizationConfig,
    NormalizationResult,
    ProtectedSpan,
    SpellingDictionary,
    SpellingRule,
    Transformation,
)
from lahja.pipeline import PipelineResult, PipelineStage, PipelineStageResult, TextPipeline
from lahja.preprocessing import PreprocessingConfig, ProcessingResult, TextPreprocessor
from lahja.taxonomy import Label, Taxonomy
from lahja.translation import (
    DialectTranslator,
    GenerationConfig,
    TranslationResult,
    TranslationRule,
)
from lahja.transliteration import (
    ArabiziTransliterator,
    TransliterationConfig,
    TransliterationResult,
)

__version__ = version("lahja-nlp")

__all__ = [
    "ArabiziTransliterator",
    "BackendInfo",
    "CalibrationStatus",
    "Candidate",
    "Clearance",
    "Decision",
    "DialectClassifier",
    "DialectNormalizer",
    "DialectTranslator",
    "ErrorCode",
    "GenerationConfig",
    "Head",
    "Label",
    "LahjaError",
    "ModelEligibility",
    "ModelMetadata",
    "ModelUse",
    "NormalizationConfig",
    "NormalizationResult",
    "PipelineResult",
    "PipelineStage",
    "PipelineStageResult",
    "Policy",
    "Prediction",
    "PredictionResult",
    "PreprocessingConfig",
    "ProcessingResult",
    "ProtectedSpan",
    "ScoreSpec",
    "ScoreType",
    "ScoreVector",
    "SpellingDictionary",
    "SpellingRule",
    "Taxonomy",
    "TextPipeline",
    "TextPreprocessor",
    "Track",
    "Transformation",
    "TranslationResult",
    "TranslationRule",
    "TransliterationConfig",
    "TransliterationResult",
    "Uncertainty",
    "__version__",
    "backends",
    "verify_model",
]
