"""Public types for offline dialect-preserving normalization."""

from .engine import (
    NORMALIZATION_PROFILES,
    DialectNormalizer,
    NormalizationConfig,
    NormalizationResult,
    ProtectedSpan,
    SpellingDictionary,
    SpellingRule,
    Transformation,
)

__all__ = [
    "NORMALIZATION_PROFILES",
    "DialectNormalizer",
    "NormalizationConfig",
    "NormalizationResult",
    "ProtectedSpan",
    "SpellingDictionary",
    "SpellingRule",
    "Transformation",
]
