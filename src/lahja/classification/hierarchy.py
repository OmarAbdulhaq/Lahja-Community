"""Taxonomy-aware routing and scale-aligned score fusion for research inference."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from lahja.data.integration.taxonomy import Taxonomy

Scores = Mapping[str, float]


def log_scores(scores: Scores, temperature: float = 1.0) -> dict[str, float]:
    """Normalize finite margins or logits into uncalibrated log scores."""
    if not scores or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected scores and a positive finite temperature")
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("Expected finite scores")
    peak = max(scores.values())
    centered = {label: (value - peak) / temperature for label, value in scores.items()}
    normalizer = math.log(sum(math.exp(value) for value in centered.values()))
    return {label: value - normalizer for label, value in centered.items()}


def hybrid(classical: Scores, transformer: Scores, weight: float) -> dict[str, float]:
    """Pool normalized log scores over the exact shared country vocabulary."""
    if classical.keys() != transformer.keys() or not 0 <= weight <= 1:
        raise ValueError("Hybrid requires identical vocabularies and a weight in [0, 1]")
    return {
        label: (1 - weight) * score + weight * transformer[label]
        for label, score in classical.items()
    }


@dataclass(frozen=True, slots=True)
class Candidate:
    """A canonical label and its uncalibrated ranking score."""

    label: str
    score: float


@dataclass(frozen=True, slots=True)
class Prediction:
    """Predicted register, regional ranking and compatible country candidates."""

    register: str | None
    region: tuple[Candidate, ...]
    country: tuple[Candidate, ...]
    compatible_country: tuple[Candidate, ...]
    consistent: bool | None
    backend: str
    taxonomy: str
    input_script: str | None = None


def ranked(scores: Scores, top_k: int) -> tuple[Candidate, ...]:
    """Return descending scores with deterministic tie-breaking."""
    return tuple(
        Candidate(label, scores[label])
        for label in sorted(scores, key=lambda label: (-scores[label], label))[:top_k]
    )


class Hierarchy:
    """Retain all canonical region ancestors and represent absent evidence explicitly."""

    def __init__(self, taxonomy: Taxonomy):
        self.version = taxonomy.version
        self.score_labels = {
            task: frozenset(
                label.id
                for label in taxonomy.labels.values()
                if label.kind in kinds and label.replacement is None
            )
            for task, kinds in {
                "country": {"country", "state"},
                "region": {"region", "state"},
                "register": {"register", "state"},
            }.items()
        }
        # Existing register supervision includes the operational non-MSA target.
        self.score_labels["register"] |= {"dialectal"}
        self.regions = {
            label.id
            for label in taxonomy.labels.values()
            if label.kind == "region" and label.replacement is None
        }
        self.parents = {
            label.id: frozenset(
                taxonomy.resolve(parent).id
                for parent in taxonomy.ancestors(label.id)
                if taxonomy.resolve(parent).kind == "region"
            )
            for label in taxonomy.labels.values()
            if label.kind in {"country", "city", "subregion"} and label.replacement is None
        }

    def compatible(self, country: str, region: str) -> bool | None:
        """Return unknown for a dialect without known regional ancestry."""
        parents = self.parents.get(country)
        return region in parents if parents and region in self.regions else None

    def constrain(self, country: Scores, region: str) -> dict[str, float]:
        """Filter contradictions while retaining classes with unknown ancestry."""
        return {
            label: score
            for label, score in country.items()
            if self.compatible(label, region) is not False
        }

    def fuse(self, country: Scores, region: Scores, weight: float) -> dict[str, float]:
        """Add pooled regional log evidence, counting each parent only once."""
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Expected a finite nonnegative regional weight")
        result = dict(country)
        for label, score in country.items():
            evidence = self.parents.get(label, frozenset()) & region.keys()
            if evidence and weight:
                peak = max(region[parent] for parent in evidence)
                pooled = peak + math.log(sum(math.exp(region[p] - peak) for p in evidence))
                result[label] = score + weight * pooled
        return result

    def predict(
        self,
        country: Scores,
        region: Scores,
        register: Scores,
        *,
        backend: str,
        top_k: int = 3,
        hard: bool = False,
        gate_register: bool = False,
        region_weight: float = 0.0,
        input_script: str | None = None,
    ) -> Prediction:
        """Optionally rerank or route existing country scores and gate explicit MSA."""
        if top_k < 1:
            raise ValueError("Expected positive top_k")
        regions = ranked(region, top_k)
        register_id = ranked(register, 1)[0].label if register else None
        region_id = regions[0].label if regions else None
        scores = self.fuse(country, region, region_weight)
        compatible = self.constrain(scores, region_id) if region_id else scores
        countries = ranked(compatible if hard else scores, top_k)
        compatible_rank = ranked(compatible, top_k)
        if gate_register and register_id == "msa":
            countries = compatible_rank = ()
        consistency = (
            self.compatible(countries[0].label, region_id) if countries and region_id else None
        )
        return Prediction(
            register_id,
            regions,
            countries,
            compatible_rank,
            consistency,
            backend,
            self.version,
            input_script,
        )
