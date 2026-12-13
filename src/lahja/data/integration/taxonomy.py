"""Versioned labels and revision-scoped source aliases."""

import json
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Label:
    """A canonical category with optional operational geographic relationships."""

    id: str
    en: str
    ar: str
    kind: str
    country: str | None = None
    parents: tuple[str, ...] = ()
    replacement: str | None = None


class Taxonomy:
    """Validate category identities, hierarchy and deprecation relationships."""

    def __init__(self, definition: dict[str, Any]):
        self.version: str = definition["version"]
        self.labels: dict[str, Label] = {}
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("Invalid taxonomy version")
        for row in definition["labels"]:
            label = Label(**{**row, "parents": tuple(row.get("parents", ()))})
            if (
                not re.fullmatch(r"[a-z][a-z0-9_]*", label.id)
                or label.id in self.labels
                or not label.en.strip()
                or not label.ar.strip()
                or label.kind not in {"region", "country", "city", "subregion", "register", "state"}
                or (label.kind == "country" and not label.country)
                or (
                    label.country is not None
                    and (
                        label.kind not in {"country", "city", "subregion"}
                        or not re.fullmatch(r"[A-Z]{2}", label.country)
                    )
                )
                or len(set(label.parents)) != len(label.parents)
            ):
                raise ValueError(f"Invalid or duplicate label {label.id}")
            self.labels[label.id] = label
        if not self.labels:
            raise ValueError("Empty taxonomy")
        for label in self.labels.values():
            self._ancestors(label.id, frozenset())
            self.resolve(label.id)
        parent_kinds = {
            "region": {"region"},
            "country": {"region"},
            "subregion": {"region", "country", "subregion"},
            "city": {"region", "country", "subregion"},
            "register": set(),
            "state": set(),
        }
        for label in self.labels.values():
            for parent in label.parents:
                node = self.labels[parent]
                if node.kind not in parent_kinds[label.kind] or (
                    label.country and node.country and label.country != node.country
                ):
                    raise ValueError(f"Invalid hierarchy edge {label.id} -> {parent}")

    def _ancestors(self, id_: str, active: frozenset[str]) -> frozenset[str]:
        if id_ in active or id_ not in self.labels:
            raise ValueError(f"Invalid hierarchy or cycle at {id_}")
        parents = self.labels[id_].parents
        return frozenset(parents).union(
            *(self._ancestors(parent, active | {id_}) for parent in parents)
        )

    def ancestors(self, id_: str) -> frozenset[str]:
        """Return all primary and alternate ancestors."""
        return self._ancestors(id_, frozenset())

    def canonical_labels(self) -> tuple[Label, ...]:
        """List current categories in the taxonomy's declared order."""
        return tuple(label for label in self.labels.values() if label.replacement is None)

    def children(self, id_: str) -> tuple[str, ...]:
        """Return current immediate children, including alternate parent edges."""
        parent = self.resolve(id_).id
        return tuple(label.id for label in self.canonical_labels() if parent in label.parents)

    def resolve(self, id_: str) -> Label:
        """Follow a historical identifier to its current category."""
        visited = set()
        while id_ in self.labels and id_ not in visited:
            label = self.labels[id_]
            if label.replacement is None:
                return label
            visited.add(id_)
            id_ = label.replacement
        raise ValueError(f"Unknown label or replacement cycle at {id_}")

    @classmethod
    def read(cls, path: Path | None = None) -> "Taxonomy":
        """Load the installed default without requiring optional dependencies."""
        if path is not None:
            text = path.read_text(encoding="utf-8-sig")
            try:
                definition = json.loads(text)
            except json.JSONDecodeError:
                try:
                    import yaml  # type: ignore[import-untyped]
                except ImportError as exc:
                    raise ValueError("Install PyYAML to read a non-JSON taxonomy.") from exc
                definition = yaml.safe_load(text)
            return cls(definition)
        resource = files("lahja.data.integration").joinpath("taxonomy.yaml")
        if resource.is_file():
            return cls(json.loads(resource.read_text(encoding="utf8")))
        # Editable installs resolve the checked-in JSON-compatible YAML.
        default = Path(__file__).resolve().parents[4] / "configs" / "taxonomy.yaml"
        return cls(json.loads(default.read_text(encoding="utf8")))


class Mappings:
    """Validate source field rules and preserve each original annotation."""

    def __init__(self, definition: dict[str, Any], taxonomy: Taxonomy):
        self.definition = definition
        self.version: str = definition["version"]
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("Invalid mapping version")
        self.taxonomy = taxonomy
        for dataset in definition["datasets"].values():
            if not isinstance(dataset["revision"], str) or not dataset["revision"]:
                raise ValueError("Mapping requires a pinned revision")
            for field, rule in dataset["fields"].items():
                if not field or not all(
                    isinstance(rule[key], str) and rule[key].strip()
                    for key in ("rationale", "evidence", "uncertainty")
                ):
                    raise ValueError("Incomplete mapping evidence")
                for alias, target in rule["labels"].items():
                    if not isinstance(alias, str) or not alias.strip():
                        raise ValueError("Invalid source alias")
                    if target is not None:
                        taxonomy.resolve(target)

    def rules(self, dataset: str, revision: str) -> dict[str, Any]:
        """Select only mappings for the exact source revision."""
        spec = self.definition["datasets"].get(dataset, {})
        return dict(spec["fields"]) if spec.get("revision") == revision else {}

    def annotations(
        self,
        dataset: str,
        revision: str,
        values: dict[str, Any],
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Return canonical IDs, unmapped values and fields with missing labels."""
        rules = self.rules(dataset, revision)
        mapped, unknown, missing = [], [], []
        for field, raw in values.items():
            aliases = rules.get(field, {}).get("labels", {})
            for value in raw if isinstance(raw, (list, tuple)) and raw else [raw]:
                if value is None or value == "" or value == []:
                    missing.append(field)
                elif str(value) not in aliases:
                    unknown.append(f"{field}={value}")
                elif aliases[str(value)] is None:
                    missing.append(field)
                else:
                    mapped.append(self.taxonomy.resolve(aliases[str(value)]).id)
        return (
            tuple(dict.fromkeys(mapped)),
            tuple(dict.fromkeys(unknown)),
            tuple(dict.fromkeys(missing)),
        )
