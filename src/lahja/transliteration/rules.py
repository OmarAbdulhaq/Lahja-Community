"""Original, versioned grapheme rules and caller-owned lexical resources."""

import re
from dataclasses import dataclass

from lahja.preprocessing.transforms import script_letter

SOURCE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def _arabic(text: str) -> bool:
    return bool(text) and all(
        word
        and all(script_letter(char) == "arabic" for char in word)
        and any(char.isalpha() for char in word)
        for word in text.split(" ")
    )


@dataclass(frozen=True, slots=True)
class RuleProvenance:
    """Declared origin, licence, rationale and review state for a rule."""

    source: str
    license: str
    rationale: str
    review_status: str = "draft"

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.source, self.license, self.rationale)):
            raise ValueError("Rules require source, licence and rationale")
        if self.review_status not in {"draft", "reviewed"}:
            raise ValueError("Expected draft or reviewed rule provenance")


@dataclass(frozen=True, slots=True)
class GraphemeRule:
    """An ordered list of Arabic renderings for a source grapheme."""

    rule_id: str
    source: str
    targets: tuple[str, ...]
    provenance: RuleProvenance
    dialect: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", tuple(self.targets))
        if not self.rule_id.strip() or not re.fullmatch(r"[a-z0-9]+'?", self.source):
            raise ValueError("Invalid grapheme rule identifier or source")
        if not self.targets or any(target and not _arabic(target) for target in self.targets):
            raise ValueError("Grapheme targets must be Arabic or empty")
        if any(" " in target for target in self.targets):
            raise ValueError("Use a lexical entry to propose word segmentation")


@dataclass(frozen=True, slots=True)
class DictionaryEntry:
    """A lexical candidate with optional adjacent-token constraints and dialect."""

    rule_id: str
    source: str
    target: str
    provenance: RuleProvenance
    dialect: str | None = None
    priority: int = 0
    previous: str | None = None
    following: str | None = None

    def __post_init__(self) -> None:
        if not self.rule_id.strip() or not SOURCE.fullmatch(self.source):
            raise ValueError("Invalid dictionary identifier or source")
        if not _arabic(self.target) or type(self.priority) is not int:
            raise ValueError("Dictionary entries need Arabic targets and integer priorities")
        if any(
            value is not None and (not value or len(value.split()) != 1 or value.strip() != value)
            for value in (self.previous, self.following)
        ):
            raise ValueError("Context constraints must each be a single token")


@dataclass(frozen=True, slots=True)
class RuleSet:
    """Versioned inventory with optional overrides for explicit dialects."""

    version: str
    rules: tuple[GraphemeRule, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", tuple(self.rules))
        keys = {(row.source, row.dialect) for row in self.rules}
        if len(keys) != len(self.rules):
            raise ValueError("Duplicate grapheme for the same dialect")
        _validate_inventory(self.version, tuple(row.rule_id for row in self.rules))


@dataclass(frozen=True, slots=True)
class TransliterationDictionary:
    """Versioned lexical entries supplied and governed by the caller."""

    version: str
    entries: tuple[DictionaryEntry, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", tuple(self.entries))
        _validate_inventory(self.version, tuple(row.rule_id for row in self.entries))


def _validate_inventory(version: str, identifiers: tuple[str, ...]) -> None:
    if not version.strip() or len(set(identifiers)) != len(identifiers):
        raise ValueError("Inventory requires a version and unique rule identifiers")


_CONSONANTS = RuleProvenance("Lahja Step 17", "MIT", "Broad consonant correspondences")
_NUMERIC = RuleProvenance("Lahja Step 17", "MIT", "Common numeric conventions vary by writer")
_VOWELS = RuleProvenance("Lahja Step 17", "MIT", "Short vowels may be omitted in Arabic script")
_MAPPINGS = {
    "b": "ب",
    "t": "ت",
    "j": "ج",
    "d": "د",
    "r": "ر",
    "z": "ز",
    "s": "س",
    "f": "ف",
    "q": "ق",
    "k": "ك",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "h": "ه",
    "w": "و",
    "y": "ي",
    "g": "ج ق غ",
    "p": "پ ب",
    "v": "ڤ ف",
    "c": "ك س",
    "x": "كس",
    "sh": "ش",
    "ch": "ش تش",
    "kh": "خ",
    "gh": "غ",
    "th": "ث ت",
    "dh": "ذ ض",
    "2": "ء أ ق",
    "3": "ع",
    "5": "خ",
    "6": "ط",
    "7": "ح",
    "8": "ق غ",
    "9": "ص ق",
    "2'": "ق",
    "3'": "غ",
    "6'": "ظ",
    "7'": "خ",
    "9'": "ض",
}
DEFAULT_RULES = RuleSet(
    "lahja-arabizi-1",
    tuple(
        GraphemeRule(
            f"grapheme.{key}",
            key,
            tuple(value.split()),
            _NUMERIC if key[0].isdigit() else _CONSONANTS,
        )
        for key, value in _MAPPINGS.items()
    )
    + tuple(
        GraphemeRule(f"vowel.{key}", key, value, _VOWELS)
        for key, value in {
            "a": ("", "ا"),
            "e": ("", "ي"),
            "i": ("", "ي"),
            "o": ("", "و"),
            "u": ("", "و"),
            "aa": ("ا",),
            "ee": ("ي",),
            "ii": ("ي",),
            "oo": ("و",),
            "ou": ("و",),
            "uu": ("و",),
            "ay": ("اي", "ي"),
            "aw": ("او", "و"),
        }.items()
    ),
)
