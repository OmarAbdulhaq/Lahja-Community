"""Offline Arabizi detection, bounded transduction and exact span alignment."""

import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import Any, Literal

from lahja.normalization.engine import TOKENS, Span
from lahja.preprocessing.transforms import script_letter
from lahja.taxonomy import Taxonomy
from lahja.transliteration.rules import (
    DEFAULT_RULES,
    SOURCE,
    DictionaryEntry,
    GraphemeRule,
    RuleProvenance,
    RuleSet,
    TransliterationDictionary,
)

InputMode = Literal["mixed", "arabizi"]
Status = Literal["complete", "partial", "abstained"]
_MARKED = re.compile(r"[a-z][2356789]'?[a-z]")
_REPEAT = re.compile(r"([a-z])\1{2,}")
_MEASUREMENT = re.compile(
    r"(?<!\w)\d+(?:[.,]\d+)?\s*(?:km/h|m/s|mm|cm|km|mg|kg|ml|hz|mhz|ghz|kb|mb|gb|tb|"
    r"ms|mph|°\s*[CF]|[gmlshw])\b",
    re.IGNORECASE,
)
_UNITS = frozenset("mm cm km mg kg ml hz mhz ghz kb mb gb tb ms mph min sec".split())
_CODE_SWITCH = frozenset(
    (
        "a an and are at be but by can do for from had has have he hello i in is it me my "
        "no not of on or our please she thanks that the their them there they this to "
        "today tomorrow up us was we were what when where who will with yes you your "
        "meeting call email file link ok okay hi salut bonjour bonsoir merci avec "
        "dans des du elle est et ils je la le les mais moi mon non nous oui ou par "
        "pas pour que qui sur toi tu une vous rendez vous demain très bien"
    ).split()
)
_REPEAT_PROVENANCE = RuleProvenance(
    "Lahja Step 17", "MIT", "Reduce elongation while retaining defined doubled graphemes"
)
_MAX_WORD = 128


@dataclass(frozen=True, slots=True)
class TransliterationConfig:
    """Configure detection, ambiguity policy and returned candidate count."""

    mode: InputMode = "mixed"
    candidate_limit: int = 5
    select_best: bool = False
    provenance: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"mixed", "arabizi"}:
            raise ValueError("Unknown transliteration mode")
        if type(self.candidate_limit) is not int or not 1 <= self.candidate_limit <= 32:
            raise ValueError("Candidate limit must be an integer from 1 to 32")
        if type(self.select_best) is not bool or type(self.provenance) is not bool:
            raise ValueError("Selection and provenance settings must be boolean")


@dataclass(frozen=True, slots=True)
class Candidate:
    """An Arabic spelling with an ordinal heuristic rank and optional trace."""

    text: str
    rank: int
    rule_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TransliterationSpan:
    """A token or literal positioned by half-open input and output code point ranges."""

    kind: str
    original_span: Span
    output_span: Span
    candidates: tuple[Candidate, ...] = ()


@dataclass(frozen=True, slots=True)
class TransliterationResult:
    """Output, status and positional evidence for one input document."""

    original_text: str
    text: str
    status: Status
    converted_spans: tuple[TransliterationSpan, ...]
    protected_spans: tuple[TransliterationSpan, ...]
    ambiguous_spans: tuple[TransliterationSpan, ...]
    source_dialect: str | None
    config: TransliterationConfig
    rule_set_version: str
    dictionary_version: str | None
    rule_provenance: dict[str, RuleProvenance]
    warnings: tuple[str, ...]
    taxonomy_version: str | None
    model_id: str | None = None
    model_revision: str | None = None
    score_semantics: str = "ordinal heuristic rank, 1 is first"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible mapping with lists for all arrays."""
        result: dict[str, Any] = json.loads(self.to_json())
        return result

    def to_json(self) -> str:
        """Serialize the output and evidence as a Unicode JSON object."""
        return json.dumps(asdict(self), ensure_ascii=False)


def _fold(word: str) -> str:
    return unicodedata.normalize("NFC", word).lower().replace("’", "'")


def _token_kind(word: str, mode: InputMode) -> str:
    scripts = {script_letter(char) for char in word if char.isalpha()}
    if "arabic" in scripts:
        return "arabic" if scripts == {"arabic"} else "mixed_script"
    if not scripts and any(char.isdecimal() for char in word):
        return "number"
    if (
        "_" in word
        or "." in word
        or "-" in word
        or any(char.isupper() for char in word)
        or (word[:1].isdigit() and not re.fullmatch(r"[2356789]'?[a-z]{2,}", _fold(word)))
        or re.search(r"\d{2,}|\d$", word)
        or any(char.isdecimal() and char not in "2356789" for char in word)
    ):
        return "identifier"
    folded = _fold(word)
    if folded in _CODE_SWITCH or folded in _UNITS:
        return "possible_code_switch"
    if scripts != {"latin"} or not SOURCE.fullmatch(folded):
        return "unsupported"
    if mode == "mixed" and not _MARKED.search(folded):
        return "uncertain_language"
    return "eligible"


class ArabiziTransliterator:
    """Transliterate explicit or strongly marked input while preserving literal spans."""

    def __init__(
        self,
        config: TransliterationConfig | None = None,
        *,
        rules: RuleSet = DEFAULT_RULES,
        dictionary: TransliterationDictionary | None = None,
    ) -> None:
        self.config = config if config is not None else TransliterationConfig()
        self.rules = rules
        self.dictionary = dictionary
        entries = dictionary.entries if dictionary else ()
        resources: tuple[GraphemeRule | DictionaryEntry, ...] = (*rules.rules, *entries)
        for row in resources:
            if row.dialect is not None:
                self._validate_dialect(row.dialect)
        self._entries: dict[str, list[DictionaryEntry]] = defaultdict(list)
        for entry in entries:
            if entry.provenance.review_status == "reviewed":
                self._entries[entry.source].append(entry)
        self._provenance = {
            **{f"rule:{row.rule_id}": row.provenance for row in rules.rules},
            **{f"lexicon:{row.rule_id}": row.provenance for row in entries},
            "repeat": _REPEAT_PROVENANCE,
        }

    @cached_property
    def _taxonomy(self) -> Taxonomy:
        return Taxonomy.read()

    def _validate_dialect(self, dialect: str) -> None:
        label = self._taxonomy.resolve(dialect)
        if label.id != dialect or label.kind not in {"region", "country", "subregion", "city"}:
            raise ValueError("Expected a canonical geographic dialect identifier")

    def _inventory(self, dialect: str | None) -> re.Pattern[str]:
        keys = {row.source for row in self.rules.rules if row.dialect in (None, dialect)}
        return re.compile(
            "|".join(map(re.escape, sorted(keys, key=lambda key: (-len(key), key)))) or r"(?!)"
        )

    def _dictionary_candidates(
        self, word: str, dialect: str | None, previous: str | None, following: str | None
    ) -> dict[str, tuple[str, ...]]:
        eligible = (
            row
            for row in self._entries.get(word, ())
            if row.dialect in (None, dialect)
            and row.previous in (None, previous)
            and row.following in (None, following)
        )
        candidates: dict[str, tuple[str, ...]] = {}
        for row in sorted(
            eligible, key=lambda item: (-item.priority, item.dialect is None, item.rule_id)
        ):
            candidates.setdefault(row.target, (f"lexicon:{row.rule_id}",))
            if len(candidates) > self.config.candidate_limit:
                break
        return candidates

    def _generate(
        self, word: str, pattern: re.Pattern[str], inventory: dict[str, GraphemeRule]
    ) -> tuple[dict[str, tuple[str, ...]], bool]:
        if len(word) > _MAX_WORD:
            return {}, False
        reduced = _REPEAT.sub(
            lambda match: match[1] * 2 if match[1] * 2 in inventory else match[1], word
        )
        beam: dict[str, tuple[str, ...]] = {"": ("repeat",) if reduced != word else ()}
        limit = self.config.candidate_limit + 2  # Reserve room for empty output and overflow.
        truncated = False
        cursor = 0
        while cursor < len(reduced):
            match = pattern.match(reduced, cursor)
            if match is None:
                return {}, False
            row = inventory[match[0]]
            expanded: dict[str, tuple[str, ...]] = {}
            for text, trace in beam.items():
                for target in row.targets:
                    spelling = text + target
                    if spelling in expanded:
                        continue
                    if len(expanded) == limit:
                        truncated = True
                        break
                    expanded[spelling] = trace + (f"rule:{row.rule_id}",)
                if len(expanded) == limit and truncated:
                    break
            beam = expanded
            cursor = match.end()
        beam.pop("", None)
        return beam, truncated

    def _transliterate(
        self,
        text: str,
        dialect: str | None,
        pattern: re.Pattern[str],
        inventory: dict[str, GraphemeRule],
        explicit: Iterable[Span],
    ) -> TransliterationResult:
        requested = sorted(explicit)
        end = 0
        for start, stop in requested:
            if not end <= start < stop <= len(text):
                raise ValueError("Protected ranges must be nonempty, disjoint input offsets")
            end = stop
        literal_ranges = sorted(
            (*requested, *(match.span() for match in _MEASUREMENT.finditer(text)))
        )
        intervals: list[Span] = []
        for start, stop in literal_ranges:
            if intervals and start < intervals[-1][1]:
                intervals[-1] = intervals[-1][0], max(stop, intervals[-1][1])
            else:
                intervals.append((start, stop))

        tokens = iter(TOKENS.finditer(text))
        current = next(tokens, None)
        previous: re.Match[str] | None = None
        literals = iter(intervals)
        literal = next(literals, None)
        output: list[str] = []
        converted: list[TransliterationSpan] = []
        protected: list[TransliterationSpan] = []
        ambiguous: list[TransliterationSpan] = []
        provenance: dict[str, RuleProvenance] = {}
        warnings: dict[str, None] = {}
        cursor = output_end = 0
        while current is not None or literal is not None:
            if literal is not None and (current is None or literal[0] < current.end()):
                start, stop = literal
                literal = next(literals, None)
                while current is not None and current.start() < stop:
                    start, stop = min(start, current.start()), max(stop, current.end())
                    current = next(tokens, None)
                while literal is not None and literal[0] < stop:
                    stop = max(stop, literal[1])
                    literal = next(literals, None)
                    while current is not None and current.start() < stop:
                        stop = max(stop, current.end())
                        current = next(tokens, None)
                previous = None
                kind = "literal"
            else:
                assert current is not None
                start, stop = current.span()
                kind = current.lastgroup or "word"
            value = text[start:stop]
            replacement = value
            alternatives: tuple[Candidate, ...] = ()
            destination = protected
            if kind == "word":
                assert current is not None
                following = next(tokens, None)
                before = (
                    _fold(previous[0])
                    if previous is not None and text[previous.end() : start].isspace()
                    else None
                )
                after = (
                    _fold(following[0])
                    if following is not None
                    and (literal is None or literal[0] >= following.end())
                    and text[stop : following.start()].isspace()
                    else None
                )
                previous, current = current, following
                kind = _token_kind(value, self.config.mode)
                proposals: dict[str, tuple[str, ...]] = {}
                truncated = False
                if kind in {"eligible", "uncertain_language", "possible_code_switch"}:
                    proposals = self._dictionary_candidates(_fold(value), dialect, before, after)
                from_dictionary = bool(proposals)
                if kind == "eligible" and not proposals:
                    proposals, truncated = self._generate(_fold(value), pattern, inventory)
                if proposals:
                    multiple = truncated or len(proposals) > 1
                    if multiple:
                        warnings["ambiguous_spelling"] = None
                    if truncated or len(proposals) > self.config.candidate_limit:
                        warnings["candidate_limit_reached"] = None
                    ranked = list(proposals.items())[: self.config.candidate_limit]
                    alternatives = tuple(
                        Candidate(spelling, rank, trace if self.config.provenance else ())
                        for rank, (spelling, trace) in enumerate(ranked, 1)
                    )
                    for candidate in alternatives:
                        provenance.update(
                            (key, self._provenance[key]) for key in candidate.rule_ids
                        )
                    if not multiple or self.config.select_best:
                        destination, kind, replacement = (
                            converted,
                            "converted",
                            alternatives[0].text,
                        )
                        if (
                            self.config.mode == "arabizi"
                            and not from_dictionary
                            and not _MARKED.search(_fold(value))
                        ):
                            warnings["unmarked_latin_converted"] = None
                    else:
                        destination, kind = ambiguous, "ambiguous_spelling"
                elif kind in {"eligible", "uncertain_language", "unsupported"}:
                    kind = "unsupported_grapheme_or_length" if kind == "eligible" else kind
                    destination = ambiguous
                    warnings[kind] = None
            elif kind != "literal":
                previous, current = current, next(tokens, None)
            output.append(text[cursor:start])
            output.append(replacement)
            output_start = output_end + start - cursor
            output_end = output_start + len(replacement)
            destination.append(
                TransliterationSpan(kind, (start, stop), (output_start, output_end), alternatives)
            )
            cursor = stop
        output.append(text[cursor:])
        status: Status = ("partial" if ambiguous else "complete") if converted else "abstained"
        if not converted:
            warnings["no_conversion"] = None
        return TransliterationResult(
            text,
            "".join(output),
            status,
            tuple(converted),
            tuple(protected),
            tuple(ambiguous),
            dialect,
            self.config,
            self.rules.version,
            self.dictionary.version if self.dictionary else None,
            provenance,
            tuple(warnings),
            self._taxonomy.version if dialect is not None else None,
        )

    def _selection(
        self, dialect: str | None
    ) -> tuple[str | None, re.Pattern[str], dict[str, GraphemeRule]]:
        if dialect is not None:
            self._validate_dialect(dialect)
        inventory = {row.source: row for row in self.rules.rules if row.dialect is None}
        if dialect is not None:
            inventory.update(
                (row.source, row) for row in self.rules.rules if row.dialect == dialect
            )
        return dialect, self._inventory(dialect), inventory

    def transliterate(
        self, text: str, *, source_dialect: str | None = None, protected_spans: Iterable[Span] = ()
    ) -> TransliterationResult:
        """Convert a single text with optional caller-designated literal ranges."""
        return self._transliterate(text, *self._selection(source_dialect), protected_spans)

    def transliterate_iter(
        self, texts: Iterable[str], *, source_dialect: str | None = None
    ) -> Iterator[TransliterationResult]:
        """Yield results lazily with one shared dialect and no cross-document context."""
        selection = self._selection(source_dialect)
        for text in texts:
            yield self._transliterate(text, *selection, ())

    def transliterate_batch(
        self, texts: Iterable[str], *, source_dialect: str | None = None
    ) -> list[TransliterationResult]:
        """Return an ordered list using the same path as lazy iteration."""
        return list(self.transliterate_iter(texts, source_dialect=source_dialect))
