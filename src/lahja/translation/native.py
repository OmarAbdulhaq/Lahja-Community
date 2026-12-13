"""Verify a pinned T5-family receipt before loading optional local runtimes."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lahja._artifacts import _check_file
from lahja._hashing import ModelDigestMismatch, read_model_json, reject_link
from lahja.errors import ErrorCode, LahjaError
from lahja.inference.scores import Track, check_hash
from lahja.model_metadata import ModelEligibility, ModelUse
from lahja.taxonomy import Taxonomy
from lahja.translation import GenerationConfig, dialect_id

_FILES = {"config.json", "tokenizer.json", "model.safetensors"}


class NativeGenerator:
    """Pinned local generation with task prefixes and explicit sequence limits."""

    def __init__(
        self, model: Any, tokenizer: Any, device: str, prefixes: dict[str, str], torch: Any
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.prefixes = prefixes
        self.torch = torch

    def generate(
        self, texts: Sequence[str], dialect: str | None, config: GenerationConfig
    ) -> list[tuple[str, tuple[str, ...], int]]:
        """Generate ordered translations and detect input and output length limits."""
        key = dialect or ""
        prefix = self.prefixes.get(key, self.prefixes[""])
        encoded = self.tokenizer([prefix + text for text in texts], verbose=False)
        lengths = [len(ids) for ids in encoded["input_ids"]]
        limit = config.max_input_tokens
        eos = self.model.config.eos_token_id
        ids = [
            tokens[: limit - 1] + [eos] if len(tokens) > limit else tokens
            for tokens in encoded["input_ids"]
        ]
        inputs = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
        with self.torch.inference_mode():
            sequences = (
                self.model.generate(
                    **inputs.to(self.device),
                    do_sample=False,
                    num_beams=config.num_beams,
                    max_new_tokens=config.max_new_tokens,
                    no_repeat_ngram_size=config.no_repeat_ngram_size,
                    eos_token_id=eos,
                    pad_token_id=self.model.config.pad_token_id,
                    decoder_start_token_id=self.model.config.decoder_start_token_id,
                )
                .cpu()
                .tolist()
            )
        results = []
        for length, tokens in zip(lengths, sequences, strict=True):
            warnings = []
            if length > limit:
                warnings.append("input_truncated")
            generated = tokens[1:]
            token_count = len(generated)
            if eos in generated:
                token_count = generated.index(eos) + 1
            else:
                warnings.append("output_missing_eos")
                if len(tokens) - 1 >= config.max_new_tokens:
                    warnings.append("output_token_limit_reached")
            if dialect is not None and key not in self.prefixes:
                warnings.append("source_dialect_not_used_by_model")
            results.append(
                (
                    self.tokenizer.decode(tokens, skip_special_tokens=True),
                    tuple(warnings),
                    token_count,
                )
            )
        return results


def _receipt(
    folder: Path, revision: str, use: ModelUse | str, taxonomy: Taxonomy
) -> tuple[str, ModelEligibility, GenerationConfig, dict[str, str]]:
    if not isinstance(revision, str):
        raise ValueError("Supply a pinned lowercase SHA-256 revision")
    check_hash(revision)
    reject_link(folder)
    receipt = folder / "translation.json"
    try:
        record = read_model_json(receipt, revision)
    except ModelDigestMismatch as exc:
        raise LahjaError(ErrorCode.CHECKSUM_MISMATCH, str(exc)) from exc
    if (
        type(record["schema"]) is not int
        or record["schema"] != 1
        or record["kind"] != "t5-dialect-to-msa"
        or record["target"] != "ar-MSA"
        or record["taxonomy_version"] != taxonomy.version
        or set(record["checksums"]) != _FILES
        or {entry.name for entry in folder.iterdir()} != {*_FILES, receipt.name}
    ):
        raise ValueError("Invalid translation artifact format, taxonomy or inventory")
    track = Track(record["track"])
    eligibility = ModelEligibility(track)
    eligibility.require(use)
    if track not in {Track.RESEARCH, Track.OPEN, Track.SYNTHETIC}:
        raise ValueError("Unsupported translation artifact track")
    identity = record["model_identifier"]
    for value in (identity, record["licence"], record["provenance"]):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Missing translation artifact provenance")
    if track != Track.SYNTHETIC:
        check_hash(record["lineage_sha256"])
        if record["local_inference_authorized"] is not True:
            raise LahjaError(
                ErrorCode.INELIGIBLE_MODEL, "No local translation inference clearance."
            )
    generation = GenerationConfig(**record["generation"])
    prefixes = record["prefixes"]
    if not isinstance(prefixes, dict) or "" not in prefixes:
        raise ValueError("Expected a default task prefix")
    for key, prefix in prefixes.items():
        if key:
            dialect_id(key, taxonomy)
        if not isinstance(prefix, str) or len(prefix) > 256:
            raise ValueError("Invalid task prefix")
    for name, checksum in record["checksums"].items():
        _check_file(folder / name, checksum)
    return identity, eligibility, generation, prefixes


def load_native(
    folder: Path, revision: str, device: str, use: ModelUse | str, taxonomy: Taxonomy
) -> tuple[NativeGenerator, str, ModelEligibility, GenerationConfig]:
    """Load only verified, local Safetensors and a fast tokenizer."""
    if device not in {"cpu", "cuda"}:
        raise LahjaError(ErrorCode.UNSUPPORTED_DEVICE, "Translation requires cpu or cuda.")
    try:
        identity, eligibility, generation, prefixes = _receipt(folder, revision, use, taxonomy)
        settings = read_model_json(folder / "config.json")
        if {
            "auto_map",
            "custom_pipelines",
            "custom_generate",
            "trust_remote_code",
        } & settings.keys():
            raise ValueError("Custom model code is outside the translation artifact format")
        for key in ("_attn_implementation_internal", "_attn_implementation", "attn_implementation"):
            if settings.get(key) not in (None, "eager", "sdpa"):
                raise ValueError("Expected a built-in translation attention implementation")
        architecture = settings["model_type"]
        if architecture not in {"t5", "mt5"} or settings.get("is_encoder_decoder") is not True:
            raise ValueError("Translation requires an encoder-decoder T5 or mT5 artifact")
        for key in ("pad_token_id", "eos_token_id", "decoder_start_token_id"):
            if type(settings[key]) is not int or not 0 <= settings[key] < settings["vocab_size"]:
                raise ValueError(f"Invalid token identifier {key}")
    except (KeyError, TypeError, AttributeError, OSError) as exc:
        raise LahjaError(
            ErrorCode.INVALID_MANIFEST, "Invalid translation artifact receipt."
        ) from exc
    try:
        import torch
        from transformers import (
            MT5Config,
            MT5ForConditionalGeneration,
            PreTrainedTokenizerFast,
            T5Config,
            T5ForConditionalGeneration,
        )
    except ImportError as exc:
        raise ValueError(
            "Native translation requires PyTorch and Transformers (transformer extra)"
        ) from exc

    if device == "cuda" and not torch.cuda.is_available():
        raise LahjaError(ErrorCode.UNSUPPORTED_DEVICE, "CUDA is unavailable.")
    config_class, model_class = (
        (T5Config, T5ForConditionalGeneration)
        if architecture == "t5"
        else (MT5Config, MT5ForConditionalGeneration)
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
    special = tokenizer.backend_tokenizer.get_added_tokens_decoder()
    for attribute in ("pad_token", "eos_token"):
        token_id = settings[f"{attribute}_id"]
        if token_id not in special or not special[token_id].special:
            raise ValueError(f"Missing special tokenizer entry {attribute}")
        setattr(tokenizer, attribute, special[token_id].content)
    if tokenizer.encode("", add_special_tokens=True)[-1:] != [settings["eos_token_id"]]:
        raise ValueError("The tokenizer must append EOS to encoder inputs")
    if max(tokenizer.get_vocab().values()) >= settings["vocab_size"]:
        raise ValueError("Tokenizer vocabulary exceeds embedding size")
    model = (
        model_class.from_pretrained(
            str(folder.resolve()),
            config=config_class.from_dict(settings),
            use_safetensors=True,
            local_files_only=True,
        )
        .to(device)
        .eval()
    )
    return (
        NativeGenerator(model, tokenizer, device, prefixes, torch),
        identity,
        eligibility,
        generation,
    )
