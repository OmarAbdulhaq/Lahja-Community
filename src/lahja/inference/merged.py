"""Save and reload the adapter-merged, three-head BERT as verified local data."""

import json
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any

from safetensors.torch import load_model, save_model
from transformers import BertConfig, BertModel, BertTokenizerFast

from lahja._hashing import read_model_json
from lahja.classification.multitask import MultiConfig, MultiModel
from lahja.inference.backends import verify_artifact, write_receipt
from lahja.inference.onnx_runtime import TOKENIZER_FILES
from lahja.preprocessing.config import PROFILE_VERSION

FILES = TOKENIZER_FILES | {"config.json", "model.safetensors"}


def export_tokenizer(tokenizer: Any, folder: Path) -> None:
    """Save the canonical tokenizer inventory across Transformers release formats."""
    tokenizer.save_pretrained(folder)
    special = folder / "special_tokens_map.json"
    if not special.exists():
        special.write_text(json.dumps(tokenizer.special_tokens_map), encoding="utf8")
    vocab = folder / "vocab.txt"
    if not vocab.exists():
        entries = tokenizer.backend_tokenizer.get_vocab(with_added_tokens=False)
        tokens = sorted(entries, key=entries.__getitem__)
        if [entries[token] for token in tokens] != list(range(len(tokens))):
            raise ValueError("Expected contiguous BERT vocabulary IDs")
        vocab.write_text("\n".join(tokens) + "\n", encoding="utf8", newline="\n")


def export_merged(model: MultiModel, folder: Path, lineage: Mapping[str, Any]) -> str:
    """Save merged encoder tensors and all three fitted heads without pickling."""
    if not isinstance(model.encoder, BertModel):
        raise ValueError("Expected an adapter-merged BERT model")
    folder.mkdir(parents=True)
    model.encoder.config.to_json_file(folder / "config.json")
    export_tokenizer(model.tokenizer, folder)
    save_model(model, folder / "model.safetensors")
    return write_receipt(
        folder,
        sorted(FILES),
        {
            **lineage,
            "kind": "merged-multitask",
            "profile_version": PROFILE_VERSION,
            "task_labels": model.task_labels,
            "attention": model.encoder.config._attn_implementation,
            "runtime": {name: version(name) for name in ("torch", "transformers", "safetensors")},
        },
    )


def load_merged(folder: Path, expected: str) -> MultiModel:
    """Reload the canonical BERT architecture and all merged tensors on CPU."""
    metadata = verify_artifact(folder, expected, "merged-multitask", FILES)
    return _restore_merged(folder, metadata)


def _restore_merged(folder: Path, metadata: dict[str, Any]) -> MultiModel:
    """Restore a merged BERT from an already verified receipt."""
    if metadata["profile_version"] != PROFILE_VERSION or metadata["track"] not in {
        "research",
        "synthetic",
    }:
        raise ValueError("Incompatible merged model lineage")
    settings = read_model_json(folder / "config.json")
    tokenizer_settings = read_model_json(folder / "tokenizer_config.json")
    if settings.get("model_type") != "bert" or any(
        {"auto_map", "custom_pipelines"} & config.keys()
        for config in (settings, tokenizer_settings)
    ):
        raise ValueError("Expected a built-in BERT model and tokenizer")
    if metadata.get("attention") not in ("eager", "sdpa"):
        raise ValueError("Expected a built-in BERT attention implementation")
    tokenizer = BertTokenizerFast.from_pretrained(folder, local_files_only=True)
    config = BertConfig.from_dict(settings)
    config._attn_implementation = metadata["attention"]
    model = MultiModel(
        tokenizer,
        BertModel(config, add_pooling_layer=False),
        metadata["task_labels"],
        MultiConfig(**metadata["training_config"]),
        merged=True,
    )
    load_model(model, folder / "model.safetensors", strict=True)
    model.eval()
    return model
