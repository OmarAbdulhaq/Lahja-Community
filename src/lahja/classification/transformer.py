"""Optional local transformer models and experimental prediction."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from lahja._hashing import read_model_json
from lahja.inference import INFERENCE_PROBE_TEXTS as INFERENCE_PROBE_TEXTS
from lahja.preprocessing import TextPreprocessor


@dataclass(frozen=True)
class Config:
    """Validated scalar-task settings for local transformer training."""

    experiment: str = "multi-source"
    task: str = "country"
    mode: str = "frozen"
    device: str = "auto"
    precision: str = "fp32"
    max_length: int = 128
    batch: int = 32
    accumulation: int = 1
    epochs: int = 3
    lr: float = 0.001
    weight_decay: float = 0.01
    warmup: float = 0.06
    clip: float = 1.0
    seed: int = 42
    weighting: str | None = None
    pilot: int = 0
    patience: int = 2
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = ("query", "value")
    train_head: bool = True
    training_diagnostic: bool = False
    length_window: int = 0
    checkpoint_steps: int = 100
    validation_limit: int | None = None
    stratify_source: bool = False

    def __post_init__(self) -> None:
        if self.task not in {"country", "region", "register"}:
            raise ValueError("Expected a scalar corpus task")
        if self.mode not in {"frozen", "lora", "full"}:
            raise ValueError("Unknown training mode")
        if self.precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("Unknown precision")
        if min(self.batch, self.accumulation, self.epochs, self.patience, self.lora_rank) < 1:
            raise ValueError("Batch and training counts must be positive")
        if self.max_length < 2 or self.pilot < 0 or not 0 <= self.warmup < 1:
            raise ValueError("Invalid sequence length, pilot size or warmup")
        if self.checkpoint_steps < 1 or self.length_window < 0:
            raise ValueError("Invalid recovery interval or length window")
        if self.validation_limit is not None and self.validation_limit < 0:
            raise ValueError("Invalid validation limit")
        if self.stratify_source and (not self.pilot or self.training_diagnostic):
            raise ValueError("Source stratification requires a bounded selection run")
        if self.training_diagnostic and (not self.pilot or self.weighting):
            raise ValueError("Training diagnostic requires a bounded, unweighted training subset")
        if self.lr <= 0 or self.weight_decay < 0 or self.clip <= 0:
            raise ValueError("Invalid optimizer settings")
        if not self.train_head and self.mode == "frozen":
            raise ValueError("Frozen encoder mode requires a trainable head")
        if self.weighting not in {None, "sqrt_inverse", "joint"}:
            raise ValueError("Unknown weighting strategy")


def device_for(name: str) -> Any:
    """Resolve an explicit CPU or CUDA device, or pick the available accelerator."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Expected cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    return device


def load_local(folder: Path, *, source_bin: bool = False) -> tuple[Any, Any]:
    """Load an approved local BERT snapshot without remote code or downloads."""
    settings = read_model_json(folder / "config.json")
    tokenizer_settings = read_model_json(folder / "tokenizer_config.json")
    if settings.get("model_type") != "bert" or any(
        {"auto_map", "custom_pipelines", "trust_remote_code"} & config.keys()
        for config in (settings, tokenizer_settings)
    ):
        raise ValueError("Expected a built-in BERT model and tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    encoder = AutoModel.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=not source_bin,
        add_pooling_layer=False,
        attn_implementation="sdpa",
    )
    return tokenizer, encoder


def tokenize(tokenizer: Any, texts: Sequence[str], limit: int, device: Any) -> Any:
    """Dynamically pad a batch and move tensors and their masks to the device."""
    if isinstance(texts, (str, bytes)) or not all(isinstance(t, str) for t in texts):
        raise TypeError("Expected a sequence of Unicode strings")
    return tokenizer(
        list(texts), max_length=limit, truncation=True, padding=True, return_tensors="pt"
    ).to(device)


def weighted_loss(logits: Any, targets: Any, weights: Any) -> Any:
    """Apply each example weight once, using an ordinary example-count reduction."""
    losses = nn.functional.cross_entropy(logits.float(), targets, reduction="none")
    return (losses * weights).mean()


class Model(nn.Module):  # type: ignore[misc]
    """Local BERT encoder with masked mean pooling and canonical scalar classes."""

    def __init__(self, tokenizer: Any, encoder: Any, labels: Sequence[str], config: Config):
        super().__init__()
        if not labels or len(labels) != len(set(labels)):
            raise ValueError("Expected unique ordered labels")
        if config.max_length > encoder.config.max_position_embeddings:
            raise ValueError("Sequence length exceeds model context")
        self.tokenizer = tokenizer
        self.labels = tuple(labels)
        self.config = config
        self.head = nn.Linear(encoder.config.hidden_size, len(labels))
        self.head.requires_grad_(config.train_head)
        if config.mode == "frozen":
            encoder.requires_grad_(False)
            encoder.eval()
        elif config.mode == "lora":
            from peft import LoraConfig, get_peft_model

            modules = {name.rsplit(".", 1)[-1] for name, _ in encoder.named_modules()}
            if not config.lora_targets or not set(config.lora_targets) <= modules:
                raise ValueError("LoRA target module missing from encoder")
            encoder = get_peft_model(
                encoder,
                LoraConfig(
                    r=config.lora_rank,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    target_modules=list(config.lora_targets),
                    bias="none",
                ),
            )
        self.encoder = encoder

    def embeddings(self, encoded: Any) -> Any:
        """Pool contextual token states with attention masks."""
        if self.config.mode == "frozen":
            self.encoder.eval()
        states = self.encoder(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)
        return (states.float() * mask).sum(1) / mask.sum(1).clamp_min(1)

    def forward(self, encoded: Any) -> Any:
        return self.head(self.embeddings(encoded))

    def predict_batch(self, texts: Sequence[str], *, batch_size: int = 16) -> list[dict[str, Any]]:
        """Predict canonical labels, ordered logits and uncalibrated softmax scores."""
        if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes)):
            raise TypeError("Expected a sequence of Unicode strings")
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        device = next(self.head.parameters()).device
        processor = TextPreprocessor("minimal")
        self.eval()
        result = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = [processor.process(t).text for t in texts[start : start + batch_size]]
                if not all(batch):
                    raise ValueError("Empty text after preprocessing")
                logits = self(tokenize(self.tokenizer, batch, self.config.max_length, device))
                for row, probs in zip(logits.tolist(), logits.softmax(1).tolist(), strict=True):
                    result.append(
                        {
                            "label": self.labels[max(range(len(row)), key=row.__getitem__)],
                            "logits": row,
                            "probabilities": probs,
                        }
                    )
        return result

    def predict(self, text: str) -> dict[str, Any]:
        """Predict one original text."""
        return self.predict_batch([text])[0]
