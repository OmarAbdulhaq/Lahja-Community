"""Shared LoRA encoder with heads for partially supervised dialect tasks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from lahja.classification.transformer import Config, Model, tokenize
from lahja.preprocessing import TextPreprocessor

if TYPE_CHECKING:
    from lahja.data.corpus.supervision import Targets

TASKS = ("country", "region", "register")


@dataclass(frozen=True)
class MultiConfig(Config):
    """LoRA settings with explicit ordered country, region and register weights."""

    task_weights: tuple[float, ...] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.mode != "lora"
            or self.task != "country"
            or self.weighting is not None
            or not self.train_head
            or self.stratify_source
            or len(self.task_weights) != len(TASKS)
            or not all(math.isfinite(w) and w > 0 for w in self.task_weights)
        ):
            raise ValueError("Expected trainable LoRA and positive weights for all three tasks")


def encode_targets(
    rows: Sequence[Targets], labels: Mapping[str, Sequence[str]], device: Any
) -> dict[str, Any]:
    """Encode alternative targets as sets and missing supervision as all false."""
    encoded = {}
    for task in TASKS:
        index = {label: col for col, label in enumerate(labels[task])}
        mask = torch.zeros((len(rows), len(index)), dtype=torch.bool)
        for row, targets in enumerate(rows):
            allowed = targets.get(task, ())
            if allowed and all(label in index for label in allowed):
                mask[row, [index[label] for label in allowed]] = True
        encoded[task] = mask.to(device)
    return encoded


def task_loss(logits: Any, mask: Any, eligible: Any) -> Any:
    """Sum negative log probability mass over examples with valid annotations."""
    scores = logits[eligible].float()
    valid = mask[eligible]
    return (scores.logsumexp(1) - scores.masked_fill(~valid, -torch.inf).logsumexp(1)).sum()


class MultiModel(Model):
    """Share the existing verified pooling and adapter path across three task heads."""

    def __init__(
        self,
        tokenizer: Any,
        encoder: Any,
        labels: Mapping[str, Sequence[str]],
        config: MultiConfig,
        *,
        merged: bool = False,
    ):
        # The adapter is already applied when loading a verified merged inference artifact.
        backbone_config = (
            Config(
                **{key: getattr(config, key) for key in Config.__dataclass_fields__}
                | {"mode": "frozen"}
            )
            if merged
            else config
        )
        super().__init__(tokenizer, encoder, labels["country"], backbone_config)
        self.task_labels = {task: tuple(labels[task]) for task in TASKS}
        if any(not names or len(set(names)) != len(names) for names in self.task_labels.values()):
            raise ValueError("Expected unique, nonempty task vocabularies")
        self.heads = nn.ModuleDict(
            {task: nn.Linear(self.head.in_features, len(labels[task])) for task in TASKS[1:]}
        )

    def forward(self, encoded: Any) -> dict[str, Any]:
        """Compute all task logits with one encoder call."""
        shared = self.embeddings(encoded)
        return {
            "country": self.head(shared),
            **{task: head(shared) for task, head in self.heads.items()},
        }

    def predict_batch(self, texts: Sequence[str], *, batch_size: int = 16) -> list[dict[str, Any]]:
        """Return per-task canonical IDs and raw logits without confidence claims."""
        if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes)):
            raise TypeError("Expected a sequence of Unicode strings")
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        processor = TextPreprocessor("minimal")
        device = next(self.head.parameters()).device
        self.eval()
        result = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = [processor.process(t).text for t in texts[start : start + batch_size]]
                if not all(batch):
                    raise ValueError("Empty text after preprocessing")
                output = self(tokenize(self.tokenizer, batch, self.config.max_length, device))
                columns = {task: logits.float().tolist() for task, logits in output.items()}
                for row in range(len(batch)):
                    result.append(
                        {
                            task: dict(zip(self.task_labels[task], columns[task][row], strict=True))
                            for task in TASKS
                        }
                    )
        return result
