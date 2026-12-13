"""Verified local ONNX Runtime execution for the fixed BERT multi-task contract."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lahja._hashing import read_model_json
from lahja.inference.backends import Backend, verify_artifact
from lahja.inference.scores import ScoreSpec, ScoreType, Track
from lahja.preprocessing import TextPreprocessor
from lahja.preprocessing.config import PROFILE_VERSION

TASKS = ("country", "region", "register")
INPUTS = ("input_ids", "attention_mask", "token_type_ids")
OUTPUTS = tuple(f"{task}_logits" for task in TASKS)
TOKENIZER_FILES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
}
FILES = TOKENIZER_FILES | {"model.onnx"}


def runtime() -> Any:
    """Import the optional CPU or GPU runtime at the point of use."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install the optional ONNX CPU or CUDA runtime") from exc
    return ort


def options(ort: Any, threads: int) -> Any:
    """Use bounded intra-op execution, one inter-op thread and sequential scheduling."""
    if threads < 1:
        raise ValueError("Expected positive ONNX Runtime thread count")
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = threads
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return session_options


class OnnxScorer:
    """Load one verified graph and reuse its session for bounded batches."""

    def __init__(
        self,
        folder: Path,
        expected: str,
        *,
        device: str,
        threads: int = 2,
        batch_size: int = 32,
        profile: bool = False,
    ) -> None:
        if device not in {"cpu", "cuda"} or not 1 <= batch_size <= 128:
            raise ValueError("Unsupported device or batch bound")
        metadata = verify_artifact(folder, expected, "multitask-onnx", FILES)
        self._initialize(folder, expected, metadata, device, threads, batch_size, profile)

    @classmethod
    def _from_verified(
        cls, folder: Path, expected: str, metadata: dict[str, Any], device: str, batch_size: int
    ) -> "OnnxScorer":
        """Create a session from an already verified manifest and payloads."""
        scorer = cls.__new__(cls)
        scorer._initialize(folder, expected, metadata, device, 2, batch_size, False)
        return scorer

    def _initialize(
        self,
        folder: Path,
        expected: str,
        metadata: dict[str, Any],
        device: str,
        threads: int,
        batch_size: int,
        profile: bool,
    ) -> None:
        self.metadata = metadata
        if (
            self.metadata["device"] != device
            or self.metadata["precision"] not in ({"fp32", "int8"} if device == "cpu" else {"fp16"})
            or self.metadata["profile_version"] != PROFILE_VERSION
            or self.metadata["track"] not in {Track.RESEARCH, Track.SYNTHETIC}
            or set(self.metadata["task_labels"]) != set(TASKS)
            or not 1 <= self.metadata["max_length"] <= 512
        ):
            raise ValueError("Incompatible ONNX graph device, precision or schema")
        ort = runtime()
        provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[device]
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"Requested ONNX Runtime provider is unavailable: {provider}")
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        config = read_model_json(folder / "tokenizer_config.json")
        self.tokenizer.enable_truncation(
            max_length=self.metadata["max_length"], direction=config.get("truncation_side", "right")
        )
        pad = config["pad_token"]
        pad_id = self.tokenizer.token_to_id(pad)
        if pad_id is None:
            raise ValueError("Missing tokenizer padding token")
        self.tokenizer.enable_padding(
            direction=config.get("padding_side", "right"), pad_id=pad_id, pad_token=pad
        )
        session_options = options(ort, threads)
        session_options.enable_profiling = profile
        if profile:
            session_options.profile_file_prefix = str(folder.parent / "cuda-placement")
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), sess_options=session_options, providers=[provider]
        )
        self.session.disable_fallback()
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"Failed to activate requested ONNX Runtime provider: {provider}")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (
            tuple(i.name for i in inputs) != INPUTS
            or any(i.type != "tensor(int64)" or i.shape != ["batch", "sequence"] for i in inputs)
            or tuple(o.name for o in outputs) != OUTPUTS
            or any(
                o.type != "tensor(float)"
                or o.shape != ["batch", len(self.metadata["task_labels"][task])]
                for task, o in zip(TASKS, outputs, strict=True)
            )
        ):
            raise ValueError("Unexpected ONNX input/output types, order or dimensions")
        self.batch_size = batch_size
        self.processor = TextPreprocessor("minimal")
        self.backend = Backend(
            "onnx-runtime",
            device,
            self.metadata["precision"],
            tuple(
                ScoreSpec(
                    self.metadata["model_identifier"],
                    expected,
                    Track(self.metadata["track"]),
                    task,
                    ScoreType.LOGIT,
                    tuple(self.metadata["task_labels"][task]),
                )
                for task in TASKS
            ),
            self.score_batch,
        )

    def encode(self, texts: Sequence[str]) -> dict[str, Any]:
        """Build BERT inputs with the exported tokenizer and dynamic padding."""
        import numpy as np

        encodings = self.tokenizer.encode_batch(list(texts))
        return {
            name: np.asarray([getattr(row, field) for row in encodings], dtype=np.int64)
            for name, field in zip(INPUTS, ("ids", "attention_mask", "type_ids"), strict=True)
        }

    def score_batch(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        """Return per-task ordered logits, preserving caller order across chunk boundaries."""
        if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes)):
            raise TypeError("Expected a sequence of Unicode strings")
        result = []
        for start in range(0, len(texts), self.batch_size):
            prepared = [
                self.processor.process(text).text for text in texts[start : start + self.batch_size]
            ]
            if not all(prepared):
                raise ValueError("Empty text after preprocessing")
            outputs = self.session.run(list(OUTPUTS), self.encode(prepared))
            rows = zip(*(column.tolist() for column in outputs), strict=True)
            for row in rows:
                result.append(
                    {
                        spec.task: dict(zip(spec.class_labels, values, strict=True))
                        for spec, values in zip(self.backend.specs, row, strict=True)
                    }
                )
        return result
