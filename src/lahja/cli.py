"""Lightweight UTF-8 command line for local Lahja models and text processing."""

import argparse
import importlib.util
import json
import platform
import sys
from collections.abc import Iterator
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

from lahja import (
    ArabiziTransliterator,
    DialectClassifier,
    DialectNormalizer,
    DialectTranslator,
    ErrorCode,
    LahjaError,
    ModelUse,
    SpellingDictionary,
    Taxonomy,
    TextPreprocessor,
    TranslationRule,
    TransliterationConfig,
    __version__,
    backends,
    verify_model,
)
from lahja.normalization import NORMALIZATION_PROFILES
from lahja.preprocessing.config import PROFILES


def _model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=Path, required=True, help="verified local model directory")
    parser.add_argument("--revision", required=True, help="pinned manifest SHA-256")
    parser.add_argument(
        "--backend", required=True, choices=sorted({b.identifier for b in backends()})
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--precision", choices=("fp32", "fp16", "fp64"))
    parser.add_argument("--use", choices=list(ModelUse), default=ModelUse.LOCAL_RESEARCH)


def _input_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument("text", nargs="?")
    source.add_argument("--input", type=Path, help="UTF-8 file (default is standard input)")
    source.add_argument("--stdin", action="store_true", help="read from standard input")
    parser.add_argument("--input-format", choices=("text", "jsonl"), default="text")
    parser.add_argument("--json", "--jsonl", dest="json_output", action="store_true")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lahja", description="Offline Arabic text processing.")
    parser.add_argument("--version", action="version", version=f"lahja {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="predict with a verified local model")
    _model_arguments(predict)
    _input_arguments(predict)
    predict.add_argument("--batch-size", type=int, default=32)
    predict.add_argument("--top-k", type=int, default=1)
    predict.add_argument(
        "--trusted-local", action="store_true", help="trust a local native checkpoint"
    )

    preprocess = commands.add_parser("preprocess", help="apply an existing text profile")
    _input_arguments(preprocess)
    preprocess.add_argument("--profile", choices=tuple(PROFILES), default="minimal")

    normalize = commands.add_parser("normalize", help="normalize spelling and formatting offline")
    _input_arguments(normalize)
    normalize.add_argument("--profile", choices=NORMALIZATION_PROFILES, default="conservative")
    normalize.add_argument("--dialect", help="explicit Lahja taxonomy identifier")
    normalize.add_argument("--dictionary", type=Path, help="local UTF-8 spelling dictionary JSON")

    translate = commands.add_parser("translate", help="run a translation baseline or local model")
    _input_arguments(translate)
    translate.add_argument(
        "--backend",
        choices=("identity", "normalization", "word", "phrase", "native"),
        default="identity",
    )
    translate.add_argument("--source-dialect", help="explicit canonical Lahja dialect identifier")
    translate.add_argument("--normalization", choices=NORMALIZATION_PROFILES)
    translate.add_argument("--model", type=Path)
    translate.add_argument("--revision")
    translate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    translate.add_argument("--use", choices=list(ModelUse), default=ModelUse.LOCAL_RESEARCH)
    translate.add_argument("--rules", type=Path, help="local JSON array of reviewed rules")
    translate.add_argument("--batch-size", type=int, default=16)

    transliterate = commands.add_parser("transliterate", help="convert Arabizi to Arabic script")
    _input_arguments(transliterate)
    transliterate.add_argument("--mode", choices=("mixed", "arabizi"), default="mixed")
    transliterate.add_argument(
        "--source-dialect", help="explicit canonical Lahja dialect identifier"
    )
    transliterate.add_argument("--candidate-limit", type=int, default=5)
    transliterate.add_argument("--select-best", action="store_true")

    dialects = commands.add_parser("dialects", help="inspect the canonical taxonomy")
    dialect_commands = dialects.add_subparsers(dest="action", required=True)
    dialect_commands.add_parser("list").add_argument("--json", action="store_true")
    info = dialect_commands.add_parser("info")
    info.add_argument("label")
    info.add_argument("--json", action="store_true")

    commands.add_parser("backends", help="list configurable backends").add_argument(
        "--json", action="store_true"
    )
    model = commands.add_parser("model", help="inspect or verify a local artifact")
    model_commands = model.add_subparsers(dest="action", required=True)
    for action in ("info", "verify"):
        sub = model_commands.add_parser(action)
        _model_arguments(sub)
        sub.add_argument("--json", action="store_true")
    return parser


def _lines(stream: TextIO, input_format: str) -> Iterator[str]:
    for number, line in enumerate(stream, 1):
        if input_format == "text":
            yield line.rstrip("\r\n")
        else:
            try:
                row = json.loads(line)
                text = row["text"] if isinstance(row, dict) else row
                if not isinstance(text, str):
                    raise ValueError("Expected string")
            except (ValueError, KeyError) as exc:
                raise LahjaError(
                    ErrorCode.INVALID_CONFIGURATION,
                    f"Invalid JSON Lines input at line {number}. Expected a string or a text field.",
                ) from exc
            yield text


def _texts(args: argparse.Namespace) -> Iterator[str]:
    if args.text is not None:
        if args.input_format != "text":
            raise LahjaError(ErrorCode.INVALID_CONFIGURATION, "Use a file or stdin for JSON Lines.")
        yield args.text
    elif args.input is None:
        yield from _lines(sys.stdin, args.input_format)
    else:
        with args.input.open(encoding="utf-8-sig") as handle:
            yield from _lines(handle, args.input_format)


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _translate(args: argparse.Namespace) -> None:
    normalizer = DialectNormalizer(args.normalization) if args.normalization else None
    if args.backend == "native":
        if args.model is None or args.revision is None or args.rules is not None:
            raise ValueError("Native translation requires --model and --revision, with no --rules")
        with redirect_stdout(sys.stderr):
            translator = DialectTranslator.from_artifact(
                args.model,
                revision=args.revision,
                device=args.device,
                use=args.use,
                normalizer=normalizer,
                batch_size=args.batch_size,
            )
    else:
        if args.model is not None or args.revision is not None or args.device != "cpu":
            raise ValueError("Model, revision and device selection require the native backend")
        if args.use != ModelUse.LOCAL_RESEARCH:
            raise ValueError("Baseline rules and outputs have no cleared release or commercial use")
        rules = []
        if args.rules is not None:
            try:
                rows = json.loads(args.rules.read_text(encoding="utf-8-sig"))
                if not isinstance(rows, list):
                    raise ValueError("Expected a JSON array")
                rules = [TranslationRule(**row) for row in rows]
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError("Invalid translation rule file") from exc
        translator = DialectTranslator(
            args.backend, normalizer=normalizer, rules=rules, batch_size=args.batch_size
        )
    for result in translator.translate_iter(_texts(args), source_dialect=args.source_dialect):
        if args.json_output:
            print(result.to_json())
        else:
            print(result.text)
            if result.warnings:
                print(f"{result.status}: {', '.join(result.warnings)}", file=sys.stderr)


def _run(args: argparse.Namespace) -> None:
    if args.command == "transliterate":
        transliterator = ArabiziTransliterator(
            TransliterationConfig(
                args.mode, args.candidate_limit, args.select_best, provenance=args.json_output
            )
        )
        for transliterated in transliterator.transliterate_iter(
            _texts(args), source_dialect=args.source_dialect
        ):
            print(transliterated.to_json() if args.json_output else transliterated.text)
        return
    if args.command == "translate":
        _translate(args)
        return
    if args.command in {"predict", "model"}:
        selection = {
            "revision": args.revision,
            "backend": args.backend,
            "device": args.device,
            "precision": args.precision,
            "use": args.use,
        }
        if args.command == "model":
            metadata = verify_model(args.model, **selection)
            if args.json:
                _print_json({"verified": True, **metadata.to_dict()})
            else:
                print(f"Verified {metadata.model_identifier} ({metadata.artifact_revision})")
                print(
                    f"{metadata.backend.identifier} / {metadata.backend.device} / {metadata.backend.precision}"
                )
                print(
                    f"{metadata.corpus_track} / {metadata.validation_status} / {metadata.calibration_status}"
                )
                for task, labels in metadata.supported_labels.items():
                    print(f"{task}\t{', '.join(labels)}")
                for restriction in metadata.restrictions:
                    print(restriction)
            return
        # Some runtimes print provider initialization diagnostics to Python stdout.
        with redirect_stdout(sys.stderr):
            classifier = DialectClassifier.from_artifact(
                args.model,
                **selection,
                batch_size=args.batch_size,
                trusted_local=args.trusted_local,
            )
        for result in classifier.predict_iter(_texts(args), top_k=args.top_k):
            if args.json_output:
                print(result.to_json())
            else:
                prediction = result.prediction
                entries = []
                for task in classifier.supported_tasks:
                    head = getattr(prediction, task)
                    ranked = (
                        ", ".join(candidate.label for candidate in head.candidates) if head else ""
                    )
                    entries.append(f"{task}={ranked or 'unavailable'}")
                entries.append(str(result.calibration_status))
                if prediction.abstention_reason:
                    entries.append(prediction.abstention_reason)
                print("\t".join(entries))
        return
    if args.command == "preprocess":
        processor = TextPreprocessor(args.profile)
        for processed in processor.iter_process(_texts(args)):
            if args.json_output:
                _print_json(asdict(processed))
            else:
                print(processed.text)
        return
    if args.command == "normalize":
        dictionary = None
        if args.dictionary is not None:
            try:
                data = json.loads(args.dictionary.read_text(encoding="utf-8-sig"))
                dictionary = SpellingDictionary.from_dict(data)
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid spelling dictionary: {exc}") from exc
        normalizer = DialectNormalizer(
            args.profile, dictionary=dictionary, provenance=args.json_output
        )
        for normalized in normalizer.normalize_iter(_texts(args), dialect=args.dialect):
            print(normalized.to_json() if args.json_output else normalized.text)
        return
    if args.command == "backends":
        for backend in backends():
            installed, available = _backend_runtime_status(backend.identifier, backend.device)
            row = {
                **asdict(backend),
                "registered": True,
                "installed": installed,
                "available": available,
                "community_supported": backend.identifier in {"portable", "onnx-cpu"},
            }
            if args.json:
                _print_json(row)
            else:
                print(
                    f"{backend.identifier}\t{backend.device}\t{backend.precision}"
                    f"\t{backend.extra}\tregistered\t{_yes_no(installed)}"
                    f"\t{_yes_no(available)}\t{_yes_no(row['community_supported'])}"
                )
        return
    taxonomy = Taxonomy.read()
    if args.action == "list":
        for label in taxonomy.canonical_labels():
            if args.json:
                _print_json({"taxonomy_version": taxonomy.version, **asdict(label)})
            else:
                print(f"{label.id}\t{label.en}\t{label.ar}")
    else:
        label = taxonomy.resolve(args.label)
        data = {
            "taxonomy_version": taxonomy.version,
            **asdict(label),
            "children": taxonomy.children(label.id),
            "ancestors": sorted(taxonomy.ancestors(label.id)),
        }
        if args.json:
            _print_json(data)
        else:
            for field, value in data.items():
                print(f"{field}\t{value}")


def _yes_no(value: bool) -> str:
    """Render a backend status as a stable CLI cell."""
    return "yes" if value else "no"


def _backend_runtime_status(identifier: str, device: str) -> tuple[bool, bool]:
    """Report optional dependency installation and current device availability."""
    modules = {
        "portable": ("numpy", "scipy", "sklearn"),
        "native-classical": ("numpy", "scipy", "sklearn", "joblib"),
        "native-transformer": ("torch", "transformers", "safetensors", "peft"),
        "onnx-cpu": ("onnxruntime", "numpy", "tokenizers"),
        "onnx-cuda": ("onnxruntime", "numpy", "tokenizers"),
    }[identifier]
    installed = all(importlib.util.find_spec(name) is not None for name in modules)
    if not installed:
        return False, False
    if device == "cpu":
        return True, True
    if identifier == "native-transformer":
        try:
            import torch

            return True, bool(torch.cuda.is_available())
        except (ImportError, OSError, RuntimeError):
            return True, False
    if identifier == "onnx-cuda":
        try:
            import onnxruntime

            cuda_runtime = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
            return cuda_runtime, cuda_runtime
        except (ImportError, OSError, RuntimeError):
            return True, False
    return True, platform.system() in {"Windows", "Linux"}


def main(argv: list[str] | None = None) -> int:
    """Run a CLI command, writing errors and diagnostics to standard error."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except LahjaError as exc:
        print(f"lahja [{exc.code}] {exc}", file=sys.stderr)
        if exc.code == ErrorCode.INVALID_CONFIGURATION:
            return 2
        return 1
    except (UnicodeError, OSError, ValueError) as exc:
        message = (
            str(exc)
            if isinstance(exc, ValueError)
            else "Unable to read or write the input/output stream."
        )
        print(f"lahja {message}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
