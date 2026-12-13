"""Exercise the installed Community wheel with original, ephemeral fixtures."""

import argparse
import json
import socket
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lahja
from lahja import (
    ArabiziTransliterator,
    DialectClassifier,
    DialectNormalizer,
    DialectTranslator,
    ErrorCode,
    LahjaError,
    PipelineStage,
    Taxonomy,
    TextPipeline,
    TextPreprocessor,
)

TEXT = "وين خليت المفتاح؟"


def portable(folder: Path) -> str:
    """Fit an in-memory toy classifier solely to test the file and runtime contract."""
    from lahja.classification.classical import Config, Features, Model
    from lahja.inference.portable import export_sparse

    model = Model(Config(model="logistic", character=Features(min_df=1), max_iter=500))
    texts = [TEXT, "بكره نمر على الفرن", "فين حطيت القلم؟", "واش وصل البريد؟"]
    assert model.vectorizer is not None
    model.classifier.fit(
        model.vectorizer.fit_transform(texts), ["jordanian", "jordanian", "egyptian", "moroccan"]
    )
    return export_sparse(model, folder, {"track": "synthetic"})


def onnx(folder: Path) -> str:
    """Export a tiny shape-compatible constant-score graph, with no learned weights."""
    from onnx import TensorProto, helper, save
    from tokenizers import Tokenizer, models

    from lahja.inference.backends import write_receipt
    from lahja.inference.onnx_runtime import FILES, INPUTS

    folder.mkdir()
    tokenizer = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]"))
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text('{"pad_token":"[PAD]"}', encoding="utf8")
    (folder / "special_tokens_map.json").write_text("{}", encoding="utf8")
    (folder / "vocab.txt").write_text("[PAD]\n[UNK]\n", encoding="utf8")
    labels = {
        "country": ["jordanian", "moroccan"],
        "region": ["levantine", "maghrebi"],
        "register": ["dialectal", "msa"],
    }
    graph = helper.make_graph(
        [
            helper.make_node("Shape", ["input_ids"], ["shape"]),
            helper.make_node("Gather", ["shape", "zero"], ["batch"], axis=0),
            helper.make_node("Concat", ["batch", "width"], ["dimensions"], axis=0),
            *[
                helper.make_node("Expand", ["scores", "dimensions"], [f"{task}_logits"])
                for task in labels
            ],
        ],
        "smoke",
        [
            helper.make_tensor_value_info(name, TensorProto.INT64, ["batch", "sequence"])
            for name in INPUTS
        ],
        [
            helper.make_tensor_value_info(f"{task}_logits", TensorProto.FLOAT, ["batch", 2])
            for task in labels
        ],
        [
            helper.make_tensor("zero", TensorProto.INT64, [1], [0]),
            helper.make_tensor("width", TensorProto.INT64, [1], [2]),
            helper.make_tensor("scores", TensorProto.FLOAT, [1, 2], [1.0, 0.0]),
        ],
    )
    save(
        helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]),
        folder / "model.onnx",
    )
    return write_receipt(
        folder,
        sorted(FILES),
        {
            "kind": "multitask-onnx",
            "device": "cpu",
            "precision": "fp32",
            "max_length": 16,
            "profile_version": 1,
            "track": "synthetic",
            "model_identifier": "original-software-fixture",
            "task_labels": labels,
        },
    )


def missing_optional_dependency(folder: Path) -> None:
    """Inspect a receipt in core and check the actionable runtime dependency error."""
    from lahja import verify_model
    from lahja.inference.backends import write_receipt

    folder.mkdir()
    files = ("parameters.npz", "vocabularies.json")
    for name in files:
        (folder / name).write_bytes(b"receipt-only test payload")
    pin = write_receipt(
        folder,
        files,
        {
            "kind": "portable-logistic",
            "track": "synthetic",
            "profile_version": 1,
            "labels": ["egyptian", "jordanian", "moroccan"],
            "config": {"task": "country", "model": "logistic", "character": None, "word": None},
        },
    )
    assert verify_model(folder, revision=pin, backend="portable").tasks == ("country",)
    try:
        DialectClassifier.from_artifact(folder, revision=pin, backend="portable")
    except LahjaError as exc:
        assert exc.code == ErrorCode.MISSING_DEPENDENCY
    else:
        raise AssertionError("The core wheel unexpectedly loaded a portable backend")


def main() -> None:
    """Verify installed imports, Arabic CLI, local scoring and release restrictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("core", "portable", "onnx-cpu"))
    args = parser.parse_args()
    import importlib.util

    assert importlib.util.find_spec("lahja.data.acquisition") is None
    assert importlib.util.find_spec("lahja.classification.experiments") is None
    assert importlib.util.find_spec("lahja.evaluation") is None
    assert Taxonomy.read().resolve("jordanian").ar
    assert TextPreprocessor().process(TEXT).text == TEXT
    pipeline = TextPipeline(
        [PipelineStage(ArabiziTransliterator()), PipelineStage(DialectNormalizer())]
    )
    assert pipeline.process("n7bb merci 123").text == "نحبب merci 123"
    cli = Path(sysconfig.get_path("scripts")) / (
        "lahja.exe" if sys.platform == "win32" else "lahja"
    )
    assert DialectNormalizer().normalize("ويــن", dialect="jordanian").text == "وين"
    assert DialectTranslator().translate(TEXT).status == "baseline"
    assert ArabiziTransliterator().transliterate("n7bb merci 123").text == "نحبب merci 123"
    aliases = [cli.with_name(name + cli.suffix) for name in ("lahja", "lahja-nlp")]
    for alias in aliases:
        version = subprocess.check_output([str(alias), "--version"], encoding="utf8")
        assert lahja.__version__ in version
        processed = subprocess.check_output(
            [str(alias), "preprocess", "--stdin", "--input-format", "jsonl", "--jsonl"],
            input=json.dumps({"text": TEXT}, ensure_ascii=False) + "\n",
            encoding="utf8",
        )
        assert json.loads(processed)["text"] == TEXT
        normalized = subprocess.check_output(
            [str(alias), "normalize", "ويــن", "--json"], encoding="utf8"
        )
        assert json.loads(normalized)["transformations"][0]["rule_id"] == "tatweel"
        dialects = subprocess.check_output(
            [str(alias), "dialects", "list", "--json"], encoding="utf8"
        )
        assert any(json.loads(row)["id"] == "jordanian" for row in dialects.splitlines())
        label = subprocess.check_output(
            [str(alias), "dialects", "info", "jordanian", "--json"], encoding="utf8"
        )
        assert json.loads(label)["id"] == "jordanian"
        available = subprocess.check_output([str(alias), "backends", "--json"], encoding="utf8")
        assert any(json.loads(row)["identifier"] == "portable" for row in available.splitlines())
        translated = subprocess.check_output(
            [str(alias), "translate", TEXT, "--json"], encoding="utf8"
        )
        assert json.loads(translated)["text"] == TEXT
        arabizi = subprocess.check_output(
            [str(alias), "transliterate", "n7bb merci 123", "--json"], encoding="utf8"
        )
        assert json.loads(arabizi)["text"] == "نحبب merci 123"
    if args.mode == "core":
        assert importlib.util.find_spec("sklearn") is None
        assert importlib.util.find_spec("onnxruntime") is None
        with TemporaryDirectory() as directory:
            missing_optional_dependency(Path(directory) / "receipt")
        examples = Path(__file__).resolve().parents[1] / "examples" / "public_inference.py"
        output = subprocess.check_output(
            [sys.executable, "-I", "-X", "utf8", str(examples)], encoding="utf8"
        )
        assert "\u0627\u0644\u0642\u0637\u0627\u0631" in output
    else:
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "fixture"
            pin = portable(folder) if args.mode == "portable" else onnx(folder)
            config = {"revision": pin, "backend": args.mode}
            with (
                patch.object(socket.socket, "connect", side_effect=AssertionError("Network")),
                patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS")),
            ):
                model = DialectClassifier.from_artifact(folder, **config)
                batch = model.predict_batch([TEXT, "", TEXT], top_k=2)
                assert batch[0] == batch[2]
                assert batch[0].country_candidates and batch[0].prediction.country_output is None
                assert batch[0].calibration_status == "uncalibrated"
                assert not batch[1].country_candidates
                try:
                    model.metadata.eligibility.require("commercial_hosting")
                except LahjaError as exc:
                    assert exc.code == ErrorCode.INELIGIBLE_MODEL
                else:
                    raise AssertionError("Fixture gained commercial clearance")
            options = ["--model", str(folder), "--revision", pin, "--backend", args.mode, "--json"]
            for alias in aliases:
                output = subprocess.check_output(
                    [str(alias), "predict", *options, TEXT], encoding="utf8"
                )
                assert json.loads(output)["country"]["candidates"]
                for action in ("info", "verify"):
                    output = subprocess.check_output(
                        [str(alias), "model", action, *options], encoding="utf8"
                    )
                    assert json.loads(output)["verified"]
            if args.mode == "onnx-cpu":
                assert importlib.util.find_spec("torch") is None
                assert importlib.util.find_spec("transformers") is None
    print(f"Community {args.mode} passed on Python {sys.version.split()[0]} ({sys.platform}).")


if __name__ == "__main__":
    main()
