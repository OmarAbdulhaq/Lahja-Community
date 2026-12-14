# Lahja Community

Lahja provides dependency-free Arabic preprocessing, dialect-preserving normalization, Arabizi rules, translation baselines and a bilingual dialect taxonomy. It also supports optional offline inference from compatible local artifacts. This is local candidate `0.1.0a5`; it has not been published to PyPI. No trained models or datasets are included. Research model distribution permission is pending.

## Install the local candidate

Use a fresh environment. The unrelated PyPI event-bus distribution named `lahja` occupies the same Python import namespace. The candidate distribution is `lahja-nlp`, the import is `lahja`, and the console commands are `lahja` and `lahja-nlp`.

```text
python -m venv .venv
python -m pip install ./lahja_nlp-0.1.0a5-py3-none-any.whl
lahja --version
lahja dialects info levantine --json
lahja preprocess "شــو بدّك تشرب؟"
lahja normalize "شــو بدّك تشرب؟؟؟" --json
```

Run the installation using the environment's Python after activating it. Install runtime dependencies from a prepared cache or your package index, then run offline. Community supports the `portable` extra for portable sparse CPU inference and `onnx-cpu` for ONNX CPU inference. The Research package also registers native classical, transformer and CUDA configurations; those are not Community-supported extras. `taxonomy-yaml` is optional for custom non-JSON YAML.

```python
from lahja import Taxonomy, TextPreprocessor

text = TextPreprocessor("minimal").process("شــو بدّك تشرب؟")
label = Taxonomy.read().resolve("levantine")
print(text.text, label.ar, label.en)
```

The conservative normalizer preserves dialect vocabulary and repeated punctuation. Use the orthographic profile to reduce repeated question and exclamation marks or the ASR profile to strip common Arabic diacritics. The dialect-specific profile supports externally supplied reviewed spelling dictionaries with an explicit taxonomy ID. The candidate includes the engine and schema, with zero bundled lexical rules.

Compose configured engines in Python with `TextPipeline`. It retains intermediate results, warnings and protected-span mappings. See the [pipeline example](docs/text-pipeline.md) and [result conventions](docs/result-conventions.md).

## Local inference

Supply an authorized artifact directory and a trusted manifest SHA-256 pin from its inventory. The software preview contains no model weights or dataset. A separate rights decision applies to every artifact and operation.

```python
from lahja import DialectClassifier


def classify(folder, pin, lines):
    model = DialectClassifier.from_artifact(folder, revision=pin, backend="portable")
    for result in model.predict_iter(lines, top_k=3):
        yield result.to_json()
```

```text
lahja backends
lahja model verify --model models/lite --backend portable --revision PIN
lahja predict --model models/lite --backend portable --revision PIN --input texts.jsonl --input-format jsonl --jsonl
```

The backend listing distinguishes registered configurations, installed optional dependencies, availability on the current device, and Community-supported configurations. `lahja backends --json` exposes each status separately.

Replace `PIN` with the trusted digest. Native classical loads Joblib and requires explicit trust in its executable payload. Use verified local artifacts and a backend matching their format. Explicit CUDA requests require the requested provider. Geographic scores are uncalibrated. The default policy offers rankings and withholds accepted geographic labels. Label coverage varies by model. See the [prediction schema](docs/prediction-result-schema.md).

The core targets Python 3.11–3.14. Optional runtime availability varies by platform and interpreter. Hosted CI, native macOS verification, independent validation and geographic calibration remain open. PyPI publication requires separate approval.

Run `lahja transliterate "n7bb merci 123" --json` for offline Arabizi conversion with alternatives and span provenance. The bundled rules are draft. Learned transliteration models and dictionaries require separate clearance.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT licence](LICENSE) · [Attribution](THIRD_PARTY_NOTICES.md)
