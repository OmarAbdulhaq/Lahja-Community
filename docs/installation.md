# Community alpha installation

Lahja Community is a software-only alpha. It ships no pretrained models, fitted vectorizers or datasets. The package is currently a local candidate. Create and activate a fresh Python 3.11â€“3.14 virtual environment before running these commands from the directory containing the supplied wheel.

```sh
python -m pip install --no-index ./lahja_nlp-0.1.0a5-py3-none-any.whl
python -c "from importlib.metadata import version; import lahja; print(version('lahja-nlp'))"
lahja --help
lahja-nlp --help
lahja normalize "ÙˆÙŠÙ€Ù€Ù† Ø§Ù„Ù…ÙØªØ§Ø­ØŸ" --json
lahja transliterate "n7bb merci 123" --json
lahja translate "ÙˆÙŠÙ† Ø§Ù„Ù…ÙØªØ§Ø­ØŸ" --json
```

The base package runs offline and has zero runtime dependencies. Both commands and the `lahja` import belong to the `lahja-nlp` distribution. Use a dedicated environment to avoid the unrelated `lahja` event-bus distribution. This is a local alpha candidate; PyPI publication has not occurred.

The only Community extras are `portable` (portable sparse CPU inference) and `onnx-cpu` (ONNX CPU inference). CUDA and native classical/transformer backends are registered in the full Lahja development package but are not Community-supported extras.

Arabizi uses experimental rules. The translation baseline handles a limited set of phrases and may return the input unchanged. Geographic scores from optional local classifiers are uncalibrated rankings. Model use and distribution require separate rights review. See the [API stability guide](public-api-stability.md) and [pipeline guide](text-pipeline.md).

Local candidate checks cover Windows x64 with Python 3.11â€“3.14 and Ubuntu under WSL x86-64 with Python 3.12. Hosted and macOS verification are pending. Public metadata provides the dependency-free core, portable CPU inference and ONNX CPU inference. CUDA and native transformer dependencies are not declared as Community extras.
