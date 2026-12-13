# Contributing

Use an isolated environment and Python 3.11 or later. Install from the local source tree or built wheel. Run `python tests/smoke.py core` from outside an editable source checkout using the installed wheel. Portable and ONNX smoke modes use original ephemeral fixtures. ONNX fixture generation also needs the development package `onnx`. Include tests for behavioral changes and keep examples original. Keep credentials, trained weights and source datasets outside patches.
