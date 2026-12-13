# Public API stability

The named exports in `lahja.__all__` are the intended public interface for this alpha. Keep source compatibility where practical and document schema or signature changes. The Community source also exposes caller resource types documented in the task guides, including `lahja.transliteration.RuleSet`, `GraphemeRule`, `DictionaryEntry`, `RuleProvenance` and `TransliterationDictionary`. Inspect [the Python API inventory](python-api.md) for methods and per-task options.

Construct lightweight text engines directly. Use `from_artifact` for classifier and native translator inference. The low-level classifier constructor expects an already constructed predictor and metadata. Keep `LahjaError.code` for artifact and runtime failures and ordinary `TypeError` or `ValueError` for existing input and configuration errors. Optional backends load on demand.

Linguistic outputs, the interpretation of uncalibrated scores, heuristic selective policies, custom rule inventories and native translation quality remain experimental. Taxonomy versions, exact artifact revisions and rule versions are independently tracked. Research training, acquisition, evaluation, adapter internals and export formats outside the documented verified loaders can evolve independently.
