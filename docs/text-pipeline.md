# Compose text stages

Build a pipeline from configured Lahja engines in the order you want them to run. Stages can repeat and an empty pipeline returns the original input. The base installation runs the following example offline.

```python
from lahja import ArabiziTransliterator, DialectNormalizer, PipelineStage, TextPipeline

pipeline = TextPipeline(
    [
        PipelineStage(ArabiziTransliterator(), on_uncertain="continue"),
        PipelineStage(DialectNormalizer()),
    ]
)
result = pipeline.process("n7bb القَهْوة merci https://example.org")
print(result.text)
print(result.to_json())
```

Use `process_batch(texts)` for a list or `iter_process(texts)` for lazy ordered results. These methods process each record independently. Use `process(text, protected_spans=...)` per record for caller-designated spans. Native standalone batching remains available for workloads where batching model calls matters.

A classifier stage consumes the current text, retains its structured prediction and passes the text through unchanged. Set `top_k` on that stage if needed. Classification includes its calibration disposition and never sets the dialect for another stage. Set `dialect` explicitly on a translator, normalizer or transliterator stage. Load classifier and neural translator artifacts beforehand using a locally supplied trusted revision and authorized runtime. Pass a `GenerationConfig` as `generation` on a native translation stage to override the verified artifact's defaults within its supported limits.

| Event | Default | Other dispositions |
| --- | --- | --- |
| Partial or ambiguous transliteration | Preserve the stage input and retain candidates | Continue with engine output, or stop with the input |
| Baseline, partial or empty translation, generation limits, unused dialect conditioning or potential preservation loss | Preserve the stage input and retain the proposal | Continue with engine output, or stop with the input |
| Protected offsets unavailable for changed text | Preserve the stage input and report `protected_span_mapping_unavailable` | Stop with the input |
| Stage exception | Raise the original exception | Stop, or preserve the input and continue with a failure record |
| Invalid pipeline input or ranges | Raise before running stages | |

Set `on_uncertain` to `preserve`, `continue` or `stop`. Set `on_error` to `raise`, `stop` or `preserve`. A stage runs at most once per record. Stage warnings and proposals remain available when their text is rejected. “Complete” describes execution through the last configured stage and can include warnings, preserved outputs or recorded exceptions.

Caller spans are half-open Unicode code-point offsets. They map through the normalizer with provenance enabled and through the transliterator using unchanged ranges returned by the engine. A changed preprocessing or translation output has no general offset map, so the pipeline preserves the entire incoming text when caller spans are present. Built-in URL, number and other literal handling follows each engine's own configuration. Use explicit spans for an end-to-end guarantee. See [result conventions](result-conventions.md).
