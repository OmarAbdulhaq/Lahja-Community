# Result conventions

Schema 1 of the pipeline is an additive envelope. It retains the input and final accepted text, execution status and ordered stage records. Each record has its own input and accepted output, input and output ranges, warnings, stage choices, underlying task result, and failure details when applicable. `to_dict()` uses JSON-compatible primitives and arrays. `to_json()` preserves Unicode.

| Task result | Existing representation retained |
| --- | --- |
| `ProcessingResult` | Original and processed text, profile version, script statistics, validation issues and named transformations. No standalone JSON schema marker. |
| `NormalizationResult` | Original and normalized text, config, rule and optional dictionary and taxonomy versions, warnings and optional span provenance. No standalone JSON schema marker. |
| `TransliterationResult` | Original and converted text, complete/partial/abstained status, candidates, warnings, rule/config and optional dictionary/taxonomy revisions. No standalone JSON schema marker. |
| `PredictionResult` | Existing [schema 1](prediction-result-schema.md), input script and flags, task decisions, score semantics, calibration disposition, backend/device, trusted model revision and permissions. |
| `TranslationResult` | Original and proposed text, effective text in nested normalization if used, status, generation settings, preservation findings, backend, model identity, optional revision and permissions. No standalone JSON schema marker or standalone device field. |

Pipeline span offsets are local to each stage's accepted input/output pair. A retained task result whose proposal was rejected still uses its own proposed-output offsets. Normalization edits describe the original and final segment bounds, including when several rules touched the same segment. Transliteration reports exact token offsets. The classifier envelope records the text sent to the scorer. The standalone prediction records input diagnostics and may preprocess internally without exposing that internal text. No cross-stage alignment is implied for changed, untracked portions of text. Unavailable fields remain absent or null according to each existing result contract.
