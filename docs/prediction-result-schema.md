# Prediction result schema

`DialectClassifier` returns a typed `PredictionResult`. The `prediction` field contains the Step 11 policy response below. `model` contains verified identity, track, artifact revision, score label coverage, backend, device, precision, restrictions and eligibility. `to_dict()` and `to_json()` render schema version 1 with the prediction fields at the top level, plus `schema_version`, `model`, `calibration_status` and `heuristic_policy`. Serialized predictions omit input text and the full private manifest. Missing heads are represented by null and observable in `model.tasks`. Unsupported input has `unsupported_input` decisions and a specific input reason. Geographic abstention for valid input carries the policy reason and retains available ranked heads.

Raw score type and native label remain part of each score vector. Model probabilities and softmax outputs have uncalibrated status. The default policy withholds accepted country and regional output. Explicit thresholds are heuristics, with `heuristic_policy` set to true. This interface retains Step 11 tie ordering, policy decisions and score semantics, and caps public top-k at each geographic vocabulary size.

## Step 11 response fields

`lahja.inference.selective.Predictor` accepts verified head specifications and an ordered batch scorer. Its `predict` and `predict_batch` methods share the result type. Legacy scalar and hierarchy calls remain available. Batch prediction skips unsupported inputs and preserves the original batch order.

| Field | Meaning |
| --- | --- |
| `model_identifiers`, `taxonomy_version`, `policy_identifier` | Backend, taxonomy and heuristic configuration provenance |
| `input_script`, `input_flags` | Script and review hints, without retaining input text |
| `country`, `region`, `register` | Optional `Head` objects with native label, candidates and uncertainty |
| `country_decision`, `region_decision` | Stable enum values `accept`, `candidates_only`, `regional_fallback`, `abstain`, `unsupported_input` |
| `disagreement` | Optional same-track country comparison evidence |
| `country_output`, `region_output` | Policy outputs, absent when withheld |
| `compatible`, `abstention_reason` | Top-ranked country/region consistency where known and a machine-readable reason where applicable |

Each head carries `ScoreVector` with its `ScoreSpec`, class labels, exact column-ordered raw scores and optional native prediction. The head also exposes native or derived distributions, fitted probabilities when present, calibration status, method and artifact ID. Ranking uses the available transformed probability or raw score with ties resolved by canonical label. Each candidate retains rank, label, raw score, optional probability and applicable region relationships. Requested k must be positive and within the available vocabulary for that head. A candidate list is a ranking over mutually exclusive class outcomes. A supervised mixed-dialect output requires separate evidence.

Illustrative original fixture inputs include `إحنا هنروح بدري`, `شو بدك تشرب`, `شلون الجو يمكم`, `السلام عليكم`, `تمام`, `خلينا نروح demain`, `نحكي about it`, and `shu baddak 3al 3asha`. Test predictions come from original synthetic score fixtures. These examples carry no reference dialect labels.
