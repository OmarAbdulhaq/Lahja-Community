"""Run local single, batch, streaming and model-inspection examples."""

import argparse
import json
from pathlib import Path

from lahja import DialectClassifier, LahjaError, TextPreprocessor, backends

EXAMPLES = ("شو بدك تعمل بكرا؟", "القطار وصل بدري", "فين حطيت الدفتر؟")


def main() -> None:
    """Preprocess original examples and optionally classify with a pinned local model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--backend", choices=sorted({item.identifier for item in backends()}))
    args = parser.parse_args()
    if args.model is None and args.revision is None and args.backend is None:
        processor = TextPreprocessor("dialogue")
        for result in processor.iter_process(EXAMPLES):
            print(result.text, result.applied_transformations)
        return
    if not (args.model and args.revision and args.backend):
        parser.error("Classification needs --model, --revision and --backend.")
    try:
        model = DialectClassifier.from_artifact(
            args.model, revision=args.revision, backend=args.backend, batch_size=2
        )
        print(json.dumps(model.metadata.to_dict(), ensure_ascii=False))
        print(model.predict(EXAMPLES[0], top_k=3).to_json())
        print([row.country_candidates for row in model.predict_batch(EXAMPLES, top_k=3)])
        for result in model.predict_iter(text for text in EXAMPLES):
            print(result.to_json())
    except LahjaError as exc:
        parser.exit(1, f"{exc.code}: {exc}\n")


if __name__ == "__main__":
    main()
