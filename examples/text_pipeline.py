"""Compose offline stages on original text without any model or dictionary."""

from lahja import ArabiziTransliterator, DialectNormalizer, PipelineStage, TextPipeline


def main() -> None:
    """Print a structured pipeline result with per-stage warnings and provenance."""
    pipeline = TextPipeline(
        [
            PipelineStage(ArabiziTransliterator(), on_uncertain="continue"),
            PipelineStage(DialectNormalizer()),
        ]
    )
    print(pipeline.process("n7bb القَهْوة merci https://example.org").to_json())


if __name__ == "__main__":
    main()
