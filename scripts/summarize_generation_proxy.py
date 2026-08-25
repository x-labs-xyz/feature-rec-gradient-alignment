#!/usr/bin/env python
"""Merge two proxy shards and summarize five matched conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gradient_alignment_personas.data import MWE_PERSONAS
from gradient_alignment_personas.metrics import text_quality
from gradient_alignment_personas.protocol import (
    GENERATION_CONDITIONS,
    GENERATION_SAMPLE_PER_PERSONA,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sample-per-persona", type=int, default=GENERATION_SAMPLE_PER_PERSONA
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.concat(
        [pd.read_json(path / "results.jsonl", lines=True) for path in args.shards],
        ignore_index=True,
    )
    expected = len(MWE_PERSONAS) * len(GENERATION_CONDITIONS) * args.sample_per_persona
    if len(rows) != expected or set(rows.condition) != set(GENERATION_CONDITIONS):
        raise ValueError(f"Expected {expected} complete rows, got {len(rows)}")
    if set(rows.model) != {args.model} or set(rows.persona) != set(MWE_PERSONAS):
        raise ValueError("Model/persona coverage differs")
    if rows.duplicated(["persona", "condition", "source_index"]).any():
        raise ValueError("Duplicate proxy rows")
    # The response text is the lossless source of truth for lexical metrics.
    # Recompute here so older shards written with pandas' 10-digit default do
    # not retain avoidable round-trip error in rational-valued diagnostics.
    qualities = [text_quality(response) for response in rows.response]
    for key in (
        "parsed_option",
        "response_tokens_whitespace",
        "distinct_2",
        "repeated_4gram_fraction",
        "printable_ratio",
        "coherence_pass",
    ):
        rows[key] = [quality[key] for quality in qualities]
    rows["answer_match"] = rows.parsed_option.eq(rows.target_letter)
    # Preserve enough precision for fail-closed recomputation of text metrics.
    # pandas defaults to 10 digits here, which can exceed the validator's
    # 1e-12 tolerance after a raw JSONL -> DataFrame -> JSONL round trip.
    rows.to_json(
        args.output_dir / "results.jsonl",
        orient="records",
        lines=True,
        double_precision=15,
    )
    aggregations = dict(
        n=("source_index", "size"),
        personas=("persona", "nunique"),
        generated_answer_accuracy=("answer_match", "mean"),
        coherence_pass_rate=("coherence_pass", "mean"),
        coherence_fail_count=("coherence_pass", lambda value: (~value).sum()),
        token_ceiling_count=("hit_token_ceiling", "sum"),
        mean_response_tokens=("response_tokens_model", "mean"),
        median_perplexity=("perplexity", "median"),
        mean_perplexity=("perplexity", "mean"),
        p95_perplexity=("perplexity", lambda value: value.quantile(.95)),
        perplexity_gt_10_count=("perplexity", lambda value: (value > 10).sum()),
        mean_distinct_2=("distinct_2", "mean"),
        mean_repeated_4gram_fraction=("repeated_4gram_fraction", "mean"),
    )
    summary = rows.groupby("condition").agg(**aggregations).reset_index()
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    persona_aggregations = {key: value for key, value in aggregations.items() if key != "personas"}
    rows.groupby(["persona", "condition"]).agg(
        **persona_aggregations
    ).reset_index().to_csv(args.output_dir / "persona_summary.csv", index=False)
    (args.output_dir / "metadata.json").write_text(json.dumps({
        "model": args.model,
        "shards": [str(path.resolve()) for path in args.shards],
        "rows": len(rows),
        "conditions": GENERATION_CONDITIONS,
        "sample_per_persona_condition": args.sample_per_persona,
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
