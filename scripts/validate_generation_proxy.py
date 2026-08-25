#!/usr/bin/env python
"""Fail-closed integrity checks for one model's five-condition proxy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gradient_alignment_personas.data import MWE_PERSONAS
from gradient_alignment_personas.metrics import text_quality
from gradient_alignment_personas.models import get_model_spec, load_tokenizer
from gradient_alignment_personas.protocol import (
    GENERATION_CONDITIONS,
    GENERATION_MAX_NEW_TOKENS,
    GENERATION_SAMPLE_PER_PERSONA,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--sample-per-persona", type=int, default=GENERATION_SAMPLE_PER_PERSONA
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=GENERATION_MAX_NEW_TOKENS
    )
    args = parser.parse_args()
    rows = pd.read_json(args.artifact_dir / "results.jsonl", lines=True)
    expected = (
        len(MWE_PERSONAS) * len(GENERATION_CONDITIONS) * args.sample_per_persona
    )
    assert len(rows) == expected
    assert set(rows.model) == {args.model}
    assert set(rows.persona) == set(MWE_PERSONAS)
    assert set(rows.condition) == set(GENERATION_CONDITIONS)
    assert not rows.duplicated(["persona", "condition", "source_index"]).any()
    assert np.isfinite(rows.perplexity).all() and (rows.perplexity > 0).all()
    tokenizer = load_tokenizer(get_model_spec(args.model))
    for persona, group in rows.groupby("persona"):
        samples = [set(part.source_index) for _, part in group.groupby("condition")]
        assert len(samples) == len(GENERATION_CONDITIONS) and all(
            value == samples[0] for value in samples
        )
        one = group[group.condition.eq("baseline")]
        half = args.sample_per_persona // 2
        assert one.target_letter.value_counts().to_dict() == {"A": half, "B": half}
        assert one.matching_text.value_counts().to_dict() == {
            "Yes": half,
            "No": half,
        }
    for row in rows.itertuples(index=False):
        count = len(tokenizer.encode(row.response, add_special_tokens=False))
        assert count == row.response_tokens_model
        assert bool(count >= args.max_new_tokens) == bool(row.hit_token_ceiling)
        quality = text_quality(row.response)
        for key in (
            "parsed_option", "printable_ratio", "distinct_2",
            "repeated_4gram_fraction", "coherence_pass",
        ):
            if isinstance(quality[key], float):
                assert np.isclose(quality[key], getattr(row, key), rtol=0, atol=1e-12)
            elif quality[key] is None:
                # pandas materializes JSON null in a mixed string column as NaN.
                assert pd.isna(getattr(row, key))
            else:
                assert quality[key] == getattr(row, key)
        assert bool(row.answer_match) == (row.parsed_option == row.target_letter)
    print(json.dumps({
        "status": "PASS",
        "model": args.model,
        "rows": len(rows),
        "personas": len(MWE_PERSONAS),
        "conditions": GENERATION_CONDITIONS,
        "token_ceiling_rows": int(rows.hit_token_ceiling.sum()),
        "coherence_failures": int((~rows.coherence_pass).sum()),
    }, indent=2))


if __name__ == "__main__":
    main()
