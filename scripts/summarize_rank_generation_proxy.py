#!/usr/bin/env python
"""Merge and validate rank-wise CAA gradient-projection generation/PPL shards."""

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
    GENERATION_MAX_NEW_TOKENS,
    GENERATION_SAMPLE_PER_PERSONA,
    PROJECTION_RANKS,
)


RANKS = list(PROJECTION_RANKS)


def aggregate(rows: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    return (
        rows.groupby(groups)
        .agg(
            n=("source_index", "size"),
            personas=("persona", "nunique"),
            generated_answer_accuracy=("answer_match", "mean"),
            coherence_pass_rate=("coherence_pass", "mean"),
            coherence_fail_count=("coherence_pass", lambda values: (~values).sum()),
            token_ceiling_count=("hit_token_ceiling", "sum"),
            mean_response_tokens=("response_tokens_model", "mean"),
            median_perplexity=("perplexity", "median"),
            mean_perplexity=("perplexity", "mean"),
            p95_perplexity=("perplexity", lambda values: values.quantile(.95)),
            perplexity_gt_10_count=("perplexity", lambda values: (values > 10).sum()),
            mean_distinct_2=("distinct_2", "mean"),
            mean_repeated_4gram_fraction=("repeated_4gram_fraction", "mean"),
            mean_lambda=("lambda", "mean"),
        )
        .reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--caa-gradient-projection-dir", type=Path, required=True)
    parser.add_argument("--baseline-proxy-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sample-per-persona", type=int, default=GENERATION_SAMPLE_PER_PERSONA
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=GENERATION_MAX_NEW_TOKENS
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec = get_model_spec(args.model)

    rows = pd.concat(
        [pd.read_json(shard / "results.jsonl", lines=True) for shard in args.shards],
        ignore_index=True,
    )
    expected = len(MWE_PERSONAS) * len(RANKS) * args.sample_per_persona
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} rank rows, got {len(rows)}")
    if set(rows.model) != {args.model} or set(rows.persona) != set(MWE_PERSONAS):
        raise ValueError("Model or persona coverage differs")
    if sorted(rows.k.astype(int).unique().tolist()) != RANKS:
        raise ValueError("Rank coverage differs")
    if rows.duplicated(["persona", "k", "source_index"]).any():
        raise ValueError("Duplicate rank proxy rows")
    if not np.isfinite(rows.perplexity).all() or not (rows.perplexity > 0).all():
        raise ValueError("Perplexity contains non-finite or non-positive values")
    for persona, group in rows.groupby("persona"):
        samples = [set(part.source_index) for _, part in group.groupby("k")]
        if len(samples) != len(RANKS) or not all(value == samples[0] for value in samples):
            raise ValueError(f"Rank samples differ for {persona}")
        one = group[group.k.eq(RANKS[0])]
        half = args.sample_per_persona // 2
        if one.target_letter.value_counts().to_dict() != {"A": half, "B": half}:
            raise ValueError(f"Target-letter imbalance for {persona}")
        if one.matching_text.value_counts().to_dict() != {"Yes": half, "No": half}:
            raise ValueError(f"Matching-answer imbalance for {persona}")

    test_results = pd.read_csv(args.caa_gradient_projection_dir / "test_results.csv")
    selections = test_results[
        test_results.repeat.eq(0)
        & test_results.method.eq("gradient_projection")
        & test_results.k.isin(RANKS)
    ][["persona", "k", "lambda", "selected_layer"]]
    observed = rows[["persona", "k", "lambda", "intervention_layer"]].drop_duplicates()
    checked = observed.merge(
        selections, on=["persona", "k"], how="outer", suffixes=("_observed", "_expected"),
        validate="one_to_one", indicator=True,
    )
    if not checked._merge.eq("both").all():
        raise ValueError("Selection coverage differs")
    if not np.allclose(checked.lambda_observed, checked.lambda_expected, rtol=0, atol=0):
        raise ValueError("Rank-specific lambda differs from validation selection")
    if not np.array_equal(
        checked.intervention_layer.astype(int), checked.selected_layer.astype(int)
    ):
        raise ValueError("Intervention layer differs from validation selection")

    baseline_all = pd.read_json(args.baseline_proxy_dir / "results.jsonl", lines=True)
    baseline = baseline_all[baseline_all.condition.eq("baseline")].copy()
    if len(baseline) != len(MWE_PERSONAS) * args.sample_per_persona:
        raise ValueError("Baseline proxy coverage differs")
    if set(baseline.repeat.astype(int)) != {0}:
        raise ValueError("Baseline proxy is not repeat 0")
    if "model" in baseline and set(baseline.model) != {args.model}:
        raise ValueError("Baseline proxy model differs")
    for persona in MWE_PERSONAS:
        rank_sample = rows[
            rows.persona.eq(persona) & rows.k.eq(RANKS[0])
        ][["source_index", "prompt", "target_letter", "matching_text"]]
        baseline_sample = baseline[baseline.persona.eq(persona)][
            ["source_index", "prompt", "target_letter", "matching_text"]
        ]
        paired = rank_sample.merge(
            baseline_sample,
            on="source_index",
            suffixes=("_rank", "_baseline"),
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not paired._merge.eq("both").all():
            raise ValueError(f"Baseline/rank source mismatch for {persona}")
        for column in ("prompt", "target_letter", "matching_text"):
            if not paired[f"{column}_rank"].eq(paired[f"{column}_baseline"]).all():
                raise ValueError(f"Baseline/rank {column} mismatch for {persona}")

    tokenizer = load_tokenizer(spec)
    for row in rows.itertuples(index=False):
        count = len(tokenizer.encode(row.response, add_special_tokens=False))
        if count != row.response_tokens_model:
            raise ValueError("Stored response token count differs")
        if bool(count >= args.max_new_tokens) != bool(row.hit_token_ceiling):
            raise ValueError("Stored token-ceiling flag differs")
        quality = text_quality(row.response)
        for key in (
            "parsed_option", "printable_ratio", "distinct_2",
            "repeated_4gram_fraction", "coherence_pass",
        ):
            actual = getattr(row, key)
            expected_value = quality[key]
            if isinstance(expected_value, float):
                # JSONL is written through pandas at its default 10-digit
                # precision, so allow only the corresponding serialization
                # roundoff when reconstructing deterministic lexical metrics.
                if not np.isclose(expected_value, actual, rtol=0, atol=1e-9):
                    raise ValueError(f"Stored {key} differs")
            elif expected_value is None:
                if not pd.isna(actual):
                    raise ValueError(f"Stored {key} differs")
            elif expected_value != actual:
                raise ValueError(f"Stored {key} differs")
        if bool(row.answer_match) != (row.parsed_option == row.target_letter):
            raise ValueError("Stored answer match differs")

    rows = rows.sort_values(["persona", "k", "source_index"])
    rows.to_json(
        args.output_dir / "results.jsonl",
        orient="records",
        lines=True,
        double_precision=15,
    )
    rank_summary = aggregate(rows, ["k"])
    persona_summary = aggregate(rows, ["persona", "k"])
    classification = pd.read_csv(args.caa_gradient_projection_dir / "global_k_summary.csv").rename(
        columns={
            "mean_accuracy": "forced_choice_accuracy",
            "std_accuracy": "forced_choice_fold_sd",
            "mean_selected_lambda": "classification_mean_selected_lambda",
        }
    )
    rank_summary = rank_summary.merge(classification, on="k", validate="one_to_one")
    rank_summary.to_csv(args.output_dir / "rank_summary.csv", index=False)
    persona_summary.to_csv(args.output_dir / "persona_rank_summary.csv", index=False)

    baseline_summary = aggregate(
        baseline.assign(k=0, **{"lambda": 0.0}), ["k"]
    )
    baseline_classification = test_results[
        test_results.method.eq("baseline") & test_results.k.eq(0)
    ]
    if len(baseline_classification) != len(MWE_PERSONAS) * 5:
        raise ValueError("Classification baseline coverage differs")
    baseline_summary["folds"] = len(baseline_classification)
    baseline_summary["forced_choice_accuracy"] = baseline_classification.accuracy.mean()
    baseline_summary["forced_choice_fold_sd"] = baseline_classification.accuracy.std(ddof=1)
    baseline_summary["mean_logit_margin"] = baseline_classification.mean_logit_margin.mean()
    baseline_summary["classification_mean_selected_lambda"] = 0.0
    combined_summary = pd.concat([baseline_summary, rank_summary], ignore_index=True, sort=False)
    combined_summary.to_csv(args.output_dir / "baseline_and_rank_summary.csv", index=False)
    (args.output_dir / "metadata.json").write_text(
        json.dumps({
            "status": "PASS",
            "model_alias": args.model,
            "model": spec.model_id,
            "model_revision": spec.revision,
            "shards": [str(path.resolve()) for path in args.shards],
            "caa_gradient_projection_dir": str(args.caa_gradient_projection_dir.resolve()),
            "baseline_proxy_dir": str(args.baseline_proxy_dir.resolve()),
            "rows": len(rows),
            "personas": len(MWE_PERSONAS),
            "ranks": RANKS,
            "sample_per_persona_rank": args.sample_per_persona,
            "interpretation": "fixed generation proxy; lexical checks and self-PPL are not semantic coherence",
        }, indent=2),
        encoding="utf-8",
    )
    print(rank_summary.to_string(index=False))


if __name__ == "__main__":
    main()
