#!/usr/bin/env python
"""Merge CAA gradient-projection shards and compare with CAA/angular steering."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from gradient_alignment_personas.data import MWE_PERSONAS
from gradient_alignment_personas.models import get_model_spec


KS = [1, 4, 16, 64, 256, 399]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--caa-dir", type=Path, required=True)
    parser.add_argument("--angular-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_spec = get_model_spec(args.model)
    expected = {
        "layer_validation": 26 * 5 * model_spec.expected_layers,
        "hyper_validation": 26 * 5 * 7 * 6,
        "test_results": 26 * 5 * 8,
        "projection_stats": 26 * 5 * len(KS),
    }
    merged: dict[str, pd.DataFrame] = {}
    for name, count in expected.items():
        frames = [pd.read_json(shard / f"{name}.jsonl", lines=True) for shard in args.shards]
        frame = pd.concat(frames, ignore_index=True)
        if len(frame) != count or set(frame.persona) != set(MWE_PERSONAS):
            raise ValueError(f"Incomplete {name}: expected {count}, got {len(frame)}")
        frame.to_csv(args.output_dir / f"{name}.csv", index=False)
        merged[name] = frame

    layers = merged["layer_validation"]
    hyper = merged["hyper_validation"]
    test = merged["test_results"]
    stats = merged["projection_stats"]
    if layers.duplicated(["persona", "repeat", "layer"]).any():
        raise ValueError("Duplicate layer rows")
    if hyper.duplicated(["persona", "repeat", "method", "k", "lambda"]).any():
        raise ValueError("Duplicate hyperparameter rows")
    if test.duplicated(["persona", "repeat", "method", "k"]).any():
        raise ValueError("Duplicate test rows")
    if stats.duplicated(["persona", "repeat", "k"]).any():
        raise ValueError("Duplicate projection-stat rows")

    projected = test[test.method.eq("gradient_projection")].copy()
    selected = projected[projected.is_validation_selected_k.astype(bool)].copy()
    raw = test[test.method.eq("raw_gradient")].copy()
    baseline = test[test.method.eq("baseline")].copy()
    if not (len(selected) == len(raw) == len(baseline) == 26 * 5):
        raise ValueError("Expected one baseline/raw/selected-projected row per fold")

    caa_test = pd.read_csv(args.caa_dir / "test_results.csv")
    caa_selected = caa_test[
        caa_test["lambda"].eq(caa_test.validation_selected_lambda)
    ].copy()
    if len(caa_selected) != 26 * 5:
        raise ValueError("Expected one validation-selected CAA row per fold")
    fold_comparison = (
        baseline[["persona", "repeat", "accuracy", "mean_logit_margin"]]
        .rename(columns={
            "accuracy": "baseline_accuracy",
            "mean_logit_margin": "baseline_mean_logit_margin",
        })
        .merge(
            selected[["persona", "repeat", "accuracy", "mean_logit_margin", "k", "lambda"]]
            .rename(columns={
                "accuracy": "gradient_projection_selected_accuracy",
                "mean_logit_margin": "gradient_projection_selected_mean_logit_margin",
                "k": "gradient_projection_selected_k",
                "lambda": "gradient_projection_selected_lambda",
            }),
            on=["persona", "repeat"], validate="one_to_one",
        )
        .merge(
            raw[["persona", "repeat", "accuracy", "mean_logit_margin", "lambda"]]
            .rename(columns={
                "accuracy": "raw_gradient_accuracy",
                "mean_logit_margin": "raw_gradient_mean_logit_margin",
                "lambda": "raw_gradient_lambda",
            }),
            on=["persona", "repeat"], validate="one_to_one",
        )
        .merge(
            caa_selected[[
                "persona", "repeat", "accuracy", "mean_logit_margin", "lambda",
                "selected_layer",
            ]].rename(columns={
                "accuracy": "caa_selected_accuracy",
                "mean_logit_margin": "caa_selected_mean_logit_margin",
                "lambda": "caa_selected_lambda",
                "selected_layer": "caa_selected_layer",
            }),
            on=["persona", "repeat"], validate="one_to_one",
        )
    )
    fold_comparison["gradient_minus_baseline"] = (
        fold_comparison.gradient_projection_selected_accuracy - fold_comparison.baseline_accuracy
    )
    fold_comparison["gradient_projection_minus_caa"] = (
        fold_comparison.gradient_projection_selected_accuracy
        - fold_comparison.caa_selected_accuracy
    )
    fold_comparison["raw_minus_projected"] = (
        fold_comparison.raw_gradient_accuracy
        - fold_comparison.gradient_projection_selected_accuracy
    )
    fold_comparison.to_csv(args.output_dir / "fold_comparison.csv", index=False)

    k_summary = (
        projected.groupby(["persona", "k"])
        .agg(
            repeats=("repeat", "size"),
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_logit_margin=("mean_logit_margin", "mean"),
            mean_selected_lambda=("lambda", "mean"),
        )
        .reset_index()
    )
    k_summary.to_csv(args.output_dir / "k_summary.csv", index=False)
    global_k = (
        projected.groupby("k")
        .agg(
            folds=("repeat", "size"),
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_logit_margin=("mean_logit_margin", "mean"),
            mean_selected_lambda=("lambda", "mean"),
        )
        .reset_index()
    )
    global_k.to_csv(args.output_dir / "global_k_summary.csv", index=False)
    projection_summary = (
        stats.groupby("k")
        .agg(
            folds=("repeat", "size"),
            mean_retained_gradient_fraction=("retained_gradient_fraction", "mean"),
            median_retained_gradient_fraction=("retained_gradient_fraction", "median"),
            mean_explained_variance_fraction=("explained_variance_fraction", "mean"),
            median_explained_variance_fraction=("explained_variance_fraction", "median"),
            max_activation_mean_relative_error=("activation_mean_relative_error", "max"),
        )
        .reset_index()
    )
    projection_summary.to_csv(args.output_dir / "projection_summary.csv", index=False)

    caa = pd.read_csv(args.caa_dir / "persona_comparison.csv").set_index("persona")
    angular = pd.read_csv(args.angular_dir / "persona_summary.csv").set_index("persona")
    rows = []
    for persona in MWE_PERSONAS:
        base_rows = baseline[baseline.persona.eq(persona)]
        raw_rows = raw[raw.persona.eq(persona)]
        selected_rows = selected[selected.persona.eq(persona)]
        persona_k = k_summary[k_summary.persona.eq(persona)]
        best_accuracy = persona_k.mean_accuracy.max()
        posthoc_best = persona_k[persona_k.mean_accuracy.eq(best_accuracy)].sort_values("k").iloc[0]
        base_mean = base_rows.accuracy.mean()
        if not np.isclose(base_mean, caa.loc[persona, "baseline_mean_accuracy"]):
            raise ValueError(f"Baseline mismatch for {persona}")
        rows.append(
            {
                "persona": persona,
                "baseline_mean_accuracy": base_mean,
                "baseline_std_accuracy": base_rows.accuracy.std(),
                "gradient_projection_selected_mean_accuracy": selected_rows.accuracy.mean(),
                "gradient_projection_selected_std_accuracy": selected_rows.accuracy.std(),
                "gradient_projection_selected_delta": selected_rows.accuracy.mean() - base_mean,
                "gradient_projection_posthoc_best_k": int(posthoc_best.k),
                "gradient_projection_posthoc_best_mean_accuracy": posthoc_best.mean_accuracy,
                "gradient_projection_posthoc_best_delta": posthoc_best.mean_accuracy - base_mean,
                "raw_gradient_mean_accuracy": raw_rows.accuracy.mean(),
                "raw_gradient_std_accuracy": raw_rows.accuracy.std(),
                "raw_gradient_delta": raw_rows.accuracy.mean() - base_mean,
                "caa_validation_tuned_mean_accuracy": caa.loc[
                    persona, "caa_validation_tuned_mean_accuracy"
                ],
                "angular_posthoc_best_mean_accuracy": angular.loc[
                    persona, "best_steered_mean_accuracy"
                ],
                "gradient_projection_selected_minus_caa": selected_rows.accuracy.mean()
                - caa.loc[persona, "caa_validation_tuned_mean_accuracy"],
                "gradient_projection_selected_minus_angular": selected_rows.accuracy.mean()
                - angular.loc[persona, "best_steered_mean_accuracy"],
            }
        )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(args.output_dir / "persona_comparison.csv", index=False)
    selected.to_csv(args.output_dir / "validation_selected_test_rows.csv", index=False)

    selection_counts = (
        selected.groupby(["k", "lambda"]).size().rename("folds").reset_index()
    )
    selection_counts.to_csv(args.output_dir / "selection_counts.csv", index=False)
    layer_counts = (
        test[["persona", "repeat", "selected_layer"]]
        .drop_duplicates()
        .selected_layer.value_counts()
        .sort_index()
        .rename_axis("layer")
        .rename("folds")
        .reset_index()
    )
    layer_counts.to_csv(args.output_dir / "layer_counts.csv", index=False)

    macro = {
        "baseline": float(comparison.baseline_mean_accuracy.mean()),
        "gradient_validation_selected": float(
            comparison.gradient_projection_selected_mean_accuracy.mean()
        ),
        "gradient_projection_posthoc_best_k": float(
            comparison.gradient_projection_posthoc_best_mean_accuracy.mean()
        ),
        "raw_gradient_validation_selected": float(
            comparison.raw_gradient_mean_accuracy.mean()
        ),
        "caa_validation_selected": float(
            comparison.caa_validation_tuned_mean_accuracy.mean()
        ),
        "angular_posthoc_best": float(
            comparison.angular_posthoc_best_mean_accuracy.mean()
        ),
    }
    rankings = {
        "macro_means": macro,
        "gradient_minus_baseline": macro["gradient_validation_selected"] - macro["baseline"],
        "gradient_projection_minus_caa": macro["gradient_validation_selected"]
        - macro["caa_validation_selected"],
        "gradient_projection_minus_angular": macro["gradient_validation_selected"]
        - macro["angular_posthoc_best"],
        "persona_wins_vs_caa": {
            "gradient_projection": int((comparison.gradient_projection_selected_minus_caa > 0).sum()),
            "tie": int((comparison.gradient_projection_selected_minus_caa == 0).sum()),
            "caa": int((comparison.gradient_projection_selected_minus_caa < 0).sum()),
        },
        "fold_wins_vs_caa": {
            "gradient": int((fold_comparison.gradient_projection_minus_caa > 0).sum()),
            "tie": int((fold_comparison.gradient_projection_minus_caa == 0).sum()),
            "caa": int((fold_comparison.gradient_projection_minus_caa < 0).sum()),
        },
        "largest_gradient_gains": comparison.nlargest(5, "gradient_projection_selected_delta")[[
            "persona", "baseline_mean_accuracy", "gradient_projection_selected_mean_accuracy",
            "gradient_projection_selected_delta",
        ]].to_dict("records"),
        "largest_advantage_over_caa": comparison.nlargest(
            5, "gradient_projection_selected_minus_caa"
        )[[
            "persona", "gradient_projection_selected_mean_accuracy",
            "caa_validation_tuned_mean_accuracy", "gradient_projection_selected_minus_caa",
        ]].to_dict("records"),
    }
    (args.output_dir / "rankings.json").write_text(
        json.dumps(rankings, indent=2), encoding="utf-8"
    )

    metadata = {
        "shards": [str(path.resolve()) for path in args.shards],
        "caa_dir": str(args.caa_dir.resolve()),
        "angular_dir": str(args.angular_dir.resolve()),
        "source_metadata": [],
    }
    for shard in args.shards:
        metadata["source_metadata"].append(
            json.loads((shard / "metadata.json").read_text(encoding="utf-8"))
        )
        for folder in ("gradients", "directions", "splits"):
            destination = args.output_dir / folder
            destination.mkdir(exist_ok=True)
            for child in (shard / folder).iterdir():
                target = destination / child.name
                if child.is_dir():
                    shutil.copytree(child, target, dirs_exist_ok=True)
                else:
                    shutil.copy2(child, target)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(comparison.to_string(index=False))
    print("\n" + json.dumps(rankings, indent=2))


if __name__ == "__main__":
    main()
