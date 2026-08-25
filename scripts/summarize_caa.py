#!/usr/bin/env python
"""Merge CAA shards and compare them with the angular-steering results."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from gradient_alignment_personas.data import MWE_PERSONAS
from gradient_alignment_personas.models import get_model_spec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--angular-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    names = ("layer_validation", "lambda_validation", "test_results")
    merged: dict[str, pd.DataFrame] = {}
    for name in names:
        frames = [pd.read_json(shard / f"{name}.jsonl", lines=True) for shard in args.shards]
        merged[name] = pd.concat(frames, ignore_index=True)
        merged[name].to_csv(args.output_dir / f"{name}.csv", index=False)

    layers = merged["layer_validation"]
    lambda_validation = merged["lambda_validation"]
    test = merged["test_results"]
    model_spec = get_model_spec(args.model)
    expected = {
        "layer_validation": len(MWE_PERSONAS) * 5 * model_spec.expected_layers,
        "lambda_validation": len(MWE_PERSONAS) * 5 * 6,
        "test_results": len(MWE_PERSONAS) * 5 * 6,
    }
    for name, frame in merged.items():
        if len(frame) != expected[name] or set(frame.persona) != set(MWE_PERSONAS):
            raise ValueError(f"Incomplete {name}: {len(frame)} rows")
    if layers.duplicated(["persona", "repeat", "layer"]).any():
        raise ValueError("Duplicate layer-validation rows")
    if lambda_validation.duplicated(["persona", "repeat", "layer", "lambda"]).any():
        raise ValueError("Duplicate lambda-validation rows")
    if test.duplicated(["persona", "repeat", "lambda"]).any():
        raise ValueError("Duplicate test rows")

    lambda_summary = (
        test.groupby(["persona", "lambda"])
        .agg(
            repeats=("repeat", "size"),
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_logit_margin=("mean_logit_margin", "mean"),
        )
        .reset_index()
    )
    lambda_summary.to_csv(args.output_dir / "lambda_summary.csv", index=False)

    angular = pd.read_csv(args.angular_dir / "persona_summary.csv")
    angular = angular.set_index("persona")
    persona_rows = []
    tuned_fold_rows = []
    for persona in MWE_PERSONAS:
        rows = lambda_summary[lambda_summary.persona.eq(persona)]
        baseline = rows[rows["lambda"].eq(0)].iloc[0]
        active = rows[rows["lambda"].gt(0)]
        best_accuracy = active.mean_accuracy.max()
        best = active[active.mean_accuracy.eq(best_accuracy)].sort_values("lambda")
        chosen = best.iloc[0]

        persona_test = test[test.persona.eq(persona)]
        tuned = persona_test[
            np.isclose(persona_test["lambda"], persona_test.validation_selected_lambda)
        ].copy()
        if len(tuned) != 5:
            raise ValueError(f"Validation-selected test rows incomplete for {persona}")
        tuned_fold_rows.append(tuned)
        tuned_mean = tuned.accuracy.mean()
        angular_row = angular.loc[persona]
        if not np.isclose(baseline.mean_accuracy, angular_row.baseline_mean_accuracy):
            raise ValueError(f"Baseline mismatch with angular run for {persona}")
        persona_rows.append(
            {
                "persona": persona,
                "baseline_mean_accuracy": baseline.mean_accuracy,
                "baseline_std_accuracy": baseline.std_accuracy,
                "caa_best_mean_accuracy": best_accuracy,
                "caa_best_std_accuracy": chosen.std_accuracy,
                "caa_best_lambda": chosen["lambda"],
                "caa_tied_best_lambdas": ",".join(str(int(x)) for x in best["lambda"]),
                "caa_posthoc_delta": best_accuracy - baseline.mean_accuracy,
                "caa_validation_tuned_mean_accuracy": tuned_mean,
                "caa_validation_tuned_std_accuracy": tuned.accuracy.std(),
                "caa_validation_tuned_delta": tuned_mean - baseline.mean_accuracy,
                "angular_best_mean_accuracy": angular_row.best_steered_mean_accuracy,
                "angular_best_angle": angular_row.best_angle,
                "angular_posthoc_delta": angular_row.delta_steered_minus_baseline,
                "caa_minus_angular_best": best_accuracy
                - angular_row.best_steered_mean_accuracy,
                "winner_posthoc": (
                    "caa"
                    if best_accuracy > angular_row.best_steered_mean_accuracy
                    else "angular"
                    if best_accuracy < angular_row.best_steered_mean_accuracy
                    else "tie"
                ),
            }
        )
    summary = pd.DataFrame(persona_rows)
    summary.to_csv(args.output_dir / "persona_comparison.csv", index=False)
    pd.concat(tuned_fold_rows, ignore_index=True).to_csv(
        args.output_dir / "validation_tuned_test_rows.csv", index=False
    )

    global_lambdas = (
        test.groupby("lambda")
        .agg(mean_accuracy=("accuracy", "mean"), std_accuracy=("accuracy", "std"))
        .reset_index()
        .sort_values("lambda")
    )
    global_lambdas.to_csv(args.output_dir / "global_lambda_summary.csv", index=False)
    active_global = global_lambdas[global_lambdas["lambda"].gt(0)]
    best_global = active_global.sort_values(
        ["mean_accuracy", "lambda"], ascending=[False, True]
    ).iloc[0]
    baseline_global = global_lambdas[global_lambdas["lambda"].eq(0)].iloc[0]
    rankings = {
        "largest_caa_posthoc_delta": summary.nlargest(5, "caa_posthoc_delta")[
            [
                "persona",
                "baseline_mean_accuracy",
                "caa_best_mean_accuracy",
                "caa_best_lambda",
                "caa_posthoc_delta",
            ]
        ].to_dict("records"),
        "largest_caa_advantage_over_angular": summary.nlargest(
            5, "caa_minus_angular_best"
        )[
            [
                "persona",
                "caa_best_mean_accuracy",
                "angular_best_mean_accuracy",
                "caa_minus_angular_best",
            ]
        ].to_dict("records"),
        "posthoc_winner_counts": summary.winner_posthoc.value_counts().to_dict(),
        "best_global_active_lambda": {
            "lambda": float(best_global["lambda"]),
            "mean_accuracy": float(best_global.mean_accuracy),
            "delta_from_baseline": float(best_global.mean_accuracy - baseline_global.mean_accuracy),
        },
        "macro_means_across_personas": {
            "baseline": float(summary.baseline_mean_accuracy.mean()),
            "caa_posthoc_best": float(summary.caa_best_mean_accuracy.mean()),
            "caa_validation_tuned": float(
                summary.caa_validation_tuned_mean_accuracy.mean()
            ),
            "angular_posthoc_best": float(summary.angular_best_mean_accuracy.mean()),
            "caa_posthoc_minus_angular_posthoc": float(
                summary.caa_minus_angular_best.mean()
            ),
        },
    }
    (args.output_dir / "rankings.json").write_text(
        json.dumps(rankings, indent=2), encoding="utf-8"
    )

    metadata = {
        "shards": [str(path.resolve()) for path in args.shards],
        "angular_dir": str(args.angular_dir.resolve()),
        "source_metadata": [],
    }
    for shard in args.shards:
        shard_meta = json.loads((shard / "metadata.json").read_text(encoding="utf-8"))
        metadata["source_metadata"].append(shard_meta)
        for folder in ("directions", "splits"):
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
    print(summary.sort_values("caa_minus_angular_best", ascending=False).to_string(index=False))
    print("\n" + json.dumps(rankings, indent=2))


if __name__ == "__main__":
    main()
