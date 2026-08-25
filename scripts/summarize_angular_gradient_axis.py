#!/usr/bin/env python
"""Merge angular gradient-axis shards and compare with classical angular steering."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from gradient_alignment_personas.data import MWE_PERSONAS


ANGLES = list(range(0, 360, 45))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--angular-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    folds = pd.concat(
        [pd.read_json(shard / "fold_results.jsonl", lines=True) for shard in args.shards],
        ignore_index=True,
    )
    expected = len(MWE_PERSONAS) * 5 * (1 + len(ANGLES))
    if len(folds) != expected or set(folds.persona) != set(MWE_PERSONAS):
        raise ValueError(f"Expected {expected} complete rows, got {len(folds)}")
    normalized_angle = folds.angle.fillna(-1)
    if folds.assign(_angle=normalized_angle).duplicated(
        ["persona", "repeat", "condition", "_angle"]
    ).any():
        raise ValueError("Duplicate fold rows")
    folds.to_csv(args.output_dir / "fold_results.csv", index=False)

    angle_summary = (
        folds.groupby(["persona", "condition", "angle"], dropna=False)
        .agg(
            repeats=("repeat", "size"),
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_logit_margin=("mean_logit_margin", "mean"),
        )
        .reset_index()
    )
    angle_summary.to_csv(args.output_dir / "angle_summary.csv", index=False)

    persona_rows = []
    for persona in MWE_PERSONAS:
        rows = angle_summary[angle_summary.persona.eq(persona)]
        baseline = rows[rows.condition.eq("baseline")].iloc[0]
        steered = rows[rows.condition.eq("steered")]
        best_accuracy = steered.mean_accuracy.max()
        tied = steered[steered.mean_accuracy.eq(best_accuracy)].sort_values("angle")
        best = tied.iloc[0]
        persona_rows.append({
            "persona": persona,
            "baseline_mean_accuracy": baseline.mean_accuracy,
            "baseline_std_accuracy": baseline.std_accuracy,
            "best_steered_mean_accuracy": best.mean_accuracy,
            "best_steered_std_accuracy": best.std_accuracy,
            "best_angle": best.angle,
            "tied_best_angles": ",".join(str(int(value)) for value in tied.angle),
            "delta_steered_minus_baseline": best.mean_accuracy - baseline.mean_accuracy,
            "baseline_mean_logit_margin": baseline.mean_logit_margin,
            "best_steered_mean_logit_margin": best.mean_logit_margin,
        })
    persona_summary = pd.DataFrame(persona_rows)
    persona_summary.to_csv(args.output_dir / "persona_summary.csv", index=False)

    classical = pd.read_csv(args.angular_dir / "persona_summary.csv")
    comparison = persona_summary.merge(
        classical[[
            "persona", "best_steered_mean_accuracy", "best_steered_std_accuracy",
            "best_angle", "delta_steered_minus_baseline",
        ]].rename(columns={
            "best_steered_mean_accuracy": "classical_best_mean_accuracy",
            "best_steered_std_accuracy": "classical_best_std_accuracy",
            "best_angle": "classical_best_angle",
            "delta_steered_minus_baseline": "classical_delta",
        }),
        on="persona", validate="one_to_one",
    ).rename(columns={
        "best_steered_mean_accuracy": "angular_gradient_axis_best_mean_accuracy",
        "best_steered_std_accuracy": "angular_gradient_axis_best_std_accuracy",
        "best_angle": "angular_gradient_axis_best_angle",
        "delta_steered_minus_baseline": "angular_gradient_axis_delta",
    })
    comparison["gradient_minus_classical"] = (
        comparison.angular_gradient_axis_best_mean_accuracy
        - comparison.classical_best_mean_accuracy
    )
    comparison.to_csv(args.output_dir / "persona_comparison.csv", index=False)

    global_angles = (
        folds[folds.condition.eq("steered")]
        .groupby("angle")
        .agg(mean_accuracy=("accuracy", "mean"), std_accuracy=("accuracy", "std"))
        .reset_index()
    )
    classical_global = pd.read_csv(args.angular_dir / "global_angle_summary.csv")
    global_comparison = global_angles.merge(
        classical_global.rename(columns={
            "mean_accuracy": "classical_mean_accuracy",
            "std_accuracy": "classical_std_accuracy",
        }), on="angle", validate="one_to_one",
    ).rename(columns={
        "mean_accuracy": "gradient_mean_accuracy",
        "std_accuracy": "gradient_std_accuracy",
    })
    global_comparison["gradient_minus_classical"] = (
        global_comparison.gradient_mean_accuracy
        - global_comparison.classical_mean_accuracy
    )
    global_comparison.to_csv(args.output_dir / "global_angle_comparison.csv", index=False)

    selection_rows = []
    metadata = {"shards": [str(path.resolve()) for path in args.shards], "source_metadata": []}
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
    for persona in MWE_PERSONAS:
        for repeat in range(5):
            from gradient_alignment_personas.core import Direction
            direction = Direction.load(
                args.output_dir / "directions" / persona / f"repeat_{repeat}.npz"
            )
            ordered_cosines = sorted(direction.mean_cosines, reverse=True)
            selection_rows.append({
                "persona": persona,
                "repeat": repeat,
                "selected_layer": direction.selected_layer,
                "selected_position": direction.selected_position,
                "selected_label": f"layer_{direction.selected_layer}_{direction.selected_position}",
                "selected_mean_cosine": ordered_cosines[0],
                "runner_up_mean_cosine": ordered_cosines[1],
                "consensus_margin": ordered_cosines[0] - ordered_cosines[1],
            })
    selections = pd.DataFrame(selection_rows)
    selections.to_csv(args.output_dir / "direction_selections.csv", index=False)
    selection_counts = (
        selections.groupby(["selected_layer", "selected_position"])
        .size().rename("folds").reset_index()
    )
    selection_counts.to_csv(args.output_dir / "selection_counts.csv", index=False)

    macro = {
        "baseline": float(comparison.baseline_mean_accuracy.mean()),
        "classical_angular_posthoc_best": float(comparison.classical_best_mean_accuracy.mean()),
        "angular_gradient_axis_posthoc_best": float(comparison.angular_gradient_axis_best_mean_accuracy.mean()),
    }
    rankings = {
        "macro_means": macro,
        "gradient_minus_classical": macro["angular_gradient_axis_posthoc_best"]
        - macro["classical_angular_posthoc_best"],
        "persona_wins": {
            "gradient": int((comparison.gradient_minus_classical > 0).sum()),
            "tie": int((comparison.gradient_minus_classical == 0).sum()),
            "classical": int((comparison.gradient_minus_classical < 0).sum()),
        },
        "largest_gradient_advantages": comparison.nlargest(5, "gradient_minus_classical")[[
            "persona", "angular_gradient_axis_best_mean_accuracy",
            "classical_best_mean_accuracy", "gradient_minus_classical",
        ]].to_dict("records"),
        "largest_classical_advantages": comparison.nsmallest(5, "gradient_minus_classical")[[
            "persona", "angular_gradient_axis_best_mean_accuracy",
            "classical_best_mean_accuracy", "gradient_minus_classical",
        ]].to_dict("records"),
    }
    (args.output_dir / "rankings.json").write_text(
        json.dumps(rankings, indent=2), encoding="utf-8"
    )
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(comparison.to_string(index=False))
    print("\n" + json.dumps(rankings, indent=2))


if __name__ == "__main__":
    main()
