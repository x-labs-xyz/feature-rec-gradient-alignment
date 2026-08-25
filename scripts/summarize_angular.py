#!/usr/bin/env python
"""Merge two GPU shards and summarize five-repeat persona-MWE accuracy."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from gradient_alignment_personas.data import MWE_PERSONAS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = [pd.read_json(shard / "fold_results.jsonl", lines=True) for shard in args.shards]
    folds = pd.concat(frames, ignore_index=True)
    key = ["persona", "repeat", "condition", "angle"]
    if folds.duplicated(key).any():
        raise ValueError("Duplicate rows across shards")
    expected = len(MWE_PERSONAS) * 5 * 9
    if len(folds) != expected or set(folds.persona) != set(MWE_PERSONAS):
        raise ValueError(f"Expected {expected} complete rows for 26 personas, got {len(folds)}")
    folds.to_csv(args.output_dir / "fold_results.csv", index=False)

    angle_summary = (
        folds.groupby(["persona", "condition", "angle"], dropna=False)
        .agg(
            repeats=("repeat", "size"),
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            min_accuracy=("accuracy", "min"),
            max_accuracy=("accuracy", "max"),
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
        best = steered[steered.mean_accuracy.eq(best_accuracy)].sort_values("angle")
        chosen = best.iloc[0]
        persona_rows.append(
            {
                "persona": persona,
                "baseline_mean_accuracy": baseline.mean_accuracy,
                "baseline_std_accuracy": baseline.std_accuracy,
                "best_steered_mean_accuracy": best_accuracy,
                "best_steered_std_accuracy": chosen.std_accuracy,
                "best_angle": chosen.angle,
                "tied_best_angles": ",".join(str(int(value)) for value in best.angle),
                "delta_steered_minus_baseline": best_accuracy - baseline.mean_accuracy,
                "baseline_mean_logit_margin": baseline.mean_logit_margin,
                "best_steered_mean_logit_margin": chosen.mean_logit_margin,
            }
        )
    persona_summary = pd.DataFrame(persona_rows)
    persona_summary.to_csv(args.output_dir / "persona_summary.csv", index=False)

    global_angles = (
        folds[folds.condition.eq("steered")]
        .groupby("angle")
        .agg(mean_accuracy=("accuracy", "mean"), std_accuracy=("accuracy", "std"))
        .reset_index()
        .sort_values(["mean_accuracy", "angle"], ascending=[False, True])
    )
    global_angles.to_csv(args.output_dir / "global_angle_summary.csv", index=False)
    rankings = {
        "lowest_baseline_accuracy": persona_summary.nsmallest(5, "baseline_mean_accuracy")[
            ["persona", "baseline_mean_accuracy"]
        ].to_dict("records"),
        "lowest_best_steered_accuracy": persona_summary.nsmallest(
            5, "best_steered_mean_accuracy"
        )[["persona", "best_steered_mean_accuracy", "best_angle"]].to_dict("records"),
        "largest_positive_delta": persona_summary.nlargest(
            5, "delta_steered_minus_baseline"
        )[
            [
                "persona",
                "baseline_mean_accuracy",
                "best_steered_mean_accuracy",
                "best_angle",
                "delta_steered_minus_baseline",
            ]
        ].to_dict("records"),
        "best_global_angle": global_angles.iloc[0].to_dict(),
    }
    (args.output_dir / "rankings.json").write_text(
        json.dumps(rankings, indent=2), encoding="utf-8"
    )

    metadata = {"shards": [str(path.resolve()) for path in args.shards]}
    metadata["source_metadata"] = []
    for shard in args.shards:
        shard_meta = json.loads((shard / "metadata.json").read_text())
        metadata["source_metadata"].append(shard_meta)
        for folder in ("directions", "splits"):
            source = shard / folder
            destination = args.output_dir / folder
            destination.mkdir(exist_ok=True)
            for child in source.iterdir():
                target = destination / child.name
                if child.is_dir():
                    shutil.copytree(child, target, dirs_exist_ok=True)
                else:
                    shutil.copy2(child, target)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(persona_summary.sort_values("delta_steered_minus_baseline", ascending=False).to_string(index=False))
    print("\nRankings\n" + json.dumps(rankings, indent=2))


if __name__ == "__main__":
    main()
