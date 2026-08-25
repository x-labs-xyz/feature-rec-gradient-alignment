#!/usr/bin/env python
"""Create a compact cross-model report for held-out per-example gradients."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


CONTROLS = ["none", "layer", "dataset"]
RELATIONSHIPS = [
    "steerability vs mean per-example cosine",
    "SNR vs mean per-example cosine",
    "mean mu-alignment vs mean per-example cosine",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact",
        action="append",
        required=True,
        metavar="MODEL=PATH",
        help="Model display label and merged per-example-gradient artifact.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def parse_artifact(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"Expected MODEL=PATH, got {value!r}")
    model, raw_path = value.split("=", 1)
    return model, Path(raw_path)


def coefficient(value: float, p_value: float) -> str:
    marker = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
    return f"{value:+.3f}{marker}"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    primary_frames = []
    comparison_frames = []
    rank_frames = []
    for value in args.artifact:
        model, root = parse_artifact(value)
        primary = pd.read_csv(root / "primary_correlations_k399.csv")
        primary.insert(0, "model", model)
        primary_frames.append(primary)

        comparison = pd.read_csv(root / "comparison_to_train_mean_gradient.csv")
        comparison.insert(0, "model", model)
        comparison_frames.append(comparison)

        ranks = pd.read_csv(root / "correlations_all_projections.csv")
        ranks.insert(0, "model", model)
        rank_frames.append(ranks)

    primary_all = pd.concat(primary_frames, ignore_index=True)
    comparison_all = pd.concat(comparison_frames, ignore_index=True)
    ranks_all = pd.concat(rank_frames, ignore_index=True)

    primary_spearman = primary_all[
        primary_all.method.eq("spearman")
        & primary_all.control.isin(CONTROLS)
        & primary_all.relationship.isin(RELATIONSHIPS)
    ].copy()
    old_new_spearman = comparison_all[
        comparison_all.method.eq("spearman")
        & comparison_all.control.isin(CONTROLS)
    ].copy()
    rank_spearman = ranks_all[
        ranks_all.method.eq("spearman")
        & ranks_all.control.isin(CONTROLS)
        & ranks_all.relationship.isin(RELATIONSHIPS)
    ].copy()

    primary_spearman.to_csv(args.output_dir / "primary_spearman.csv", index=False)
    old_new_spearman.to_csv(args.output_dir / "old_new_spearman.csv", index=False)
    rank_spearman.to_csv(args.output_dir / "rank_sensitivity_spearman.csv", index=False)

    lines = [
        "# Cross-model held-out per-example gradient correlations",
        "",
        "## Primary top-399-PC Spearman correlations",
        "",
        "| Model | Relationship | Raw | Control layer | Control dataset | Sites |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    model_order = primary_spearman.model.drop_duplicates().tolist()
    for model in model_order:
        for relationship in RELATIONSHIPS:
            subset = primary_spearman[
                primary_spearman.model.eq(model)
                & primary_spearman.relationship.eq(relationship)
            ].set_index("control")
            cells = [
                coefficient(subset.loc[control, "correlation"], subset.loc[control, "p_value"])
                for control in CONTROLS
            ]
            lines.append(
                f"| {model} | {relationship} | {' | '.join(cells)} | {int(subset.loc['none', 'n']):,} |"
            )

    lines.extend(
        [
            "",
            "Cosines are averaged over the 500 held-out examples within each persona x layer site before correlation.",
            "The construction-set steering vector and PCA subspace remain fixed. Stars are nominal two-sided p-values:",
            "`*` p<.05, `**` p<.01, `***` p<.001.",
            "",
            "## Change from the construction-mean gradient analysis (Spearman)",
            "",
            "| Model | Relationship | Control | Training mean J | Mean test-example cosine | Delta |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in old_new_spearman.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.relationship} | {row.control} | "
            f"{row.train_mean_gradient_correlation:+.3f} | "
            f"{row.mean_test_example_cosine_correlation:+.3f} | {row.delta:+.3f} |"
        )

    (args.output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
