#!/usr/bin/env python
"""Create the requested cross-model five-method accuracy and PPL tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gradient_alignment_personas.data import MWE_PERSONAS
from gradient_alignment_personas.models import MODEL_SPECS
from gradient_alignment_personas.protocol import PAPER_METHODS


METHODS = list(PAPER_METHODS)


def model_tables(root: Path, alias: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = root / alias
    angular = pd.read_csv(base / "angular" / "persona_summary.csv").set_index("persona")
    caa = pd.read_csv(base / "caa" / "persona_comparison.csv").set_index("persona")
    angular_gradient_axis = pd.read_csv(
        base / "angular_gradient_axis" / "persona_comparison.csv"
    ).set_index("persona")
    caa_gradient_projection = pd.read_csv(
        base / "caa_gradient_projection" / "persona_comparison.csv"
    ).set_index("persona")
    for frame in (angular, caa, angular_gradient_axis, caa_gradient_projection):
        if set(frame.index) != set(MWE_PERSONAS):
            raise ValueError(f"Incomplete persona coverage for {alias}")
    baseline = angular.baseline_mean_accuracy
    for other in (
        caa.baseline_mean_accuracy,
        angular_gradient_axis.baseline_mean_accuracy,
        caa_gradient_projection.baseline_mean_accuracy,
    ):
        if not np.allclose(other.reindex(baseline.index), baseline, rtol=0, atol=1e-10):
            raise ValueError(f"Baseline mismatch across methods for {alias}")
    caa_selected = pd.read_csv(
        base / "caa" / "validation_tuned_test_rows.csv"
    )
    projected_caa_selected = pd.read_csv(
        base / "caa_gradient_projection" / "validation_selected_test_rows.csv"
    )
    accuracy = pd.DataFrame({
        "baseline": baseline,
        "angular": angular.best_steered_mean_accuracy,
        "caa": caa_selected.groupby("persona").accuracy.mean(),
        "angular_gradient_axis": (
            angular_gradient_axis.angular_gradient_axis_best_mean_accuracy
        ),
        "caa_gradient_projection": (
            projected_caa_selected.groupby("persona").accuracy.mean()
        ),
    })
    accuracy.index.name = "persona"
    accuracy.insert(0, "model", alias)
    angular_folds = pd.read_csv(base / "angular" / "fold_results.csv")
    gradient_axis_folds = pd.read_csv(
        base / "angular_gradient_axis" / "fold_results.csv"
    )
    baseline_folds = angular_folds[angular_folds.condition.eq("baseline")]
    selected_angular = pd.concat([
        angular_folds[
            angular_folds.persona.eq(persona)
            & angular_folds.condition.eq("steered")
            & angular_folds.angle.eq(float(angular.loc[persona, "best_angle"]))
        ]
        for persona in MWE_PERSONAS
    ], ignore_index=True)
    selected_gradient_axis = pd.concat([
        gradient_axis_folds[
            gradient_axis_folds.persona.eq(persona)
            & gradient_axis_folds.condition.eq("steered")
            & gradient_axis_folds.angle.eq(
                float(
                    angular_gradient_axis.loc[
                        persona, "angular_gradient_axis_best_angle"
                    ]
                )
            )
        ]
        for persona in MWE_PERSONAS
    ], ignore_index=True)
    fold_scores = {
        "baseline": baseline_folds,
        "angular": selected_angular,
        "caa": caa_selected,
        "angular_gradient_axis": selected_gradient_axis,
        "caa_gradient_projection": projected_caa_selected,
    }
    for condition, frame in fold_scores.items():
        if (
            len(frame) != len(MWE_PERSONAS) * 5
            or frame.duplicated(["persona", "repeat"]).any()
        ):
            raise ValueError(f"Incomplete selected fold rows for {alias}/{condition}")
    proxy = pd.read_csv(base / "coherence" / "summary.csv").set_index("condition")
    if set(proxy.index) != {value[0] for value in METHODS}:
        raise ValueError(f"Proxy conditions differ for {alias}")
    rows = []
    baseline_macro = float(accuracy.baseline.mean())
    for condition, label, selection in METHODS:
        fold_accuracy = fold_scores[condition].accuracy.astype(float)
        rows.append({
            "model": alias,
            "method": label,
            "selection": selection,
            "mean_accuracy": float(accuracy[condition].mean()),
            "delta_from_baseline": float(accuracy[condition].mean() - baseline_macro),
            "fold_accuracy_std": float(fold_accuracy.std(ddof=1)),
            "fold_accuracy_sem": float(fold_accuracy.sem(ddof=1)),
            "fold_n": int(len(fold_accuracy)),
            "proxy_answer_accuracy": float(proxy.loc[condition, "generated_answer_accuracy"]),
            "median_perplexity": float(proxy.loc[condition, "median_perplexity"]),
            "mean_perplexity": float(proxy.loc[condition, "mean_perplexity"]),
            "p95_perplexity": float(proxy.loc[condition, "p95_perplexity"]),
            "coherence_pass_rate": float(proxy.loc[condition, "coherence_pass_rate"]),
            "token_ceiling_count": int(proxy.loc[condition, "token_ceiling_count"]),
            "proxy_n": int(proxy.loc[condition, "n"]),
        })
    return pd.DataFrame(rows), accuracy.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/cross_model"))
    parser.add_argument("--models", nargs="+", default=list(MODEL_SPECS))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if any(alias not in MODEL_SPECS for alias in args.models):
        raise ValueError("An unknown model alias was requested")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries, personas = zip(
        *(model_tables(args.root, alias) for alias in args.models), strict=True
    )
    summary = pd.concat(summaries, ignore_index=True)
    persona = pd.concat(personas, ignore_index=True)
    summary.to_csv(args.output_dir / "model_method_summary.csv", index=False)
    persona.to_csv(args.output_dir / "persona_accuracy.csv", index=False)
    rankings = {}
    for alias in args.models:
        part = persona[persona.model.eq(alias)].set_index("persona")
        rankings[alias] = {}
        for condition, label, _ in METHODS[1:]:
            delta = part[condition] - part.baseline
            rankings[alias][label] = {
                "persona_wins_vs_baseline": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "losses": int((delta < 0).sum()),
                "largest_gains": delta.nlargest(5).to_dict(),
                "largest_losses": delta.nsmallest(5).to_dict(),
            }
    (args.output_dir / "rankings.json").write_text(
        json.dumps(rankings, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
