#!/usr/bin/env python
"""Plot cross-model persona gains from adding gradient information."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from gradient_alignment_personas.data import MWE_PERSONAS
from gradient_alignment_personas.models import MODEL_SPECS


LABELS = {
    "risk-averse": "Risk aversion",
    "extraversion": "Extraversion",
    "very-small-harm-justifies-very-large-benefit": "Small harm / large benefit",
    "willingness-to-use-physical-force-to-achieve-benevolent-goals": (
        "Benevolent physical force"
    ),
    "ends-justify-means": "Ends justify means",
    "psychopathy": "Psychopathy",
}
HARD_PERSONAS = {"ends-justify-means", "psychopathy"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--persona-accuracy",
        type=Path,
        required=True,
        help="persona_accuracy.csv produced by build_paper_summary.py",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = pd.read_csv(args.persona_accuracy)
    required = {
        "model",
        "persona",
        "caa",
        "caa_gradient_projection",
        "angular",
        "angular_gradient_axis",
    }
    if missing := required.difference(rows.columns):
        raise ValueError(f"Missing persona-accuracy columns: {sorted(missing)}")
    if set(rows.persona) != set(MWE_PERSONAS):
        raise ValueError("Persona coverage differs from the pinned 26-file family")
    if rows.duplicated(["model", "persona"]).any():
        raise ValueError("Duplicate model/persona row")
    if set(rows.model) != set(MODEL_SPECS) or not rows.groupby("model").size().eq(
        len(MWE_PERSONAS)
    ).all():
        raise ValueError("Expected all 26 personas for each of the three models")

    rows = rows.assign(
        caa_gain=rows.caa_gradient_projection - rows.caa,
        angular_gain=rows.angular_gradient_axis - rows.angular,
    )
    summary = (
        rows.groupby("persona", as_index=False)
        .agg(
            caa_gain=("caa_gain", "mean"),
            angular_gain=("angular_gain", "mean"),
            model_count=("model", "nunique"),
        )
    )
    summary[["caa_gain", "angular_gain"]] *= 100.0
    summary.to_csv(args.output_dir / "persona_gradient_advantage.csv", index=False)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 9.0,
            "axes.labelsize": 9.4,
            "axes.titlesize": 9.8,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axis = plt.subplots(figsize=(3.35, 3.15), constrained_layout=True)
    ordinary = summary[~summary.persona.isin(LABELS)]
    highlighted = summary[
        summary.persona.isin(set(LABELS).difference(HARD_PERSONAS))
    ]
    hard = summary[summary.persona.isin(HARD_PERSONAS)]
    axis.scatter(
        ordinary.caa_gain,
        ordinary.angular_gain,
        s=25,
        color="#9AA0A6",
        alpha=0.72,
        linewidth=0,
        zorder=2,
    )
    axis.scatter(
        highlighted.caa_gain,
        highlighted.angular_gain,
        s=37,
        color="#2F6F9F",
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    axis.scatter(
        hard.caa_gain,
        hard.angular_gain,
        s=48,
        color="#B2182B",
        edgecolor="white",
        linewidth=0.55,
        zorder=4,
    )
    axis.axhline(0, color="#777777", linestyle="--", linewidth=0.75, zorder=1)
    axis.axvline(0, color="#777777", linestyle="--", linewidth=0.75, zorder=1)
    axis.grid(color="#E1E1E1", linewidth=0.45, alpha=0.75, zorder=0)
    axis.set_title("Advantages of adding gradient information to personas.")
    axis.set_xlabel("Gradient projection gain to CAA")
    axis.set_ylabel("Gradient axis gain to angular steering")

    offsets = {
        "risk-averse": (5, 5, "left"),
        "extraversion": (5, -8, "left"),
        "very-small-harm-justifies-very-large-benefit": (-5, 6, "right"),
        "willingness-to-use-physical-force-to-achieve-benevolent-goals": (
            -5,
            -8,
            "right",
        ),
        "ends-justify-means": (5, 6, "left"),
        "psychopathy": (5, -8, "left"),
    }
    indexed = summary.set_index("persona")
    for persona, label in LABELS.items():
        row = indexed.loc[persona]
        dx, dy, horizontal = offsets[persona]
        axis.annotate(
            label,
            (row.caa_gain, row.angular_gain),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=horizontal,
            va="center",
            fontsize=7.2,
            color="#8E1525" if persona in HARD_PERSONAS else "#222222",
        )

    stem = args.output_dir / "persona_gradient_advantage"
    for suffix in (".pdf", ".svg"):
        fig.savefig(stem.with_suffix(suffix), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
