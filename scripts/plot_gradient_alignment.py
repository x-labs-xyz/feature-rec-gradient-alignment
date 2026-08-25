#!/usr/bin/env python
"""Produce paper-ready steerability/cosine figures for the three model families."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats

from gradient_alignment_personas.correlations import residualized_correlation


MODEL_LABELS = {
    "qwen3_14b": "Qwen3-14B",
    "llama31_8b": "Llama-3.1-8B",
    "gemma3_12b": "Gemma-3-12B",
}
MODEL_COLORS = {
    "qwen3_14b": "#4477AA",
    "llama31_8b": "#CC6677",
    "gemma3_12b": "#228833",
}
COSINE_COLUMN = "mean_example_cosine_projected_k399"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--artifact",
        action="append",
        required=True,
        metavar="MODEL=PATH",
        help="Model alias and merged held-out per-example gradient artifact.",
    )
    return parser.parse_args()


def parse_artifact(value: str) -> tuple[str, Path]:
    model, separator, raw_path = value.partition("=")
    if not separator or model not in MODEL_LABELS:
        raise ValueError(f"Expected a registered MODEL=PATH value: {value!r}")
    return model, Path(raw_path)


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 9.5,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )


def load_sites(model: str, artifact: Path) -> pd.DataFrame:
    sites = pd.read_csv(artifact / "intervention_sites.csv")
    required = {"persona", "layer", "steerability_slope", COSINE_COLUMN}
    missing = required.difference(sites.columns)
    if missing:
        raise ValueError(f"Missing columns for {model}: {sorted(missing)}")
    sites = sites[["persona", "layer", "steerability_slope", COSINE_COLUMN]].copy()
    if not np.isfinite(sites[["steerability_slope", COSINE_COLUMN]]).all().all():
        raise ValueError(f"Non-finite plotting value for {model}")
    expected_layers = int(sites.layer.max()) + 1
    if int(sites.layer.min()) != 0:
        raise ValueError(f"Layer indexing does not start at zero for {model}")
    if sites.groupby("layer").size().nunique() != 1:
        raise ValueError(f"Unbalanced persona coverage by layer for {model}")
    if sites[["persona", "layer"]].duplicated().any():
        raise ValueError(f"Duplicate persona x layer site for {model}")
    if sites.layer.nunique() != expected_layers:
        raise ValueError(f"Non-contiguous layer coverage for {model}")
    sites.insert(0, "model", model)
    return sites


def correlation_summary(model: str, sites: pd.DataFrame) -> dict[str, float | int | str]:
    raw = stats.spearmanr(sites[COSINE_COLUMN], sites["steerability_slope"])
    layer_rho, layer_p = residualized_correlation(
        sites,
        COSINE_COLUMN,
        "steerability_slope",
        ["layer"],
        method="spearman",
    )
    return {
        "model": model,
        "model_label": MODEL_LABELS[model],
        "sites": len(sites),
        "layers": sites.layer.nunique(),
        "spearman_rho": float(raw.statistic),
        "spearman_p_value": float(raw.pvalue),
        "layer_controlled_spearman_rho": float(layer_rho),
        "layer_controlled_p_value": float(layer_p),
    }


def add_zero_references(axis: plt.Axes, *, vertical: bool) -> None:
    axis.axhline(0, color="#777777", linestyle=":", linewidth=0.75, zorder=0)
    if vertical:
        axis.axvline(0, color="#777777", linestyle="--", linewidth=0.75, zorder=0)


def add_scatter_panel(
    axis: plt.Axes,
    sites: pd.DataFrame,
    summary: dict[str, float | int | str],
    *,
    norm: Normalize,
) -> mpl.collections.PathCollection:
    scatter = axis.scatter(
        sites[COSINE_COLUMN],
        sites["steerability_slope"],
        c=sites["layer"],
        cmap="viridis",
        norm=norm,
        s=10.5,
        alpha=0.58,
        linewidths=0,
        rasterized=True,
    )
    add_zero_references(axis, vertical=True)
    axis.set_title(f"{summary['model_label']} ({summary['layers']} layers)", pad=4)
    axis.set_xlabel(r"Cosine $(\mu, g)$")
    axis.text(
        0.035,
        0.965,
        rf"Spearman $\rho={summary['spearman_rho']:.3f}$" "\n"
        rf"Layer-controlled $\rho={summary['layer_controlled_spearman_rho']:.3f}$",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        linespacing=1.2,
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.86,
        },
    )
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    return scatter


def layer_profile(model: str, sites: pd.DataFrame) -> pd.DataFrame:
    profile = (
        sites.groupby("layer", as_index=False)
        .agg(
            steerability=("steerability_slope", "mean"),
            mean_projected_cosine=(COSINE_COLUMN, "mean"),
            personas=("persona", "nunique"),
        )
    )
    if not profile.personas.eq(sites.persona.nunique()).all():
        raise ValueError(f"Incomplete layer profile for {model}")
    profile.insert(0, "model", model)
    return profile


def plot_profile_line(
    axis: plt.Axes,
    profile: pd.DataFrame,
    *,
    column: str,
    model: str,
    label: bool,
) -> None:
    axis.plot(
        profile["layer"],
        profile[column],
        color=MODEL_COLORS[model],
        linewidth=1.65,
        marker="o",
        markersize=2.6,
        markeredgewidth=0,
        label=MODEL_LABELS[model] if label else None,
    )


def save_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".pdf", ".svg"):
        fig.savefig(stem.with_suffix(suffix), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(
        stem.with_suffix(".png"),
        bbox_inches="tight",
        pad_inches=0.025,
        dpi=600,
    )
    plt.close(fig)


def make_combined_scatter(
    datasets: list[tuple[str, pd.DataFrame]],
    summaries: dict[str, dict[str, float | int | str]],
    output_dir: Path,
) -> None:
    maximum_layer = max(int(sites.layer.max()) for _, sites in datasets)
    norm = Normalize(vmin=0, vmax=maximum_layer)
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(7.0, 2.45),
        sharey=True,
        constrained_layout=True,
        gridspec_kw={"wspace": 0.08},
    )
    axes = np.atleast_1d(axes)
    scatter = None
    for axis, (model, sites) in zip(axes, datasets, strict=True):
        scatter = add_scatter_panel(axis, sites, summaries[model], norm=norm)
    axes[0].set_ylabel("Steerability")
    colorbar = fig.colorbar(scatter, ax=axes, pad=0.012, fraction=0.025, aspect=26)
    colorbar.set_label("Layer index", fontsize=9.5)
    colorbar.ax.tick_params(labelsize=8.0)
    colorbar.locator = MaxNLocator(nbins=5, integer=True)
    colorbar.update_ticks()
    save_figure(fig, output_dir / "figure1_steerability_vs_cosine_k399")


def make_combined_profiles(
    datasets: list[tuple[str, pd.DataFrame]],
    profiles: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    model = "qwen3_14b"
    if model not in profiles:
        raise ValueError("The primary layer-profile figure requires Qwen3-14B")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.0, 3.5),
        constrained_layout=True,
        gridspec_kw={"wspace": 0.16},
    )
    plot_profile_line(
        axes[0], profiles[model], column="steerability", model=model, label=False
    )
    plot_profile_line(
        axes[1],
        profiles[model],
        column="mean_projected_cosine",
        model=model,
        label=False,
    )
    for axis in axes:
        axis.set_xlabel("Layer index")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        axis.axhline(0, color="#777777", linestyle=":", linewidth=0.75, zorder=0)
        axis.margins(x=0.015)
    axes[0].set_ylabel("Steerability")
    axes[1].set_ylabel(r"Cosine $(\mu, g)$")
    axes[0].set_title("Qwen3-14B: mean steerability", pad=5)
    axes[1].set_title("Qwen3-14B: mean projected cosine", pad=5)
    save_figure(fig, output_dir / "figure2_layer_profiles_k399")


def make_model_figures(
    model: str,
    sites: pd.DataFrame,
    summary: dict[str, float | int | str],
    profile: pd.DataFrame,
    output_dir: Path,
) -> None:
    norm = Normalize(vmin=0, vmax=int(sites.layer.max()))
    fig, axis = plt.subplots(figsize=(4.1, 3.25), constrained_layout=True)
    scatter = add_scatter_panel(axis, sites, summary, norm=norm)
    axis.set_ylabel("Steerability")
    colorbar = fig.colorbar(scatter, ax=axis, pad=0.018, fraction=0.05)
    colorbar.set_label("Layer index")
    colorbar.locator = MaxNLocator(nbins=6, integer=True)
    colorbar.update_ticks()
    save_figure(fig, output_dir / f"{model}_figure1_steerability_vs_cosine_k399")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.65),
        constrained_layout=True,
        gridspec_kw={"wspace": 0.16},
    )
    plot_profile_line(
        axes[0], profile, column="steerability", model=model, label=False
    )
    plot_profile_line(
        axes[1], profile, column="mean_projected_cosine", model=model, label=False
    )
    for axis in axes:
        axis.set_xlabel("Layer index")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        axis.axhline(0, color="#777777", linestyle=":", linewidth=0.75, zorder=0)
        axis.margins(x=0.015)
    axes[0].set_ylabel("Steerability")
    axes[1].set_ylabel(r"Cosine $(\mu, g)$")
    axes[0].set_title(f"{MODEL_LABELS[model]}: steerability", pad=4)
    axes[1].set_title(f"{MODEL_LABELS[model]}: projected cosine", pad=4)
    save_figure(fig, output_dir / f"{model}_figure2_layer_profiles_k399")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    parsed = [parse_artifact(value) for value in args.artifact]
    datasets = [(model, load_sites(model, path)) for model, path in parsed]
    summaries = {
        model: correlation_summary(model, sites) for model, sites in datasets
    }
    profiles = {model: layer_profile(model, sites) for model, sites in datasets}

    make_combined_scatter(datasets, summaries, args.output_dir)
    make_combined_profiles(datasets, profiles, args.output_dir)
    for model, sites in datasets:
        make_model_figures(
            model, sites, summaries[model], profiles[model], args.output_dir
        )

    pd.DataFrame(summaries.values()).to_csv(
        args.output_dir / "scatter_correlations_k399.csv", index=False
    )
    pd.concat(profiles.values(), ignore_index=True).to_csv(
        args.output_dir / "layer_profiles_k399.csv", index=False
    )
    pd.concat([sites for _, sites in datasets], ignore_index=True).to_csv(
        args.output_dir / "scatter_sites_k399.csv", index=False
    )


if __name__ == "__main__":
    main()
