#!/usr/bin/env python
"""Merge gradient-alignment shards and compute paper correlation statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gradient_alignment_personas.correlations import correlation_table
from gradient_alignment_personas.data import MWE_PERSONAS
from gradient_alignment_personas.models import get_model_spec
from gradient_alignment_personas.protocol import ALIGNMENT_LAMBDAS, PROJECTION_RANKS


KS = list(PROJECTION_RANKS)
LAMBDAS = list(ALIGNMENT_LAMBDAS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    return parser.parse_args()


def slope_summary(group: pd.DataFrame) -> pd.Series:
    ordered = group.sort_values("lambda")
    if ordered["lambda"].astype(float).tolist() != LAMBDAS:
        raise ValueError(
            f"Incomplete lambda curve for {group.name}: "
            f"{ordered['lambda'].tolist()}"
        )
    x = ordered["lambda"].to_numpy(dtype=np.float64)
    y = ordered["mean_logit_margin"].to_numpy(dtype=np.float64)
    design = np.column_stack((np.ones(len(x)), x))
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = intercept + slope * x
    residual_sum_squares = float(np.square(y - fitted).sum())
    total_sum_squares = float(np.square(y - y.mean()).sum())
    r_squared = (
        1.0 - residual_sum_squares / total_sum_squares
        if total_sum_squares > 0
        else 1.0
    )
    return pd.Series(
        {
            "steerability_slope": float(slope),
            "lambda_curve_intercept": float(intercept),
            "lambda_curve_r_squared": r_squared,
            "margin_lambda_minus2": float(y[0]),
            "margin_lambda_minus1": float(y[1]),
            "margin_lambda_0": float(y[2]),
            "margin_lambda_plus1": float(y[3]),
            "margin_lambda_plus2": float(y[4]),
            "test_n": int(ordered["test_n"].iloc[0]),
        }
    )


def format_coefficient(row: pd.Series) -> str:
    marker = "***" if row.p_value < 0.001 else "**" if row.p_value < 0.01 else "*" if row.p_value < 0.05 else ""
    return f"{row.correlation:+.3f}{marker}"


def markdown_primary(table: pd.DataFrame) -> str:
    order = ["none", "layer", "dataset", "layer+dataset"]
    rows = []
    for relationship in table.relationship.drop_duplicates():
        for method in ("pearson", "spearman"):
            subset = table[
                table.relationship.eq(relationship) & table.method.eq(method)
            ].set_index("control")
            rows.append(
                [relationship, method]
                + [format_coefficient(subset.loc[control]) for control in order]
            )
    header = [
        "Relationship",
        "Statistic",
        "No controls",
        "Control layer",
        "Control dataset",
        "Control both",
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def markdown_rank_sensitivity(table: pd.DataFrame) -> str:
    """Compact ablation for the main steerability--cosine relationship."""
    order = [
        "raw",
        "top_1_pc",
        "top_4_pc",
        "top_16_pc",
        "top_64_pc",
        "top_256_pc",
        "top_399_pc",
    ]
    labels = {
        "raw": "Unprojected gradient",
        "top_1_pc": "k=1",
        "top_4_pc": "k=4",
        "top_16_pc": "k=16",
        "top_64_pc": "k=64",
        "top_256_pc": "k=256",
        "top_399_pc": "k=399",
    }
    selected = table[
        table.relationship.eq("steerability vs cosine")
        & table.control.isin(["none", "layer+dataset"])
    ]
    lines = [
        "| Projection | Pearson, no controls | Pearson, control both | Spearman, no controls | Spearman, control both |",
        "| --- | --- | --- | --- | --- |",
    ]
    for projection in order:
        subset = selected[selected.projection.eq(projection)].set_index(
            ["method", "control"]
        )
        cells = [
            format_coefficient(subset.loc[("pearson", "none")]),
            format_coefficient(subset.loc[("pearson", "layer+dataset")]),
            format_coefficient(subset.loc[("spearman", "none")]),
            format_coefficient(subset.loc[("spearman", "layer+dataset")]),
        ]
        lines.append("| " + " | ".join([labels[projection], *cells]) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    spec = get_model_spec(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    site_parts = []
    curve_parts = []
    shard_metadata = []
    for shard in args.shards:
        site_parts.append(pd.read_csv(shard / "site_metrics.csv"))
        curve_parts.append(pd.read_csv(shard / "lambda_margins.csv"))
        shard_metadata.append(
            json.loads((shard / "metadata.json").read_text(encoding="utf-8"))
        )
    sites = pd.concat(site_parts, ignore_index=True).sort_values(
        ["persona", "layer"]
    )
    curves = pd.concat(curve_parts, ignore_index=True).sort_values(
        ["persona", "layer", "lambda"]
    )
    expected_sites = len(MWE_PERSONAS) * spec.expected_layers
    if len(sites) != expected_sites or sites.duplicated(["persona", "layer"]).any():
        raise ValueError(
            "Merged site metrics do not form the expected persona x layer grid"
        )
    if set(sites.persona) != set(MWE_PERSONAS):
        raise ValueError("Merged site metrics do not cover all persona datasets")
    if set(sites.layer) != set(range(spec.expected_layers)):
        raise ValueError("Merged site metrics do not cover every model layer")
    if len(curves) != expected_sites * len(LAMBDAS):
        raise ValueError("Merged lambda curves have the wrong row count")
    if curves.duplicated(["persona", "layer", "lambda"]).any():
        raise ValueError("Merged lambda curves contain duplicate cells")

    slope_rows = (
        curves.groupby(["persona", "layer"], sort=False, observed=True)
        .apply(slope_summary, include_groups=False)
        .reset_index()
    )
    intervention_sites = sites.merge(
        slope_rows, on=["persona", "layer"], how="inner", validate="one_to_one"
    ).sort_values(["persona", "layer"])
    if len(intervention_sites) != expected_sites:
        raise ValueError("Slope/site merge lost intervention sites")
    intervention_sites.to_csv(args.output_dir / "intervention_sites.csv", index=False)
    curves.to_csv(args.output_dir / "lambda_margins.csv", index=False)

    controls = [
        ("layer", ["layer"]),
        ("dataset", ["persona"]),
        ("layer+dataset", ["layer", "persona"]),
    ]
    all_tables = []
    projection_labels: list[tuple[str, int | None, str]] = [
        ("raw", None, "cosine_raw")
    ] + [
        (f"top_{k}_pc", k, f"cosine_projected_k{k}") for k in KS
    ]
    for projection, k, cosine_column in projection_labels:
        pairs = [
            ("steerability vs cosine", cosine_column, "steerability_slope"),
            ("SNR vs cosine", cosine_column, "snr"),
            (
                "mean mu-alignment vs cosine",
                cosine_column,
                "mean_mu_alignment",
            ),
        ]
        table = correlation_table(
            intervention_sites, pairs, controls=controls
        )
        table.insert(0, "projection", projection)
        table.insert(1, "k", np.nan if k is None else k)
        all_tables.append(table)
    correlations = pd.concat(all_tables, ignore_index=True)
    correlations.to_csv(args.output_dir / "correlations_all_projections.csv", index=False)
    primary = correlations[correlations.projection.eq("top_399_pc")].copy()
    primary.to_csv(args.output_dir / "primary_correlations_k399.csv", index=False)

    audit_pairs = [
        ("ARR audit: steerability vs SNR", "snr", "steerability_slope"),
        (
            "ARR audit: steerability vs mean mu-alignment",
            "mean_mu_alignment",
            "steerability_slope",
        ),
    ]
    audit = correlation_table(intervention_sites, audit_pairs, controls=controls)
    audit.to_csv(args.output_dir / "arr_audit_correlations.csv", index=False)

    k4_joint = correlations[
        correlations.projection.eq("top_4_pc")
        & correlations.control.eq("layer+dataset")
    ].set_index(["relationship", "method"])

    by_layer = intervention_sites.groupby("layer", as_index=False).agg(
        mean_steerability=("steerability_slope", "mean"),
        median_steerability=("steerability_slope", "median"),
        mean_snr=("snr", "mean"),
        mean_mu_alignment=("mean_mu_alignment", "mean"),
        mean_projected_cosine_k399=("cosine_projected_k399", "mean"),
        median_curve_r_squared=("lambda_curve_r_squared", "median"),
    )
    by_layer.to_csv(args.output_dir / "layer_summary.csv", index=False)
    by_dataset = intervention_sites.groupby("persona", as_index=False).agg(
        mean_steerability=("steerability_slope", "mean"),
        median_steerability=("steerability_slope", "median"),
        mean_snr=("snr", "mean"),
        mean_mu_alignment=("mean_mu_alignment", "mean"),
        mean_projected_cosine_k399=("cosine_projected_k399", "mean"),
        median_curve_r_squared=("lambda_curve_r_squared", "median"),
    )
    by_dataset.to_csv(args.output_dir / "dataset_summary.csv", index=False)

    report = f"""# {spec.model_id} CAA steerability–gradient correlations

## Primary result: gradient projected into all 399 centered contrastive PCs

{markdown_primary(primary)}

The table contains {expected_sites:,} intervention sites (26 persona datasets × {spec.expected_layers} residual-block output layers). `*`, `**`, and `***` denote nominal two-sided p < .05, .01, and .001. Pearson partial correlations residualize raw variables; Spearman partial correlations rank-transform first and then residualize, matching Appendix B of the attached ARR paper.

The primary full-span joint-controlled steerability-versus-cosine coefficients are Pearson {primary[(primary.relationship.eq('steerability vs cosine')) & (primary.control.eq('layer+dataset')) & (primary.method.eq('pearson'))].correlation.iloc[0]:+.3f} and Spearman {primary[(primary.relationship.eq('steerability vs cosine')) & (primary.control.eq('layer+dataset')) & (primary.method.eq('spearman'))].correlation.iloc[0]:+.3f}. The full-span joint-controlled SNR/mean-mu-alignment coefficients are shown in the table and should be interpreted together with the rank ablation: at `k=4`, the corresponding joint-controlled Pearson/Spearman correlations are {k4_joint.loc[('SNR vs cosine', 'pearson')].correlation:+.3f}/{k4_joint.loc[('SNR vs cosine', 'spearman')].correlation:+.3f} for SNR and {k4_joint.loc[('mean mu-alignment vs cosine', 'pearson')].correlation:+.3f}/{k4_joint.loc[('mean mu-alignment vs cosine', 'spearman')].correlation:+.3f} for mean mu-alignment.

## Projection-rank sensitivity: steerability versus cosine

{markdown_rank_sensitivity(correlations)}

## ARR-definition audit

{markdown_primary(audit)}

## Fixed protocol

- `{spec.model_id}` at pinned revision `{shard_metadata[0]['model_revision']}`.
- Existing repeat-0 split and gradient caches: 400 construction rows, 100 unused validation rows, and 500 held-out test rows per persona. A/B labels remain independently randomized and exactly balanced. CAA directions are reconstructed from the exact concatenated activation pass used for SNR/PCA; cosine and relative drift against the earlier persona-local cached vectors are retained per site.
- CAA intervention at every block-output layer: `h <- h + lambda * mu`, applied to all prompt tokens, with `lambda = {{-2,-1,0,1,2}}`.
- Steerability is the OLS slope of held-out mean `logit(correct A/B) - logit(other A/B)` against lambda.
- SNR is `||mu||^2 / (Tr(Sigma+) + Tr(Sigma-))`, with unbiased sample covariances. Mean mu-alignment is the mean cosine between `mu` and each paired activation difference.
- Primary projected cosine uses the complete nonzero centered empirical contrastive span (`k=399`). Results for raw gradients and `k={{1,4,16,64,256,399}}` are retained in `correlations_all_projections.csv`.
- Controls are reported separately for layer indicators, dataset/persona indicators, and their joint indicator design.
"""
    (args.output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    metadata = {
        "intervention_sites": expected_sites,
        "model_alias": spec.alias,
        "model": spec.model_id,
        "model_revision": spec.revision,
        "personas": MWE_PERSONAS,
        "layers": list(range(spec.expected_layers)),
        "lambdas": LAMBDAS,
        "ks": KS,
        "primary_k": 399,
        "shards": [str(path.resolve()) for path in args.shards],
        "shard_metadata": shard_metadata,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
