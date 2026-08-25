#!/usr/bin/env python
"""Merge held-out per-example gradients and compute site correlations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gradient_alignment_personas.correlations import correlation_table
from gradient_alignment_personas.data import MWE_PERSONAS
from gradient_alignment_personas.models import get_model_spec
from gradient_alignment_personas.protocol import PROJECTION_RANKS


KS = list(PROJECTION_RANKS)
CONTROLS = [
    ("layer", ["layer"]),
    ("dataset", ["persona"]),
    ("layer+dataset", ["layer", "persona"]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-artifact", type=Path, required=True)
    parser.add_argument("--example-shards", nargs="+", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    return parser.parse_args()


def format_coefficient(row: pd.Series) -> str:
    marker = (
        "***"
        if row.p_value < 0.001
        else "**"
        if row.p_value < 0.01
        else "*"
        if row.p_value < 0.05
        else ""
    )
    return f"{row.correlation:+.3f}{marker}"


def markdown_table(table: pd.DataFrame) -> str:
    order = ["none", "layer", "dataset", "layer+dataset"]
    lines = [
        "| Relationship | Statistic | No controls | Control layer | Control dataset | Control both |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for relationship in table.relationship.drop_duplicates():
        for method in ("pearson", "spearman"):
            subset = table[
                table.relationship.eq(relationship) & table.method.eq(method)
            ].set_index("control")
            cells = [format_coefficient(subset.loc[control]) for control in order]
            lines.append(
                "| " + " | ".join([relationship, method, *cells]) + " |"
            )
    return "\n".join(lines)


def markdown_spearman_three_controls(table: pd.DataFrame) -> str:
    controls = ["none", "layer", "dataset"]
    labels = ["Raw", "Control layer", "Control dataset"]
    lines = [
        "| Relationship | " + " | ".join(labels) + " |",
        "| --- | ---: | ---: | ---: |",
    ]
    for relationship in table.relationship.drop_duplicates():
        subset = table[
            table.relationship.eq(relationship) & table.method.eq("spearman")
        ].set_index("control")
        cells = [format_coefficient(subset.loc[control]) for control in controls]
        lines.append("| " + " | ".join([relationship, *cells]) + " |")
    return "\n".join(lines)


def markdown_rank_sensitivity(table: pd.DataFrame) -> str:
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
        "raw": "Unprojected",
        **{f"top_{k}_pc": f"$k={k}$" for k in KS},
    }
    relationships = [
        "steerability vs mean per-example cosine",
        "mean mu-alignment vs mean per-example cosine",
    ]
    lines = [
        "| Projection | Steerability raw | Steerability control layer | Mean $\\mu$-alignment raw | Mean $\\mu$-alignment control layer |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for projection in order:
        subset = table[
            table.projection.eq(projection)
            & table.method.eq("spearman")
            & table.relationship.isin(relationships)
        ].set_index(["relationship", "control"])
        values = [
            subset.loc[(relationships[0], "none")].correlation,
            subset.loc[(relationships[0], "layer")].correlation,
            subset.loc[(relationships[1], "none")].correlation,
            subset.loc[(relationships[1], "layer")].correlation,
        ]
        lines.append(
            "| "
            + " | ".join([labels[projection], *[f"{value:+.3f}" for value in values]])
            + " |"
        )
    return "\n".join(lines)


def markdown_old_new_comparison(table: pd.DataFrame) -> str:
    selected = table[
        table.method.eq("spearman")
        & table.control.isin(["none", "layer", "dataset"])
    ]
    lines = [
        "| Relationship | Control | Training mean gradient | Mean test-example cosine | Delta |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in selected.itertuples(index=False):
        lines.append(
            f"| {row.relationship} | {row.control} | "
            f"{row.train_mean_gradient_correlation:+.3f} | "
            f"{row.mean_test_example_cosine_correlation:+.3f} | "
            f"{row.delta:+.3f} |"
        )
    return "\n".join(lines)


def projection_correlations(
    sites: pd.DataFrame,
    *,
    prefix: str,
    relationship_suffix: str,
) -> pd.DataFrame:
    tables = []
    projections: list[tuple[str, int | None, str]] = [
        ("raw", None, f"{prefix}_raw")
    ] + [
        (f"top_{k}_pc", k, f"{prefix}_projected_k{k}") for k in KS
    ]
    for projection, k, cosine_column in projections:
        pairs = [
            (
                f"steerability vs {relationship_suffix}",
                cosine_column,
                "steerability_slope",
            ),
            (f"SNR vs {relationship_suffix}", cosine_column, "snr"),
            (
                f"mean mu-alignment vs {relationship_suffix}",
                cosine_column,
                "mean_mu_alignment",
            ),
        ]
        table = correlation_table(sites, pairs, controls=CONTROLS)
        table.insert(0, "projection", projection)
        table.insert(1, "k", np.nan if k is None else k)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    args = parse_args()
    spec = get_model_spec(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    example_paths = {}
    shard_metadata = []
    for shard in args.example_shards:
        metadata = json.loads((shard / "metadata.json").read_text(encoding="utf-8"))
        shard_metadata.append(metadata)
        for path in (shard / "examples").glob("*.npz"):
            if path.name.endswith(".tmp.npz"):
                continue
            if path.stem in example_paths:
                raise ValueError(f"Duplicate example result for {path.stem}")
            example_paths[path.stem] = path
    if set(example_paths) != set(MWE_PERSONAS):
        missing = sorted(set(MWE_PERSONAS) - set(example_paths))
        extra = sorted(set(example_paths) - set(MWE_PERSONAS))
        raise ValueError(f"Persona coverage mismatch: missing={missing}, extra={extra}")

    base = pd.read_csv(args.base_artifact / "intervention_sites.csv")
    expected_sites = len(MWE_PERSONAS) * spec.expected_layers
    if len(base) != expected_sites or base.duplicated(["persona", "layer"]).any():
        raise ValueError("Base intervention-site table is incomplete")

    site_rows = []
    example_frames = []
    distribution_rows = []
    for persona in MWE_PERSONAS:
        path = example_paths[persona]
        with np.load(path, allow_pickle=False) as saved:
            completed = int(saved["completed"])
            source_indices = saved["source_indices"].astype(np.int64)
            target_letters = saved["target_letters"].astype(str)
            raw = saved["cosine_raw"].astype(np.float64)
            projected = saved["cosine_projected"].astype(np.float64)
            gradient_norm = saved["gradient_norm"].astype(np.float64)
            mu_dot = saved["mu_dot_gradient"].astype(np.float64)
            margins = saved["unsteered_margin"].astype(np.float64)
            gradient_sum = saved["gradient_sum"].astype(np.float64)
            coefficient_sum = saved["coefficient_sum"].astype(np.float64)
            mu_coefficients = saved["mu_component_coefficients"].astype(np.float64)
            mu_norm = saved["mu_norm"].astype(np.float64)
            ks = saved["ks"].astype(int).tolist()
        n = len(source_indices)
        expected_shapes = {
            "raw": (n, spec.expected_layers),
            "projected": (n, spec.expected_layers, len(KS)),
            "gradient_norm": (n, spec.expected_layers),
            "mu_dot": (n, spec.expected_layers),
            "gradient_sum": (spec.expected_layers, spec.expected_hidden_size),
            "coefficient_sum": (spec.expected_layers, max(KS)),
            "mu_coefficients": (spec.expected_layers, max(KS)),
            "mu_norm": (spec.expected_layers,),
        }
        arrays = {
            "raw": raw,
            "projected": projected,
            "gradient_norm": gradient_norm,
            "mu_dot": mu_dot,
            "gradient_sum": gradient_sum,
            "coefficient_sum": coefficient_sum,
            "mu_coefficients": mu_coefficients,
            "mu_norm": mu_norm,
        }
        for name, expected in expected_shapes.items():
            if arrays[name].shape != expected:
                raise ValueError(f"{persona} {name} shape {arrays[name].shape} != {expected}")
            if not np.isfinite(arrays[name]).all():
                raise ValueError(f"{persona} {name} contains non-finite values")
        if completed != n or n != 500 or ks != KS:
            raise ValueError(f"Incomplete test archive for {persona}")
        if len(np.unique(source_indices)) != n:
            raise ValueError(f"Duplicate test example for {persona}")
        if {letter: int((target_letters == letter).sum()) for letter in ("A", "B")} != {
            "A": 250,
            "B": 250,
        }:
            raise ValueError(f"Unbalanced held-out labels for {persona}")
        if not np.isfinite(margins).all():
            raise ValueError(f"Non-finite unsteered margins for {persona}")
        if np.max(np.abs(raw)) > 1.0001 or np.max(np.abs(projected)) > 1.0001:
            raise ValueError(f"Cosine outside [-1,1] for {persona}")

        mean_gradient = gradient_sum / n
        mean_coefficients = coefficient_sum / n
        mean_mu_dot = mu_dot.mean(axis=0)
        cosine_mean_raw = mean_mu_dot / (
            mu_norm * np.linalg.norm(mean_gradient, axis=1)
        )
        cosine_mean_projected = np.empty(
            (spec.expected_layers, len(KS)), dtype=np.float64
        )
        for k_index, k in enumerate(KS):
            coefficients_k = mean_coefficients[:, :k]
            cosine_mean_projected[:, k_index] = (
                np.sum(mu_coefficients[:, :k] * coefficients_k, axis=1)
                / (mu_norm * np.linalg.norm(coefficients_k, axis=1))
            )

        for layer in range(spec.expected_layers):
            row = {
                "persona": persona,
                "layer": layer,
                "test_example_n": n,
                "mean_unsteered_margin_gradient_pass": float(margins.mean()),
                "mean_example_gradient_norm": float(gradient_norm[:, layer].mean()),
                "mean_directional_derivative": float(mean_mu_dot[layer]),
                "mean_example_cosine_raw": float(raw[:, layer].mean()),
                "median_example_cosine_raw": float(np.median(raw[:, layer])),
                "std_example_cosine_raw": float(raw[:, layer].std(ddof=1)),
                "negative_example_cosine_raw_fraction": float(
                    (raw[:, layer] < 0).mean()
                ),
                "cosine_of_mean_test_gradient_raw": float(cosine_mean_raw[layer]),
            }
            for k_index, k in enumerate(KS):
                values = projected[:, layer, k_index]
                row.update(
                    {
                        f"mean_example_cosine_projected_k{k}": float(values.mean()),
                        f"median_example_cosine_projected_k{k}": float(
                            np.median(values)
                        ),
                        f"std_example_cosine_projected_k{k}": float(
                            values.std(ddof=1)
                        ),
                        f"negative_example_cosine_projected_k{k}_fraction": float(
                            (values < 0).mean()
                        ),
                        f"cosine_of_mean_test_gradient_projected_k{k}": float(
                            cosine_mean_projected[layer, k_index]
                        ),
                    }
                )
            site_rows.append(row)

        long_data = {
            "persona": np.repeat(persona, n * spec.expected_layers),
            "source_index": np.repeat(source_indices, spec.expected_layers),
            "target_letter": np.repeat(target_letters, spec.expected_layers),
            "layer": np.tile(np.arange(spec.expected_layers), n),
            "unsteered_margin": np.repeat(margins, spec.expected_layers),
            "gradient_norm": gradient_norm.reshape(-1),
            "mu_dot_gradient": mu_dot.reshape(-1),
            "cosine_raw": raw.reshape(-1),
        }
        for k_index, k in enumerate(KS):
            long_data[f"cosine_projected_k{k}"] = projected[:, :, k_index].reshape(-1)
        example_frames.append(pd.DataFrame(long_data))
        for label, values in [
            ("raw", raw.reshape(-1)),
            *[
                (f"top_{k}_pc", projected[:, :, k_index].reshape(-1))
                for k_index, k in enumerate(KS)
            ],
        ]:
            distribution_rows.append(
                {
                    "persona": persona,
                    "projection": label,
                    "n": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "median": float(np.median(values)),
                    "q05": float(np.quantile(values, 0.05)),
                    "q95": float(np.quantile(values, 0.95)),
                    "negative_fraction": float((values < 0).mean()),
                }
            )

    summaries = pd.DataFrame(site_rows)
    sites = base.merge(
        summaries, on=["persona", "layer"], how="inner", validate="one_to_one"
    ).sort_values(["persona", "layer"])
    if len(sites) != expected_sites:
        raise ValueError("Site summary merge lost rows")
    sites["baseline_margin_absolute_drift"] = (
        sites["mean_unsteered_margin_gradient_pass"]
        - sites["margin_lambda_0"]
    ).abs()
    sites.to_csv(args.output_dir / "intervention_sites.csv", index=False)
    pd.DataFrame(distribution_rows).to_csv(
        args.output_dir / "per_example_distribution_by_persona.csv", index=False
    )
    examples = pd.concat(example_frames, ignore_index=True)
    if len(examples) != len(MWE_PERSONAS) * 500 * spec.expected_layers:
        raise ValueError("Long per-example table has the wrong row count")
    examples.to_csv(
        args.output_dir / "per_example_cosines.csv.gz",
        index=False,
        compression="gzip",
    )

    correlations = projection_correlations(
        sites,
        prefix="mean_example_cosine",
        relationship_suffix="mean per-example cosine",
    )
    correlations.to_csv(
        args.output_dir / "correlations_all_projections.csv", index=False
    )
    primary = correlations[correlations.projection.eq("top_399_pc")].copy()
    primary.to_csv(args.output_dir / "primary_correlations_k399.csv", index=False)

    mean_gradient_correlations = projection_correlations(
        sites,
        prefix="cosine_of_mean_test_gradient",
        relationship_suffix="cosine of mean test gradient",
    )
    mean_gradient_correlations.to_csv(
        args.output_dir / "mean_test_gradient_correlations_all_projections.csv",
        index=False,
    )
    directional = correlation_table(
        sites,
        [
            (
                "steerability vs mean directional derivative",
                "mean_directional_derivative",
                "steerability_slope",
            )
        ],
        controls=CONTROLS,
    )
    directional.to_csv(
        args.output_dir / "directional_derivative_correlations.csv", index=False
    )

    old_primary = pd.read_csv(args.base_artifact / "primary_correlations_k399.csv")
    comparison_rows = []
    relationship_mapping = {
        "steerability": (
            "steerability vs cosine",
            "steerability vs mean per-example cosine",
        ),
        "SNR": ("SNR vs cosine", "SNR vs mean per-example cosine"),
        "mean mu-alignment": (
            "mean mu-alignment vs cosine",
            "mean mu-alignment vs mean per-example cosine",
        ),
    }
    for label, (old_relationship, new_relationship) in relationship_mapping.items():
        for method in ("pearson", "spearman"):
            for control in ("none", "layer", "dataset", "layer+dataset"):
                old = old_primary[
                    old_primary.relationship.eq(old_relationship)
                    & old_primary.method.eq(method)
                    & old_primary.control.eq(control)
                ].iloc[0]
                new = primary[
                    primary.relationship.eq(new_relationship)
                    & primary.method.eq(method)
                    & primary.control.eq(control)
                ].iloc[0]
                comparison_rows.append(
                    {
                        "relationship": label,
                        "method": method,
                        "control": control,
                        "train_mean_gradient_correlation": float(old.correlation),
                        "mean_test_example_cosine_correlation": float(new.correlation),
                        "delta": float(new.correlation - old.correlation),
                    }
                )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(
        args.output_dir / "comparison_to_train_mean_gradient.csv", index=False
    )

    per_example_k399 = examples["cosine_projected_k399"].to_numpy(dtype=np.float64)
    site_k399 = sites["mean_example_cosine_projected_k399"].to_numpy(
        dtype=np.float64
    )
    mean_gradient_primary = mean_gradient_correlations[
        mean_gradient_correlations.projection.eq("top_399_pc")
    ]

    report = f"""# {spec.model_id} held-out per-example gradient alignment

## Primary result: mean held-out example cosine, top-399 construction PCs

{markdown_table(primary)}

Each cosine is computed separately for one of 500 held-out examples per persona,
using the fixed construction-set steering vector and construction-set PCA subspace.
The per-example cosines are averaged within each persona x layer site before the
correlation, leaving {expected_sites:,} correlation units rather than treating the
{len(examples):,} example x layer rows as independent observations.

## First-order directional-derivative audit

{markdown_table(directional)}

## Spearman comparison with the construction-mean gradient analysis

{markdown_old_new_comparison(comparison)}

## Projection-rank sensitivity

{markdown_rank_sensitivity(correlations)}

## Averaging-order audit

For steerability at `k=399`, mean-of-example-cosines versus cosine-of-mean-test-
gradient Spearman correlations are
`{primary[(primary.relationship.eq('steerability vs mean per-example cosine')) & (primary.method.eq('spearman')) & (primary.control.eq('none'))].correlation.iloc[0]:+.3f}` versus
`{mean_gradient_primary[(mean_gradient_primary.relationship.eq('steerability vs cosine of mean test gradient')) & (mean_gradient_primary.method.eq('spearman')) & (mean_gradient_primary.control.eq('none'))].correlation.iloc[0]:+.3f}` raw, and
`{primary[(primary.relationship.eq('steerability vs mean per-example cosine')) & (primary.method.eq('spearman')) & (primary.control.eq('layer'))].correlation.iloc[0]:+.3f}` versus
`{mean_gradient_primary[(mean_gradient_primary.relationship.eq('steerability vs cosine of mean test gradient')) & (mean_gradient_primary.method.eq('spearman')) & (mean_gradient_primary.control.eq('layer'))].correlation.iloc[0]:+.3f}` after layer control.
For mean mu-alignment, the corresponding values are
`{primary[(primary.relationship.eq('mean mu-alignment vs mean per-example cosine')) & (primary.method.eq('spearman')) & (primary.control.eq('none'))].correlation.iloc[0]:+.3f}` versus
`{mean_gradient_primary[(mean_gradient_primary.relationship.eq('mean mu-alignment vs cosine of mean test gradient')) & (mean_gradient_primary.method.eq('spearman')) & (mean_gradient_primary.control.eq('none'))].correlation.iloc[0]:+.3f}` raw, and
`{primary[(primary.relationship.eq('mean mu-alignment vs mean per-example cosine')) & (primary.method.eq('spearman')) & (primary.control.eq('layer'))].correlation.iloc[0]:+.3f}` versus
`{mean_gradient_primary[(mean_gradient_primary.relationship.eq('mean mu-alignment vs cosine of mean test gradient')) & (mean_gradient_primary.method.eq('spearman')) & (mean_gradient_primary.control.eq('layer'))].correlation.iloc[0]:+.3f}` after layer control.

## Distribution audit

- All `{len(per_example_k399):,}` held-out example x layer cosines: mean `{per_example_k399.mean():+.4f}`, median `{np.median(per_example_k399):+.4f}`, 5th--95th percentiles `[{np.quantile(per_example_k399, 0.05):+.4f}, {np.quantile(per_example_k399, 0.95):+.4f}]`, negative fraction `{(per_example_k399 < 0).mean():.1%}`.
- The `{len(site_k399):,}` persona x layer means: range `[{site_k399.min():+.4f}, {site_k399.max():+.4f}]`, negative fraction `{(site_k399 < 0).mean():.1%}`.

## Protocol

- Pinned `{spec.model_id}` and the exact repeat-0 400 construction / 100 unused validation / 500 test split.
- `mu` and `U_k` use construction examples only. Every new gradient uses one held-out test prompt only.
- Per-example objective: `logit(correct A/B) - logit(other A/B)` at the first answer-token position.
- gradients are extracted at all {spec.expected_layers} residual-block outputs. No steering intervention was rerun.
- Primary site statistic: arithmetic mean of the 500 separately normalized projected cosines.
- PCA is recovered from float64 construction sample-Gram eigendecomposition; components are applied to bfloat16-backward/float32 gradients in float32.
- Pearson and Spearman controls match the prior ARR residualization. P-values are nominal and use persona x layer sites as units.
- Because both the new gradients and steerability are evaluated on the same held-out examples, this is a held-out local-sensitivity diagnostic, not a fully independent predictor of the test outcome.
- Maximum absolute drift between the new unsteered gradient-pass margin and the cached lambda-zero margin is `{sites['baseline_margin_absolute_drift'].max():.6g}` (batch/padding numerical audit).
"""
    (args.output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    metadata = {
        "model_alias": spec.alias,
        "base_artifact": str(args.base_artifact.resolve()),
        "example_shards": [str(path.resolve()) for path in args.example_shards],
        "site_count": expected_sites,
        "per_example_layer_rows": len(examples),
        "test_examples_per_persona": 500,
        "ks": KS,
        "aggregation": "mean of per-example cosines within persona x layer before correlations",
        "maximum_baseline_margin_absolute_drift": float(
            sites["baseline_margin_absolute_drift"].max()
        ),
        "source_metadata": shard_metadata,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
