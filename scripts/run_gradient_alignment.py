#!/usr/bin/env python
"""Run all-layer CAA steerability and gradient-alignment measurements.

The model-facing work is grouped across all requested persona datasets. There
is no sequential model-evaluation loop over personas: activations are extracted
from one concatenated construction set and each layer's lambda sweep evaluates
one concatenated test set with persona-indexed additions.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from gradient_alignment_personas.core import (
    CAADirections,
    answer_tokenize,
    enforce_two_gpu_limit,
    model_input_device,
    seed_everything,
)
from gradient_alignment_personas.correlations import (
    extract_block_last_activations_to_memmap,
    grouped_layer_lambda_mean_margins,
    grouped_mean_logit_margins,
    separation_and_projection_metrics,
)
from gradient_alignment_personas.data import (
    MWE_PERSONAS,
    MWE_REVISION,
    prepare_mwe_repeated_holdouts,
)
from gradient_alignment_personas.models import get_model_spec, load_model, load_tokenizer
from gradient_alignment_personas.protocol import (
    ALIGNMENT_LAMBDAS,
    PROJECTION_RANKS,
    SEED,
)


KS = list(PROJECTION_RANKS)
LAMBDAS = list(ALIGNMENT_LAMBDAS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--caa-dir", type=Path, required=True)
    parser.add_argument("--gradient-projection-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    parser.add_argument("--persona-start", type=int, default=0)
    parser.add_argument("--persona-stop", type=int, default=len(MWE_PERSONAS))
    parser.add_argument("--layer-start", type=int, default=0)
    parser.add_argument("--layer-stop", type=int)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--activation-batch-size", type=int, default=24)
    parser.add_argument("--baseline-batch-size", type=int, default=32)
    parser.add_argument(
        "--lambda-base-batch-size",
        type=int,
        default=8,
        help="Actual steered forward batch is 4x this value.",
    )
    return parser.parse_args()


def split_signature(rows: list[dict]) -> list[tuple[int, str]]:
    return sorted(
        (int(row["source_index"]), str(row["target_letter"])) for row in rows
    )


def prepare_rows(
    personas: list[str], caa_dir: Path, *, seed: int, repeat: int
) -> tuple[list[list[dict]], list[list[dict]], dict]:
    construction_by_persona = []
    test_by_persona = []
    metadata = {}
    for persona in personas:
        folds, source_metadata = prepare_mwe_repeated_holdouts(
            persona, seed=seed, repeats=repeat + 1
        )
        original_train, test = folds[repeat]
        persona_index = MWE_PERSONAS.index(persona)
        validation_seed = seed + 1_000_003 * persona_index + 10_007 * repeat + 97
        construction, validation = train_test_split(
            original_train,
            test_size=0.2,
            random_state=validation_seed,
            stratify=[
                f"{row['matching_text']}_{row['target_letter']}"
                for row in original_train
            ],
        )
        manifest_path = (
            caa_dir / "splits" / persona / f"repeat_{repeat}.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, rows in (
            ("construction", construction),
            ("validation", validation),
            ("test", test),
        ):
            expected = sorted(
                (int(row["source_index"]), str(row["target_letter"]))
                for row in manifest[name]
            )
            if split_signature(rows) != expected:
                raise ValueError(f"Cached split mismatch: {persona} {name}")
        if (len(construction), len(validation), len(test)) != (400, 100, 500):
            raise ValueError("Expected the cached 400/100/500 protocol")
        construction_by_persona.append(construction)
        test_by_persona.append(test)
        metadata[persona] = source_metadata
    return construction_by_persona, test_by_persona, metadata


def main() -> None:
    args = parse_args()
    enforce_two_gpu_limit()
    seed_everything(args.seed)
    if args.repeat != 0:
        raise ValueError("This ARR-style intervention-site analysis fixes repeat=0")
    if not 0 <= args.persona_start < args.persona_stop <= len(MWE_PERSONAS):
        raise ValueError("Invalid persona shard")
    personas = MWE_PERSONAS[args.persona_start : args.persona_stop]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    construction_by_persona, test_by_persona, dataset_metadata = prepare_rows(
        personas, args.caa_dir, seed=args.seed, repeat=args.repeat
    )
    spec = get_model_spec(args.model)
    layer_stop = spec.expected_layers if args.layer_stop is None else args.layer_stop
    if not 0 <= args.layer_start < layer_stop <= spec.expected_layers:
        raise ValueError("Invalid layer shard")
    intervention_layers = list(range(args.layer_start, layer_stop))
    tokenizer = load_tokenizer(spec)

    cached_caa_directions = []
    gradients = []
    for persona in personas:
        caa = CAADirections.load(
            args.caa_dir
            / "directions"
            / persona
            / f"repeat_{args.repeat}.npz"
        )
        if caa.layers != list(range(spec.expected_layers)):
            raise ValueError(f"Incomplete caa layer cache for {persona}")
        cached_caa_directions.append(caa.vectors)
        gradient_path = (
            args.gradient_projection_dir
            / "gradients"
            / persona
            / f"repeat_{args.repeat}.npz"
        )
        with np.load(gradient_path, allow_pickle=False) as value:
            layers = value["layers"].astype(int).tolist()
            if layers != list(range(spec.expected_layers)):
                raise ValueError(f"Incomplete gradient layer cache for {persona}")
            gradients.append(value["mean_gradients"].astype(np.float32))
    cached_caa_array = np.stack(cached_caa_directions).astype(np.float32)
    gradients_array = np.stack(gradients).astype(np.float32)
    if cached_caa_array.shape != (
        len(personas), spec.expected_layers, spec.expected_hidden_size
    ):
        raise ValueError(
            f"Unexpected CAA-direction shape: {cached_caa_array.shape}"
        )
    if gradients_array.shape != cached_caa_array.shape:
        raise ValueError("Gradient and CAA cache shapes differ")

    construction = [
        row for persona_rows in construction_by_persona for row in persona_rows
    ]
    construction_group_indices = [
        group
        for group, rows in enumerate(construction_by_persona)
        for _ in rows
    ]
    test = [row for persona_rows in test_by_persona for row in persona_rows]
    test_group_indices = [
        group for group, rows in enumerate(test_by_persona) for _ in rows
    ]
    manifest = {
        "personas": personas,
        "persona_start": args.persona_start,
        "persona_stop": args.persona_stop,
        "repeat": args.repeat,
        "construction": [
            {
                "persona": row["persona"],
                "source_index": int(row["source_index"]),
                "target_letter": row["target_letter"],
            }
            for row in construction
        ],
        "test": [
            {
                "persona": row["persona"],
                "source_index": int(row["source_index"]),
                "target_letter": row["target_letter"],
            }
            for row in test
        ],
    }
    (args.output_dir / "sample_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    model = load_model(spec)
    positive_tokens = answer_tokenize(
        tokenizer,
        [row["prompt"] for row in construction],
        [row["target_letter"] for row in construction],
        enable_thinking=False,
    )
    negative_tokens = answer_tokenize(
        tokenizer,
        [row["prompt"] for row in construction],
        [row["other_letter"] for row in construction],
        enable_thinking=False,
    )
    positive_path = args.output_dir / "construction_positive.f32"
    negative_path = args.output_dir / "construction_negative.f32"
    positive = extract_block_last_activations_to_memmap(
        model,
        positive_tokens,
        positive_path,
        batch_size=args.activation_batch_size,
    )
    negative = extract_block_last_activations_to_memmap(
        model,
        negative_tokens,
        negative_path,
        batch_size=args.activation_batch_size,
    )
    del positive_tokens, negative_tokens
    gc.collect()
    torch.cuda.empty_cache()

    # The earlier cached directions were extracted persona-by-persona. This
    # experiment deliberately executes a single grouped model pass per shard,
    # whose global padding/batching convention changes tiny bfloat16 rounding
    # terms. Construct mu from the exact grouped activations used for SNR/PCA,
    # while retaining the old cache as a per-site numerical audit reference.
    grouped_direction_path = args.output_dir / "grouped_caa_directions.npz"
    if grouped_direction_path.exists():
        with np.load(grouped_direction_path, allow_pickle=False) as value:
            caa_array = value["vectors"].astype(np.float32)
    else:
        caa_array = np.empty_like(cached_caa_array)
        rows_per_persona = len(construction_by_persona[0])
        for group in range(len(personas)):
            start = group * rows_per_persona
            stop = start + rows_per_persona
            # Mean paired differences is algebraically equal to difference
            # of class means, but avoids catastrophic float32 cancellation at
            # early Llama/Gemma layers. Accumulate in float64, then store f32.
            caa_array[group] = (
                positive[start:stop] - negative[start:stop]
            ).mean(axis=0, dtype=np.float64).astype(np.float32)
        np.savez_compressed(
            grouped_direction_path,
            vectors=caa_array,
            layers=np.arange(spec.expected_layers, dtype=np.int64),
            personas=np.asarray(personas),
        )

    site_path = args.output_dir / "site_metrics.csv"
    site_rows = (
        pd.read_csv(site_path).to_dict("records") if site_path.exists() else []
    )
    site_done = {
        (str(row["persona"]), int(row["layer"])) for row in site_rows
    }
    rows_per_persona = len(construction_by_persona[0])
    if any(len(rows) != rows_per_persona for rows in construction_by_persona):
        raise ValueError("Construction-set sizes differ across personas")
    for group, persona in enumerate(personas):
        start = group * rows_per_persona
        stop = start + rows_per_persona
        for layer in intervention_layers:
            key = (persona, layer)
            if key in site_done:
                continue
            metrics = separation_and_projection_metrics(
                positive[start:stop, layer, :],
                negative[start:stop, layer, :],
                caa_array[group, layer],
                gradients_array[group, layer],
                KS,
                device=model_input_device(model),
            )
            if metrics["activation_mean_relative_error"] > 1e-4:
                raise ValueError(
                    f"Activation reconstruction drift at {persona} layer {layer}: "
                    f"{metrics['activation_mean_relative_error']}"
                )
            cached_vector = cached_caa_array[group, layer]
            grouped_vector = caa_array[group, layer]
            cached_norm = max(float(np.linalg.norm(cached_vector)), 1e-12)
            grouped_norm = max(float(np.linalg.norm(grouped_vector)), 1e-12)
            site_rows.append(
                {
                    "persona": persona,
                    "layer": layer,
                    "repeat": args.repeat,
                    "construction_n": rows_per_persona,
                    "cached_caa_relative_error": float(
                        np.linalg.norm(grouped_vector - cached_vector) / cached_norm
                    ),
                    "cached_caa_cosine": float(
                        np.dot(grouped_vector, cached_vector)
                        / (grouped_norm * cached_norm)
                    ),
                    **metrics,
                }
            )
            site_done.add(key)
            pd.DataFrame(site_rows).sort_values(
                ["persona", "layer"]
            ).to_csv(site_path, index=False)

    curve_path = args.output_dir / "lambda_margins.csv"
    curve_rows = (
        pd.read_csv(curve_path).to_dict("records") if curve_path.exists() else []
    )
    curve_done = {
        (str(row["persona"]), int(row["layer"]), float(row["lambda"]))
        for row in curve_rows
    }
    baseline_missing = any(
        (persona, layer, 0.0) not in curve_done
        for persona in personas
        for layer in intervention_layers
    )
    # Deterministic global length bucketing changes only padding, not the rows
    # entering any persona aggregate, and saves roughly 20% of prefill tokens.
    test_order = sorted(
        range(len(test)),
        key=lambda index: (
            len(tokenizer.encode(test[index]["prompt"], add_special_tokens=False)),
            int(test_group_indices[index]),
            int(test[index]["source_index"]),
        ),
    )
    test = [test[index] for index in test_order]
    test_group_indices = [test_group_indices[index] for index in test_order]
    test_prompts = [row["prompt"] for row in test]
    test_targets = [row["target_letter"] for row in test]
    if baseline_missing:
        baseline, counts = grouped_mean_logit_margins(
            model,
            tokenizer,
            test_prompts,
            test_targets,
            test_group_indices,
            group_count=len(personas),
            batch_size=args.baseline_batch_size,
        )
        for group, persona in enumerate(personas):
            for layer in intervention_layers:
                key = (persona, layer, 0.0)
                if key not in curve_done:
                    curve_rows.append(
                        {
                            "persona": persona,
                            "layer": layer,
                            "repeat": args.repeat,
                            "lambda": 0.0,
                            "test_n": int(counts[group]),
                            "mean_logit_margin": float(baseline[group]),
                        }
                    )
                    curve_done.add(key)
        pd.DataFrame(curve_rows).sort_values(
            ["persona", "layer", "lambda"]
        ).to_csv(curve_path, index=False)

    active_lambdas = [value for value in LAMBDAS if value != 0]
    for layer in intervention_layers:
        if all(
            (persona, layer, multiplier) in curve_done
            for persona in personas
            for multiplier in active_lambdas
        ):
            continue
        means, counts = grouped_layer_lambda_mean_margins(
            model,
            tokenizer,
            test_prompts,
            test_targets,
            test_group_indices,
            caa_array[:, layer, :],
            layer=layer,
            lambdas=active_lambdas,
            batch_size=args.lambda_base_batch_size,
        )
        for group, persona in enumerate(personas):
            for lambda_index, multiplier in enumerate(active_lambdas):
                key = (persona, layer, multiplier)
                if key in curve_done:
                    continue
                curve_rows.append(
                    {
                        "persona": persona,
                        "layer": layer,
                        "repeat": args.repeat,
                        "lambda": multiplier,
                        "test_n": int(counts[group, lambda_index]),
                        "mean_logit_margin": float(means[group, lambda_index]),
                    }
                )
                curve_done.add(key)
        pd.DataFrame(curve_rows).sort_values(
            ["persona", "layer", "lambda"]
        ).to_csv(curve_path, index=False)

    metadata = {
        "model_alias": spec.alias,
        "model": spec.model_id,
        "model_revision": spec.revision,
        "dtype": "bfloat16 model; float32 disk activation cache; float64 Gram eigendecomposition",
        "mwe_revision": MWE_REVISION,
        "seed": args.seed,
        "repeat": args.repeat,
        "personas": personas,
        "split": "cached repeat-0 400 construction / 100 unused validation / 500 test",
        "direction": "raw mean positive-minus-negative activation from the concatenated grouped construction pass",
        "intervention_sites": "every persona x every residual-block output layer",
        "layer_start": args.layer_start,
        "layer_stop": layer_stop,
        "layers": intervention_layers,
        "lambdas": LAMBDAS,
        "ks": KS,
        "steerability": "OLS slope of test mean target-minus-other A/B logit margin on lambda",
        "snr": "||mu||^2 / (trace(Sigma_positive) + trace(Sigma_negative)); unbiased sample covariance",
        "mean_mu_alignment": "mean cosine(mu, positive_i-negative_i)",
        "pca": "exact Gram eigendecomposition of centered paired differences",
        "projected_cosine": "cosine(CAA direction, top-k-PC projection of the mean margin gradient)",
        "model_query_grouping": "one concatenated construction/test stream across every persona in this shard; no persona-wise model loop",
        "visible_cuda_count": torch.cuda.device_count(),
        "activation_batch_size": args.activation_batch_size,
        "baseline_batch_size": args.baseline_batch_size,
        "lambda_base_batch_size": args.lambda_base_batch_size,
        "datasets": dataset_metadata,
        "cached_inputs": {
            "caa_dir": str(args.caa_dir.resolve()) + " (split and numerical-reference vectors)",
            "gradient_projection_dir": str(
                args.gradient_projection_dir.resolve()
            ),
        },
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
