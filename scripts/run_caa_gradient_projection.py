#!/usr/bin/env python
"""Five-repeat CAA evaluation with contrastive-subspace gradient projection."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from gradient_alignment_personas.core import (
    CAADirections,
    GradientProjectionDirections,
    caa_hooks,
    answer_tokenize,
    enforce_two_gpu_limit,
    extract_layer_last_activations,
    extract_mean_margin_gradients,
    logit_margins,
    model_input_device,
    model_num_hidden_layers,
    project_gradient_to_contrastive_pcs,
    seed_everything,
)
from gradient_alignment_personas.data import MWE_PERSONAS, MWE_REVISION, prepare_mwe_repeated_holdouts
from gradient_alignment_personas.models import get_model_spec, load_model, load_tokenizer
from gradient_alignment_personas.protocol import (
    CAA_LAMBDAS,
    PROJECTION_RANKS,
    REPEATS,
    SEED,
)


RAW_K = -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    parser.add_argument("--caa-dir", type=Path, required=True)
    parser.add_argument("--personas", nargs="+", default=None)
    parser.add_argument("--persona-start", type=int, default=0)
    parser.add_argument("--persona-stop", type=int, default=len(MWE_PERSONAS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--ks", nargs="+", type=int, default=list(PROJECTION_RANKS))
    parser.add_argument("--lambdas", nargs="+", type=float, default=list(CAA_LAMBDAS))
    parser.add_argument("--gradient-batch-size", type=int, default=2)
    parser.add_argument("--activation-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict]:
    return pd.read_json(path, lines=True).to_dict("records") if path.exists() else []


def write_rows(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).to_json(path, orient="records", lines=True)


def summarize_margins(margins: list[float]) -> dict:
    values = np.asarray(margins, dtype=np.float64)
    return {
        "n": len(values),
        "correct": int((values > 0).sum()),
        "accuracy": float((values > 0).mean()),
        "mean_logit_margin": float(values.mean()),
        "median_logit_margin": float(np.median(values)),
    }


def choose_lambda(rows: list[dict]) -> dict:
    return max(
        rows,
        key=lambda row: (
            row["accuracy"], row["mean_logit_margin"], -float(row["lambda"])
        ),
    )


def split_signature(rows: list[dict]) -> list[tuple[int, str]]:
    return sorted((int(row["source_index"]), str(row["target_letter"])) for row in rows)


def main() -> None:
    args = parse_args()
    enforce_two_gpu_limit()
    seed_everything(args.seed)
    if sorted(set(args.lambdas)) != list(CAA_LAMBDAS):
        raise ValueError("This comparison requires lambda in {0,1,2,3,4,5}")
    if sorted(set(args.ks)) != args.ks or args.ks != list(PROJECTION_RANKS):
        raise ValueError("This ablation is preregistered for k={1,4,16,64,256,399}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gradients_dir = args.output_dir / "gradients"
    directions_dir = args.output_dir / "directions"
    splits_dir = args.output_dir / "splits"
    for directory in (gradients_dir, directions_dir, splits_dir):
        directory.mkdir(exist_ok=True)

    personas = args.personas or MWE_PERSONAS[args.persona_start : args.persona_stop]
    if sorted(set(personas) - set(MWE_PERSONAS)):
        raise ValueError("An unknown persona was requested")

    layer_path = args.output_dir / "layer_validation.jsonl"
    hyper_path = args.output_dir / "hyper_validation.jsonl"
    test_path = args.output_dir / "test_results.jsonl"
    stats_path = args.output_dir / "projection_stats.jsonl"
    layer_rows, hyper_rows, test_rows, stats_rows = map(
        read_rows, (layer_path, hyper_path, test_path, stats_path)
    )
    layer_done = {
        (row["persona"], int(row["repeat"]), int(row["layer"])) for row in layer_rows
    }
    hyper_done = {
        (
            row["persona"], int(row["repeat"]), str(row["method"]),
            int(row["k"]), float(row["lambda"]),
        )
        for row in hyper_rows
    }
    test_done = {
        (row["persona"], int(row["repeat"]), str(row["method"]), int(row["k"]))
        for row in test_rows
    }
    stats_done = {
        (row["persona"], int(row["repeat"]), int(row["k"])) for row in stats_rows
    }

    model_spec = get_model_spec(args.model)
    tokenizer = load_tokenizer(model_spec)
    model = load_model(model_spec, for_activation_gradients=True)
    layers = list(range(model_num_hidden_layers(model)))
    caa_test = pd.read_csv(args.caa_dir / "test_results.csv")
    caa_baselines = {
        (str(row.persona), int(row.repeat)): {
            "n": int(row.n), "correct": int(row.correct),
            "accuracy": float(row.accuracy),
            "mean_logit_margin": float(row.mean_logit_margin),
            "median_logit_margin": float(row.median_logit_margin),
        }
        for row in caa_test[caa_test["lambda"].eq(0)].itertuples(index=False)
    }
    if any(
        (persona, repeat) not in caa_baselines
        for persona in personas for repeat in range(args.repeats)
    ):
        raise ValueError("CAA baseline rows do not cover every requested fold")

    dataset_metadata: dict[str, dict] = {}
    selection_metadata: dict[str, dict] = {}
    for persona in personas:
        folds, source_metadata = prepare_mwe_repeated_holdouts(
            persona, seed=args.seed, repeats=args.repeats
        )
        dataset_metadata[persona] = source_metadata
        for base in (gradients_dir, directions_dir, splits_dir):
            (base / persona).mkdir(exist_ok=True)
        persona_index = MWE_PERSONAS.index(persona)

        for repeat, (original_train, test) in enumerate(folds):
            validation_seed = args.seed + 1_000_003 * persona_index + 10_007 * repeat + 97
            construction, validation = train_test_split(
                original_train,
                test_size=0.2,
                random_state=validation_seed,
                stratify=[
                    f"{row['matching_text']}_{row['target_letter']}"
                    for row in original_train
                ],
            )
            if (len(construction), len(validation), len(test)) != (400, 100, 500):
                raise ValueError("Expected 400/100/500 construction/validation/test")
            source_manifest_path = (
                args.caa_dir / "splits" / persona / f"repeat_{repeat}.json"
            )
            source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
            for name, rows in (
                ("construction", construction), ("validation", validation), ("test", test)
            ):
                expected = sorted(
                    (int(row["source_index"]), str(row["target_letter"]))
                    for row in source_manifest[name]
                )
                if split_signature(rows) != expected:
                    raise ValueError(f"Split mismatch for {persona} repeat {repeat} {name}")
            shutil.copy2(
                source_manifest_path, splits_dir / persona / f"repeat_{repeat}.json"
            )

            caa = CAADirections.load(
                args.caa_dir / "directions" / persona / f"repeat_{repeat}.npz"
            )
            if caa.layers != layers:
                raise ValueError("Ordinary caa archive does not cover all block outputs")
            caa_norms = np.linalg.norm(caa.vectors, axis=1).astype(np.float32)

            gradient_path = gradients_dir / persona / f"repeat_{repeat}.npz"
            if gradient_path.exists():
                with np.load(gradient_path, allow_pickle=False) as value:
                    mean_gradients = value["mean_gradients"].astype(np.float32)
                    raw_vectors = value["raw_vectors"].astype(np.float32)
            else:
                mean_gradients = extract_mean_margin_gradients(
                    model,
                    tokenizer,
                    [row["prompt"] for row in construction],
                    [row["target_letter"] for row in construction],
                    batch_size=args.gradient_batch_size,
                    enable_thinking=False,
                )
                gradient_norms = np.linalg.norm(mean_gradients, axis=1)
                if (gradient_norms <= 1e-12).any():
                    raise ValueError("A mean gradient direction vanished")
                raw_vectors = (
                    mean_gradients
                    * (caa_norms / gradient_norms).reshape(-1, 1)
                ).astype(np.float32)
                np.savez_compressed(
                    gradient_path,
                    mean_gradients=mean_gradients,
                    raw_vectors=raw_vectors,
                    caa_norms=caa_norms,
                    layers=np.asarray(layers, dtype=np.int64),
                )

            validation_prompts = [row["prompt"] for row in validation]
            validation_targets = [row["target_letter"] for row in validation]
            for layer in layers:
                key = (persona, repeat, layer)
                if key in layer_done:
                    continue
                margins = logit_margins(
                    model,
                    tokenizer,
                    validation_prompts,
                    validation_targets,
                    hooks=caa_hooks(model, raw_vectors[layer], layer, 1.0),
                    batch_size=args.eval_batch_size,
                    enable_thinking=False,
                )
                row = {
                    "persona": persona, "repeat": repeat, "method": "raw_gradient",
                    "k": RAW_K, "layer": layer, "lambda": 1.0,
                }
                row.update(summarize_margins(margins))
                layer_rows.append(row)
                layer_done.add(key)
                write_rows(layer_rows, layer_path)

            candidates = [
                row for row in layer_rows
                if row["persona"] == persona and int(row["repeat"]) == repeat
            ]
            if len(candidates) != len(layers):
                raise ValueError("Raw-gradient layer validation is incomplete")
            selected_layer = int(
                max(
                    candidates,
                    key=lambda row: (
                        row["accuracy"], row["mean_logit_margin"], -int(row["layer"])
                    ),
                )["layer"]
            )

            direction_path = directions_dir / persona / f"repeat_{repeat}.npz"
            if direction_path.exists():
                directions = GradientProjectionDirections.load(direction_path)
                if directions.selected_layer != selected_layer or directions.ks != args.ks:
                    raise ValueError("Saved gradient projection selection is inconsistent")
            else:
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
                positive = extract_layer_last_activations(
                    model,
                    positive_tokens,
                    layer=selected_layer,
                    batch_size=args.activation_batch_size,
                )
                negative = extract_layer_last_activations(
                    model,
                    negative_tokens,
                    layer=selected_layer,
                    batch_size=args.activation_batch_size,
                )
                differences = (positive.float() - negative.float()).numpy()
                loaded_mean = caa.vector(selected_layer)
                mean_relative_error = float(
                    np.linalg.norm(differences.mean(axis=0) - loaded_mean)
                    / max(np.linalg.norm(loaded_mean), 1e-12)
                )
                if mean_relative_error > 2e-3:
                    raise ValueError(
                        f"Re-extracted contrastive mean drifted: {mean_relative_error}"
                    )
                projected, retained, explained, projection_norms = (
                    project_gradient_to_contrastive_pcs(
                        mean_gradients[selected_layer],
                        differences,
                        args.ks,
                        target_norm=float(caa_norms[selected_layer]),
                        device=model_input_device(model),
                    )
                )
                directions = GradientProjectionDirections(
                    raw_vectors=raw_vectors,
                    mean_gradients=mean_gradients,
                    caa_norms=caa_norms,
                    layers=layers,
                    selected_layer=selected_layer,
                    ks=args.ks,
                    projected_vectors=projected,
                    retained_gradient_fraction=retained,
                    explained_variance_fraction=explained,
                    projection_norms=projection_norms,
                    activation_mean_relative_error=mean_relative_error,
                )
                directions.save(direction_path)
                del positive_tokens, negative_tokens, positive, negative, differences
                gc.collect()
                torch.cuda.empty_cache()

            for k, retained, explained, projection_norm in zip(
                directions.ks,
                directions.retained_gradient_fraction,
                directions.explained_variance_fraction,
                directions.projection_norms,
                strict=True,
            ):
                key = (persona, repeat, k)
                if key not in stats_done:
                    stats_rows.append(
                        {
                            "persona": persona, "repeat": repeat,
                            "selected_layer": selected_layer, "k": k,
                            "retained_gradient_fraction": float(retained),
                            "explained_variance_fraction": float(explained),
                            "projection_norm_before_rescale": float(projection_norm),
                            "direction_l2_norm": float(
                                np.linalg.norm(directions.projected_vector(k))
                            ),
                            "caa_direction_l2_norm": float(caa_norms[selected_layer]),
                            "activation_mean_relative_error": float(
                                directions.activation_mean_relative_error
                            ),
                        }
                    )
                    stats_done.add(key)
                    write_rows(stats_rows, stats_path)

            configurations = [("raw_gradient", RAW_K, raw_vectors[selected_layer])] + [
                ("gradient_projection", k, directions.projected_vector(k)) for k in args.ks
            ]
            baseline_validation = None
            for method, k, vector in configurations:
                for multiplier in args.lambdas:
                    key = (persona, repeat, method, k, float(multiplier))
                    if key in hyper_done:
                        continue
                    if multiplier == 0 and baseline_validation is not None:
                        summary = baseline_validation
                    elif (
                        method == "raw_gradient" and multiplier == 1
                    ):
                        source = next(
                            row for row in candidates if int(row["layer"]) == selected_layer
                        )
                        summary = {
                            name: source[name]
                            for name in (
                                "n", "correct", "accuracy", "mean_logit_margin",
                                "median_logit_margin",
                            )
                        }
                    else:
                        hooks = [] if multiplier == 0 else caa_hooks(
                            model, vector, selected_layer, multiplier
                        )
                        summary = summarize_margins(
                            logit_margins(
                                model,
                                tokenizer,
                                validation_prompts,
                                validation_targets,
                                hooks=hooks,
                                batch_size=args.eval_batch_size,
                                enable_thinking=False,
                            )
                        )
                    if multiplier == 0:
                        baseline_validation = summary
                    row = {
                        "persona": persona, "repeat": repeat, "method": method,
                        "k": k, "layer": selected_layer, "lambda": float(multiplier),
                    }
                    row.update(summary)
                    hyper_rows.append(row)
                    hyper_done.add(key)
                    write_rows(hyper_rows, hyper_path)

            fold_hyper = [
                row for row in hyper_rows
                if row["persona"] == persona and int(row["repeat"]) == repeat
            ]
            expected_hyper = len(configurations) * len(args.lambdas)
            if len(fold_hyper) != expected_hyper:
                raise ValueError("Gradient hyperparameter validation is incomplete")
            best_by_configuration: dict[tuple[str, int], dict] = {}
            for method, k, _ in configurations:
                rows = [
                    row for row in fold_hyper
                    if row["method"] == method and int(row["k"]) == k
                ]
                best_by_configuration[(method, k)] = choose_lambda(rows)
            selected_projected = max(
                [best_by_configuration[("gradient_projection", k)] for k in args.ks],
                key=lambda row: (
                    row["accuracy"], row["mean_logit_margin"],
                    -int(row["k"]), -float(row["lambda"]),
                ),
            )
            selected_k = int(selected_projected["k"])

            test_prompts = [row["prompt"] for row in test]
            test_targets = [row["target_letter"] for row in test]
            test_configurations = [("baseline", 0, 0.0, None)]
            raw_best = best_by_configuration[("raw_gradient", RAW_K)]
            test_configurations.append(
                (
                    "raw_gradient", RAW_K, float(raw_best["lambda"]),
                    raw_vectors[selected_layer],
                )
            )
            for k in args.ks:
                best = best_by_configuration[("gradient_projection", k)]
                test_configurations.append(
                    (
                        "gradient_projection", k, float(best["lambda"]),
                        directions.projected_vector(k),
                    )
                )

            for method, k, multiplier, vector in test_configurations:
                key = (persona, repeat, method, k)
                if key in test_done:
                    continue
                if method == "baseline":
                    summary = caa_baselines[(persona, repeat)]
                else:
                    hooks = caa_hooks(
                        model, vector, selected_layer, multiplier
                    )
                    summary = summarize_margins(logit_margins(
                        model,
                        tokenizer,
                        test_prompts,
                        test_targets,
                        hooks=hooks,
                        batch_size=args.eval_batch_size,
                        enable_thinking=False,
                    ))
                row = {
                    "persona": persona, "repeat": repeat, "method": method,
                    "k": k, "lambda": float(multiplier),
                    "selected_layer": selected_layer,
                    "validation_selected_k": selected_k,
                    "is_validation_selected_k": method == "gradient_projection" and k == selected_k,
                }
                row.update(summary)
                test_rows.append(row)
                test_done.add(key)
                write_rows(test_rows, test_path)

            selection_metadata[f"{persona}/repeat_{repeat}"] = {
                "gradient_file": str(gradient_path.resolve()),
                "direction_file": str(direction_path.resolve()),
                "selected_layer_from_raw_gradient_lambda_1": selected_layer,
                "selected_projected_k": selected_k,
                "selected_projected_lambda": float(selected_projected["lambda"]),
                "selected_raw_lambda": float(raw_best["lambda"]),
                "activation_mean_relative_error": directions.activation_mean_relative_error,
            }
            metadata = {
                "method_name": "CAA with gradient projection",
                "model_alias": model_spec.alias,
                "model": model_spec.model_id,
                "model_revision": model_spec.revision,
                "dtype": "bfloat16 forward/backward; float32 PCA",
                "mwe_revision": MWE_REVISION,
                "personas_run": personas,
                "seed": args.seed,
                "repeats": args.repeats,
                "splits": "exact caa experiment 400 construction / 100 validation / 500 test",
                "gradient": "mean d(logit(target A/B)-logit(other A/B))/d(final-prompt block output)",
                "layer_selection": "raw mean gradient norm-matched to the CAA direction; validation lambda=1; accuracy, margin, lower layer",
                "pca": "exact SVD of centered per-example paired answer-token activation differences at selected layer",
                "ks": args.ks,
                "projection_scaling": "each projected gradient is rescaled to the selected-layer CAA-direction L2 norm",
                "hyper_selection": "for each k select lambda on validation; then select k by accuracy, margin, lower k/lambda",
                "lambdas": args.lambdas,
                "intervention": "one selected block output; h=h+lambda*v; all prompt/decode tokens",
                "raw_control": "unprojected mean gradient, norm-matched; excluded from projected-rank selection",
                "test_baseline": "reused exact caa fold baseline row",
                "visible_cuda_count": torch.cuda.device_count(),
                "gradient_batch_size": args.gradient_batch_size,
                "activation_batch_size": args.activation_batch_size,
                "evaluation_batch_size": args.eval_batch_size,
                "datasets": dataset_metadata,
                "selections": selection_metadata,
            }
            (args.output_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

    print(pd.DataFrame(test_rows).tail(24).to_string(index=False))


if __name__ == "__main__":
    main()
