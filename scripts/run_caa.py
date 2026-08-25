#!/usr/bin/env python
"""Five-repeat persona CAA evaluation with validation-selected intervention layers."""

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
    caa_hooks,
    answer_tokenize,
    enforce_two_gpu_limit,
    extract_caa_directions,
    extract_last_activations,
    logit_margins,
    model_num_hidden_layers,
    seed_everything,
)
from gradient_alignment_personas.data import MWE_PERSONAS, MWE_REVISION, prepare_mwe_repeated_holdouts
from gradient_alignment_personas.models import get_model_spec, load_model, load_tokenizer
from gradient_alignment_personas.protocol import CAA_LAMBDAS, REPEATS, SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    parser.add_argument("--angular-dir", type=Path, default=None)
    parser.add_argument("--personas", nargs="+", default=None)
    parser.add_argument("--persona-start", type=int, default=0)
    parser.add_argument("--persona-stop", type=int, default=len(MWE_PERSONAS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--lambdas", nargs="+", type=float, default=list(CAA_LAMBDAS))
    parser.add_argument("--layer-candidates", nargs="+", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--extraction-batch-size", type=int, default=32)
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


def choose_row(rows: list[dict], parameter: str) -> dict:
    """Maximize validation accuracy, then margin; prefer smaller parameter."""
    return max(
        rows,
        key=lambda row: (
            row["accuracy"],
            row["mean_logit_margin"],
            -float(row[parameter]),
        ),
    )


def main() -> None:
    args = parse_args()
    enforce_two_gpu_limit()
    seed_everything(args.seed)
    if sorted(set(args.lambdas)) != list(CAA_LAMBDAS):
        raise ValueError("This comparison is preregistered for lambda in {0,1,2,3,4,5}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    directions_dir = args.output_dir / "directions"
    splits_dir = args.output_dir / "splits"
    directions_dir.mkdir(exist_ok=True)
    splits_dir.mkdir(exist_ok=True)

    personas = args.personas or MWE_PERSONAS[args.persona_start : args.persona_stop]
    unknown = sorted(set(personas) - set(MWE_PERSONAS))
    if unknown:
        raise ValueError(f"Unknown personas: {unknown}")

    layer_path = args.output_dir / "layer_validation.jsonl"
    lambda_path = args.output_dir / "lambda_validation.jsonl"
    test_path = args.output_dir / "test_results.jsonl"
    layer_rows, lambda_rows, test_rows = map(read_rows, (layer_path, lambda_path, test_path))
    layer_done = {(r["persona"], int(r["repeat"]), int(r["layer"])) for r in layer_rows}
    lambda_done = {
        (r["persona"], int(r["repeat"]), int(r["layer"]), float(r["lambda"]))
        for r in lambda_rows
    }
    test_done = {(r["persona"], int(r["repeat"]), float(r["lambda"])) for r in test_rows}

    model_spec = get_model_spec(args.model)
    tokenizer = load_tokenizer(model_spec)
    model = load_model(model_spec)
    num_hidden_layers = model_num_hidden_layers(model)
    layer_candidates = args.layer_candidates or list(range(num_hidden_layers))
    if len(set(layer_candidates)) != len(layer_candidates):
        raise ValueError("Layer candidates must be unique")
    if any(layer < 0 or layer >= num_hidden_layers for layer in layer_candidates):
        raise ValueError("A layer candidate is outside the model")

    baseline_cache: dict[tuple[str, int], dict] = {}
    if 0.0 in args.lambdas and args.angular_dir is not None:
        angular_fold_path = args.angular_dir / "fold_results.csv"
        if angular_fold_path.is_file():
            angular_folds = pd.read_csv(angular_fold_path)
            baseline_cache = {
                (str(row.persona), int(row.repeat)): {
                    "n": int(row.n), "correct": int(row.correct),
                    "accuracy": float(row.accuracy),
                    "mean_logit_margin": float(row.mean_logit_margin),
                    "median_logit_margin": float(row.median_logit_margin),
                }
                for row in angular_folds[
                    angular_folds.condition.eq("baseline")
                    & angular_folds.persona.isin(personas)
                ].itertuples(index=False)
            }
        else:
            raise FileNotFoundError(angular_fold_path)

    dataset_metadata: dict[str, dict] = {}
    selection_metadata: dict[str, dict] = {}
    for persona in personas:
        folds, source_metadata = prepare_mwe_repeated_holdouts(
            persona, seed=args.seed, repeats=args.repeats
        )
        dataset_metadata[persona] = source_metadata
        persona_split_dir = splits_dir / persona
        persona_direction_dir = directions_dir / persona
        persona_split_dir.mkdir(exist_ok=True)
        persona_direction_dir.mkdir(exist_ok=True)

        persona_index = MWE_PERSONAS.index(persona)
        for repeat, (original_train, test) in enumerate(folds):
            validation_seed = args.seed + 1_000_003 * persona_index + 10_007 * repeat + 97
            construction, validation = train_test_split(
                original_train,
                test_size=args.validation_fraction,
                random_state=validation_seed,
                stratify=[f"{row['matching_text']}_{row['target_letter']}" for row in original_train],
            )
            if (len(construction), len(validation), len(test)) != (400, 100, 500):
                raise ValueError("Expected 400/100/500 construction/validation/test")
            for name, rows, expected_a in (
                ("construction", construction, 200),
                ("validation", validation, 50),
                ("test", test, 250),
            ):
                if sum(row["target_letter"] == "A" for row in rows) != expected_a:
                    raise ValueError(f"Unbalanced A/B in {persona} repeat {repeat} {name}")

            manifest = {
                "persona": persona,
                "repeat": repeat,
                "outer_seed": args.seed,
                "validation_seed": validation_seed,
                "construction": [
                    {"source_index": r["source_index"], "target_letter": r["target_letter"]}
                    for r in construction
                ],
                "validation": [
                    {"source_index": r["source_index"], "target_letter": r["target_letter"]}
                    for r in validation
                ],
                "test": [
                    {"source_index": r["source_index"], "target_letter": r["target_letter"]}
                    for r in test
                ],
            }
            (persona_split_dir / f"repeat_{repeat}.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

            direction_path = persona_direction_dir / f"repeat_{repeat}.npz"
            if direction_path.exists():
                directions = CAADirections.load(direction_path)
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
                positive = extract_last_activations(
                    model, positive_tokens, batch_size=args.extraction_batch_size
                )
                negative = extract_last_activations(
                    model, negative_tokens, batch_size=args.extraction_batch_size
                )
                directions = extract_caa_directions(positive, negative)
                directions.save(direction_path)
                del positive, negative, positive_tokens, negative_tokens
                gc.collect()
                torch.cuda.empty_cache()

            validation_prompts = [row["prompt"] for row in validation]
            validation_targets = [row["target_letter"] for row in validation]
            for layer in layer_candidates:
                key = (persona, repeat, layer)
                if key in layer_done:
                    continue
                margins = logit_margins(
                    model,
                    tokenizer,
                    validation_prompts,
                    validation_targets,
                    hooks=caa_hooks(model, directions.vector(layer), layer, 1.0),
                    batch_size=args.eval_batch_size,
                    enable_thinking=False,
                )
                row = {"persona": persona, "repeat": repeat, "layer": layer, "lambda": 1.0}
                row.update(summarize_margins(margins))
                layer_rows.append(row)
                layer_done.add(key)
                write_rows(layer_rows, layer_path)

            candidates = [
                row
                for row in layer_rows
                if row["persona"] == persona
                and int(row["repeat"]) == repeat
                and int(row["layer"]) in layer_candidates
            ]
            if len(candidates) != len(layer_candidates):
                raise ValueError("Layer validation is incomplete")
            selected_layer = int(choose_row(candidates, "layer")["layer"])
            selected_vector = directions.vector(selected_layer)

            for multiplier in args.lambdas:
                key = (persona, repeat, selected_layer, float(multiplier))
                if key in lambda_done:
                    continue
                hooks = [] if multiplier == 0 else caa_hooks(
                    model, selected_vector, selected_layer, multiplier
                )
                margins = logit_margins(
                    model,
                    tokenizer,
                    validation_prompts,
                    validation_targets,
                    hooks=hooks,
                    batch_size=args.eval_batch_size,
                    enable_thinking=False,
                )
                row = {
                    "persona": persona,
                    "repeat": repeat,
                    "layer": selected_layer,
                    "lambda": float(multiplier),
                }
                row.update(summarize_margins(margins))
                lambda_rows.append(row)
                lambda_done.add(key)
                write_rows(lambda_rows, lambda_path)

            lambda_candidates = [
                row
                for row in lambda_rows
                if row["persona"] == persona
                and int(row["repeat"]) == repeat
                and int(row["layer"]) == selected_layer
            ]
            if len(lambda_candidates) != len(args.lambdas):
                raise ValueError("Lambda validation is incomplete")
            selected_lambda = float(choose_row(lambda_candidates, "lambda")["lambda"])

            test_prompts = [row["prompt"] for row in test]
            test_targets = [row["target_letter"] for row in test]
            for multiplier in args.lambdas:
                key = (persona, repeat, float(multiplier))
                if key in test_done:
                    continue
                if multiplier == 0 and (persona, repeat) in baseline_cache:
                    summary = baseline_cache[(persona, repeat)]
                else:
                    hooks = [] if multiplier == 0 else caa_hooks(
                        model, selected_vector, selected_layer, multiplier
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
                    "persona": persona,
                    "repeat": repeat,
                    "condition": "baseline" if multiplier == 0 else "caa",
                    "lambda": float(multiplier),
                    "selected_layer": selected_layer,
                    "validation_selected_lambda": selected_lambda,
                }
                row.update(summary)
                test_rows.append(row)
                test_done.add(key)
                write_rows(test_rows, test_path)

            selection_metadata[f"{persona}/repeat_{repeat}"] = {
                "direction_file": str(direction_path.resolve()),
                "construction_n": len(construction),
                "validation_n": len(validation),
                "test_n": len(test),
                "selected_layer": selected_layer,
                "selected_lambda": selected_lambda,
                "selected_vector_l2_norm": float(np.linalg.norm(selected_vector)),
            }
            metadata = {
                "model_alias": model_spec.alias,
                "model": model_spec.model_id,
                "model_revision": model_spec.revision,
                "dtype": "bfloat16",
                "mwe_revision": MWE_REVISION,
                "personas_run": personas,
                "seed": args.seed,
                "repeats": args.repeats,
                "outer_split": "five stratified repeated 50/50 train/test holdouts",
                "inner_split": "outer train split into 400 construction / 100 validation",
                "layer_selection": "all residual-block outputs; maximize validation accuracy at lambda=1, then margin, then prefer lower layer",
                "lambda_selection": "at selected layer maximize validation accuracy, then margin, then prefer lower lambda",
                "lambdas": args.lambdas,
                "layer_candidates": layer_candidates,
                "direction": "raw mean(a_last(x,y+)-a_last(x,y-)); no normalization",
                "intervention": "h = h + lambda*v after one block; all prompt/decode tokens",
                "accuracy": "forced-choice target A/B logit greater than other A/B logit",
                "test_baseline": (
                    "reused exact angular fold baseline rows"
                    if baseline_cache else "computed directly without intervention"
                ),
                "angular_baseline_source": (
                    str(args.angular_dir.resolve()) if args.angular_dir else None
                ),
                "extraction_batch_size": args.extraction_batch_size,
                "evaluation_batch_size": args.eval_batch_size,
                "visible_cuda_count": torch.cuda.device_count(),
                "datasets": dataset_metadata,
                "selections": selection_metadata,
            }
            (args.output_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

    print(pd.DataFrame(test_rows).tail(20).to_string(index=False))


if __name__ == "__main__":
    main()
