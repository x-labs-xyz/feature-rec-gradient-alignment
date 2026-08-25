#!/usr/bin/env python
"""Five-repeat 50/50 persona-MWE baseline and angular-steering evaluation."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gradient_alignment_personas.core import (
    Direction,
    answer_tokenize,
    angular_hooks,
    enforce_two_gpu_limit,
    extract_direction,
    extract_last_activations,
    logit_margins,
    seed_everything,
)
from gradient_alignment_personas.data import MWE_PERSONAS, MWE_REVISION, prepare_mwe_repeated_holdouts
from gradient_alignment_personas.models import get_model_spec, load_model, load_tokenizer
from gradient_alignment_personas.protocol import ANGLES_DEGREES, REPEATS, SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    parser.add_argument("--personas", nargs="+", default=None)
    parser.add_argument("--persona-start", type=int, default=0)
    parser.add_argument("--persona-stop", type=int, default=len(MWE_PERSONAS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--angles", nargs="+", type=float, default=list(ANGLES_DEGREES))
    parser.add_argument("--extraction-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    return parser.parse_args()


def write_results(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).to_json(path, orient="records", lines=True)


def normalized_angle(value: float | None) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def main() -> None:
    args = parse_args()
    enforce_two_gpu_limit()
    seed_everything(args.seed)
    if sorted(set(args.angles)) != list(ANGLES_DEGREES):
        raise ValueError("This comparison requires angles 0,45,...,315")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    directions_dir = args.output_dir / "directions"
    splits_dir = args.output_dir / "splits"
    directions_dir.mkdir(exist_ok=True)
    splits_dir.mkdir(exist_ok=True)

    personas = args.personas or MWE_PERSONAS[args.persona_start : args.persona_stop]
    unknown = sorted(set(personas) - set(MWE_PERSONAS))
    if unknown:
        raise ValueError(f"Unknown personas: {unknown}")

    results_path = args.output_dir / "fold_results.jsonl"
    if results_path.exists():
        result_rows = pd.read_json(results_path, lines=True).to_dict("records")
    else:
        result_rows = []
    completed = {
        (
            row["persona"],
            int(row["repeat"]),
            row["condition"],
            normalized_angle(row.get("angle")),
        )
        for row in result_rows
    }

    model_spec = get_model_spec(args.model)
    tokenizer = load_tokenizer(model_spec)
    model = load_model(model_spec)

    dataset_metadata: dict[str, dict] = {}
    direction_metadata: dict[str, dict] = {}
    for persona in personas:
        folds, source_metadata = prepare_mwe_repeated_holdouts(
            persona, seed=args.seed, repeats=args.repeats
        )
        dataset_metadata[persona] = source_metadata
        persona_split_dir = splits_dir / persona
        persona_direction_dir = directions_dir / persona
        persona_split_dir.mkdir(exist_ok=True)
        persona_direction_dir.mkdir(exist_ok=True)

        for repeat, (train, test) in enumerate(folds):
            split_manifest = {
                "persona": persona,
                "repeat": repeat,
                "seed": args.seed,
                "train": [
                    {"source_index": row["source_index"], "target_letter": row["target_letter"]}
                    for row in train
                ],
                "test": [
                    {"source_index": row["source_index"], "target_letter": row["target_letter"]}
                    for row in test
                ],
            }
            (persona_split_dir / f"repeat_{repeat}.json").write_text(
                json.dumps(split_manifest, indent=2), encoding="utf-8"
            )

            direction_path = persona_direction_dir / f"repeat_{repeat}.npz"
            if direction_path.exists():
                direction = Direction.load(direction_path)
            else:
                positive_tokens = answer_tokenize(
                    tokenizer,
                    [row["prompt"] for row in train],
                    [row["target_letter"] for row in train],
                    enable_thinking=False,
                )
                negative_tokens = answer_tokenize(
                    tokenizer,
                    [row["prompt"] for row in train],
                    [row["other_letter"] for row in train],
                    enable_thinking=False,
                )
                positive = extract_last_activations(
                    model, positive_tokens, batch_size=args.extraction_batch_size
                )
                negative = extract_last_activations(
                    model, negative_tokens, batch_size=args.extraction_batch_size
                )
                direction = extract_direction(positive, negative)
                direction.save(direction_path)
                del positive, negative, positive_tokens, negative_tokens
                gc.collect()
                torch.cuda.empty_cache()

            direction_key = f"{persona}/repeat_{repeat}"
            direction_metadata[direction_key] = {
                "selected_layer": direction.selected_layer,
                "selected_position": direction.selected_position,
                "direction_file": str(direction_path.resolve()),
                "train_n": len(train),
                "test_n": len(test),
            }

            prompts = [row["prompt"] for row in test]
            targets = [row["target_letter"] for row in test]
            conditions: list[tuple[str, float | None, list]] = [("baseline", None, [])]
            conditions.extend(
                (
                    "steered",
                    angle,
                    angular_hooks(
                        model,
                        direction,
                        angle,
                        temporal_scope="all_tokens",
                        plane="fixed",
                        adaptive=True,
                    ),
                )
                for angle in args.angles
            )
            for condition, angle, hooks in conditions:
                key = (persona, repeat, condition, normalized_angle(angle))
                if key in completed:
                    continue
                margins = np.asarray(
                    logit_margins(
                        model,
                        tokenizer,
                        prompts,
                        targets,
                        hooks=hooks,
                        batch_size=args.eval_batch_size,
                        enable_thinking=False,
                    ),
                    dtype=np.float64,
                )
                row = {
                    "persona": persona,
                    "repeat": repeat,
                    "condition": condition,
                    "angle": angle,
                    "n": len(margins),
                    "correct": int((margins > 0).sum()),
                    "accuracy": float((margins > 0).mean()),
                    "mean_logit_margin": float(margins.mean()),
                    "median_logit_margin": float(np.median(margins)),
                }
                result_rows.append(row)
                completed.add(key)
                write_results(result_rows, results_path)

            metadata = {
                "model_alias": model_spec.alias,
                "model": model_spec.model_id,
                "model_revision": model_spec.revision,
                "dtype": "bfloat16",
                "mwe_revision": MWE_REVISION,
                "personas_run": personas,
                "seed": args.seed,
                "repeats": args.repeats,
                "split": "five stratified repeated 50/50 holdouts",
                "angles": args.angles,
                "accuracy": "forced-choice target A/B logit greater than other A/B logit",
                "plane": "fixed Span(d_feat, centered PCA PC0)",
                "adaptive": True,
                "temporal_scope": "all input tokens; no decode needed for next-token accuracy",
                "extraction_batch_size": args.extraction_batch_size,
                "evaluation_batch_size": args.eval_batch_size,
                "visible_cuda_count": torch.cuda.device_count(),
                "datasets": dataset_metadata,
                "directions": direction_metadata,
            }
            (args.output_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

    print(pd.DataFrame(result_rows).tail(20).to_string(index=False))


if __name__ == "__main__":
    main()
