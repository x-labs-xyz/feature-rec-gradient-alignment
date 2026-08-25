#!/usr/bin/env python
"""Five-repeat masked angular steering with a consensus gradient axis."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gradient_alignment_personas.core import (
    Direction,
    angular_hooks,
    enforce_two_gpu_limit,
    extract_consensus_gradient_direction,
    extract_mean_margin_gradients_at_activation_sites,
    logit_margins,
    seed_everything,
)
from gradient_alignment_personas.data import (
    MWE_PERSONAS,
    MWE_REVISION,
    prepare_mwe_repeated_holdouts,
)
from gradient_alignment_personas.models import get_model_spec, load_model, load_tokenizer
from gradient_alignment_personas.protocol import ANGLES_DEGREES, REPEATS, SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    parser.add_argument("--angular-dir", type=Path, required=True)
    parser.add_argument("--personas", nargs="+", default=None)
    parser.add_argument("--persona-start", type=int, default=0)
    parser.add_argument("--persona-stop", type=int, default=len(MWE_PERSONAS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--angles", nargs="+", type=float, default=list(ANGLES_DEGREES))
    parser.add_argument("--gradient-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict]:
    return pd.read_json(path, lines=True).to_dict("records") if path.exists() else []


def write_rows(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).to_json(path, orient="records", lines=True)


def normalized_angle(value: float | None) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def split_signature(rows: list[dict]) -> list[tuple[int, str]]:
    return sorted((int(row["source_index"]), str(row["target_letter"])) for row in rows)


def main() -> None:
    args = parse_args()
    enforce_two_gpu_limit()
    seed_everything(args.seed)
    if sorted(set(args.angles)) != list(ANGLES_DEGREES):
        raise ValueError("This comparison requires angles 0,45,...,315")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gradients_dir = args.output_dir / "gradients"
    directions_dir = args.output_dir / "directions"
    splits_dir = args.output_dir / "splits"
    for directory in (gradients_dir, directions_dir, splits_dir):
        directory.mkdir(exist_ok=True)

    personas = args.personas or MWE_PERSONAS[args.persona_start : args.persona_stop]
    unknown = sorted(set(personas) - set(MWE_PERSONAS))
    if unknown:
        raise ValueError(f"Unknown personas: {unknown}")

    results_path = args.output_dir / "fold_results.jsonl"
    result_rows = read_rows(results_path)
    completed = {
        (row["persona"], int(row["repeat"]), row["condition"], normalized_angle(row.get("angle")))
        for row in result_rows
    }
    classical_folds = pd.read_csv(args.angular_dir / "fold_results.csv")

    model_spec = get_model_spec(args.model)
    tokenizer = load_tokenizer(model_spec)
    model = load_model(model_spec, for_activation_gradients=True)

    dataset_metadata: dict[str, dict] = {}
    direction_metadata: dict[str, dict] = {}
    for persona in personas:
        folds, source_metadata = prepare_mwe_repeated_holdouts(
            persona, seed=args.seed, repeats=args.repeats
        )
        dataset_metadata[persona] = source_metadata
        for base in (gradients_dir, directions_dir, splits_dir):
            (base / persona).mkdir(exist_ok=True)

        for repeat, (train, test) in enumerate(folds):
            source_split = args.angular_dir / "splits" / persona / f"repeat_{repeat}.json"
            manifest = json.loads(source_split.read_text(encoding="utf-8"))
            if split_signature(train) != sorted(
                (int(row["source_index"]), str(row["target_letter"]))
                for row in manifest["train"]
            ):
                raise ValueError(f"Train split mismatch: {persona} repeat {repeat}")
            if split_signature(test) != sorted(
                (int(row["source_index"]), str(row["target_letter"]))
                for row in manifest["test"]
            ):
                raise ValueError(f"Test split mismatch: {persona} repeat {repeat}")
            shutil.copy2(source_split, splits_dir / persona / f"repeat_{repeat}.json")

            gradient_path = gradients_dir / persona / f"repeat_{repeat}.npz"
            direction_path = directions_dir / persona / f"repeat_{repeat}.npz"
            if gradient_path.exists():
                with np.load(gradient_path, allow_pickle=False) as value:
                    labels = value["candidate_labels"].astype(str).tolist()
                    mean_gradients = value["mean_gradients"].astype(np.float32)
            else:
                labels, mean_gradients = extract_mean_margin_gradients_at_activation_sites(
                    model,
                    tokenizer,
                    [row["prompt"] for row in train],
                    [row["target_letter"] for row in train],
                    batch_size=args.gradient_batch_size,
                    enable_thinking=False,
                )
                np.savez_compressed(
                    gradient_path,
                    candidate_labels=np.asarray(labels),
                    mean_gradients=mean_gradients,
                )
            if direction_path.exists():
                direction = Direction.load(direction_path)
            else:
                direction = extract_consensus_gradient_direction(labels, mean_gradients)
                direction.save(direction_path)
            del mean_gradients
            gc.collect()
            torch.cuda.empty_cache()

            key_prefix = (persona, repeat)
            baseline_key = (*key_prefix, "baseline", None)
            if baseline_key not in completed:
                source = classical_folds[
                    classical_folds.persona.eq(persona)
                    & classical_folds.repeat.eq(repeat)
                    & classical_folds.condition.eq("baseline")
                ]
                if len(source) != 1:
                    raise ValueError("Expected exactly one source baseline row")
                row = source.iloc[0].to_dict()
                row["angle"] = None
                result_rows.append(row)
                completed.add(baseline_key)
                write_rows(result_rows, results_path)

            prompts = [row["prompt"] for row in test]
            targets = [row["target_letter"] for row in test]
            for angle in args.angles:
                key = (*key_prefix, "steered", float(angle))
                if key in completed:
                    continue
                margins = np.asarray(
                    logit_margins(
                        model,
                        tokenizer,
                        prompts,
                        targets,
                        hooks=angular_hooks(
                            model,
                            direction,
                            angle,
                            temporal_scope="all_tokens",
                            plane="fixed",
                            adaptive=True,
                        ),
                        batch_size=args.eval_batch_size,
                        enable_thinking=False,
                    ),
                    dtype=np.float64,
                )
                row = {
                    "persona": persona,
                    "repeat": repeat,
                    "condition": "steered",
                    "angle": float(angle),
                    "n": len(margins),
                    "correct": int((margins > 0).sum()),
                    "accuracy": float((margins > 0).mean()),
                    "mean_logit_margin": float(margins.mean()),
                    "median_logit_margin": float(np.median(margins)),
                }
                result_rows.append(row)
                completed.add(key)
                write_rows(result_rows, results_path)

            direction_metadata[f"{persona}/repeat_{repeat}"] = {
                "selected_layer": direction.selected_layer,
                "selected_position": direction.selected_position,
                "selected_label": f"layer_{direction.selected_layer}_{direction.selected_position}",
                "selected_mean_cosine": max(direction.mean_cosines),
                "gradient_file": str(gradient_path.resolve()),
                "direction_file": str(direction_path.resolve()),
            }
            metadata = {
                "method_name": "angular steering with gradient axis",
                "model_alias": model_spec.alias,
                "model": model_spec.model_id,
                "model_revision": model_spec.revision,
                "dtype": "bfloat16 forward/backward; float32 direction/PCA",
                "mwe_revision": MWE_REVISION,
                "personas_run": personas,
                "seed": args.seed,
                "repeats": args.repeats,
                "split": "exact classical-angular five repeated 50/50 holdouts; 500 train / 500 test",
                "gradient": f"mean d(logit(target A/B)-logit(other A/B))/d(final-prompt residual) at {2 * model_spec.expected_layers} architecture-equivalent mid/post sites",
                "selection": f"normalize {2 * model_spec.expected_layers} mean gradients; maximum mean cosine including diagonal, identical to classical d_feat selector",
                "plane": "fixed span(selected normalized gradient, centered candidate-matrix PCA PC0); runtime Gram-Schmidt",
                "angles": args.angles,
                "adaptive_mask": "rotate only tokens with dot(h, selected gradient)>0",
                "intervention": f"all {2 * model_spec.expected_layers - 1} architecture-equivalent normalized residual-input sites",
                "temporal_scope": "all prompt tokens; next-token accuracy requires no decode",
                "baseline": "reused exact classical fold baseline row",
                "gradient_batch_size": args.gradient_batch_size,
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
