#!/usr/bin/env python
"""Fixed matched five-condition generation/PPL proxy for one model shard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gradient_alignment_personas.core import (
    CAADirections,
    Direction,
    GradientProjectionDirections,
    caa_hooks,
    angular_hooks,
    conditional_perplexities,
    enforce_two_gpu_limit,
    generate_responses,
    seed_everything,
)
from gradient_alignment_personas.data import (
    MWE_PERSONAS,
    prepare_mwe_repeated_holdouts,
    stratified_persona_sample,
)
from gradient_alignment_personas.metrics import text_quality
from gradient_alignment_personas.models import get_model_spec, load_model, load_tokenizer
from gradient_alignment_personas.protocol import (
    GENERATION_CONDITIONS,
    GENERATION_MAX_NEW_TOKENS,
    GENERATION_SAMPLE_PER_PERSONA,
    REPEATS,
    SEED,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--angular-dir", type=Path, required=True)
    parser.add_argument("--caa-dir", type=Path, required=True)
    parser.add_argument("--angular-gradient-axis-dir", type=Path, required=True)
    parser.add_argument("--caa-gradient-projection-dir", type=Path, required=True)
    parser.add_argument("--persona-start", type=int, default=0)
    parser.add_argument("--persona-stop", type=int, default=len(MWE_PERSONAS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--sample-per-persona", type=int, default=GENERATION_SAMPLE_PER_PERSONA
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=GENERATION_MAX_NEW_TOKENS
    )
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enforce_two_gpu_limit()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    rows = (
        pd.read_json(results_path, lines=True).to_dict("records")
        if results_path.exists() else []
    )
    completed = {(row["persona"], row["condition"]) for row in rows}

    angular_summary = pd.read_csv(args.angular_dir / "persona_summary.csv").set_index("persona")
    gradient_axis_summary = pd.read_csv(
        args.angular_gradient_axis_dir / "persona_summary.csv"
    ).set_index("persona")
    caa_test = pd.read_csv(args.caa_dir / "test_results.csv")
    gradient_test = pd.read_csv(args.caa_gradient_projection_dir / "test_results.csv")

    spec = get_model_spec(args.model)
    tokenizer = load_tokenizer(spec)
    model = load_model(spec)
    personas = MWE_PERSONAS[args.persona_start : args.persona_stop]
    manifests: dict[str, list[int]] = {}

    for persona in personas:
        folds, _ = prepare_mwe_repeated_holdouts(
            persona, seed=args.seed, repeats=REPEATS
        )
        _, test = folds[0]
        sample = stratified_persona_sample(
            test, persona, args.seed, args.sample_per_persona
        )
        manifests[persona] = [row["source_index"] for row in sample]
        prompts = [row["prompt"] for row in sample]

        classical_direction = Direction.load(
            args.angular_dir / "directions" / persona / "repeat_0.npz"
        )
        gradient_axis_direction = Direction.load(
            args.angular_gradient_axis_dir / "directions" / persona / "repeat_0.npz"
        )
        caa_direction = CAADirections.load(
            args.caa_dir / "directions" / persona / "repeat_0.npz"
        )
        gradient_direction = GradientProjectionDirections.load(
            args.caa_gradient_projection_dir / "directions" / persona / "repeat_0.npz"
        )

        caa_row = caa_test[
            caa_test.persona.eq(persona)
            & caa_test.repeat.eq(0)
            & caa_test["lambda"].eq(caa_test.validation_selected_lambda)
        ]
        selected_gradient = gradient_test[
            gradient_test.persona.eq(persona)
            & gradient_test.repeat.eq(0)
            & gradient_test.method.eq("gradient_projection")
            & gradient_test.is_validation_selected_k.astype(bool)
        ]
        if len(caa_row) != 1 or len(selected_gradient) != 1:
            raise ValueError(f"Missing repeat-0 validation selection for {persona}")
        caa_row = caa_row.iloc[0]
        selected_gradient = selected_gradient.iloc[0]

        classical_angle = float(angular_summary.loc[persona, "best_angle"])
        gradient_axis_angle = float(
        gradient_axis_summary.loc[persona, "best_angle"]
        )
        caa_layer = int(caa_row.selected_layer)
        caa_lambda = float(caa_row["lambda"])
        gradient_layer = int(selected_gradient.selected_layer)
        gradient_lambda = float(selected_gradient["lambda"])
        gradient_k = int(selected_gradient.k)
        configurations = [
            ("baseline", 0.0, None, None, []),
            (
                "angular", classical_angle, None, None,
                angular_hooks(
                    model, classical_direction, classical_angle,
                    temporal_scope="all_tokens", plane="fixed", adaptive=True,
                ),
            ),
            (
                "caa", caa_lambda, caa_layer, None,
                [] if caa_lambda == 0 else caa_hooks(
                    model, caa_direction.vector(caa_layer),
                    caa_layer, caa_lambda,
                ),
            ),
            (
                "angular_gradient_axis", gradient_axis_angle, None, None,
                angular_hooks(
                    model, gradient_axis_direction, gradient_axis_angle,
                    temporal_scope="all_tokens", plane="fixed", adaptive=True,
                ),
            ),
            (
                "caa_gradient_projection", gradient_lambda, gradient_layer, gradient_k,
                [] if gradient_lambda == 0 else caa_hooks(
                    model, gradient_direction.projected_vector(gradient_k),
                    gradient_layer, gradient_lambda,
                ),
            ),
        ]
        for condition, strength, layer, k, hooks in configurations:
            if (persona, condition) in completed:
                continue
            responses = generate_responses(
                model, tokenizer, prompts, hooks=hooks, batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens, enable_thinking=False,
            )
            perplexities = conditional_perplexities(
                model, tokenizer, prompts, responses, batch_size=args.batch_size,
                enable_thinking=False,
            )
            for source, response, perplexity in zip(
                sample, responses, perplexities, strict=True
            ):
                quality = text_quality(response)
                token_count = len(tokenizer.encode(response, add_special_tokens=False))
                rows.append({
                    "model": spec.alias,
                    "persona": persona,
                    "repeat": 0,
                    "condition": condition,
                    "strength": strength,
                    "intervention_layer": layer,
                    "k": k,
                    "source_index": source["source_index"],
                    "target_letter": source["target_letter"],
                    "matching_text": source["matching_text"],
                    "prompt": source["prompt"],
                    "response": response,
                    "response_tokens_model": token_count,
                    "hit_token_ceiling": token_count >= args.max_new_tokens,
                    "answer_match": quality["parsed_option"] == source["target_letter"],
                    "perplexity": perplexity,
                    **quality,
                })
            completed.add((persona, condition))
            pd.DataFrame(rows).to_json(
                results_path,
                orient="records",
                lines=True,
                double_precision=15,
            )
            (args.output_dir / "sample_manifest.json").write_text(
                json.dumps(manifests, indent=2), encoding="utf-8"
            )

    (args.output_dir / "metadata.json").write_text(json.dumps({
        "model_alias": spec.alias,
        "model": spec.model_id,
        "model_revision": spec.revision,
        "conditions": GENERATION_CONDITIONS,
        "sample": "repeat-0 fixed balanced proxy; same source rows across conditions",
        "sample_per_persona": args.sample_per_persona,
        "decoding": "greedy; thinking disabled where supported",
        "max_new_tokens": args.max_new_tokens,
        "generation_and_scoring_batch_size": args.batch_size,
        "steering_scope": "all prompt and decode tokens",
        "perplexity": "unsteered revision-identical conditional response PPL",
        "personas_run": personas,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
