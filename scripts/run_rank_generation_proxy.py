#!/usr/bin/env python
"""Generate and score the matched proxy at every gradient-projection rank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from gradient_alignment_personas.core import (
    GradientProjectionDirections,
    caa_hooks,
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
    GENERATION_MAX_NEW_TOKENS,
    GENERATION_SAMPLE_PER_PERSONA,
    PROJECTION_RANKS,
    REPEATS,
    SEED,
)


RANKS = list(PROJECTION_RANKS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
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
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def write_results(rows: list[dict], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_json(
        temporary, orient="records", lines=True, double_precision=15
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    enforce_two_gpu_limit()
    seed_everything(args.seed)
    if not 0 <= args.persona_start < args.persona_stop <= len(MWE_PERSONAS):
        raise ValueError("Invalid persona shard")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    result_rows = (
        pd.read_json(results_path, lines=True).to_dict("records")
        if results_path.exists() else []
    )
    completed = {
        (str(row["persona"]), int(row["k"])) for row in result_rows
    }
    for persona, rank in completed:
        count = sum(
            row["persona"] == persona and int(row["k"]) == rank
            for row in result_rows
        )
        if count != args.sample_per_persona:
            raise ValueError(f"Incomplete saved condition {persona}/k={rank}: {count}")

    spec = get_model_spec(args.model)
    test_results = pd.read_csv(args.caa_gradient_projection_dir / "test_results.csv")
    expected_rows = test_results[
        test_results.repeat.eq(0)
        & test_results.method.eq("gradient_projection")
        & test_results.k.isin(RANKS)
    ]
    if expected_rows.groupby("persona").size().to_dict() != {
        persona: len(RANKS) for persona in MWE_PERSONAS
    }:
        raise ValueError("Rank-specific repeat-0 validation selections are incomplete")

    tokenizer = load_tokenizer(spec)
    model = load_model(spec)
    personas = MWE_PERSONAS[args.persona_start : args.persona_stop]
    manifest: dict[str, list[int]] = {}

    for persona in personas:
        folds, _ = prepare_mwe_repeated_holdouts(
            persona, seed=args.seed, repeats=REPEATS
        )
        _, test = folds[0]
        sample = stratified_persona_sample(
            test, persona, args.seed, args.sample_per_persona
        )
        manifest[persona] = [int(row["source_index"]) for row in sample]
        prompts = [row["prompt"] for row in sample]
        directions = GradientProjectionDirections.load(
            args.caa_gradient_projection_dir / "directions" / persona / "repeat_0.npz"
        )
        if directions.ks != RANKS:
            raise ValueError(f"Unexpected direction ranks for {persona}: {directions.ks}")
        fold_rows = expected_rows[expected_rows.persona.eq(persona)].set_index("k")
        layers = set(fold_rows.selected_layer.astype(int))
        if layers != {directions.selected_layer}:
            raise ValueError(f"Direction/selection layer mismatch for {persona}: {layers}")

        for rank in RANKS:
            if (persona, rank) in completed:
                continue
            selection = fold_rows.loc[rank]
            multiplier = float(selection["lambda"])
            layer = int(selection.selected_layer)
            hooks = [] if multiplier == 0 else caa_hooks(
                model,
                directions.projected_vector(rank),
                layer,
                multiplier,
                temporal_scope="all_tokens",
            )
            responses = generate_responses(
                model,
                tokenizer,
                prompts,
                hooks=hooks,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                enable_thinking=False,
            )
            perplexities = conditional_perplexities(
                model,
                tokenizer,
                prompts,
                responses,
                batch_size=args.batch_size,
                enable_thinking=False,
            )
            for source, response, perplexity in zip(
                sample, responses, perplexities, strict=True
            ):
                quality = text_quality(response)
                response_tokens = len(tokenizer.encode(response, add_special_tokens=False))
                result_rows.append({
                    "model": args.model,
                    "persona": persona,
                    "repeat": 0,
                    "k": rank,
                    "lambda": multiplier,
                    "intervention_layer": layer,
                    "source_index": int(source["source_index"]),
                    "target_letter": source["target_letter"],
                    "matching_text": source["matching_text"],
                    "prompt": source["prompt"],
                    "response": response,
                    "response_tokens_model": response_tokens,
                    "hit_token_ceiling": response_tokens >= args.max_new_tokens,
                    "answer_match": quality["parsed_option"] == source["target_letter"],
                    "perplexity": perplexity,
                    **quality,
                })
            completed.add((persona, rank))
            write_results(result_rows, results_path)
            print(
                f"{args.model} {persona} k={rank} lambda={multiplier:g} "
                f"answer_acc={sum(row['answer_match'] for row in result_rows[-len(sample):]) / len(sample):.3f} "
                f"median_ppl={pd.Series(perplexities).median():.3f}",
                flush=True,
            )

        (args.output_dir / "sample_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        (args.output_dir / "metadata.json").write_text(
            json.dumps({
                "model_alias": args.model,
                "model": spec.model_id,
                "model_revision": spec.revision,
                "caa_gradient_projection_dir": str(args.caa_gradient_projection_dir.resolve()),
                "personas_run": personas,
                "ranks": RANKS,
                "selection": "repeat-0 rank-specific validation-selected lambda; shared validated layer",
                "sample": "exact fixed repeat-0 matching Yes/No x randomized target A/B proxy",
                "sample_per_persona_rank": args.sample_per_persona,
                "decoding": "greedy; thinking disabled",
                "max_new_tokens": args.max_new_tokens,
                "steering_scope": "one selected block output; all prompt and decode tokens",
                "perplexity": "unsteered revision-identical conditional response PPL",
                "coherence": "printable>=.98, repeated 4gram<=.35, distinct2>=.25, >=2 tokens",
                "visible_cuda_count": torch.cuda.device_count(),
                "batch_size": args.batch_size,
            }, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
