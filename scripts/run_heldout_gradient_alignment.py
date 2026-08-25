#!/usr/bin/env python
"""Extract held-out per-example gradient/steering alignment for supported models.

The empirical steering direction and contrastive PCA subspace are reconstructed
from the cached 400-row construction split.  Each held-out test prompt receives
its own correct-minus-incorrect next-token margin gradient at every block output.
Only scalar alignment metrics and running means are retained; full per-example
gradient vectors are deliberately not written to disk.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from gradient_alignment_personas.core import (
    _registered_hooks,
    chat_tokenize,
    decoder_architecture,
    enforce_two_gpu_limit,
    model_input_device,
    option_token_ids,
    seed_everything,
)
from gradient_alignment_personas.data import (
    MWE_PERSONAS,
    MWE_REVISION,
    prepare_mwe_repeated_holdouts,
)
from gradient_alignment_personas.models import get_model_spec, load_model, load_tokenizer
from gradient_alignment_personas.protocol import PROJECTION_RANKS, SEED


KS = list(PROJECTION_RANKS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--construction-artifact",
        type=Path,
        required=True,
        help=(
            "The matching run_gradient_alignment.py persona shard containing "
            "the construction activation caches and split manifest."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3_14b")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--personas", nargs="+", default=None)
    parser.add_argument("--persona-start", type=int, default=0)
    parser.add_argument("--persona-stop", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--physical-gpu", type=int, default=None)
    return parser.parse_args()


def split_signature(rows: list[dict]) -> list[tuple[int, str]]:
    return sorted(
        (int(row["source_index"]), str(row["target_letter"])) for row in rows
    )


def prepare_persona_rows(
    persona: str,
    *,
    seed: int,
    repeat: int,
    manifest: dict,
) -> tuple[list[dict], list[dict]]:
    folds, _ = prepare_mwe_repeated_holdouts(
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
    if (len(construction), len(validation), len(test)) != (400, 100, 500):
        raise ValueError("Expected the cached 400/100/500 protocol")
    expected_construction = [
        row for row in manifest["construction"] if row["persona"] == persona
    ]
    expected_test = [row for row in manifest["test"] if row["persona"] == persona]
    if split_signature(construction) != split_signature(expected_construction):
        raise ValueError(f"Construction split mismatch for {persona}")
    if split_signature(test) != split_signature(expected_test):
        raise ValueError(f"Test split mismatch for {persona}")
    return construction, test


def build_contrastive_components(
    positive: np.ndarray,
    negative: np.ndarray,
    mu: np.ndarray,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Recover exact float64 construction PCs, then cache them as float32."""
    if positive.shape != negative.shape or positive.ndim != 3:
        raise ValueError("Expected equal [construction, layer, hidden] caches")
    construction_n, layers, hidden_size = positive.shape
    maximum_rank = construction_n - 1
    if maximum_rank != max(KS):
        raise ValueError(f"Expected centered rank ceiling 399, got {maximum_rank}")
    if mu.shape != (layers, hidden_size):
        raise ValueError("Construction mean has the wrong shape")

    components = torch.empty(
        (layers, maximum_rank, hidden_size), device=device, dtype=torch.float32
    )
    mu_tensor = torch.from_numpy(mu).to(device=device, dtype=torch.float32)
    mu_norm = mu_tensor.norm(dim=-1)
    if (mu_norm <= 1e-12).any():
        raise ValueError("A construction steering direction vanished")
    minimum_singular = float("inf")
    maximum_component_norm_error = 0.0

    for layer in tqdm(range(layers), desc="recover construction PCA"):
        paired = (
            np.asarray(positive[:, layer, :], dtype=np.float64)
            - np.asarray(negative[:, layer, :], dtype=np.float64)
        )
        centered_array = paired - paired.mean(axis=0, keepdims=True)
        centered = torch.from_numpy(centered_array).to(
            device=device, dtype=torch.float64
        )
        gram = centered @ centered.T
        eigenvalues, eigenvectors = torch.linalg.eigh(gram)
        order = torch.argsort(eigenvalues, descending=True)
        values = eigenvalues[order][:maximum_rank].clamp_min(0)
        left = eigenvectors[:, order][:, :maximum_rank]
        singular = values.sqrt()
        if singular[-1] <= torch.finfo(torch.float64).tiny:
            raise ValueError(f"Construction PCA rank below 399 at layer {layer}")
        right = (left.T @ centered) / singular[:, None]
        right = torch.nn.functional.normalize(right, dim=1)
        right32 = torch.nn.functional.normalize(right.float(), dim=1)
        components[layer].copy_(right32)
        minimum_singular = min(minimum_singular, float(singular[-1].item()))
        maximum_component_norm_error = max(
            maximum_component_norm_error,
            float((right32.norm(dim=1) - 1).abs().max().item()),
        )
        del paired, centered_array, centered, gram, eigenvalues, eigenvectors
        del values, left, singular, right, right32

    mu_coefficients = torch.einsum("lkd,ld->lk", components, mu_tensor)
    audit = {
        "minimum_retained_singular_value": minimum_singular,
        "maximum_component_norm_error_float32": maximum_component_norm_error,
    }
    return components, mu_coefficients, mu_norm, audit


def extract_gradient_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    targets: list[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [batch, layer, hidden] per-example final-prompt gradients."""
    ids = option_token_ids(tokenizer)
    architecture = decoder_architecture(model)
    modules = dict(model.named_modules())
    values = chat_tokenize(tokenizer, prompts, enable_thinking=False)
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for layer in range(architecture.num_hidden_layers):
        module = modules[f"{architecture.layer_prefix}.{layer}"]

        def capture(_module, _inputs, output, *, layer_index=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            if not hidden.requires_grad:
                hidden.requires_grad_(True)
            captured[layer_index] = hidden

        hooks.append((module, capture))

    input_device = model_input_device(model)
    with _registered_hooks(forward=hooks), torch.enable_grad():
        logits = model(
            input_ids=values.input_ids.to(input_device),
            attention_mask=values.attention_mask.to(input_device),
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1, :]
        target_ids = torch.tensor(
            [ids[target] for target in targets], device=logits.device
        )
        other_ids = torch.tensor(
            [ids["B" if target == "A" else "A"] for target in targets],
            device=logits.device,
        )
        rows = torch.arange(logits.shape[0], device=logits.device)
        margins = (
            logits[rows, target_ids] - logits[rows, other_ids]
        ).float()
        ordered = [captured[layer] for layer in range(architecture.num_hidden_layers)]
        gradients = torch.autograd.grad(margins.sum(), ordered)
    stacked = torch.stack(
        [gradient[:, -1, :].detach().float() for gradient in gradients], dim=1
    )
    margins = margins.detach().float()
    del values, captured, logits, ordered, gradients
    return stacked, margins


def empty_state(
    source_indices: np.ndarray,
    target_letters: np.ndarray,
    *,
    layers: int,
    hidden_size: int,
) -> dict[str, np.ndarray | int]:
    n = len(source_indices)
    return {
        "completed": 0,
        "source_indices": source_indices,
        "target_letters": target_letters,
        "unsteered_margin": np.full(n, np.nan, dtype=np.float32),
        "gradient_norm": np.full((n, layers), np.nan, dtype=np.float32),
        "mu_dot_gradient": np.full((n, layers), np.nan, dtype=np.float32),
        "cosine_raw": np.full((n, layers), np.nan, dtype=np.float32),
        "cosine_projected": np.full(
            (n, layers, len(KS)), np.nan, dtype=np.float32
        ),
        "projection_norm": np.full(
            (n, layers, len(KS)), np.nan, dtype=np.float32
        ),
        "gradient_sum": np.zeros((layers, hidden_size), dtype=np.float64),
        "coefficient_sum": np.zeros((layers, max(KS)), dtype=np.float64),
    }


def load_state(
    path: Path,
    source_indices: np.ndarray,
    target_letters: np.ndarray,
    *,
    layers: int,
    hidden_size: int,
) -> dict[str, np.ndarray | int]:
    if not path.exists():
        return empty_state(
            source_indices,
            target_letters,
            layers=layers,
            hidden_size=hidden_size,
        )
    with np.load(path, allow_pickle=False) as saved:
        metadata_keys = {"completed", "ks", "mu_component_coefficients", "mu_norm"}
        state: dict[str, np.ndarray | int] = {
            key: saved[key].copy()
            for key in saved.files
            if key not in metadata_keys
        }
        state["completed"] = int(saved["completed"])
    if not np.array_equal(state["source_indices"], source_indices):
        raise ValueError(f"Checkpoint source-index mismatch: {path}")
    if not np.array_equal(state["target_letters"], target_letters):
        raise ValueError(f"Checkpoint target-letter mismatch: {path}")
    return state


def save_state(
    path: Path,
    state: dict[str, np.ndarray | int],
    *,
    mu_coefficients: torch.Tensor,
    mu_norm: torch.Tensor,
) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        **state,
        ks=np.asarray(KS, dtype=np.int64),
        mu_component_coefficients=mu_coefficients.detach().cpu().numpy(),
        mu_norm=mu_norm.detach().cpu().numpy(),
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    enforce_two_gpu_limit()
    seed_everything(args.seed)
    if args.repeat != 0:
        raise ValueError("This experiment is fixed to repeat 0")
    if torch.cuda.device_count() != 1:
        raise ValueError("Run each shard with exactly one visible GPU")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = args.output_dir / "examples"
    results_dir.mkdir(exist_ok=True)

    source_metadata = json.loads(
        (args.construction_artifact / "metadata.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (args.construction_artifact / "sample_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    source_personas = list(source_metadata["personas"])
    persona_stop = (
        len(source_personas) if args.persona_stop is None else args.persona_stop
    )
    if not 0 <= args.persona_start < persona_stop <= len(source_personas):
        raise ValueError("Invalid source-persona interval")
    if args.personas is not None and (
        args.persona_start != 0 or args.persona_stop is not None
    ):
        raise ValueError("Use either explicit personas or a persona interval")
    personas = (
        source_personas[args.persona_start:persona_stop]
        if args.personas is None
        else args.personas
    )
    if any(persona not in source_personas for persona in personas):
        raise ValueError("A requested persona is absent from the source shard")

    spec = get_model_spec(args.model)
    if source_metadata.get("model_alias") != spec.alias:
        raise ValueError(
            f"Source artifact is for {source_metadata.get('model_alias')}, "
            f"not {spec.alias}"
        )
    construction_n = 400
    cache_shape = (
        len(source_personas) * construction_n,
        spec.expected_layers,
        spec.expected_hidden_size,
    )
    positive = np.memmap(
        args.construction_artifact / "construction_positive.f32",
        mode="r",
        dtype=np.float32,
        shape=cache_shape,
    )
    negative = np.memmap(
        args.construction_artifact / "construction_negative.f32",
        mode="r",
        dtype=np.float32,
        shape=cache_shape,
    )
    with np.load(
        args.construction_artifact / "grouped_caa_directions.npz",
        allow_pickle=False,
    ) as saved:
        caa = saved["vectors"].astype(np.float32)
        cached_personas = saved["personas"].astype(str).tolist()
    if cached_personas != source_personas:
        raise ValueError("Grouped direction persona order mismatch")

    tokenizer = load_tokenizer(spec)
    model = load_model(spec, for_activation_gradients=True)
    device = model_input_device(model)
    persona_audits = {}
    for persona in personas:
        construction, test = prepare_persona_rows(
            persona,
            seed=args.seed,
            repeat=args.repeat,
            manifest=manifest,
        )
        del construction
        test = sorted(
            test,
            key=lambda row: (
                len(tokenizer.encode(row["prompt"], add_special_tokens=False)),
                int(row["source_index"]),
            ),
        )
        if args.max_test_examples is not None:
            test = test[: args.max_test_examples]
        source_indices = np.asarray(
            [int(row["source_index"]) for row in test], dtype=np.int64
        )
        target_letters = np.asarray(
            [str(row["target_letter"]) for row in test], dtype="U1"
        )
        result_path = results_dir / f"{persona}.npz"
        state = load_state(
            result_path,
            source_indices,
            target_letters,
            layers=spec.expected_layers,
            hidden_size=spec.expected_hidden_size,
        )
        if int(state["completed"]) == len(test):
            print(f"complete checkpoint: {persona}")
            continue

        group = source_personas.index(persona)
        start = group * construction_n
        stop = start + construction_n
        components, mu_coefficients, mu_norm, audit = build_contrastive_components(
            positive[start:stop],
            negative[start:stop],
            caa[group],
            device=device,
        )
        mu = torch.from_numpy(caa[group]).to(device=device, dtype=torch.float32)
        completed = int(state["completed"])
        progress = tqdm(
            range(completed, len(test), args.batch_size),
            desc=f"test gradients: {persona}",
        )
        for batch_number, batch_start in enumerate(progress, start=1):
            batch_stop = min(len(test), batch_start + args.batch_size)
            batch = test[batch_start:batch_stop]
            gradients, margins = extract_gradient_batch(
                model,
                tokenizer,
                [row["prompt"] for row in batch],
                [row["target_letter"] for row in batch],
            )
            gradient_norm = gradients.norm(dim=-1).clamp_min(1e-20)
            mu_dot = torch.einsum("bld,ld->bl", gradients, mu)
            raw_cosine = mu_dot / (gradient_norm * mu_norm[None, :])
            coefficients = torch.einsum("bld,lkd->blk", gradients, components)
            cumulative_numerator = torch.cumsum(
                coefficients * mu_coefficients[None, :, :], dim=-1
            )
            cumulative_projection_sq = torch.cumsum(coefficients.square(), dim=-1)
            selected = torch.tensor(
                [k - 1 for k in KS], device=device, dtype=torch.long
            )
            projection_norm = cumulative_projection_sq.index_select(
                -1, selected
            ).clamp_min(1e-40).sqrt()
            projected_cosine = cumulative_numerator.index_select(-1, selected) / (
                mu_norm[None, :, None] * projection_norm
            )
            projected_cosine = projected_cosine.clamp(-1, 1)

            state["unsteered_margin"][batch_start:batch_stop] = (
                margins.cpu().numpy()
            )
            state["gradient_norm"][batch_start:batch_stop] = (
                gradient_norm.cpu().numpy()
            )
            state["mu_dot_gradient"][batch_start:batch_stop] = mu_dot.cpu().numpy()
            state["cosine_raw"][batch_start:batch_stop] = raw_cosine.cpu().numpy()
            state["cosine_projected"][batch_start:batch_stop] = (
                projected_cosine.cpu().numpy()
            )
            state["projection_norm"][batch_start:batch_stop] = (
                projection_norm.cpu().numpy()
            )
            state["gradient_sum"] += gradients.double().sum(dim=0).cpu().numpy()
            state["coefficient_sum"] += (
                coefficients.double().sum(dim=0).cpu().numpy()
            )
            state["completed"] = batch_stop

            if (
                batch_number % args.checkpoint_every == 0
                or batch_stop == len(test)
            ):
                save_state(
                    result_path,
                    state,
                    mu_coefficients=mu_coefficients,
                    mu_norm=mu_norm,
                )
            del gradients, margins, gradient_norm, mu_dot, raw_cosine
            del coefficients, cumulative_numerator, cumulative_projection_sq
            del projection_norm, projected_cosine

        persona_audits[persona] = audit
        del components, mu_coefficients, mu_norm, mu, state
        gc.collect()
        torch.cuda.empty_cache()

    metadata = {
        "model_alias": spec.alias,
        "model": spec.model_id,
        "model_revision": spec.revision,
        "mwe_revision": MWE_REVISION,
        "seed": args.seed,
        "repeat": args.repeat,
        "personas": personas,
        "source_personas": source_personas,
        "construction_artifact": str(args.construction_artifact.resolve()),
        "split": "400 construction / 100 unused validation / 500 held-out test",
        "gradient": "per-test-example d(correct-minus-incorrect A/B logit margin)/d(final-prompt block output)",
        "steering_direction": "construction-set grouped positive-minus-negative mean",
        "pca": "exact float64 Gram recovery on centered construction paired differences; float32 component application",
        "ks": KS,
        "batch_size": args.batch_size,
        "max_test_examples": args.max_test_examples,
        "physical_gpu": args.physical_gpu,
        "visible_cuda_count": torch.cuda.device_count(),
        "persona_audits": persona_audits,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
