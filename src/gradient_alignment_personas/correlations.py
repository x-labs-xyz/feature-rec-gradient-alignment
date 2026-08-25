"""Statistics and grouped interventions for CAA-steerability correlations."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats
from tqdm.auto import tqdm

from .core import (
    _registered_hooks,
    chat_tokenize,
    decoder_architecture,
    model_input_device,
    option_token_ids,
)


def extract_block_last_activations_to_memmap(
    model: torch.nn.Module,
    tokenized: Any,
    path: str | Path,
    *,
    batch_size: int,
) -> np.memmap:
    """Extract every block output at the final sequence position to float32 disk.

    All examples and all block outputs are handled in a single batched model pass.
    The disk-backed array avoids retaining the full activation tensor in RAM.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    architecture = decoder_architecture(model)
    shape = (
        int(tokenized.input_ids.shape[0]),
        architecture.num_hidden_layers,
        architecture.hidden_size,
    )
    expected_bytes = int(np.prod(shape)) * np.dtype(np.float32).itemsize
    if path.exists():
        if path.stat().st_size != expected_bytes:
            raise ValueError(
                f"Activation cache has {path.stat().st_size} bytes; "
                f"expected {expected_bytes}: {path}"
            )
        return np.memmap(path, mode="r+", dtype=np.float32, shape=shape)

    values = np.memmap(path, mode="w+", dtype=np.float32, shape=shape)
    modules = dict(model.named_modules())
    active_slice: dict[str, int] = {"start": 0, "stop": 0}
    hooks = []
    for layer in range(architecture.num_hidden_layers):
        module = modules[f"{architecture.layer_prefix}.{layer}"]

        def capture(_module, _inputs, output, *, layer_index=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            # Preserve the model's bfloat16 values exactly. Converting absolute
            # residuals to float16 before subtracting class means can cause large
            # relative error when the contrastive mean is small.
            part = hidden[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
            values[
                active_slice["start"] : active_slice["stop"], layer_index, :
            ] = part.numpy()

        hooks.append((module, capture))

    input_device = model_input_device(model)
    total = shape[0]
    with _registered_hooks(forward=hooks), torch.inference_mode():
        for start in tqdm(
            range(0, total, batch_size), desc=f"extract {path.name}"
        ):
            stop = min(total, start + batch_size)
            active_slice.update(start=start, stop=stop)
            model(
                input_ids=tokenized.input_ids[start:stop].to(input_device),
                attention_mask=tokenized.attention_mask[start:stop].to(input_device),
                use_cache=False,
                logits_to_keep=1,
            )
    values.flush()
    return values


def separation_and_projection_metrics(
    positive: np.ndarray,
    negative: np.ndarray,
    caa_direction: np.ndarray,
    gradient: np.ndarray,
    ks: Sequence[int],
    *,
    device: torch.device,
) -> dict[str, float]:
    """Compute ARR separation metrics and exact nested PCA projections.

    PCA is obtained from the exact eigendecomposition of the centered sample
    Gram matrix. This is algebraically equivalent to an economy SVD but avoids
    materializing all right singular vectors at once.
    """
    positive = np.asarray(positive, dtype=np.float32)
    negative = np.asarray(negative, dtype=np.float32)
    caa_direction = np.asarray(caa_direction, dtype=np.float32)
    gradient = np.asarray(gradient, dtype=np.float32)
    if positive.shape != negative.shape or positive.ndim != 2:
        raise ValueError("Positive and negative activations must be equal 2-D arrays")
    if (
        caa_direction.shape != positive.shape[1:]
        or gradient.shape != caa_direction.shape
    ):
        raise ValueError("Direction shapes do not match the activations")
    maximum_rank = positive.shape[0] - 1
    if not ks or min(ks) < 1 or max(ks) > maximum_rank:
        raise ValueError(f"k must lie in [1, {maximum_rank}]")

    paired = positive - negative
    # Accumulate the small contrastive mean in float64.  At early residual
    # layers, subtracting two large float32 class means can lose most of the
    # signal even though the per-pair differences themselves are well formed.
    empirical_mean = paired.mean(axis=0, dtype=np.float64).astype(np.float32)
    mean_relative_error = float(
        np.linalg.norm(empirical_mean - caa_direction)
        / max(float(np.linalg.norm(caa_direction)), 1e-12)
    )
    mu_norm = float(np.linalg.norm(caa_direction))
    gradient_norm = float(np.linalg.norm(gradient))
    if mu_norm <= 1e-12 or gradient_norm <= 1e-12:
        raise ValueError("A CAA or gradient direction vanished")

    positive_centered = positive - positive.mean(axis=0, keepdims=True)
    negative_centered = negative - negative.mean(axis=0, keepdims=True)
    trace_positive = float(
        np.square(positive_centered, dtype=np.float64).sum()
        / (positive.shape[0] - 1)
    )
    trace_negative = float(
        np.square(negative_centered, dtype=np.float64).sum()
        / (negative.shape[0] - 1)
    )
    snr_denominator = trace_positive + trace_negative
    pair_norms = np.linalg.norm(paired, axis=1)
    valid = pair_norms > 1e-12
    if not valid.all():
        raise ValueError("A paired activation difference vanished")
    mean_mu_alignment = float(
        np.mean((paired @ caa_direction) / (pair_norms * mu_norm))
    )

    # Float64 sample-Gram recovery is algebraically equivalent to the exact
    # centered SVD used in the earlier projected-steering experiment. A
    # float32 Gram matrix squares the condition number and loses many valid
    # low-variance PCs for strongly anisotropic Llama/Gemma activations.
    paired_mean = paired.mean(axis=0, keepdims=True, dtype=np.float64)
    centered = torch.from_numpy(paired.astype(np.float64) - paired_mean).to(
        device=device, dtype=torch.float64
    )
    gradient = torch.from_numpy(gradient).to(device=device, dtype=torch.float64)
    mu = torch.from_numpy(caa_direction).to(device=device, dtype=torch.float64)
    gram = centered @ centered.T
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order].clamp_min(0)
    eigenvectors = eigenvectors[:, order]
    # Keep a conservative stable-rank diagnostic, while retaining the nominal
    # top-k components exactly as the prior exact-SVD method does.
    rank_tolerance = (
        eigenvalues[0].sqrt()
        * max(centered.shape)
        * torch.finfo(centered.dtype).eps
    )
    nonzero = eigenvalues[:maximum_rank].sqrt() > rank_tolerance
    empirical_rank = int(nonzero.sum().item())
    if empirical_rank < 1:
        raise ValueError("Centered contrastive activations have zero numerical rank")
    total_variance = eigenvalues[:maximum_rank].sum().clamp_min(1e-20)
    centered_gradient = centered @ gradient

    result = {
        "caa_direction_l2_norm": mu_norm,
        "gradient_l2_norm": gradient_norm,
        "activation_mean_relative_error": mean_relative_error,
        "snr_numerator": mu_norm**2,
        "snr_denominator": snr_denominator,
        "snr": mu_norm**2 / snr_denominator,
        "mean_mu_alignment": mean_mu_alignment,
        "empirical_contrastive_rank": empirical_rank,
        "pseudoinverse_relative_tolerance": float(
            rank_tolerance / eigenvalues[0].sqrt().clamp_min(1e-20)
        ),
        "cosine_raw": float(
            torch.dot(mu, gradient) / (mu.norm() * gradient.norm())
        ),
    }
    for k in ks:
        values = eigenvalues[:k]
        basis_left = eigenvectors[:, :k]
        singular_values = values.sqrt()
        if singular_values[-1] <= torch.finfo(centered.dtype).tiny:
            raise ValueError(f"Centered activation rank is below requested k={k}")
        components = (basis_left.T @ centered) / singular_values[:, None]
        components = torch.nn.functional.normalize(components, dim=1)
        projection = components.T @ (components @ gradient)
        projection_norm = projection.norm()
        if projection_norm <= 1e-12:
            raise ValueError(f"Projected gradient vanished for k={k}")
        result[f"cosine_projected_k{k}"] = float(
            torch.dot(mu, projection) / (mu.norm() * projection_norm)
        )
        result[f"effective_k{k}"] = k
        result[f"gradient_retained_k{k}"] = float(
            projection_norm / gradient.norm()
        )
        result[f"variance_explained_k{k}"] = float(
            values.sum() / total_variance
        )
    del centered, gradient, mu, gram, eigenvalues, eigenvectors
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


class _GroupedAddition:
    """A hook whose per-row persona directions are updated for every batch."""

    def __init__(self, directions: np.ndarray):
        self.directions_cpu = torch.from_numpy(
            np.asarray(directions, dtype=np.float32)
        )
        self.group_indices: torch.Tensor | None = None
        self.multipliers: torch.Tensor | None = None
        self.cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def set_batch(
        self, group_indices: torch.Tensor, multipliers: torch.Tensor
    ) -> None:
        self.group_indices = group_indices
        self.multipliers = multipliers

    def __call__(self, _module, _inputs, output):
        if self.group_indices is None or self.multipliers is None:
            raise RuntimeError("Grouped-addition batch metadata was not set")
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        key = (hidden.device, hidden.dtype)
        if key not in self.cache:
            self.cache[key] = self.directions_cpu.to(
                device=hidden.device, dtype=hidden.dtype
            )
        group_indices = self.group_indices.to(hidden.device)
        multipliers = self.multipliers.to(hidden.device, dtype=hidden.dtype)
        additions = self.cache[key][group_indices] * multipliers[:, None]
        steered = hidden + additions[:, None, :]
        if is_tuple:
            return (steered, *output[1:])
        return steered


def grouped_mean_logit_margins(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    targets: Sequence[str],
    group_indices: Sequence[int],
    *,
    group_count: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Unsteered mean target-minus-other margins for multiple datasets."""
    if not (len(prompts) == len(targets) == len(group_indices)):
        raise ValueError("Prompt, target, and group counts differ")
    ids = option_token_ids(tokenizer)
    sums = np.zeros(group_count, dtype=np.float64)
    counts = np.zeros(group_count, dtype=np.int64)
    input_device = model_input_device(model)
    for start in tqdm(range(0, len(prompts), batch_size), desc="baseline margins"):
        stop = min(len(prompts), start + batch_size)
        values = chat_tokenize(tokenizer, prompts[start:stop], enable_thinking=False)
        with torch.inference_mode():
            logits = model(
                input_ids=values.input_ids.to(input_device),
                attention_mask=values.attention_mask.to(input_device),
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1, :]
        batch_targets = targets[start:stop]
        target_ids = torch.tensor(
            [ids[target] for target in batch_targets], device=logits.device
        )
        other_ids = torch.tensor(
            [ids["B" if target == "A" else "A"] for target in batch_targets],
            device=logits.device,
        )
        rows = torch.arange(logits.shape[0], device=logits.device)
        margins = (logits[rows, target_ids] - logits[rows, other_ids]).float().cpu()
        for group, margin in zip(
            group_indices[start:stop], margins.tolist(), strict=True
        ):
            sums[int(group)] += margin
            counts[int(group)] += 1
    if (counts == 0).any():
        raise ValueError("At least one dataset group has no baseline rows")
    return sums / counts, counts


def grouped_layer_lambda_mean_margins(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    targets: Sequence[str],
    group_indices: Sequence[int],
    directions: np.ndarray,
    *,
    layer: int,
    lambdas: Sequence[float],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate every active lambda for one layer in the same forward batches."""
    if any(float(value) == 0 for value in lambdas):
        raise ValueError("Use grouped_mean_logit_margins once for lambda=0")
    if not (len(prompts) == len(targets) == len(group_indices)):
        raise ValueError("Prompt, target, and group counts differ")
    directions = np.asarray(directions, dtype=np.float32)
    group_count = directions.shape[0]
    ids = option_token_ids(tokenizer)
    lambda_tensor_cpu = torch.tensor(lambdas, dtype=torch.float32)
    sums = np.zeros((group_count, len(lambdas)), dtype=np.float64)
    counts = np.zeros((group_count, len(lambdas)), dtype=np.int64)
    architecture = decoder_architecture(model)
    if not 0 <= layer < architecture.num_hidden_layers:
        raise ValueError(f"Layer {layer} is outside the model")
    module = dict(model.named_modules())[f"{architecture.layer_prefix}.{layer}"]
    hook = _GroupedAddition(directions)
    input_device = model_input_device(model)

    with _registered_hooks(forward=[(module, hook)]):
        for start in tqdm(
            range(0, len(prompts), batch_size), desc=f"layer {layer} margins"
        ):
            stop = min(len(prompts), start + batch_size)
            base_size = stop - start
            values = chat_tokenize(
                tokenizer, prompts[start:stop], enable_thinking=False
            )
            repeat = len(lambdas)
            input_ids = values.input_ids.repeat_interleave(repeat, dim=0)
            attention = values.attention_mask.repeat_interleave(repeat, dim=0)
            base_groups = torch.tensor(
                group_indices[start:stop], dtype=torch.long
            )
            expanded_groups = base_groups.repeat_interleave(repeat)
            expanded_lambdas = lambda_tensor_cpu.repeat(base_size)
            hook.set_batch(expanded_groups, expanded_lambdas)
            with torch.inference_mode():
                logits = model(
                    input_ids=input_ids.to(input_device),
                    attention_mask=attention.to(input_device),
                    use_cache=False,
                    logits_to_keep=1,
                ).logits[:, -1, :]
            expanded_targets = [
                target
                for target in targets[start:stop]
                for _ in range(repeat)
            ]
            target_ids = torch.tensor(
                [ids[target] for target in expanded_targets], device=logits.device
            )
            other_ids = torch.tensor(
                [ids["B" if target == "A" else "A"] for target in expanded_targets],
                device=logits.device,
            )
            rows = torch.arange(logits.shape[0], device=logits.device)
            margins = (
                logits[rows, target_ids] - logits[rows, other_ids]
            ).float().cpu().numpy().reshape(base_size, repeat)
            for row_index, group in enumerate(group_indices[start:stop]):
                sums[int(group)] += margins[row_index]
                counts[int(group)] += 1
    if (counts == 0).any():
        raise ValueError("At least one dataset/lambda cell has no rows")
    return sums / counts, counts


def residualized_correlation(
    frame: pd.DataFrame,
    x: str,
    y: str,
    controls: Sequence[str],
    *,
    method: str,
) -> tuple[float, float]:
    """ARR-style partial correlation via indicator-variable residualization."""
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be pearson or spearman")
    values = frame[[x, y, *controls]].dropna().copy()
    x_values = values[x].to_numpy(dtype=np.float64)
    y_values = values[y].to_numpy(dtype=np.float64)
    if method == "spearman":
        x_values = stats.rankdata(x_values)
        y_values = stats.rankdata(y_values)
    design_parts = [np.ones((len(values), 1), dtype=np.float64)]
    for control in controls:
        dummies = pd.get_dummies(values[control], drop_first=True, dtype=float)
        design_parts.append(dummies.to_numpy(dtype=np.float64))
    design = np.concatenate(design_parts, axis=1)
    x_residual = x_values - design @ np.linalg.lstsq(
        design, x_values, rcond=None
    )[0]
    y_residual = y_values - design @ np.linalg.lstsq(
        design, y_values, rcond=None
    )[0]
    result = stats.pearsonr(x_residual, y_residual)
    return float(result.statistic), float(result.pvalue)


def correlation_table(
    frame: pd.DataFrame,
    pairs: Sequence[tuple[str, str, str]],
    *,
    controls: Sequence[tuple[str, Sequence[str]]],
) -> pd.DataFrame:
    """Compute raw and ARR-residualized Pearson/Spearman correlations."""
    rows = []
    for relationship, x, y in pairs:
        clean = frame[[x, y]].dropna()
        for method in ("pearson", "spearman"):
            if method == "pearson":
                result = stats.pearsonr(clean[x], clean[y])
            else:
                result = stats.spearmanr(clean[x], clean[y])
            rows.append(
                {
                    "relationship": relationship,
                    "x": x,
                    "y": y,
                    "control": "none",
                    "method": method,
                    "n": len(clean),
                    "correlation": float(result.statistic),
                    "p_value": float(result.pvalue),
                }
            )
            for control_name, control_columns in controls:
                coefficient, p_value = residualized_correlation(
                    frame, x, y, control_columns, method=method
                )
                rows.append(
                    {
                        "relationship": relationship,
                        "x": x,
                        "y": y,
                        "control": control_name,
                        "method": method,
                        "n": int(frame[[x, y, *control_columns]].dropna().shape[0]),
                        "correlation": coefficient,
                        "p_value": p_value,
                    }
                )
    return pd.DataFrame(rows)
