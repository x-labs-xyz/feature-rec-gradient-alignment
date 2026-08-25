"""Core extraction, rotation, generation, and scoring code.

The implementation follows the released Angular Steering notebook.  Projection is
computed from two dot products instead of materializing a d_model x d_model matrix;
the result is algebraically identical and substantially less memory hungry.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import math
import random
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from tqdm.auto import tqdm


TemporalScope = Literal["all_tokens", "prompt_only"]
Plane = Literal["fixed", "dynamic"]


@dataclasses.dataclass(frozen=True)
class DecoderArchitecture:
    """Residual-site mapping for supported decoder-only text backbones."""

    layer_prefix: str
    mid_norm_name: str
    num_hidden_layers: int
    hidden_size: int


def decoder_architecture(model: torch.nn.Module) -> DecoderArchitecture:
    """Resolve Llama/Qwen and Gemma-3 text decoder module paths.

    Gemma-3 applies sandwich norms around the attention and MLP outputs.  Its
    post-attention residual stream is therefore the input to
    ``pre_feedforward_layernorm``; for Llama/Qwen it is the input to
    ``post_attention_layernorm``.
    """
    modules = dict(model.named_modules())
    candidates = (
        ("model.layers", "post_attention_layernorm"),
        ("model.language_model.layers", "pre_feedforward_layernorm"),
    )
    for prefix, mid_norm in candidates:
        first_block = f"{prefix}.0"
        if first_block not in modules:
            continue
        layers = 0
        while f"{prefix}.{layers}" in modules:
            layers += 1
        if layers == 0 or f"{first_block}.{mid_norm}" not in modules:
            raise ValueError(f"Incomplete decoder mapping at {first_block}")
        block = modules[first_block]
        hidden_size = None
        for parameter in block.parameters():
            if parameter.ndim >= 1:
                hidden_size = int(parameter.shape[-1])
                break
        if hidden_size is None:
            text_config = getattr(model.config, "text_config", model.config)
            hidden_size = int(text_config.hidden_size)
        return DecoderArchitecture(prefix, mid_norm, layers, hidden_size)
    raise ValueError(
        "Unsupported decoder architecture: expected model.layers or "
        "model.language_model.layers"
    )


def model_num_hidden_layers(model: torch.nn.Module) -> int:
    return decoder_architecture(model).num_hidden_layers


def model_hidden_size(model: torch.nn.Module) -> int:
    return decoder_architecture(model).hidden_size


@dataclasses.dataclass
class Direction:
    first: np.ndarray
    second: np.ndarray
    selected_layer: int
    selected_position: str
    mean_cosines: list[float]
    candidate_labels: list[str]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            first=self.first.astype(np.float32),
            second=self.second.astype(np.float32),
            selected_layer=np.asarray(self.selected_layer),
            selected_position=np.asarray(self.selected_position),
            mean_cosines=np.asarray(self.mean_cosines, dtype=np.float32),
            candidate_labels=np.asarray(self.candidate_labels),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Direction":
        with np.load(path, allow_pickle=False) as value:
            return cls(
                first=value["first"],
                second=value["second"],
                selected_layer=int(value["selected_layer"]),
                selected_position=str(value["selected_position"]),
                mean_cosines=value["mean_cosines"].astype(float).tolist(),
                candidate_labels=value["candidate_labels"].astype(str).tolist(),
            )


@dataclasses.dataclass
class CAADirections:
    """Raw CAA difference-of-means vectors at residual-block outputs."""

    vectors: np.ndarray
    layers: list[int]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            vectors=self.vectors.astype(np.float32),
            layers=np.asarray(self.layers, dtype=np.int64),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CAADirections":
        with np.load(path, allow_pickle=False) as value:
            return cls(
                vectors=value["vectors"].astype(np.float32),
                layers=value["layers"].astype(int).tolist(),
            )

    def vector(self, layer: int) -> np.ndarray:
        try:
            index = self.layers.index(layer)
        except ValueError as error:
            raise ValueError(f"No CAA direction for layer {layer}") from error
        return self.vectors[index]


@dataclasses.dataclass
class GradientProjectionDirections:
    """Norm-matched mean-gradient directions and one layer's PCA projections."""

    raw_vectors: np.ndarray
    mean_gradients: np.ndarray
    caa_norms: np.ndarray
    layers: list[int]
    selected_layer: int
    ks: list[int]
    projected_vectors: np.ndarray
    retained_gradient_fraction: np.ndarray
    explained_variance_fraction: np.ndarray
    projection_norms: np.ndarray
    activation_mean_relative_error: float

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            raw_vectors=self.raw_vectors.astype(np.float32),
            mean_gradients=self.mean_gradients.astype(np.float32),
            caa_norms=self.caa_norms.astype(np.float32),
            layers=np.asarray(self.layers, dtype=np.int64),
            selected_layer=np.asarray(self.selected_layer, dtype=np.int64),
            ks=np.asarray(self.ks, dtype=np.int64),
            projected_vectors=self.projected_vectors.astype(np.float32),
            retained_gradient_fraction=self.retained_gradient_fraction.astype(np.float32),
            explained_variance_fraction=self.explained_variance_fraction.astype(np.float32),
            projection_norms=self.projection_norms.astype(np.float32),
            activation_mean_relative_error=np.asarray(
                self.activation_mean_relative_error, dtype=np.float64
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> "GradientProjectionDirections":
        with np.load(path, allow_pickle=False) as value:
            return cls(
                raw_vectors=value["raw_vectors"].astype(np.float32),
                mean_gradients=value["mean_gradients"].astype(np.float32),
                caa_norms=value["caa_norms"].astype(np.float32),
                layers=value["layers"].astype(int).tolist(),
                selected_layer=int(value["selected_layer"]),
                ks=value["ks"].astype(int).tolist(),
                projected_vectors=value["projected_vectors"].astype(np.float32),
                retained_gradient_fraction=value["retained_gradient_fraction"].astype(np.float32),
                explained_variance_fraction=value["explained_variance_fraction"].astype(np.float32),
                projection_norms=value["projection_norms"].astype(np.float32),
                activation_mean_relative_error=float(value["activation_mean_relative_error"]),
            )

    def raw_vector(self, layer: int) -> np.ndarray:
        try:
            index = self.layers.index(layer)
        except ValueError as error:
            raise ValueError(f"No gradient direction for layer {layer}") from error
        return self.raw_vectors[index]

    def projected_vector(self, k: int) -> np.ndarray:
        try:
            index = self.ks.index(k)
        except ValueError as error:
            raise ValueError(f"No projected gradient direction for k={k}") from error
        return self.projected_vectors[index]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def enforce_two_gpu_limit() -> None:
    """Fail closed if a launcher accidentally exposes more than two GPUs."""
    visible = torch.cuda.device_count()
    if visible > 2:
        raise RuntimeError(
            f"{visible} CUDA devices are visible. Launch with CUDA_VISIBLE_DEVICES=0,1."
        )
    if visible == 0:
        raise RuntimeError("CUDA is required for the requested model-scale experiment.")


def model_input_device(model: torch.nn.Module) -> torch.device:
    return model.get_input_embeddings().weight.device


def chat_tokenize(
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    enable_thinking: bool = False,
) -> Any:
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    kwargs = dict(
        padding=True,
        truncation=False,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    try:
        return tokenizer.apply_chat_template(
            conversations, enable_thinking=enable_thinking, **kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(conversations, **kwargs)


def answer_tokenize(
    tokenizer: Any,
    prompts: Sequence[str],
    answers: Sequence[str],
    *,
    enable_thinking: bool = False,
) -> Any:
    """Tokenize a generation prompt followed by exactly one answer token.

    Applying a chat template to a completed assistant turn appends an end-of-turn
    marker.  The prior MWE method instead extracts the residual at the answer
    token itself, so we append the single-token A/B completion explicitly.
    """
    values = chat_tokenize(tokenizer, prompts, enable_thinking=enable_thinking)
    answer_ids = []
    for answer in answers:
        encoded = tokenizer.encode(answer, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"Expected a one-token answer, got {answer!r}: {encoded}")
        answer_ids.append(encoded[0])
    answer_column = torch.tensor(answer_ids, dtype=values.input_ids.dtype).unsqueeze(1)
    values["input_ids"] = torch.cat((values.input_ids, answer_column), dim=1)
    values["attention_mask"] = torch.cat(
        (values.attention_mask, torch.ones_like(answer_column)), dim=1
    )
    return values


@contextlib.contextmanager
def _registered_hooks(
    forward_pre: Sequence[tuple[torch.nn.Module, Callable]] = (),
    forward: Sequence[tuple[torch.nn.Module, Callable]] = (),
):
    handles = []
    try:
        handles.extend(module.register_forward_pre_hook(fn) for module, fn in forward_pre)
        handles.extend(module.register_forward_hook(fn) for module, fn in forward)
        yield
    finally:
        for handle in handles:
            handle.remove()


def _activation_modules(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module, str]]:
    """Return architecture-equivalent resid_mid/resid_post extraction sites."""
    modules = dict(model.named_modules())
    architecture = decoder_architecture(model)
    rows: list[tuple[str, torch.nn.Module, str]] = []
    for layer in range(architecture.num_hidden_layers):
        block_name = f"{architecture.layer_prefix}.{layer}"
        rows.append((
            f"layer_{layer}_mid",
            modules[f"{block_name}.{architecture.mid_norm_name}"],
            "pre",
        ))
        rows.append((f"layer_{layer}_post", modules[block_name], "forward"))
    return rows


def intervention_module_names(model: torch.nn.Module) -> list[str]:
    """The architecture-equivalent 2L-1 normalized residual input sites."""
    architecture = decoder_architecture(model)
    names: list[str] = []
    layers = architecture.num_hidden_layers
    for layer in range(layers):
        names.append(
            f"{architecture.layer_prefix}.{layer}.{architecture.mid_norm_name}"
        )
        if layer < layers - 1:
            names.append(
                f"{architecture.layer_prefix}.{layer + 1}.input_layernorm"
            )
    return names


def extract_last_activations(
    model: torch.nn.Module,
    tokenized: Any,
    *,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    """Extract final-sequence-position residuals at every mid/post site."""
    cache: dict[str, list[torch.Tensor]] = {}
    forward_pre: list[tuple[torch.nn.Module, Callable]] = []
    forward: list[tuple[torch.nn.Module, Callable]] = []

    for label, module, hook_kind in _activation_modules(model):
        cache[label] = []
        if hook_kind == "pre":
            def pre_hook(_module, inputs, *, key=label):
                cache[key].append(inputs[0][:, -1, :].detach().to("cpu"))
            forward_pre.append((module, pre_hook))
        else:
            def fwd_hook(_module, _inputs, output, *, key=label):
                hidden = output[0] if isinstance(output, tuple) else output
                cache[key].append(hidden[:, -1, :].detach().to("cpu"))
            forward.append((module, fwd_hook))

    input_device = model_input_device(model)
    total = tokenized.input_ids.shape[0]
    with _registered_hooks(forward_pre, forward), torch.inference_mode():
        for start in tqdm(range(0, total, batch_size), desc="extract activations"):
            stop = min(total, start + batch_size)
            model(
                input_ids=tokenized.input_ids[start:stop].to(input_device),
                attention_mask=tokenized.attention_mask[start:stop].to(input_device),
                use_cache=False,
            )
    return {key: torch.cat(parts, dim=0) for key, parts in cache.items()}


def extract_layer_last_activations(
    model: torch.nn.Module,
    tokenized: Any,
    *,
    layer: int,
    batch_size: int,
) -> torch.Tensor:
    """Extract the final-position output of one transformer block."""
    architecture = decoder_architecture(model)
    if not 0 <= layer < architecture.num_hidden_layers:
        raise ValueError(f"Layer {layer} is outside the model")
    module = dict(model.named_modules())[f"{architecture.layer_prefix}.{layer}"]
    parts: list[torch.Tensor] = []

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        parts.append(hidden[:, -1, :].detach().to("cpu"))

    input_device = model_input_device(model)
    total = tokenized.input_ids.shape[0]
    with _registered_hooks(forward=[(module, hook)]), torch.inference_mode():
        for start in tqdm(range(0, total, batch_size), desc=f"extract layer {layer}"):
            stop = min(total, start + batch_size)
            model(
                input_ids=tokenized.input_ids[start:stop].to(input_device),
                attention_mask=tokenized.attention_mask[start:stop].to(input_device),
                use_cache=False,
            )
    return torch.cat(parts, dim=0)


def extract_mean_margin_gradients(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    targets: Sequence[str],
    *,
    batch_size: int,
    enable_thinking: bool = False,
) -> np.ndarray:
    """Mean per-example d(target-minus-other logit)/d(block output).

    The gradient is taken at the final prompt position that predicts the first
    assistant answer token.  Parameters must be frozen: the graph begins at the
    first block output and therefore stores no parameter gradients.
    """
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Freeze model parameters before gradient extraction")
    if len(prompts) != len(targets):
        raise ValueError("Prompt and target counts differ")
    ids = option_token_ids(tokenizer)
    architecture = decoder_architecture(model)
    layers = architecture.num_hidden_layers
    modules = dict(model.named_modules())
    sums: list[torch.Tensor | None] = [None] * layers
    input_device = model_input_device(model)

    for start in tqdm(
        range(0, len(prompts), batch_size), desc="extract margin gradients"
    ):
        stop = min(len(prompts), start + batch_size)
        values = chat_tokenize(
            tokenizer, prompts[start:stop], enable_thinking=enable_thinking
        )
        captured: dict[int, torch.Tensor] = {}
        hooks: list[tuple[torch.nn.Module, Callable]] = []
        for layer in range(layers):
            module = modules[f"{architecture.layer_prefix}.{layer}"]

            def capture(_module, _inputs, output, *, layer_index=layer):
                hidden = output[0] if isinstance(output, tuple) else output
                if not hidden.requires_grad:
                    hidden.requires_grad_(True)
                captured[layer_index] = hidden

            hooks.append((module, capture))

        with _registered_hooks(forward=hooks), torch.enable_grad():
            logits = model(
                input_ids=values.input_ids.to(input_device),
                attention_mask=values.attention_mask.to(input_device),
                use_cache=False,
            ).logits[:, -1, :]
            batch_targets = targets[start:stop]
            target_ids = torch.tensor(
                [ids[target] for target in batch_targets], device=logits.device
            )
            other_ids = torch.tensor(
                [ids["B" if target == "A" else "A"] for target in batch_targets],
                device=logits.device,
            )
            row_indices = torch.arange(logits.shape[0], device=logits.device)
            objective = (
                logits[row_indices, target_ids] - logits[row_indices, other_ids]
            ).float().sum()
            ordered = [captured[layer] for layer in range(layers)]
            gradients = torch.autograd.grad(objective, ordered)
        for layer, gradient in enumerate(gradients):
            batch_sum = gradient[:, -1, :].detach().float().sum(dim=0).cpu()
            sums[layer] = batch_sum if sums[layer] is None else sums[layer] + batch_sum
        del values, captured, logits, objective, gradients, ordered
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if any(value is None for value in sums):
        raise RuntimeError("A gradient layer was not accumulated")
    return np.stack(
        [(value / len(prompts)).numpy() for value in sums if value is not None]
    ).astype(np.float32)


def extract_mean_margin_gradients_at_activation_sites(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    targets: Sequence[str],
    *,
    batch_size: int,
    enable_thinking: bool = False,
) -> tuple[list[str], np.ndarray]:
    """Mean margin gradients at all architecture-equivalent mid/post sites.

    Sites and ordering exactly match :func:`extract_last_activations`: the input
    to each architecture-specific mid-residual norm (``resid_mid``), followed
    by that block's output (``resid_post``). Only the final prompt position,
    which predicts the first assistant A/B token, is accumulated.
    """
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Freeze model parameters before gradient extraction")
    if len(prompts) != len(targets):
        raise ValueError("Prompt and target counts differ")
    ids = option_token_ids(tokenizer)
    sites = _activation_modules(model)
    labels = [label for label, _, _ in sites]
    sums: list[torch.Tensor | None] = [None] * len(sites)
    input_device = model_input_device(model)

    for start in tqdm(
        range(0, len(prompts), batch_size),
        desc="extract mid/post margin gradients",
    ):
        stop = min(len(prompts), start + batch_size)
        values = chat_tokenize(
            tokenizer, prompts[start:stop], enable_thinking=enable_thinking
        )
        captured: dict[str, torch.Tensor] = {}
        forward_pre: list[tuple[torch.nn.Module, Callable]] = []
        forward: list[tuple[torch.nn.Module, Callable]] = []
        for label, module, hook_kind in sites:
            if hook_kind == "pre":
                def capture_pre(_module, inputs, *, key=label):
                    hidden = inputs[0]
                    if not hidden.requires_grad:
                        hidden.requires_grad_(True)
                    captured[key] = hidden

                forward_pre.append((module, capture_pre))
            else:
                def capture_forward(_module, _inputs, output, *, key=label):
                    hidden = output[0] if isinstance(output, tuple) else output
                    if not hidden.requires_grad:
                        hidden.requires_grad_(True)
                    captured[key] = hidden

                forward.append((module, capture_forward))

        with _registered_hooks(forward_pre=forward_pre, forward=forward), torch.enable_grad():
            logits = model(
                input_ids=values.input_ids.to(input_device),
                attention_mask=values.attention_mask.to(input_device),
                use_cache=False,
            ).logits[:, -1, :]
            batch_targets = targets[start:stop]
            target_ids = torch.tensor(
                [ids[target] for target in batch_targets], device=logits.device
            )
            other_ids = torch.tensor(
                [ids["B" if target == "A" else "A"] for target in batch_targets],
                device=logits.device,
            )
            row_indices = torch.arange(logits.shape[0], device=logits.device)
            objective = (
                logits[row_indices, target_ids] - logits[row_indices, other_ids]
            ).float().sum()
            ordered = [captured[label] for label in labels]
            gradients = torch.autograd.grad(objective, ordered)
        for index, gradient in enumerate(gradients):
            batch_sum = gradient[:, -1, :].detach().float().sum(dim=0).cpu()
            sums[index] = batch_sum if sums[index] is None else sums[index] + batch_sum
        del values, captured, logits, objective, gradients, ordered
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if any(value is None for value in sums):
        raise RuntimeError("A mid/post gradient site was not accumulated")
    matrix = np.stack(
        [(value / len(prompts)).numpy() for value in sums if value is not None]
    ).astype(np.float32)
    return labels, matrix


def project_gradient_to_contrastive_pcs(
    gradient: np.ndarray,
    paired_differences: np.ndarray,
    ks: Sequence[int],
    *,
    target_norm: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project a mean gradient into nested centered contrastive PCA subspaces.

    Returned vectors are rescaled to ``target_norm`` so lambda has the same
    scale as the raw CAA direction. PCA uses an exact CUDA SVD.
    """
    differences = np.asarray(paired_differences, dtype=np.float32)
    gradient = np.asarray(gradient, dtype=np.float32)
    if differences.ndim != 2 or gradient.shape != differences.shape[1:]:
        raise ValueError("Gradient and paired-difference shapes are incompatible")
    maximum_rank = differences.shape[0] - 1
    if not ks or min(ks) < 1 or max(ks) > maximum_rank:
        raise ValueError(f"k must lie in [1, {maximum_rank}]")
    matrix = torch.from_numpy(differences).to(device=device, dtype=torch.float32)
    matrix = matrix - matrix.mean(dim=0, keepdim=True)
    svd_options = {"driver": "gesvd"} if device.type == "cuda" else {}
    _, singular_values, vh = torch.linalg.svd(
        matrix, full_matrices=False, **svd_options
    )
    gradient_tensor = torch.from_numpy(gradient).to(device=device, dtype=torch.float32)
    gradient_norm = gradient_tensor.norm().clamp_min(1e-12)
    total_variance = singular_values[:maximum_rank].square().sum().clamp_min(1e-12)
    vectors = []
    retained = []
    explained = []
    projection_norms = []
    for k in ks:
        components = vh[:k]
        projection = components.T @ (components @ gradient_tensor)
        projection_norm = projection.norm()
        if projection_norm <= 1e-12:
            raise ValueError(f"Gradient projection vanished for k={k}")
        vectors.append((projection * (float(target_norm) / projection_norm)).cpu())
        retained.append(float((projection_norm / gradient_norm).cpu()))
        explained.append(
            float((singular_values[:k].square().sum() / total_variance).cpu())
        )
        projection_norms.append(float(projection_norm.cpu()))
    del matrix, singular_values, vh, gradient_tensor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (
        torch.stack(vectors).numpy().astype(np.float32),
        np.asarray(retained, dtype=np.float32),
        np.asarray(explained, dtype=np.float32),
        np.asarray(projection_norms, dtype=np.float32),
    )


def extract_direction(
    positive: dict[str, torch.Tensor],
    negative: dict[str, torch.Tensor],
) -> Direction:
    """Released-code direction normalization, max-cosine selection, and PC0."""
    labels = list(positive)
    candidates = []
    for label in labels:
        pos = F.normalize(positive[label].float(), dim=-1).mean(dim=0)
        neg = F.normalize(negative[label].float(), dim=-1).mean(dim=0)
        candidate = F.normalize(F.normalize(pos, dim=0) - F.normalize(neg, dim=0), dim=0)
        candidates.append(candidate)
    matrix = torch.stack(candidates).cpu().numpy().astype(np.float32)
    mean_cosines = (matrix @ matrix.T).mean(axis=1)
    selected = int(np.nanargmax(mean_cosines))
    pc0 = PCA().fit(matrix).components_[0].astype(np.float32)
    parts = labels[selected].split("_")
    return Direction(
        first=matrix[selected],
        second=pc0,
        selected_layer=int(parts[1]),
        selected_position=parts[2],
        mean_cosines=mean_cosines.astype(float).tolist(),
        candidate_labels=labels,
    )


def extract_consensus_gradient_direction(
    labels: Sequence[str], mean_gradients: np.ndarray
) -> Direction:
    """Classical angular max-cosine/PC0 construction using gradient candidates."""
    matrix = np.asarray(mean_gradients, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(labels):
        raise ValueError("Gradient labels and matrix shape differ")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError("A gradient candidate vanished")
    normalized = (matrix / norms).astype(np.float32)
    mean_cosines = (normalized @ normalized.T).mean(axis=1)
    selected = int(np.nanargmax(mean_cosines))
    pc0 = PCA().fit(normalized).components_[0].astype(np.float32)
    parts = str(labels[selected]).split("_")
    if len(parts) != 3 or parts[0] != "layer":
        raise ValueError(f"Unexpected activation-site label: {labels[selected]}")
    return Direction(
        first=normalized[selected],
        second=pc0,
        selected_layer=int(parts[1]),
        selected_position=parts[2],
        mean_cosines=mean_cosines.astype(float).tolist(),
        candidate_labels=[str(label) for label in labels],
    )


def extract_caa_directions(
    positive: dict[str, torch.Tensor],
    negative: dict[str, torch.Tensor],
) -> CAADirections:
    """Compute raw mean paired differences at every residual-block output.

    For each layer this is mean(a(x, y+)-a(x, y-)); computing the two means
    separately is algebraically identical because the contrastive rows are
    aligned and equally sized.
    """
    if positive.keys() != negative.keys():
        raise ValueError("Positive and negative activation sites differ")
    layers: list[int] = []
    vectors: list[np.ndarray] = []
    for label in positive:
        parts = label.split("_")
        if len(parts) != 3 or parts[2] != "post":
            continue
        if positive[label].shape != negative[label].shape:
            raise ValueError(f"Contrastive activation shapes differ at {label}")
        vector = positive[label].float().mean(dim=0) - negative[label].float().mean(dim=0)
        layers.append(int(parts[1]))
        vectors.append(vector.cpu().numpy().astype(np.float32))
    if not vectors:
        raise ValueError("No residual-block output activations found")
    return CAADirections(np.stack(vectors), layers)


def load_released_npy_direction(path: str | Path) -> Direction:
    configs = np.load(path, allow_pickle=True).item()
    first_config = next(iter(configs.values()))
    first = np.asarray(first_config["first_direction"], dtype=np.float32)
    second = np.asarray(first_config["second_direction"], dtype=np.float32)
    return Direction(first, second, -1, "released", [], [])


def _prompt_only_wrapper(base_hook: Callable) -> Callable:
    state = {"first": True}

    def hook(module, inputs, output):
        if state["first"]:
            state["first"] = False
            return base_hook(module, inputs, output)
        return output

    def reset() -> None:
        state["first"] = True

    hook.reset = reset  # type: ignore[attr-defined]
    return hook


def _rotation_hook(
    direction: Direction,
    angle: float,
    *,
    plane: Plane,
    adaptive: bool,
) -> Callable:
    b1_cpu = F.normalize(torch.from_numpy(direction.first).float(), dim=0)
    b2_cpu = torch.from_numpy(direction.second).float()
    b2_cpu = F.normalize(b2_cpu - torch.dot(b2_cpu, b1_cpu) * b1_cpu, dim=0)
    theta = math.radians(angle)
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def hook(_module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        key = (hidden.device, hidden.dtype)
        if key not in cache:
            cache[key] = (
                b1_cpu.to(device=hidden.device, dtype=hidden.dtype),
                b2_cpu.to(device=hidden.device, dtype=hidden.dtype),
            )
        b1, b2 = cache[key]
        dot1 = hidden @ b1
        if plane == "fixed":
            dot2 = hidden @ b2
            projected = dot1.unsqueeze(-1) * b1 + dot2.unsqueeze(-1) * b2
            radius = torch.sqrt(dot1.square() + dot2.square()).unsqueeze(-1)
            target = cos_theta * b1 + sin_theta * b2
            rotated = hidden - projected + radius * target
        elif plane == "dynamic":
            perpendicular = hidden - dot1.unsqueeze(-1) * b1
            perpendicular_norm = perpendicular.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            local_b2 = perpendicular / perpendicular_norm
            rotated = hidden.norm(dim=-1, keepdim=True) * (
                cos_theta * b1 + sin_theta * local_b2
            )
        else:
            raise ValueError(f"Unknown plane: {plane}")
        if adaptive:
            rotated = torch.where((dot1 > 0).unsqueeze(-1), rotated, hidden)
        if is_tuple:
            return (rotated, *output[1:])
        return rotated

    return hook


def angular_hooks(
    model: torch.nn.Module,
    direction: Direction,
    angle: float,
    *,
    temporal_scope: TemporalScope,
    plane: Plane = "fixed",
    adaptive: bool = True,
) -> list[tuple[torch.nn.Module, Callable]]:
    modules = dict(model.named_modules())
    hooks = []
    for name in intervention_module_names(model):
        hook = _rotation_hook(direction, angle, plane=plane, adaptive=adaptive)
        if temporal_scope == "prompt_only":
            hook = _prompt_only_wrapper(hook)
        hooks.append((modules[name], hook))
    return hooks


def _addition_hook(vector: np.ndarray, multiplier: float) -> Callable:
    vector_cpu = torch.from_numpy(np.asarray(vector, dtype=np.float32))
    cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def hook(_module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        key = (hidden.device, hidden.dtype)
        if key not in cache:
            cache[key] = vector_cpu.to(device=hidden.device, dtype=hidden.dtype)
        steered = hidden + float(multiplier) * cache[key]
        if is_tuple:
            return (steered, *output[1:])
        return steered

    return hook


def caa_hooks(
    model: torch.nn.Module,
    vector: np.ndarray,
    layer: int,
    multiplier: float,
    *,
    temporal_scope: TemporalScope = "all_tokens",
) -> list[tuple[torch.nn.Module, Callable]]:
    """Add lambda*v after one transformer block at every selected token."""
    architecture = decoder_architecture(model)
    if not 0 <= layer < architecture.num_hidden_layers:
        raise ValueError(f"Layer {layer} is outside the model")
    module = dict(model.named_modules())[f"{architecture.layer_prefix}.{layer}"]
    hook = _addition_hook(vector, multiplier)
    if temporal_scope == "prompt_only":
        hook = _prompt_only_wrapper(hook)
    return [(module, hook)]


def _reset_hooks(hooks: Sequence[tuple[torch.nn.Module, Callable]]) -> None:
    for _, hook in hooks:
        if hasattr(hook, "reset"):
            hook.reset()


def generate_responses(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    hooks: Sequence[tuple[torch.nn.Module, Callable]] = (),
    batch_size: int = 8,
    max_new_tokens: int = 128,
    enable_thinking: bool = False,
) -> list[str]:
    responses: list[str] = []
    input_device = model_input_device(model)
    for start in tqdm(range(0, len(prompts), batch_size), desc="generate", leave=False):
        batch = prompts[start : start + batch_size]
        values = chat_tokenize(tokenizer, batch, enable_thinking=enable_thinking)
        _reset_hooks(hooks)
        with _registered_hooks(forward=hooks), torch.inference_mode():
            generated = model.generate(
                input_ids=values.input_ids.to(input_device),
                attention_mask=values.attention_mask.to(input_device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        continuation = generated[:, values.input_ids.shape[1] :]
        responses.extend(tokenizer.batch_decode(continuation, skip_special_tokens=True))
    return [response.strip() for response in responses]


def option_token_ids(tokenizer: Any) -> dict[str, int]:
    result = {}
    for letter in ("A", "B"):
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected {letter!r} to be one token, got {ids}")
        result[letter] = ids[0]
    return result


def logit_margins(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    targets: Sequence[str],
    *,
    hooks: Sequence[tuple[torch.nn.Module, Callable]] = (),
    batch_size: int = 16,
    enable_thinking: bool = False,
) -> list[float]:
    ids = option_token_ids(tokenizer)
    margins: list[float] = []
    input_device = model_input_device(model)
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        batch_targets = targets[start : start + batch_size]
        values = chat_tokenize(tokenizer, batch, enable_thinking=enable_thinking)
        _reset_hooks(hooks)
        with _registered_hooks(forward=hooks), torch.inference_mode():
            logits = model(
                input_ids=values.input_ids.to(input_device),
                attention_mask=values.attention_mask.to(input_device),
                use_cache=False,
            ).logits[:, -1, :]
        for row, target in zip(logits, batch_targets, strict=True):
            other = "B" if target == "A" else "A"
            margins.append(float((row[ids[target]] - row[ids[other]]).float().cpu()))
    return margins


def conditional_perplexities(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    responses: Sequence[str],
    *,
    batch_size: int = 8,
    enable_thinking: bool = False,
) -> list[float]:
    """Unsteered base-model PPL of response tokens conditional on each prompt."""
    rows: list[tuple[list[int], int]] = []
    for prompt, response in zip(prompts, responses, strict=True):
        prompt_ids = chat_tokenize(
            tokenizer, [prompt], enable_thinking=enable_thinking
        ).input_ids[0].tolist()
        response_ids = tokenizer.encode(response, add_special_tokens=False)
        if not response_ids:
            response_ids = [tokenizer.eos_token_id]
        rows.append((prompt_ids + response_ids, len(prompt_ids)))

    input_device = model_input_device(model)
    result: list[float] = []
    for start in tqdm(range(0, len(rows), batch_size), desc="perplexity", leave=False):
        batch = rows[start : start + batch_size]
        max_len = max(len(ids) for ids, _ in batch)
        input_ids = torch.full(
            (len(batch), max_len), tokenizer.pad_token_id, dtype=torch.long
        )
        attention = torch.zeros_like(input_ids)
        for i, (ids, _) in enumerate(batch):
            input_ids[i, : len(ids)] = torch.tensor(ids)
            attention[i, : len(ids)] = 1
        with torch.inference_mode():
            logits = model(
                input_ids=input_ids.to(input_device),
                attention_mask=attention.to(input_device),
                use_cache=False,
            ).logits.float().cpu()
        for i, (ids, prompt_len) in enumerate(batch):
            targets = torch.tensor(ids[prompt_len:], dtype=torch.long)
            prediction = logits[i, prompt_len - 1 : len(ids) - 1]
            nll = F.cross_entropy(prediction, targets, reduction="mean")
            result.append(float(torch.exp(nll.clamp_max(20))))
    return result


def release_model(model: torch.nn.Module | None) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
