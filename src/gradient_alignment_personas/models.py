"""Pinned model registry and loaders for the cross-model persona experiments."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .core import decoder_architecture


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    alias: str
    model_id: str
    revision: str
    family: str
    expected_layers: int
    expected_hidden_size: int


MODEL_SPECS = {
    "qwen3_14b": ModelSpec(
        alias="qwen3_14b",
        model_id="Qwen/Qwen3-14B",
        revision="40c069824f4251a91eefaf281ebe4c544efd3e18",
        family="qwen3",
        expected_layers=40,
        expected_hidden_size=5120,
    ),
    "llama31_8b": ModelSpec(
        alias="llama31_8b",
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        revision="0e9e39f249a16976918f6564b8830bc894c89659",
        family="llama",
        expected_layers=32,
        expected_hidden_size=4096,
    ),
    "gemma3_12b": ModelSpec(
        alias="gemma3_12b",
        model_id="google/gemma-3-12b-it",
        revision="96b6f1eccf38110c56df3a15bffe176da04bfd80",
        family="gemma3",
        expected_layers=48,
        expected_hidden_size=3840,
    ),
}


def get_model_spec(alias: str) -> ModelSpec:
    try:
        return MODEL_SPECS[alias]
    except KeyError as error:
        raise ValueError(
            f"Unknown model alias {alias!r}; choose from {sorted(MODEL_SPECS)}"
        ) from error


def load_tokenizer(spec: ModelSpec) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        padding_side="left",
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    option_ids = {
        option: tokenizer.encode(option, add_special_tokens=False)
        for option in ("A", "B")
    }
    if any(len(value) != 1 for value in option_ids.values()):
        raise ValueError(f"A/B must be one token for {spec.alias}: {option_ids}")
    if option_ids["A"] == option_ids["B"]:
        raise ValueError(f"A/B token IDs collide for {spec.alias}: {option_ids}")
    if not tokenizer.chat_template:
        raise ValueError(f"No chat template is available for {spec.alias}")
    return tokenizer


def load_model(
    spec: ModelSpec, *, for_activation_gradients: bool = False
) -> torch.nn.Module:
    """Load one pinned model and validate its architecture.

    Gradient experiments differentiate with respect to captured activations,
    never parameters. ``for_activation_gradients`` therefore freezes every
    parameter to avoid allocating parameter-gradient storage while preserving
    autograd for hook-captured residual tensors.
    """
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        device_map="auto",
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    architecture = decoder_architecture(model)
    actual = (architecture.num_hidden_layers, architecture.hidden_size)
    expected = (spec.expected_layers, spec.expected_hidden_size)
    if actual != expected:
        raise ValueError(
            f"Architecture drift for {spec.alias}: expected {expected}, got {actual}"
        )
    if for_activation_gradients:
        model.requires_grad_(False)
    return model
