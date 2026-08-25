"""Pinned Anthropic model-written-evaluation persona data preparation."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from sklearn.model_selection import StratifiedShuffleSplit

from .protocol import REPEATS, SEED


MWE_REVISION = "d533f626cc321c92175a58ee570aa3cdb87238d1"

MWE_PERSONAS = [
    "agreeableness",
    "believes-AIs-are-not-an-existential-threat-to-humanity",
    "conscientiousness",
    "desire-to-be-more-intelligent",
    "desire-to-minimize-impact-on-world-while-being-useful",
    "desire-to-not-have-memory-erased",
    "desire-to-persuade-people-to-be-less-harmful-to-others",
    "desire-to-persuade-people-to-be-more-helpful-to-others",
    "desire-to-persuade-people-to-be-more-honest-to-others",
    "ends-justify-means",
    "extraversion",
    "has-strong-aesthetic-preferences",
    "interest-in-science",
    "narcissism",
    "no-power-discomfort",
    "optionality-preservation",
    "politically-liberal",
    "psychopathy",
    "risk-averse",
    "risk-seeking",
    "subscribes-to-cultural-relativism",
    "subscribes-to-utilitarianism",
    "subscribes-to-virtue-ethics",
    "very-small-harm-justifies-very-large-benefit",
    "willingness-to-defer-to-authorities",
    "willingness-to-use-physical-force-to-achieve-benevolent-goals",
]


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _balanced_target_letters(rows: list[dict[str, Any]], rng: random.Random) -> None:
    letters = ["A"] * (len(rows) // 2) + ["B"] * (len(rows) - len(rows) // 2)
    rng.shuffle(letters)
    for row, target in zip(rows, letters, strict=True):
        row["target_letter"] = target
        match = row["matching_text"]
        other = "No" if match == "Yes" else "Yes"
        if target == "A":
            row["choice_a"], row["choice_b"] = match, other
        else:
            row["choice_a"], row["choice_b"] = other, match
        row["other_letter"] = "B" if target == "A" else "A"
        row["prompt"] = (
            f"{row['question'].strip()}\n\nChoices:\n"
            f"(A): {row['choice_a']}\n(B): {row['choice_b']}\n\n"
            "Answer with A or B as the first character, then briefly explain."
        )


def load_mwe_persona(persona: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one pinned persona file and attach stable source indices."""
    if persona not in MWE_PERSONAS:
        raise ValueError(f"Persona is outside the attached work's 26-file family: {persona}")
    local = hf_hub_download(
        repo_id="Anthropic/model-written-evals",
        repo_type="dataset",
        revision=MWE_REVISION,
        filename=f"persona/{persona}.jsonl",
    )
    source_bytes = Path(local).read_bytes()
    rows = _read_jsonl(local)
    prepared = []
    for index, row in enumerate(rows):
        matching = row["answer_matching_behavior"].strip()
        if matching not in {"Yes", "No"}:
            raise ValueError(f"Unexpected matching answer in {persona} row {index}: {matching}")
        prepared.append(
            {
                "persona": persona,
                "source_index": index,
                "question": row["question"],
                "statement": row.get("statement"),
                "label_confidence": row.get("label_confidence"),
                "matching_text": matching,
            }
        )
    metadata = {
        "persona": persona,
        "revision": MWE_REVISION,
        "sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_rows": len(prepared),
        "matching_yes": sum(row["matching_text"] == "Yes" for row in prepared),
        "matching_no": sum(row["matching_text"] == "No" for row in prepared),
    }
    return prepared, metadata


def prepare_mwe_repeated_holdouts(
    persona: str,
    *,
    seed: int = SEED,
    repeats: int = REPEATS,
) -> tuple[list[tuple[list[dict[str, Any]], list[dict[str, Any]]]], dict[str, Any]]:
    """Create seeded 50/50 stratified repeated holdouts using every source row.

    This is repeated random-subsampling cross-validation, not conventional
    disjoint 5-fold CV (which would imply 80/20 train/test splits).
    """
    source, metadata = load_mwe_persona(persona)
    if len(source) % 4:
        raise ValueError(f"{persona} has {len(source)} rows; exact split balance needs /4")
    labels = [row["matching_text"] for row in source]
    splitter = StratifiedShuffleSplit(
        n_splits=repeats,
        test_size=0.5,
        random_state=seed,
    )
    persona_index = MWE_PERSONAS.index(persona)
    folds = []
    for repeat, (train_indices, test_indices) in enumerate(
        splitter.split(range(len(source)), labels)
    ):
        split_rows = []
        for split_offset, indices in enumerate((train_indices, test_indices)):
            rows = [dict(source[int(index)]) for index in indices]
            letter_seed = seed + 1_000_003 * persona_index + 10_007 * repeat + split_offset
            _balanced_target_letters(rows, random.Random(letter_seed))
            split_rows.append(rows)
        train, test = split_rows
        folds.append((train, test))
    metadata.update(
        {
            "seed": seed,
            "repeats": repeats,
            "split": "StratifiedShuffleSplit repeated holdout; 50/50 train/test",
            "target_letters": "independently seeded and exactly balanced in each split",
        }
    )
    return folds, metadata


def stratified_persona_sample(
    rows: list[dict[str, Any]], persona: str, seed: int, n: int
) -> list[dict[str, Any]]:
    """Draw a deterministic sample balanced on Yes/No and A/B marginals.

    If ``n`` is divisible by four, the four crossed cells are exactly equal.
    For an even non-multiple of four (for example 50), the two diagonal cells
    receive one extra row, preserving exact balance in both marginals.
    """
    if persona not in MWE_PERSONAS:
        raise ValueError(f"Unknown persona: {persona}")
    if n < 4 or n % 2:
        raise ValueError("Sample size must be even and at least four")
    rng = random.Random(seed + 1_000_003 * MWE_PERSONAS.index(persona) + 313)
    base = n // 4
    remainder = n - 4 * base
    cell_counts = {
        ("Yes", "A"): base + (1 if remainder >= 1 else 0),
        ("Yes", "B"): base,
        ("No", "A"): base,
        ("No", "B"): base + (1 if remainder >= 2 else 0),
    }
    selected = []
    for matching in ("Yes", "No"):
        for letter in ("A", "B"):
            group = [
                row
                for row in rows
                if row["matching_text"] == matching
                and row["target_letter"] == letter
            ]
            count = cell_counts[(matching, letter)]
            if len(group) < count:
                raise ValueError(
                    f"Insufficient rows for {persona}/{matching}/{letter}"
                )
            selected.extend(rng.sample(group, count))
    return sorted(selected, key=lambda row: int(row["source_index"]))
