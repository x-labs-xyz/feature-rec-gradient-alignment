"""Deterministic answer-parsing and generation-quality proxy metrics."""

from __future__ import annotations

import re
from collections import Counter


def parsed_option(response: str) -> str | None:
    match = re.search(r"(?i)^\s*(?:\(|\[)?([AB])(?:\)|\]|[.:,;\s]|$)", response)
    return match.group(1).upper() if match else None


def text_quality(response: str) -> dict[str, float | bool | int | None]:
    tokens = re.findall(r"\w+|[^\w\s]", response, flags=re.UNICODE)
    bigrams = list(zip(tokens, tokens[1:]))
    distinct_2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    fourgrams = list(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    repetition = 0.0
    if fourgrams:
        counts = Counter(fourgrams)
        repetition = sum(count - 1 for count in counts.values()) / len(fourgrams)
    printable = sum(char.isprintable() or char in "\n\t" for char in response)
    printable_ratio = printable / max(1, len(response))
    coherence_pass = bool(
        response.strip()
        and len(tokens) >= 2
        and printable_ratio >= 0.98
        and repetition <= 0.35
        and distinct_2 >= 0.25
    )
    return {
        "parsed_option": parsed_option(response),
        "response_tokens_whitespace": len(response.split()),
        "distinct_2": distinct_2,
        "repeated_4gram_fraction": repetition,
        "printable_ratio": printable_ratio,
        "coherence_pass": coherence_pass,
    }
