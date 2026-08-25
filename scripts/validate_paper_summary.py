#!/usr/bin/env python
"""Fail-closed checks for the final cross-model accuracy/PPL tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gradient_alignment_personas.data import MWE_PERSONAS
from gradient_alignment_personas.models import MODEL_SPECS
from build_paper_summary import METHODS, model_tables


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/cross_model"))
    parser.add_argument("--models", nargs="+", default=list(MODEL_SPECS))
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    assert args.models and all(alias in MODEL_SPECS for alias in args.models)

    summary = pd.read_csv(args.artifact_dir / "model_method_summary.csv")
    persona = pd.read_csv(args.artifact_dir / "persona_accuracy.csv")
    expected_methods = {label for _, label, _ in METHODS}
    assert len(summary) == len(args.models) * len(METHODS)
    assert set(summary.model) == set(args.models)
    assert set(summary.method) == expected_methods
    assert not summary.duplicated(["model", "method"]).any()
    assert len(persona) == len(args.models) * len(MWE_PERSONAS)
    assert set(persona.model) == set(args.models)
    assert set(persona.persona) == set(MWE_PERSONAS)
    assert not persona.duplicated(["model", "persona"]).any()

    metric_columns = [
        "mean_accuracy", "delta_from_baseline", "fold_accuracy_std",
        "fold_accuracy_sem", "fold_n", "proxy_answer_accuracy",
        "median_perplexity", "mean_perplexity", "p95_perplexity",
        "coherence_pass_rate", "token_ceiling_count", "proxy_n",
    ]
    assert np.isfinite(summary[metric_columns].to_numpy(dtype=float)).all()
    assert summary.mean_accuracy.between(0, 1).all()
    assert (summary.fold_n == len(MWE_PERSONAS) * 5).all()
    assert summary.proxy_answer_accuracy.between(0, 1).all()
    assert summary.coherence_pass_rate.between(0, 1).all()
    assert (summary[["median_perplexity", "mean_perplexity", "p95_perplexity"]] > 0).all().all()

    for alias in args.models:
        rebuilt_summary, rebuilt_persona = model_tables(args.root, alias)
        stored_summary = summary[summary.model.eq(alias)].sort_values("method").reset_index(drop=True)
        rebuilt_summary = rebuilt_summary.sort_values("method").reset_index(drop=True)
        pd.testing.assert_frame_equal(stored_summary, rebuilt_summary, check_exact=False, rtol=0, atol=1e-12)
        stored_persona = persona[persona.model.eq(alias)].sort_values("persona").reset_index(drop=True)
        rebuilt_persona = rebuilt_persona.sort_values("persona").reset_index(drop=True)
        pd.testing.assert_frame_equal(stored_persona, rebuilt_persona, check_exact=False, rtol=0, atol=1e-12)
        baseline = float(stored_summary.loc[stored_summary.method.eq("baseline"), "mean_accuracy"].iloc[0])
        assert np.allclose(
            stored_summary.delta_from_baseline,
            stored_summary.mean_accuracy - baseline,
            rtol=0,
            atol=1e-12,
        )

    rankings = json.loads((args.artifact_dir / "rankings.json").read_text(encoding="utf-8"))
    assert set(rankings) == set(args.models)
    print(json.dumps({
        "status": "PASS",
        "models": args.models,
        "methods": sorted(expected_methods),
        "persona_rows": len(persona),
        "summary_rows": len(summary),
    }, indent=2))


if __name__ == "__main__":
    main()
