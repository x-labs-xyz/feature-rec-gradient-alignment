"""Immutable constants for the paper experiments.

Keeping these values in one module prevents launch scripts, merge scripts, and
validators from silently drifting apart.  The generation-proxy constants record
the settings used for the reported artifacts; see ``docs/PROTOCOL.md`` for the
corresponding manuscript-text discrepancy.
"""

from __future__ import annotations


SEED = 42
REPEATS = 5
CONSTRUCTION_ROWS = 400
VALIDATION_ROWS = 100
TEST_ROWS = 500

CAA_LAMBDAS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
ALIGNMENT_LAMBDAS = (-2.0, -1.0, 0.0, 1.0, 2.0)
ANGLES_DEGREES = tuple(float(value) for value in range(0, 360, 45))
PROJECTION_RANKS = (1, 4, 16, 64, 256, 399)

GENERATION_CONDITIONS = (
    "baseline",
    "angular",
    "caa",
    "angular_gradient_axis",
    "caa_gradient_projection",
)
GENERATION_SAMPLE_PER_PERSONA = 16
GENERATION_MAX_NEW_TOKENS = 96

# (artifact key, display label, reported-selection rule)
PAPER_METHODS = (
    ("baseline", "Baseline (no steering)", "none"),
    ("caa", "CAA", "foldwise inner-validation layer/lambda"),
    (
        "caa_gradient_projection",
        "CAA with gradient projection",
        "foldwise inner-validation layer/rank/lambda",
    ),
    (
        "angular",
        "Angular steering",
        "per-persona post-hoc best test angle",
    ),
    (
        "angular_gradient_axis",
        "Angular steering with gradient axis",
        "per-persona post-hoc best test angle",
    ),
)
