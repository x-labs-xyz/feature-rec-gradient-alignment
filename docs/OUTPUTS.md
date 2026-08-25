# Output schemas and integrity

All GPU runners are checkpointable and write a `metadata.json` containing the
model revision, dataset revision, split description, visible CUDA count, and
method-specific settings. Split manifests preserve source indices and randomized
target letters without redistributing source question text.

## Method artifacts

- `angular/`: merged `fold_results.csv`, `persona_summary.csv`, direction files,
  and split manifests.
- `caa/`: layer/lambda validation tables, all test-lambda rows,
  `validation_tuned_test_rows.csv`, `persona_comparison.csv`, directions, and
  exact 400/100/500 manifests.
- `caa_gradient_projection/`: layer/rank/lambda validation, rank-ablation test
  rows, projection diagnostics, validation-selected rows, and persona summaries.
- `angular_gradient_axis/`: fold/angle rows, selected gradient axes, and
  comparison to classical angular steering.
- `coherence/`: lossless prompt/response JSONL, aggregate and per-persona
  coherence/perplexity summaries, and the matched sample manifest.
- `rank_generation/`: rank-wise forced-choice accuracy, matched generations,
  lexical coherence proxies, median/mean/p95 conditional perplexity, and a
  combined baseline/rank summary.

## Gradient-alignment artifacts

`gradient_alignment_construction_shards/` contains large float32 memmaps of
construction positive/negative answer-token block activations. The merged
`gradient_alignment_construction/` contains one row per persona-layer site,
lambda curves, construction-gradient correlations, and layer/persona summaries.

`gradient_alignment_heldout_shards/` contains one compressed checkpoint per
persona. `gradient_alignment_heldout/` contains:

- `intervention_sites.csv`: construction diagnostics, steerability, and mean
  held-out per-example projected cosines.
- `primary_correlations_k399.csv`: the primary raw and controlled correlations.
- `correlations_all_projections.csv`: raw plus every rank-ablation correlation.
- `per_example_cosines.csv.gz`: scalar long-form cosine diagnostics; no vectors.
- directional-derivative, averaging-order, distribution, metadata, and report
  audits.

## Validation behavior

Merge scripts fail on incomplete coverage, duplicate fold/site/example keys,
unexpected model architecture, split drift, A/B imbalance, invalid projection
rank, or non-finite statistics. `validate_generation_proxy.py` recomputes answer
parsing and lexical coherence from the saved response text and retokenizes every
response. `validate_paper_summary.py` rebuilds all table rows from upstream
method artifacts before comparing them with the saved summary.

Generated reports include numeric results by design, but this submitted folder
contains none of those generated files. The default `.gitignore` excludes
`outputs/` and `artifacts/`.
