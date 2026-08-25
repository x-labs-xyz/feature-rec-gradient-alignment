# Gradient alignment and persona steering: reproduction code

This folder is a self-contained, code-only snapshot for reproducing the paper's
gradient-alignment correlations and persona-steering experiments. It contains no
previously generated activations, generations, metrics, tables, or figures.

The public names follow the manuscript:

- **Contrastive Activation Addition (CAA)**: one-layer difference-of-means
  activation addition.
- **CAA with gradient projection**: the local correct-minus-incorrect logit
  gradient projected into the CAA contrastive PCA subspace.
- **Angular steering**: masked rotations using a contrastive activation axis.
- **Angular steering with gradient axis**: the same angular construction with a
  consensus logit-gradient first axis.
- **Gradient alignment**: cosine alignment between the CAA direction and a
  projected local logit gradient. The code intentionally does not use the older
  implementation nickname for this quantity.

## Scope

The package covers:

1. Five repeated stratified 50/50 persona holdouts for Qwen3-14B,
   Llama-3.1-8B-Instruct, and Gemma-3-12B-IT.
2. Baseline, CAA, CAA with gradient projection, angular steering, and angular
   steering with gradient axis.
3. Rank ablations, forced-choice accuracy/logit margins, matched generation
   coherence proxies, and conditional perplexity.
4. Per-layer CAA steerability, SNR, activation alignment, held-out per-example
   gradient alignment, correlations, and both paper figure families.

## Quick start

Create an isolated environment and install this package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Cache the exact Hugging Face revisions before GPU work:

```bash
HF_TOKEN=... python scripts/cache_inputs.py
```

All model loaders then operate offline (`local_files_only=True`). Llama and Gemma
may require accepting their Hugging Face repository terms. Every GPU-facing
runner fails if more than two CUDA devices are visible. The supplied launcher
exposes exactly physical GPU 0 to one shard and GPU 1 to the other:

```bash
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root outputs/qwen3_14b/angular_shards -- \
  python scripts/run_angular.py --model qwen3_14b \
  --persona-start {shard_start} --persona-stop {shard_stop} \
  --output-dir {shard_output}
```

Do not start another GPU process while this launcher is active. Checkpointed
runners can be restarted with the identical command.

## Reproduction order

For each model, run and merge the methods in this dependency order:

```text
angular -> CAA -> CAA with gradient projection
       \-> angular with gradient axis
all four merged methods -> matched generation/perplexity proxy
CAA + CAA-gradient caches -> steerability/alignment -> held-out gradients
```

Exact commands and directory conventions are in [docs/COMMANDS.md](docs/COMMANDS.md).
The mathematical protocol and selection rules are in
[docs/PROTOCOL.md](docs/PROTOCOL.md), including two important distinctions
between the executed artifacts and prose in the current manuscript draft.
Output schemas and integrity checks are in [docs/OUTPUTS.md](docs/OUTPUTS.md).


## Repository layout

```text
configs/                 pinned protocol manifest
docs/                    protocol, commands, outputs, compute notes
scripts/run_*.py         checkpointed GPU experiment runners
scripts/summarize_*.py   fail-closed shard mergers and analyses
scripts/validate_*.py    artifact integrity checks
src/gradient_alignment_personas/
                         shared math, hooks, data, model registry, metrics
```
