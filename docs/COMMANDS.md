# Reproduction commands

Run these commands from the package root after `pip install -e .`. The examples
show one model; repeat the entire sequence with `MODEL=llama31_8b` and
`MODEL=gemma3_12b`. The launcher starts only GPU 0 and GPU 1 and writes separate
logs under each shard root.

```bash
MODEL=qwen3_14b
ROOT=outputs/${MODEL}
```

## 1. Angular steering and unsteered baseline

```bash
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root ${ROOT}/angular_shards -- \
  python scripts/run_angular.py --model ${MODEL} \
  --persona-start {shard_start} --persona-stop {shard_stop} \
  --output-dir {shard_output}

python scripts/summarize_angular.py \
  --shards ${ROOT}/angular_shards/gpu0 ${ROOT}/angular_shards/gpu1 \
  --output-dir ${ROOT}/angular
```

`summarize_angular.py` reports the exact executed post-hoc per-persona angle
selection described in `PROTOCOL.md`.

## 2. CAA

```bash
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root ${ROOT}/caa_shards -- \
  python scripts/run_caa.py --model ${MODEL} \
  --angular-dir ${ROOT}/angular \
  --persona-start {shard_start} --persona-stop {shard_stop} \
  --output-dir {shard_output}

python scripts/summarize_caa.py --model ${MODEL} \
  --shards ${ROOT}/caa_shards/gpu0 ${ROOT}/caa_shards/gpu1 \
  --angular-dir ${ROOT}/angular \
  --output-dir ${ROOT}/caa
```

## 3. CAA with gradient projection and rank ablation

```bash
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root ${ROOT}/caa_gradient_projection_shards -- \
  python scripts/run_caa_gradient_projection.py --model ${MODEL} \
  --caa-dir ${ROOT}/caa \
  --persona-start {shard_start} --persona-stop {shard_stop} \
  --output-dir {shard_output}

python scripts/summarize_caa_gradient_projection.py --model ${MODEL} \
  --shards ${ROOT}/caa_gradient_projection_shards/gpu0 \
           ${ROOT}/caa_gradient_projection_shards/gpu1 \
  --caa-dir ${ROOT}/caa --angular-dir ${ROOT}/angular \
  --output-dir ${ROOT}/caa_gradient_projection
```

The test archive includes all configured ranks; the main selected score uses
only the rank and lambda chosen on that fold's validation set.

## 4. Angular steering with gradient axis

```bash
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root ${ROOT}/angular_gradient_axis_shards -- \
  python scripts/run_angular_gradient_axis.py --model ${MODEL} \
  --angular-dir ${ROOT}/angular \
  --persona-start {shard_start} --persona-stop {shard_stop} \
  --output-dir {shard_output}

python scripts/summarize_angular_gradient_axis.py \
  --shards ${ROOT}/angular_gradient_axis_shards/gpu0 \
           ${ROOT}/angular_gradient_axis_shards/gpu1 \
  --angular-dir ${ROOT}/angular \
  --output-dir ${ROOT}/angular_gradient_axis
```

## 5. Matched generation, coherence proxy, and perplexity

The defaults below are the executed artifact protocol (16 examples and a
96-token ceiling). To run a distinct 50/128 audit, pass
`--sample-per-persona 50 --max-new-tokens 128` to the runner, merger, and
validator and keep it in a different output directory.

```bash
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root ${ROOT}/coherence_shards -- \
  python scripts/run_generation_proxy.py --model ${MODEL} \
  --angular-dir ${ROOT}/angular --caa-dir ${ROOT}/caa \
  --angular-gradient-axis-dir ${ROOT}/angular_gradient_axis \
  --caa-gradient-projection-dir ${ROOT}/caa_gradient_projection \
  --persona-start {shard_start} --persona-stop {shard_stop} \
  --output-dir {shard_output}

python scripts/summarize_generation_proxy.py --model ${MODEL} \
  --shards ${ROOT}/coherence_shards/gpu0 ${ROOT}/coherence_shards/gpu1 \
  --output-dir ${ROOT}/coherence

python scripts/validate_generation_proxy.py --model ${MODEL} \
  --artifact-dir ${ROOT}/coherence
```

### Projection-rank generation/perplexity ablation

This reuses the same repeat-0 sample and evaluates each validation-tuned rank.

```bash
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root ${ROOT}/rank_generation_shards -- \
  python scripts/run_rank_generation_proxy.py --model ${MODEL} \
  --caa-gradient-projection-dir ${ROOT}/caa_gradient_projection \
  --persona-start {shard_start} --persona-stop {shard_stop} \
  --output-dir {shard_output}

python scripts/summarize_rank_generation_proxy.py --model ${MODEL} \
  --shards ${ROOT}/rank_generation_shards/gpu0 \
           ${ROOT}/rank_generation_shards/gpu1 \
  --caa-gradient-projection-dir ${ROOT}/caa_gradient_projection \
  --baseline-proxy-dir ${ROOT}/coherence \
  --output-dir ${ROOT}/rank_generation
```

## 6. CAA steerability and construction-gradient alignment

This step uses the exact CAA directions and mean-gradient caches already created
above. Persona sharding avoids duplicating the large disk-backed activation
caches while still covering every model layer.

```bash
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root ${ROOT}/gradient_alignment_construction_shards -- \
  python scripts/run_gradient_alignment.py --model ${MODEL} \
  --caa-dir ${ROOT}/caa \
  --gradient-projection-dir ${ROOT}/caa_gradient_projection \
  --persona-start {shard_start} --persona-stop {shard_stop} \
  --output-dir {shard_output}

python scripts/summarize_gradient_alignment.py --model ${MODEL} \
  --shards ${ROOT}/gradient_alignment_construction_shards/gpu0 \
           ${ROOT}/gradient_alignment_construction_shards/gpu1 \
  --output-dir ${ROOT}/gradient_alignment_construction
```

## 7. Held-out per-example gradient alignment (paper statistic)

Each process reuses the matching construction shard. Its default persona range
is the complete persona list stored inside that shard, so no global
`--persona-start/--persona-stop` placeholders are passed here.

```bash
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root ${ROOT}/gradient_alignment_heldout_shards -- \
  python scripts/run_heldout_gradient_alignment.py --model ${MODEL} \
  --construction-artifact \
    ${ROOT}/gradient_alignment_construction_shards/gpu{gpu} \
  --physical-gpu {gpu} --output-dir {shard_output}

python scripts/summarize_heldout_gradient_alignment.py --model ${MODEL} \
  --base-artifact ${ROOT}/gradient_alignment_construction \
  --example-shards ${ROOT}/gradient_alignment_heldout_shards/gpu0 \
                   ${ROOT}/gradient_alignment_heldout_shards/gpu1 \
  --output-dir ${ROOT}/gradient_alignment_heldout
```

`run_heldout_gradient_alignment.py` checkpoints after small batches and writes
only scalar example/site diagnostics plus running gradient sums; it does not
store the full high-dimensional per-example gradients.

## 8. Cross-model tables and figures

After all three model roots are complete:

```bash
python scripts/build_paper_summary.py \
  --root outputs --output-dir outputs/paper_summary

python scripts/validate_paper_summary.py \
  --root outputs --artifact-dir outputs/paper_summary

python scripts/compare_gradient_alignment_models.py \
  --artifact qwen3_14b=outputs/qwen3_14b/gradient_alignment_heldout \
  --artifact llama31_8b=outputs/llama31_8b/gradient_alignment_heldout \
  --artifact gemma3_12b=outputs/gemma3_12b/gradient_alignment_heldout \
  --output-dir outputs/gradient_alignment_comparison

python scripts/plot_gradient_alignment.py \
  --artifact qwen3_14b=outputs/qwen3_14b/gradient_alignment_heldout \
  --artifact llama31_8b=outputs/llama31_8b/gradient_alignment_heldout \
  --artifact gemma3_12b=outputs/gemma3_12b/gradient_alignment_heldout \
  --output-dir outputs/gradient_alignment_figures

python scripts/plot_persona_gradient_advantage.py \
  --persona-accuracy outputs/paper_summary/persona_accuracy.csv \
  --output-dir outputs/persona_gradient_advantage_figure
```

No command in this document reads any historical result artifact. Every
dependency is produced by an earlier command from the pinned sources.
