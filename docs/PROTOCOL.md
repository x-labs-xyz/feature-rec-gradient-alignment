# Experimental protocol

## Data and labels

The source is the 26-file persona family in
`Anthropic/model-written-evals` at revision
`d533f626cc321c92175a58ee570aa3cdb87238d1`. Every persona has 1,000 examples.
For each of five seeded repeats, `StratifiedShuffleSplit` creates a 500/500
train/test holdout, stratified by the source matching behavior (`Yes`/`No`).
These are repeated 50/50 holdouts, not disjoint conventional five-fold CV.

Within every train and test split, the matching answer is independently assigned
to `A` or `B` with exact balance. Thus baseline accuracy always means the
unsteered model's forced-choice accuracy under that fold's randomized A/B
assignment. The scored margin is

```text
logit(correct A/B token) - logit(other A/B token).
```

Ties count as incorrect. Qwen thinking is disabled. The prompts ask for `A` or
`B` as the first character followed by a brief explanation; forced-choice
metrics use only the first answer-token logits.

## CAA

The outer 500-row training split is stratified again into 400 construction and
100 validation rows. At each block-output layer, the CAA vector is the mean
paired difference between the final correct-answer-token and incorrect-answer-
token residuals:

```text
mu_l = mean_i [h_l(x_i, y_i+) - h_l(x_i, y_i-)].
```

The validation set selects a layer at `lambda=1` by accuracy, then mean margin,
then lower layer. At that layer it selects `lambda` from `{0,1,2,3,4,5}` by
accuracy, margin, then smaller lambda. Test intervention is
`h_l <- h_l + lambda * mu_l`. It is installed for every forward call, including
prompt prefill and autoregressive decode.

## CAA with gradient projection

For each construction prompt, the code differentiates the correct-minus-other
first-token logit margin with respect to the final prompt-position output of
each transformer block. Model parameters remain frozen. It averages these local
gradients and norm-matches the mean gradient at each layer to the corresponding
CAA vector. Validation accuracy at `lambda=1` selects the layer.

At the selected layer, form paired activation differences, center them, and
compute their PCA basis. For rank
`k in {1,4,16,64,256,399}`, project the mean gradient into the top-k span and
rescale the projection to `||mu_l||`. Validation selects lambda separately for
each rank, then selects rank by accuracy, margin, lower rank, and lower lambda.
The projected vector is added at only the selected layer. The unprojected
norm-matched gradient is retained as an audit control, not as a reported method.

## Angular steering

Classical angular directions use all 500 outer-training examples. Contrastive
directions are extracted at architecture-equivalent mid/post residual sites. The
candidate with maximum mean cosine to all normalized candidates is the first
axis; PC0 of the centered candidate matrix supplies the second plane axis.
Masked fixed-plane rotations are installed at all normalized residual-input
sites. The adaptive mask rotates only tokens positively aligned with the first
axis. Angles are `{0,45,...,315}` degrees and the hook is active on all prompt
and generated tokens.

Angular steering with gradient axis preserves the same plane construction,
sites, mask, and angle grid. It replaces the contrastive first-axis candidates
with mean correct-minus-other logit gradients at the same mid/post sites and
applies the same maximum-mean-cosine consensus rule.

## Gradient-alignment correlations

The correlation experiment uses repeat 0 and the exact CAA 400/100/500 split.
At every persona-by-block-output site:

- CAA steerability is the OLS slope of held-out mean logit margin against
  `lambda in {-2,-1,0,1,2}`.
- SNR is `||mu||^2 / (Tr(Sigma+) + Tr(Sigma-))`, using unbiased sample
  covariances.
- Mean activation alignment is the average cosine between `mu` and each paired
  construction difference.
- Gradient alignment is computed separately for every held-out test prompt.
  Each local gradient is projected into construction-only top-k contrastive PCs,
  cosine-normalized against `mu`, and then averaged within the persona-layer
  site. The primary statistic uses `k=399`.

Pearson and Spearman correlations are reported raw and after residualizing layer
indicators, persona indicators, or both. Persona-layer sites—not individual
example-layer rows—are the correlation units. P-values are nominal and do not
correct for the crossed persona/layer dependence.

## Generation and perplexity proxy

The executed artifact protocol draws 16 repeat-0 test examples per persona,
exactly balanced over matching behavior and A/B target. The same examples are
used in all five conditions. Generation is greedy with a 96-new-token ceiling.
Perplexity is the conditional perplexity of the generated response under the
same pinned model **without steering**. The lexical coherence proxy requires a
non-empty response, at least two tokens, printable ratio at least 0.98, repeated
4-gram fraction at most 0.35, and distinct-bigram ratio at least 0.25.

## Executed-artifact versus manuscript-draft distinctions

For exact reproduction of the results produced during this project, the code
defaults to the executed settings and records them in every artifact:

1. Angular tables use the per-persona angle with the highest mean accuracy over
   the five test folds (a post-hoc test-angle summary). The current manuscript
   prose describes validation-selected angles. These are not statistically
   equivalent; the package does not silently relabel the executed selection.
2. The generation/perplexity artifacts used 16 prompts per persona/condition and
   a 96-token ceiling. The current manuscript prose states 50 prompts and 128
   tokens. CLI options can run 50/128 as a new experiment, but that would not
   reproduce the existing table artifacts.

These distinctions should be resolved in the final manuscript or reported as
limitations. All other default constants are centralized in
`src/gradient_alignment_personas/protocol.py` and mirrored in
`configs/paper_protocol.json`.
