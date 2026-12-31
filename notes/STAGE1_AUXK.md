# Stage 1 · Giving inactive features a training signal

**Development result · 2026-12-31 UTC.** The smaller dictionary with
896 features and up to 32 active per pair met the two measured thresholds
in both seeds with or without extra training. It is the only size and
sparsity combination to do so. Keep ordinary training as the baseline
for replication, with this AuxK variant as a paired comparison.
**Gate 1 remains open.** This sweep used one validation dimer.
The [follow-up](STAGE1_FEATURE_IG.md) checks attribution on that dimer
and reconstruction on a separate panel.

## What changed

Each cell reports **ordinary training / AuxK** averaged over the same
two seeds. Inactivity and effective feature count use the 6,144 fit rows.
Both R² columns use all 9,183 sampled validation rows on 1MHO. Effective
count describes how evenly features are used, as defined in the
[previous experiment](STAGE1_USAGE.md#encoder-results).

| Features | Per pair | Unused | Effective count | Overall R² | Pair R² |
|---:|---:|---:|---:|---:|---:|
| 896 | 16 | 29.0% / 32.9% | 249 / 265 | 0.850 / 0.855 | 0.714 / 0.719 |
| 896 | 32 | 5.6% / 4.0% | 370 / 391 | 0.890 / 0.891 | 0.793 / 0.796 |
| 1792 | 16 | 45.6% / 64.1% | 288 / 280 | 0.853 / 0.859 | 0.720 / 0.725 |
| 1792 | 32 | 14.4% / 30.7% | 467 / 481 | 0.892 / 0.895 | 0.800 / 0.805 |
| 3584 | 16 | 57.5% / 79.0% | 350 / 315 | 0.849 / 0.858 | 0.717 / 0.724 |
| 3584 | 32 | 25.4% / 60.2% | 591 / 528 | 0.888 / 0.893 | 0.800 / 0.803 |

- Allowing 32 entries per pair instead of 16 improved both reconstruction
  and coverage for every matched width, seed and training method.
- AuxK lowered inactivity in two of twelve matched comparisons, both at
  896 features and 32 active per pair. It increased inactivity in the
  other ten. It did improve overall R² slightly in all twelve. At 896/32
  the average improvement was less than 0.001.
- The [exploratory PCA comparison](../results/stage1/auxk_pca.json)
  reached overall R² of 0.745 and 0.841 for ranks 16 and 32, with pair
  R² of 0.623 and 0.739. The best pair R² across dictionary settings
  averaged 0.805. Pair reconstruction remains weaker than the overall
  number suggests. The 0.85 gate applies to overall reconstruction.
- The original test dimers played no role in this sweep. Because we
  compared configurations on 1MHO, it is now development data. Replicate
  on a larger set of unrelated complexes before interpreting features.

## Development split fixed before inference

Add [1ARR](https://www.rcsb.org/structure/1ARR) to the two original fit
examples, 1G6U and 1UTG. Reserve [1MHO](https://www.rcsb.org/structure/1MHO)
for development validation only. These are small public homodimers selected
from PDB headers for size and distinct identities, before inspecting their
activations. Use the existing sequence-only, seed 0 base model procedure.
Keep 2ZTA, 1AFO and 1ROP untouched. A single new validation example cannot
replace a family-level test. Use this exercise only to choose what to
study next. Neither labels nor experimental binding enter training.

## Comparison fixed before fitting

Use the original joint encoder, stream normalization and pair sampling.
Pick 2,048 rows without replacement per fit dimer by a fixed permutation
(seed 73, in order 1G6U, 1UTG, 1ARR). This balances the dimers. Use all
sampled 1MHO rows for evaluation. Compare widths 896, 1,792 and 3,584 at
k = 16 and 32, each with the ordinary loss and with AuxK. Repeat for
seeds 0 and 1. Pair initializations and minibatch orders within each
comparison. Train for 8 epochs of 24 batches of 256 rows at Adam 0.001.
These are short diagnostic runs. Compare only matched arms within this
study, since the pilot used a different corpus and update count.

A feature becomes eligible for auxiliary work after 8 consecutive
minibatches including the current one without any positive main activation.
For each row, use up to 32 eligible positive scores to reconstruct the
detached main residual in normalized units, without the decoder offset.
Add 1/32 of the auxiliary mean squared error divided by the mean squared
residual (floor 1e-8). Only main activations reset inactivity counters.
Ignore auxiliary codes for all metrics.

Report fit inactivity and effective feature count, and validation overall
and pair-stream R². Compare AuxK to the matched ordinary fit for both seeds.
Prefer smaller inactive fractions only if reconstruction also holds up.
Keep reporting every configuration. The original Gate 1 requirements
still apply, including the separate attribution test. Do not use this
sweep to claim a Gate 1 pass.

## How to read the checks

Imagine a dictionary in which each entry describes a pattern in the model's
numbers. For every pair of amino acids the crosscoder picks a short list of
entries and gives each a weight. A second step uses that list to rebuild
the numbers. We can ask three questions in sequence.

1. **Does it use the dictionary?** We count entries that never appear in
   any list when we replay the training examples. We want fewer than one
   in ten to sit idle. We also check whether a handful of entries account
   for most of the selections.
2. **Can it describe a new example?** We compare the rebuilt numbers with
   the original ones on a dimer excluded from training. An R² of 1 means
   a perfect reconstruction. Zero is what we would get by always predicting
   each channel's average on that example. We check the numbers that
   describe pairs separately because Protenix uses those to score how
   confidently it has placed the chains relative to each other.
3. **Did it capture the patterns that matter for the score?** An example
   could be reconstructed well overall while missing a small detail that
   changes confidence a lot. We can trace the score through the dictionary
   and measure how much credit goes to the leftover error.

AuxK gives unused entries a second job during training. They try to
describe what the ordinary list missed. At evaluation that extra job is
gone. Every comparison uses only the ordinary list.

## Reproduction

Use the [original pilot environment](STAGE1_SAE.md#reproduction) with
the pinned Protenix checkout, model weights and original fit captures.
The first command uses the same capture code with two additional PDB
file hashes. The default five Stage 0 cases are unchanged.

```sh
results/step5/run scripts/19_capture_dimers.py --cases 1ARR 1MHO
results/step5/run scripts/26_sae_auxk.py fit
results/step5/run scripts/26_sae_auxk.py evaluate
results/step5/run scripts/27_verify_auxk.py
results/step5/run -m pytest -q tests/test_sae_auxk.py tests/test_sae.py
```

The [runner](../scripts/26_sae_auxk.py) saves all 24 fits locally in
`results/stage1/auxk_fits/` before reading validation rows. Evaluation
checks the source files, training identities, sweep settings and checkpoint
hashes. The [report](../results/stage1/auxk.json) and
[provenance](../results/stage1/auxk.json.prov.json) include all runs.

For additional context, after seeing the early training counts and before
scoring 1MHO, include rank-16 and rank-32 PCA reconstructions on the same
training and validation rows. This exploratory control uses the training
means, scales and principal directions. Rank matches the maximum number
of selected entries, although PCA has far fewer parameters.
