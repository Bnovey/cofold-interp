# Stage 1 · Crosscoder feature use

**Decision · 2026-12-31 UTC.** Keep the original crosscoder as the
baseline. The sharpest loss of feature use happens in the first epoch.
Standardizing scores spreads work across more features, but overall
reconstruction on the other dimer falls in both directions. None of
the procedures approaches the under-10% inactivity requirement.

[The next experiment](STAGE1_AUXK.md) adds a third training dimer, a new
validation dimer and a sweep of width, sparsity and auxiliary training.

## Encoder results

On both development dimers together, the seed 0 baseline exactly
reproduced the pilot training metrics. Each entry below averages seeds
0 and 1. The first four numeric columns show the percentage of features
that never fired when replaying the training rows at that checkpoint.
The last three columns describe epoch 16.

| Encoder | Initial | Epoch 1 | Epoch 4 | Epoch 16 | Effective features | Overall R² | Pair R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 16.0% | 66.5% | 58.2% | 63.7% | 359 | 0.963 | 0.9005 |
| Unit weight norms | 16.0% | 66.7% | 60.9% | 68.4% | 338 | 0.959 | 0.8925 |
| Standardized scores | 3.7% | 49.5% | 52.9% | 57.1% | 1,054 | 0.952 | 0.8913 |

The effective count measures how evenly activations are distributed.
For example, 359 equally frequent features would have the same entropy
as the original model's observed firing distribution. Forcing unit
weight norms did not prevent the first-epoch loss. With standardized
scores, the busiest tenth accounted for 54.3% of activations, down from
91.4%. This gain came with lower reconstruction quality. Standardization
also changes the initial distribution and removes the learned bias, so
the comparison cannot identify which change produced the difference.

### Transfer between the two development dimers

Each entry is R² on the other dimer after fitting on just one, with seed 0.

| Fit → evaluate | Original overall / pair | Unit norms overall / pair | Standardized overall / pair |
|---|---:|---:|---:|
| 1G6U → 1UTG | 0.781 / 0.600 | 0.783 / 0.598 | 0.690 / 0.608 |
| 1UTG → 1G6U | 0.899 / 0.827 | 0.890 / 0.820 | 0.861 / 0.811 |

The standardized encoder improved pair R² slightly in one direction
and lost more in the reverse direction. The two fits used different
numbers of training rows and optimizer updates. Interpret comparisons
within each direction only.

## Matched sample results

Each percentage averages the two optimizer seeds on the same sampled
rows. The table shows the fraction of the 3,584 features that never
activated, before and after the 192 updates.

| Source | 1,024 initial | 1,024 final | 3,072 initial | 3,072 final |
|---|---:|---:|---:|---:|
| 1G6U | 52.0% | 76.0% | 42.7% | 73.9% |
| 1UTG | 38.4% | 64.2% | 24.3% | 63.1% |
| Half each | 39.5% | 66.5% | 26.1% | 66.6% |

Tripling the row count improved initial coverage for every composition.
After fitting, the largest gain was 2.1 percentage points. Mixing the
dimers gave an intermediate result at both sizes. More samples of these
same dimers did little to reduce inactivity after fitting. The experiment
leaves open what adding many unrelated complexes would do.

## Comparison fixed before fitting

The [pilot](STAGE1_SAE.md) used at most 16 features per row. On the
10,279 training rows, just 378 of 3,584 features fired at least 100 times.
They accounted for 150,740 of 164,464 activations. Their median encoder
row norm was 1.192, compared with 1.003 for unused features. This is a
correlation. A feature might grow because it already wins the competition.

Keep the joint pilot settings, row selection, input normalization and
decoder normalization fixed. Compare three training procedures.

1. Repeat the pilot unchanged.
2. Normalize each encoder weight row to unit length after each update.
   Keep the learned bias.
3. Standardize each encoder output across the training minibatch before
   selecting the top 16 positive scores. Use no learned gain or bias.
   For evaluation, freeze the mean and population variance of each score
   across all fit rows. Never use evaluation batch statistics.

Fit on both development dimers for seeds 0 and 1. Inspect feature use
and reconstruction at epochs 0, 1, 4 and 16. Require seed 0 of the original
procedure to reproduce the pilot. Record the fraction of features that
never fire, counts firing at least ten times, share of activations taken
by the most frequent 10% of features, and the effective number of features
(exp of Shannon entropy of positive firing counts normalized to sum to one).
Use the final epoch for comparisons. No checkpoint selection.

As a transfer check, fit on 1G6U alone and evaluate on 1UTG, then reverse
the roles, using seed 0. Compare overall and pair-stream R² on the other
dimer. A drop in unused fraction with worse transfer is a tradeoff.
These are development comparisons. Keep 2ZTA, 1AFO and 1ROP out of every
run. No Gate 1 decision or population inference from these results.

## Matched row-count control

After the first baseline run, add a separate check of dataset size and
composition using the original encoder. Compare 1,024 and 3,072 distinct
row indices. Within each size, draw all rows from 1G6U, all from 1UTG or
half from each. Use nested prefixes of a fixed permutation per dimer.
Use the same row draw for both optimizer seeds (0 and 1), 192 updates
of 256 rows per run and the same optimizer and architecture. Smaller
samples thus get more passes. Measure initial and final usage on the fit
rows, including how much the inactive fraction changes during fitting.
No row-level confidence intervals. This check changes the number of rows
available both for learning and for counting activations. It cannot isolate
the contribution of each process or estimate a population effect.

## Reproduction

Use the [pilot environment and cached inputs](STAGE1_SAE.md#reproduction)
from the repository root. Both scripts run on CPU and verify the loader
and training captures against the pilot's provenance. They write metrics
and sidecars, leaving the original pilot checkpoints unchanged.

```sh
results/step5/run scripts/24_sae_usage.py
results/step5/run scripts/25_sae_mix.py
results/step5/run -m pytest -q tests/test_sae.py
```

The [encoder comparison](../scripts/24_sae_usage.py) saves
[training trajectories and transfer scores](../results/stage1/usage.json).
The [sample comparison](../scripts/25_sae_mix.py) saves
[matched row-count results](../results/stage1/mix.json). Draw seed 73
fixes the row samples. The same optimizer seed controls both initialization
and shuffle order. Only the original pilot used the three external test
dimers. The later comparisons load just the two development captures.

The [training code](../src/igv/sae.py) defaults to the original behavior.
For the standardized model, training statistics come from the minibatch.
Each recorded evaluation recomputes and freezes moments over the entire
fit sample using the current encoder. The variance denominator is the
number of fit rows and the stabilizing constant is 0.00001. The scored
row cannot change its normalization. The top decile contains 359 features,
rounded up. Counts measure positive activations, regardless of magnitude.
