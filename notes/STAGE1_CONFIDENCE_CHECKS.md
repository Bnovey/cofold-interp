# Confidence follow-up

**Exploratory result · 2026-12-31 UTC.** A feature can affect ipTM even
when PCA reconstructs the confidence-relevant changes more accurately.
The more demanding question is whether the attribution ranking reliably
identifies which changes have large effects. These four dimers give mixed
evidence. No dictionary was retrained or selected using these checks.

## What happened when we reset features?

The IG ranking predicted the sign of 16 of 24 changes, including only
one of six on 5Z28. It produced larger mean absolute shifts than matched
controls in six of eight dimer and seed combinations, but larger shifts
than ranking by activation alone in only two. Five of the 24 IG picks
were also among the most active features in their respective fits. The
same four dimers recur across seeds and interventions. These counts are
descriptive, with no claim of significance or Gate 2 success.

Each number below is the mean absolute ipTM shift for three independent
resets from the original state. Each cell shows seed 0 / seed 1. The
last column counts sign agreement for IG picks across both seeds.

| Dimer | IG ranking | Activation ranking | Matched control | Signs |
|---|---:|---:|---:|---:|
| 4DJG | .00314 / .00143 | .00305 / .00292 | .00137 / .00125 | 5/6 |
| 1UDV | .00760 / .01844 | .00849 / .00436 | .00786 / .00167 | 4/6 |
| 4RZK | .02428 / .01333 | .02640 / .01480 | .01066 / .00111 | 6/6 |
| 5Z28 | .00329 / .00155 | .01753 / .00158 | .00220 / .00234 | 1/6 |

For example, on 5Z28, seed 1, removing feature 817's change from
baseline gave a predicted shift of +0.06309 and an observed shift
of −0.00092. The accounting identity for the full path still holds.
Attribution along a path where every feature varies can disagree with
an intervention that holds all other features fixed at the endpoint.
These manipulations test a model output with fixed coordinates. They
do not establish what a feature means biologically.

## What the PCA result establishes

Training rows supported 522 independent directions under the existing
numerical rank tolerance. We therefore report both the supported span
and the full 896-direction orthogonal completion. The additional 374
directions are arbitrary in the training null space. Both variants
gave identical error sums on both grids. The comparison still differs
from the SAE in coefficient signs and encoder constraints.

| Dimer | Ordinary SAE, seeds 0 / 1 | Fixed 32 PCs | Largest 32 coefficients per pair |
|---|---:|---:|---:|
| 4DJG | 4.2613 / 4.2384 | 4.9625 | 3.5376 |
| 1UDV | 2.1125 / 2.1436 | 2.2820 | 1.7832 |
| 4RZK | 3.5987 / 3.6962 | 3.9827 | 2.9745 |
| 5Z28 | 3.2239 / 3.2613 | 3.2090 | 2.7896 |

These are absolute attribution error sums on the refined grid. Lower is
better. Changing which 32 PCA coefficients are kept for each input
gave lower error than either ordinary SAE on all four cases. The
[original result](STAGE1_FEATURE_IG.md#confidence-validation-results)
used the same 32 principal components for every input.

On 5Z28 the SAE beat fixed PCA within chains (2.0104 / 2.0365 vs
2.0749), but lost across chains (1.2135 / 1.2249 vs 1.1341). This
locates the reversal. It does not establish the cause of the sign errors.

## Questions fixed before running these new checks

These are exploratory checks on the same four development dimers, chosen
after the [mixed validation result](STAGE1_FEATURE_IG.md). Keep the
original decision. Leave contact work and the four final test cases aside.

**Does the attribution identify influential changes?** Use the two ordinary
896/32 dictionaries. In each dimer rank features by the absolute value
of their signed contribution summed over all ordered pairs on the refined
grid. Take the top three. Separately rank the top three by the L2 norm of
their endpoint activations. Preserve overlaps between lists.

For each selected feature, independently reset its decoded pair contribution
to its baseline value at every site. Keep all other contributions, including
the reconstruction error, fixed. Replay the original confidence head with
coordinates unchanged. The predicted shift is minus the signed integrated
credit. The path attribution allocates a joint change, so a one-feature
reset at the endpoint need not agree. Count directional agreement, with
changes of at most 1e−5 ipTM unresolved. Report the actual shifts and the
mean absolute shift by ranking for each dimer and seed.

For each IG feature, choose a different active feature randomly from the
five closest unused alternatives by perturbation norm outside the IG top
three. Use seed 73 plus the base-36 dimer ID and dictionary seed. Scale
the control change to the same native pair-space L2 norm and report the
scale. This comparison checks the influence of direction at matched size.
It is a pilot, separate from zero ablation and the formal Gate 2 study.

**What does the PCA comparison tell us?** Keep fixed rank-32 PCA. Add a
control using the full orthogonal basis from the same normalized training
rows, retaining each endpoint's 32 largest absolute coefficients per pair.
This matches the number of available and active directions. Signed
coefficients, orthogonality and tied weights still differ from the SAE.
Compare absolute ipTM residuals on both grids. Split those sums into
within-chain (including diagonal) and cross-chain contributions to locate
the 5Z28 difference. Use no contact labels. This diagnoses reconstruction
efficiency only. It cannot establish feature meaning.

## Confidence follow-up

The [direction check](CONFIDENCE_DIRECTION.md) tested partial and full
resets and tracked changes in the winning ipTM alignment. Predicting
the direction improved. The [ranking experiment](CONFIDENCE_RANKING.md)
then compared the sizes of the effects each method identified.

## Reproduction

Use the [frozen validation caches](STAGE1_FEATURE_IG.md#four-case-confidence-validation).
Run the [confidence checks](../scripts/36_confidence_checks.py) to regenerate
the [per-feature results](../results/stage1/confidence_checks.json).

```sh
results/step5/run scripts/36_confidence_checks.py
results/step5/run -m pytest -q tests/test_confidence_checks.py
```
