# What drives Protenix confidence?

**Stage 1 pilot · 2026-12-31 UTC.** All five scores passed
the numerical checks across four inputs. The [primary ipTM experiment](../notes/STAGE0_DIMERS.md)
also passed the residual criterion on three held-out dimers. What the
remaining credit represents is still an open question. The
[first sparse dictionaries](../notes/STAGE1_SAE.md) reconstructed the
inputs well overall, but too many features were inactive to pass Gate 1.
A [smaller dictionary](../notes/STAGE1_AUXK.md) improved feature use.
On [one development case](../notes/STAGE1_FEATURE_IG.md), positive and
negative errors largely cancelled. Even untrained dictionaries passed
the signed error check. In the [four-case validation](../notes/STAGE1_FEATURE_IG.md#confidence-validation-results),
the trained dictionaries beat untrained controls on every case and
reduced absolute attribution error versus PCA on three of four.

Our longer-term question is whether two confident predictions can have
different explanations, and whether those differences help distinguish
experimentally confirmed binders from designs with no detected binding.
**An ipTM of 0.8 does not mean an 80% chance of binding.** It describes
confidence in the relative placement of chains.

## Where we measure

This diagram follows two protein chains through Protenix base v1.0.0
using the v1.1.0 source. Read downward to see how predictions become
scores. The highlighted route is the part we're investigating for ipTM.

```mermaid
flowchart TD
    input["Protein sequences and atom features"] --> embed["Input embedding"]
    embed --> trunk["Pairformer trunk"]
    trunk --> s["s · each residue"]
    trunk --> z["z · each ordered residue pair"]
    embed --> diff["Diffusion module"]
    s --> diff
    z --> diff
    diff --> xyz["Predicted 3D coordinates"]
    xyz --> head["Confidence head"]
    embed --> head
    s --> head
    z --> head
    z --> dist["Distogram head"]
    dist --> contact["Contact probabilities"]
    head --> local["pLDDT"]
    head --> resolved["Resolved"]
    head --> pae["PAE distribution"]
    head --> pde["PDE distribution"]
    pae --> ptm["pTM · whole structure"]
    pae --> iptm["ipTM · between chains"]
    pde --> gpde["gPDE · contact-weighted error"]
    contact --> gpde
    classDef focus fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    class z,head,pae,iptm focus
```

For these cases, each protein residue is a token. With **T** tokens,
the trunk produces two arrays of numbers.

- **Single representation `s`** has shape `[T, 384]`. Each row describes
  one residue in the context of the whole complex.
- **Pair representation `z`** has shape `[T, T, 128]`. Each entry describes
  a relationship from residue i to residue j. Reversing i and j can change it.

We run the model once, then reuse the same coordinates, earlier input
embedding (`s_inputs`) and interface masks while changing the final
`s` and `z`. This isolates how the confidence head reads those arrays.
It leaves out any effect a change might have through a new 3D prediction.

Within the confidence head, pair information updates single features.
Final single features have no route back into the pair outputs. That
explains why ipTM depends on the final `z` alone in this test, while
pLDDT can depend on both. See the [gradient checks](../notes/PROTENIX_STAGE0.md#what-the-cpu-check-established).

## What the outputs mean

A head is a learned part of the model that makes a prediction from its
internal features. The diffusion module generates coordinates. The
distogram head predicts a distribution of distances for each pair.
Protenix uses that distribution to estimate the probability that the pair
is closer than 8 Å. An ångström (Å) is one tenth of a nanometer.

The [confidence head](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/modules/confidence.py)
makes four predictions.

| Output | Full name | Plain-language question | How to read it |
|---|---|---|---|
| pLDDT | Predicted Local Distance Difference Test | How reliable is the geometry around this atom? | Higher is better on the 0–100 scale used here |
| Resolved | Experimentally resolved atom prediction | Would an experimental structure include coordinates for this atom? | Higher probability means more likely to be observed |
| PAE | Predicted Aligned Error | After aligning around residue A, how far off might residue B be? | Lower is better, in Å. The direction matters |
| PDE | Predicted Distance Error | How wrong might the distance between A and B be? | Lower is better, in Å. The order of A and B makes no difference |

**Why both PAE and PDE?** Imagine B is the right distance from A but on
the wrong side of it. The distance error can be zero even when the
position error after aligning around A is large. Two well-folded chains
can also have high local pLDDT while their relative placement is uncertain.

Protenix then [calculates summary scores](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/sample_confidence.py)
from the predictions.

| Score | Full name | What it summarizes |
|---|---|---|
| pTM | Predicted Template Modeling score | Overall arrangement of the structure, from the PAE probabilities. Higher is better, 0–1 |
| ipTM | Interface predicted Template Modeling score | Relative placement of different chains, from the cross-chain PAE probabilities. Higher is better, 0–1 |
| gPDE | Global Predicted Distance Error | Mean PDE weighted by predicted contact probabilities, including within-chain pairs. Lower is better, in Å |

### The five scores in our IG test

We use native **ipTM** and **gPDE** plus three [project-specific averages](../src/igv/protenix_score.py).
These are five ways to summarize outputs of the same model.

| Score | What we include | Final features with a gradient |
|---|---|---|
| ipTM | Pairs on different chains, across all valid alignment frames | `z` |
| gPDE | Pair errors and the changing contact weights from the distogram | `z` |
| Complex PDE | All distinct residue pairs with equal weight | `z` |
| Interface PAE | Both directions for cross-chain pairs whose representative atoms are less than 8 Å apart in the prediction | `z` |
| Interface pLDDT | Atoms of residues on either side of those interface pairs | `s` and `z` |

## What we are testing with Integrated Gradients

[Integrated Gradients (IG)](https://arxiv.org/abs/1703.01365) assigns
each input number a signed contribution to a score change. We start by
replacing each feature with its mean over residues or residue pairs.
We then move in a straight line from those mean values to the actual
arrays, measuring the score's sensitivity along the way.

For example, if the score rises from 0.30 to 0.80, all contributions
should sum to +0.50. Both `+0.60 − 0.10` and `+0.90 − 0.40` give that
total. They tell different stories about which features matter. This
is why we check more than the sum.

| Check | What must happen | Passing rule |
|---|---|---|
| Global completeness | Contributions add up to the overall change | Below 5% relative error on both grids |
| Local accuracy | Errors in different sections cannot hide by canceling each other | Sum of absolute section errors below 1% of the overall change on both grids |
| Attribution stability | Individual contributions stay similar when every section is split in half | Sum of absolute changes below 5% of the refined total absolute attribution, separately for each active array |

The [first run](../notes/PROTENIX_STAGE0.md#gate-a-results-on-gcp) used fixed
sampling. Only 2 of 10 combinations met both required resolutions. In the
[1VFB diagnostic](../notes/PROTENIX_STAGE0.md#1vfb-completeness-diagnostic),
independent gradient checks agreed closely. The fixed samples missed an
early peak in gPDE and sharp changes in ipTM. Protenix takes the maximum
over candidate alignment scores. On 1VFB we observed six changes in which
candidate won, each of which can abruptly change the gradient.

We specified a [new test](../notes/PROTENIX_STAGE0.md#adaptive-gate-a)
that samples difficult intervals more densely and checks the result once
on a finer grid. The original failure remains on record.

## What passed and what remains open

**First adaptive run.** All 15 totals passed and 13 of 15 passed every check. The table covers
one seed and one predicted structure per case. The full
[CUDA results](../notes/PROTENIX_STAGE0.md#adaptive-gate-a-results)
include both resolutions and the number of measurements.

| Case | ipTM | Other four scores |
|---|---|---|
| 1VFB | Passed all checks | All passed |
| EGFR example | Pair attribution drift was **7.47%** against a 5% limit | All passed |
| 3HFM, held out of the initial diagnosis | Refined local error was **1.72%** against a 1% limit | All passed |

The EGFR number measures change across the full pair array. It does
not identify which pairs moved. On 3HFM, about 93% of the local error
came from the section 40–70% of the way along the path. A [follow-up diagnostic](../notes/PROTENIX_STAGE0.md#iptm-frame-switch-diagnostic)
found 10 changes in the winning alignment on EGFR and 8 on 3HFM. When
the winner changes, ipTM can stay smooth to the eye while its gradient
jumps. Sampling on opposite sides of those jumps explains most of both
errors. The [new integration rule](../notes/PROTENIX_STAGE0.md#prospective-iptm-integration-at-frame-changes)
looks for changes before assigning credit. It splits the path at each
detected change and adds up the contributions from the individual sections.
The [four-case CUDA validation](../notes/PROTENIX_STAGE0.md#four-case-validation-results)
passed. EGFR attribution drift fell to 0.000468% and refined local
error on 3HFM fell to 0.003613%. All five scores passed on the new
4FQI heavy and light chain pair. The other four scores on each earlier
case retained their verified results.

## Where this fits in the project

| Stage | Question | Status |
|---|---|---|
| 0, Steps 1–3 | Can we read the model and establish experimental baselines? | Adapter and first EGFR benchmark complete |
| 0, Step 4 | Can we trust the numerical attribution? | Gate A passed on all four inputs |
| 0, Step 5 | How much confidence comes from features related to geometry and burial? Does the rest carry useful information? | [Dimer ipTM and gPDE checks passed](../notes/STAGE0_DIMERS.md). Experimental comparisons pending |
| **1** | Can sparse autoencoders (SAEs) separate the representations into interpretable features? | [Confidence validation mixed](../notes/STAGE1_FEATURE_IG.md#confidence-validation-results). Gate 1 remains open |
| 2 | Do changes to individual features affect confidence as IG predicts? | Planned |
| 3 | Can those features flag confident predictions that fail in the lab? | Planned, requires held-out targets |
| 4 | Do the findings extend to another model? | Optional |

The [EGFR benchmark](../notes/BINDER_BASELINES.md) is a separate analysis
of published **AlphaFold 2** predictions and experimental binding calls.
Among 92 high-confidence designs classified as de novo, 10 had detectable
binding and 82 did not. [Ten disjoint pairs](../notes/BINDER_BASELINES.md#step-5--matched-cohort-feasibility)
match exactly at published AF2 precision. Protenix must be scored
separately to select the final pairs. The four Protenix test cases
establish numerical behavior only. They do not measure binder discrimination.

The [second assay audit](../notes/BINDER_BASELINES.md#step-5-expansion--watson-assay-audit)
identified four additional targets. The provisional matches use published
ColabFold scores. A native Protenix comparison has yet to be run.

For next steps see the [research plan](../notes/PIVOT_SAE_IG_PLAN.md#9-immediate-next-steps).

## Local checks

From the repository root, inspect the protocol and run the Stage 0 tests
without starting a VM. Use a separate Python environment from Boltz-2.

```sh
python3 -m pip install -e '.[dev,binders]'
python3 scripts/protenix_gate_a.py --adaptive --dry-run
python3 -m pytest -q -m 'not network' tests/test_protenix_*.py \
  tests/test_cloud_protenix.py tests/test_ig_audit.py tests/test_binders.py \
  tests/test_feature_ig.py tests/test_subspace_ig.py
```

Tests that require PyTorch, the upstream model or cached benchmark data
skip when those dependencies are missing. For the pinned CPU environment
with upstream Protenix, run `bash scripts/check_protenix_head.sh` with Git,
uv and network access. The [technical report](../notes/PROTENIX_STAGE0.md)
covers the optional trained checkpoint, inputs, GPU runs and compute limits.
