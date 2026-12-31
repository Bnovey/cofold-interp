# Stage 0 · test of residual attribution on small dimers

## Decision rule fixed before examining activations or running IG

This tests only the orthogonal-variance branch (b) of [Gate 0](PIVOT_SAE_IG_PLAN.md#step-5--subspace-ig).
It is a feasibility decision about investing in a sparse dictionary.
It cannot establish experimental binding, chemistry or generalization to
designed binders. These are public structures, potentially in model training.

Use Protenix base v1, single sequence, CPU FP32, seed 0 with the full
inference schedule. Use two copies of the standard residues in chain A
of each RCSB SEQRES record, excluding the acetyl cap of 2ZTA. Use the
predicted coordinates for all labels. Choose small dimers to fit local
memory, without screening on confidence or predicted interfaces.

- Fit on [1G6U](https://www.rcsb.org/structure/1G6U) and [1UTG](https://www.rcsb.org/structure/1UTG).
- Evaluate on [2ZTA](https://www.rcsb.org/structure/2ZTA), [1AFO](https://www.rcsb.org/structure/1AFO)
  and [1ROP](https://www.rcsb.org/structure/1ROP). Never refit on these.

Use every ordered off-diagonal pair for fitting and probe evaluation.
Predict representative-atom distance and each residue's decrease in
relative solvent accessibility when the two chains are combined. Fit
centered ridge regression in channel units with penalty 0.001 times
the mean diagonal of the training scatter matrix. Report per-target R²
and Spearman correlation. Require median held-out Spearman ≥0.5 for distance
and ≥0.2 for each burial label, with all three targets measurable.
These are ranking checks. Report poor absolute calibration even if ranks pass.

Use the span of all three probe vectors plus the leading five training
PCs as the primary exclusion. Compare to the probes alone, five PCs alone
and a random orthonormal basis of matching combined rank (seed 73).
Use full signed directed-pair maps, including diagonal entries, for IG.
Apply the existing native and split checks on both grids. For each
target report Var(outside) / Var(native) over ordered pairs, alongside
the L1 mass fraction. Native is inside + outside per pair. Covariance
means the variance ratio need not be bounded by one.

To support further exploration require **all three** held-out targets
to have stable ipTM maps, residual variance ratio ≥0.10 and residual
pair mass fraction ≥0.10 on both grids for the combined span, as well
as the probe checks above. The floor is ten times the original 1% variance
remainder in the pivot criterion. Report the minimum and full range across
targets. Pairs within one protein are dependent. This small sample provides
no population-level interval. Repeat with gPDE as a secondary diagnostic
without using it to rescue ipTM. A missing case, failed check or inadequate
probe leaves this route inconclusive. Keep the original pivot rule and
the experimental and MSA routes separate.

## Reproduction

With the audited base checkpoint at
`data/protenix/protenix_base_default_v1.0.0.pt`, Git, uv and network access,
run `bash scripts/check_protenix_head.sh --dimers`. This uses the existing
pinned CPU build and checks the downloaded PDB files by SHA-256. All model
inference is local. [Capture](../scripts/19_capture_dimers.py) caches the
native confidence inputs. [Analysis](../scripts/20_dimer_ig.py) verifies
the identities, loads only the two required heads and checks native replay.
It saves `results/step5/dimers.json` after probe fitting and after each
score. Each partial result is inconclusive for any missing primary case.
The independent [assay audit](BINDER_BASELINES.md#step-5-expansion--watson-assay-audit)
is a separate analysis.

## Probe results

Spearman measures rank agreement. R² compares squared prediction error
with always predicting that test complex's mean. Columns i and j refer
to the first and second residue in an ordered pair. Metrics include all
off-diagonal pairs and use labels from the same model's predicted structure.

| Held-out dimer | Distance ρ | Burial i ρ | Burial j ρ | Distance R² | Burial i R² | Burial j R² |
|---|---:|---:|---:|---:|---:|---:|
| 2ZTA | 0.990 | 0.551 | 0.541 | 0.973 | 0.060 | 0.067 |
| 1AFO | 0.981 | 0.237 | 0.414 | 0.926 | −0.475 | −0.189 |
| 1ROP | 0.591 | 0.513 | 0.568 | 0.395 | 0.198 | 0.260 |

All three median ranking checks passed. The burial estimates on 1AFO
perform worse in squared error than the mean. In a subsequent sensitivity
check restricted to cross-chain pairs, distance ρ was 0.991 for 2ZTA,
0.973 for 1AFO and only 0.041 for 1ROP. On 1ROP the overall result
therefore hides a major limitation for interface interpretation. The
[verification script](../scripts/22_verify_dimers.py) recomputes the
probe scores, validates the numerical reports and saves the additional
[within- and cross-chain breakdown](../results/step5/cross_chain.json).

The combined projection removes the particular linear directions we
tested. Its residual can still reflect distance, burial and other aspects
of geometry. It is inappropriate to label that residual as chemistry
or as evidence that the model understands physical binding.

## Primary ipTM decision · 2026-12-30 UTC

The small-dimer residual branch passed its prospective numerical and
ranking criteria. All three cases passed on both grids. Refined grid
results are below. The residual variance ratio ranged from 0.254 to
0.508 and residual absolute pair credit ranged from 44.8% to 46.2%.

| Dimer | ipTM | Residual pair credit | Residual variance ratio | Seconds |
|---|---:|---:|---:|---:|
| 2ZTA | 0.881 | 46.2% | 0.508 | 108 |
| 1AFO | 0.734 | 44.8% | 0.282 | 123 |
| 1ROP | 0.303 | 45.6% | 0.254 | 597 |

This supports investigating a sparse dictionary at this model boundary.
There is no evidence yet that residual credit predicts binding. Only one
dimer cleared ipTM 0.80. The primary analysis used no confidence cutoff.

### Controls and numerical checks

The [primary report](../results/step5/dimers.json) includes the same
calculation for four alternative sets of directions. Each cell below is
the percentage of absolute pair credit outside that set on the refined
grid. The columns describe separate explanations and cannot be added.

| Dimer | Three probes | Five PCs | Combined eight | Random eight |
|---|---:|---:|---:|---:|
| 2ZTA | 81.27% | 46.76% | 46.19% | 78.89% |
| 1AFO | 79.15% | 45.91% | 44.79% | 81.34% |
| 1ROP | 81.80% | 45.62% | 45.61% | 83.07% |

Adding the probes to the PCs reduced the residual share by at most
1.12 percentage points. PCA alone gave nearly the same split. The PCs
capture directions of high activation variance and have no assigned
physical meaning. The single random draw is a reference only.

The largest refined global error was 0.000422%, the largest refined
summed absolute local error was 0.000865% or less, and the largest
relative drift among the split maps was 0.001121% or less. The three
ipTM checks used 216, 168 and 312 quadrature nodes respectively. The
CPU analysis process reached a high-water mark of 1,441 MiB on macOS.
This covers the head analysis and excludes the separate capture process.

## Secondary gPDE check · 2026-12-31 UTC

The resumed run passed native replay, integration and split-map checks on
all three dimers. Each used 120 quadrature nodes. The combined span is
the same eight directions used for ipTM. Results below use the refined grid.

| Dimer | gPDE (Å) | Residual pair credit | Residual variance ratio | Seconds |
|---|---:|---:|---:|---:|
| 2ZTA | 0.381 | 49.35% | 0.782 | 49 |
| 1AFO | 0.459 | 34.17% | 0.605 | 82 |
| 1ROP | 1.507 | 34.95% | 0.460 | 276 |

The largest refined global error was below 0.000124%, the largest summed
absolute local error below 0.000583% and the largest relative split-map
drift below 0.174%. gPDE includes within-chain pairs and weights errors
by predicted contacts. These results are secondary and do not change the
ipTM decision. Neither score identifies what the residual represents.

### Verification and handoff

The [provenance record](../results/step5/dimers.json.prov.json) identifies
the captures, checkpoint, seed, split and analysis files by digest. The
run resumed from the ipTM checkpoint in commit `f3a1393`. Removing the
three new gPDE entries reproduces that entire JSON report. The independent
[verification script](../scripts/22_verify_dimers.py) checked both scores
against all five captures, reproduced probe measurements and validated
the integration grids, split accounting and primary decision.

To resume a partial report or recheck the completed one in this workspace,
run the following commands from the repository root. The first skips
completed scores after checking the inputs. The second requires all six
records. For a fresh environment see [Reproduction](#reproduction).

```sh
results/step5/run scripts/20_dimer_ig.py --resume
results/step5/run scripts/22_verify_dimers.py
```

The [Stage 1 pilot](STAGE1_SAE.md) reuses the same captures and split.
The local launcher, weights, captures and raw data are excluded from Git.
