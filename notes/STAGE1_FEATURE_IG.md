# Stage 1 · Does the dictionary explain confidence?

**Confidence pilot complete · mixed result · 2026-12-31 UTC.** The
trained dictionaries beat both untrained controls on all four dimers.
They beat PCA on three. The fourth, 5Z28, missed the predeclared
comparison for both training seeds and both integration grids. Gate 1
remains open. Treat comparisons with contact attribution as exploratory.

## Confidence validation results

Each cell with two values shows seeds 0 and 1 in order. Positive reductions
mean lower absolute error than PCA on the same gradients. The first two
percentage columns use ordinary training. These are the refined grid
results. The [full report](../results/stage1/validation_ig.json) includes
both grids, every control, reconstruction scores and the numerical checks.

| Dimer | Native ipTM | Signed error share | Before cancellation | Error reduction vs PCA | AuxK reduction vs PCA |
|---|---:|---:|---:|---:|---:|
| 4DJG | 0.8708 | 8.52% / 3.76% | 53.73% / 54.00% | +14.13% / +14.59% | +14.55% / +15.05% |
| 1UDV | 0.1723 | 2.03% / 4.03% | 52.95% / 53.63% | +7.42% / +6.06% | +7.89% / +6.54% |
| 4RZK | 0.7928 | 1.42% / 9.33% | 50.90% / 52.41% | +9.64% / +7.19% | +10.03% / +7.82% |
| 5Z28 | 0.1087 | 6.69% / 0.59% | 48.44% / 50.52% | −0.46% / −1.63% | −0.43% / −1.56% |

5Z28 illustrates why the denominator matters. Its ordinary fits left
absolute error sums of 3.224 and 3.261 against 3.209 for PCA. Their
error shares before cancellation were still smaller than PCA's 57.53%
because the absolute feature contributions were larger. The comparison
uses the absolute error sums. The same dimer had the best overall
[reconstruction](#validation-results) and the weakest pair reconstruction.
Four cases cannot establish what caused the difference.

All trained models met the signed limit. PCA also met it on every case,
as did both untrained controls on 4DJG and 5Z28. On both grids, both
ordinary seeds reduced absolute error by at least 24% against each
untrained control on every case. AuxK gave the same per-case decisions.

Each native score replayed exactly. The four integrations used 1,104
quadrature nodes in total. Refined completeness error stayed below
0.0031%, relative L1 drift below 0.005% for both feature and error maps,
and the full decoder cross-check agreed within 4.4e−8. The reserved
test cases did not enter this analysis. These measurements concern the
confidence head at fixed coordinates. They do not test binding.

## Why the error looks small

The original development example below motivated the validation rule.

Suppose the dictionary misses a contribution of +10 at one site and
−9 at another. Adding first gives an error of 1. Counting their sizes
first gives 19. The original rule lets those errors cancel, even across
unrelated sites. In the [1MHO results](../results/stage1/feature_ig.json),
the first ordinary fit assigns −0.049176 to the features and +0.055144
to the error. They combine to give about +0.005969. With the other seed,
the features receive +0.012651 and the error −0.006682. Even the direction
of the combined feature contribution changes across seeds.

Each row below uses the refined integration grid. The first two columns of
numbers use the two definitions in the protocol below. The last column
gives the sum of absolute errors in the original pair channels, so changing
the number or scale of the feature contributions cannot dilute this number.

| Dictionary | Signed error share | Before cancellation | Absolute error sum |
|---|---:|---:|---:|
| Ordinary, seed 0 | 6.65% | 52.66% | 2.5294 |
| Ordinary, seed 1 | 0.82% | 53.20% | 2.5467 |
| AuxK, seed 0 | 5.93% | 52.49% | 2.5148 |
| AuxK, seed 1 | 1.99% | 52.84% | 2.5218 |
| PCA, rank 32 | 15.38% | 59.11% | 2.7154 |
| Untrained, seed 0 | 8.75% | 75.29% | 3.6023 |
| Untrained, seed 1 | 4.89% | 76.44% | 3.5925 |

Both shares depend on the feature representation. Neither measures a
percentage of the net ipTM change. As a further exploratory comparison,
the absolute error sum is 6.2–7.4% lower for the trained dictionaries
than for PCA. That is a lead from a single development input. It does
not establish a reliable advantage or a biological explanation.

### Numerical checks

The [native replay](../results/stage1/iptm_replay.json) reproduced ipTM
exactly at 0.3611693 with the coordinates fixed. The baseline was 0.3551999.
Across 216 quadrature nodes, the refined integral was 0.00596857, within
0.014% of the endpoint difference. All 30,976 directed pairs were included.
The maximum absolute per-pair accounting discrepancy was below 1e−16.
Relative L1 drift for both feature and error maps was below 2.4e−7.

For all four trained dictionaries, a [second calculation](../scripts/32_verify_feature_ig.py)
ran the ordinary decoder on both endpoints in FP32, subtracted the
reconstructed pair change from the observed change, then multiplied
by the saved gradients. The signed and absolute error sums agreed within
1.2e−8 on both grids. This checks the decomposition using the same
gradient integrals. It does not independently validate the gradients.

## Protocol fixed before the first attribution

Use the [existing 1MHO development case](STAGE1_AUXK.md) and the four
896-feature, k = 32 crosscoders. Ordinary training is primary, AuxK is a
paired sensitivity check. Keep both training seeds separate. No selection
by attribution. This is a development diagnostic, never a Gate 1 pass.

Use fixed-coordinate ipTM and the existing frame-aware adaptive procedure.
Store the integral of the gradient on both grids before multiplying by
activation differences. Use all ordered pairs including the diagonal.
Encode each joint endpoint separately. At the baseline use the same
broadcast channel means for both single and pair inputs as the native
integration path. At the endpoint use both original singles and the
original directed pair. Only decoded pair channels enter the readout.

For the original signed criterion sum each feature over all sites and
sum the error over all sites and channels before taking absolute values.
Divide absolute error credit by that amount plus the sum of absolute
feature credits. Require less than 25% on both grids. Separately report
the fraction taking absolute values before any pooling, which detects
cancellation. Require native checks, per-pair and total accounting, and
less than 5% relative L1 drift of feature and error maps across grids.
An undefined scale is inconclusive. Keep the primary and sensitivity
results even when they disagree.

### Controls added while native gradients were being computed

Before examining any attribution, add rank-32 PCA on the same normalized
joint training rows and the untrained 896/32 dictionaries at both seeds.
Use the same endpoint convention and gradients. These controls show
whether the residual rule alone distinguishes a learned representation.
Do not compare feature identities across dictionaries or equate a low
signed fraction with a mechanistic explanation.

## Separate reconstruction check on new validation dimers

Before new inference, freeze [the 24-entry panel](stage1_panel.json) and
evaluate the same four dictionaries on its four validation cases. Do not
refit the models or their normalization. Use the original sampling rule
and a rank-32 PCA control from the same training rows. Report all four
overall and pair R² values per seed and case. Require overall R² ≥0.85
on each case for a clean replication. Keep the 16 new fit cases and four
test cases out of this check. No IG decision on the new cases here.

### Validation results

All 16 [frozen evaluations](../results/stage1/validation.json) cleared
the 0.85 overall R² target. Each entry shows **overall R² / pair R²**.
The training seed follows the method name. Rows count sampled directed
pairs, using the original near-pair and background sampling rule without
diagonals. This differs from the full grid used for attribution.

| Dimer | Rows | Ordinary 0 | Ordinary 1 | AuxK 0 | AuxK 1 | PCA 32 |
|---|---:|---:|---:|---:|---:|---:|
| 4DJG | 4,332 | 0.8878 / 0.8334 | 0.8872 / 0.8322 | 0.8883 / 0.8349 | 0.8885 / 0.8350 | 0.8429 / 0.7661 |
| 1UDV | 8,811 | 0.8605 / 0.7486 | 0.8602 / 0.7468 | 0.8614 / 0.7516 | 0.8615 / 0.7513 | 0.8098 / 0.6797 |
| 4RZK | 8,880 | 0.8812 / 0.7158 | 0.8812 / 0.7118 | 0.8820 / 0.7195 | 0.8825 / 0.7172 | 0.8553 / 0.6528 |
| 5Z28 | 12,373 | 0.9045 / 0.6819 | 0.9056 / 0.6859 | 0.9045 / 0.6851 | 0.9065 / 0.6902 | 0.8522 / 0.6425 |

All four dictionaries outperformed PCA on both measures for every case.
5Z28 had the strongest overall reconstruction and the weakest pair
reconstruction. The single-residue inputs are easier to rebuild and lift
the overall score. At fixed coordinates, ipTM only reads the pair stream
from the joint representation. The 0.85 target was set for overall R².
No separate pair R² threshold was set.

### How the panel was prepared

The [manifest](stage1_panel.json) fixes the IDs, sequence lengths, PDB
file digests, Pfam identifiers, UniProt accessions and 30% sequence
cluster IDs. It is a deliberately small convenience sample. It cannot
estimate how often the method works across all proteins.

We screened the [wwPDB index](https://files.wwpdb.org/pub/pdb/derived_data/index/entries.idx)
and [sequence records](https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz)
for compact X-ray examples with two identical protein chains. We then
checked the author-assigned dimer annotation and standard amino acids in
the [PDB downloads](https://files.rcsb.org/download/4J8C.pdb), and
compared [RCSB entity annotations](https://data.rcsb.org/rest/v1/core/polymer_entity/4J8C/1)
for entity 1. Metadata were recorded on 2026-12-31 UTC. The manifest is
the reproducible selection, independent of changes in live annotations.

No two new entries share a recorded Pfam ID, UniProt accession or RCSB
30% sequence cluster with each other or any of the seven previous cases.
The synthetic 1G6U lacks Pfam and UniProt assignments, so only its
cluster and entry ID can be checked. These checks cannot exclude more
distant relationships or prior exposure during Protenix training.
The inputs represent protein chains only and can omit cofactors and
other molecular context present in the original structure.

Sort the 24 cases by length then ID. Within each successive group of six,
shuffle with one Python random generator seeded at 73. Reserve the first
for validation and the second for testing. Use the remaining four for
future fitting. All 24 passed [input preparation](../results/stage1/panel.json)
using the pinned Protenix featurizer. This does not imply inference on
all 24. Only the validation split enters this reconstruction check.

## Confidence first, then contacts

### 1. Finish the confidence pilot

**Question.** Do the learned features consistently leave less of the
change in ipTM unexplained than the controls do?

Run 4DJG first to verify the pipeline, then 1UDV, 4RZK and 5Z28.
Reuse the saved validation activations and coordinates. Verify native
ipTM replay, then integrate once per dimer on both grids and reuse those
gradients for every dictionary. Keep the 896/32 checkpoints, baseline,
controls and [numerical checks](#protocol-fixed-before-the-first-attribution)
from 1MHO. Save each verified case as it finishes. Preserve signed
feature contributions by residue pair for the later contact comparison.

Compare the **sum of absolute error contributions** on each dimer with
PCA and both untrained models on the same dimer. Use the same pair
channels and gradients in every comparison. Report the relative reduction
against each control as one minus the ratio of the two sums. A zero
control sum or unreliable numerical integration makes a comparison
inconclusive. Keep dimers separate so that longer chains do not dominate.

Close this pilot with a per-dimer table of reconstruction, signed and
absolute error, improvement over each control, and numerical stability.
The following development decision was informed by 1MHO.

- **Supported on validation.** Both ordinary seeds beat all three
  controls on every dimer and both grids and meet the original signed
  error limit of less than 25%. Report the size of each advantage.
- **Mixed or negative.** A valid comparison misses either condition.
  Report where it breaks down. Keep AuxK as a sensitivity check throughout.
- **Inconclusive.** Resolve any missing or unreliable comparisons where
  possible and document any that remain. Keep all four cases in the report.

Record the decision before starting contacts. A completed pilot can have
a negative result. A validation success alone does not establish Gate 1
or prove a biological mechanism. If retraining is warranted, use the 16
fit cases and keep the frozen results as the baseline.

### 2. Explain individual cross-chain contacts

The [contact pilot and control results](STAGE1_CONTACTS.md) are now
available. The plan below records the intended comparison.

**Question.** For a given residue pair, do the same features contribute
to the predicted contact and to confidence in the complex?

1. Start with the same validation cases and frozen dictionaries. For each
   cross-chain pair, explain the [distogram probability of a distance below
   8 Å](../src/igv/protenix_score.py). Verify the native probabilities and
   symmetry. Count each physical pair once, retaining contributions from
   both directed inputs.
2. Compute fresh gradients for the contact probability. Use the same
   activation baseline and repeat the accounting and control checks for
   this output. If confidence attribution was unreliable, evaluate contacts
   independently and label any comparison with ipTM exploratory.
3. Compare the feature rankings for each contact with the same pair's
   contributions to global ipTM within the same checkpoint. Keep signs
   and residuals visible. Summarize by dimer so one large interface cannot
   dominate. Fix the ranking and aggregation rules before examining results.
4. Check contact predictions against the experimental biological assembly
   using matching representative atoms and the same distance cutoff.
   Resolve chain symmetry and exclude unresolved residues from scoring.
   Evaluate the whole predicted interface separately with DockQ. Neither
   measure establishes binding in an assay.

Keep 1ZUY, 6GDJ, 1B8Z and 3U1C reserved until both protocols and the
dictionary choice are fixed. Report the final evaluation separately
from development.

## Reproduction

### Four-case confidence validation

After the reconstruction run below, use the original validation cache
and frozen fit checkpoints. Run from the repository root.

```sh
results/step5/run scripts/33_validation_iptm.py
results/step5/run scripts/34_validation_features.py
results/step5/run -m pytest -q tests/test_validation_ig.py
```

The [replay runner](../scripts/33_validation_iptm.py) saves the numerical
report and both FP64 gradient grids per passing case. On restart, it checks
completed reports against the current captures and source digests. Only
the interrupted case needs to restart from its first evaluation.

The [comparison runner](../scripts/34_validation_features.py) verifies
the existing reconstruction results, then scores seven dictionaries on
identical gradients. Add `--partial` to check completed cases during the
run without writing the final report. Checkpoints 4 and 6 are ordinary
seeds 0 and 1. Checkpoints 5 and 7 are their paired AuxK fits.

The local `results/stage1/validation_ig/<code>_pairs.pt` files retain
signed contributions for the four trained dictionaries. For each
checkpoint, row `i * tokens + j` stores both grids' values at the same
feature indices. Only the union of the two endpoint selections can have
nonzero contributions, so 64 slots suffice. We [check the stored maps](../src/igv/validation_ig.py)
against each feature sum and the absolute attribution total. A separate
calculation through the full FP32 decoder checks the signed and absolute
error sums on both grids.

### Original pilot and panel preparation

Use the [local CPU environment](STAGE1_AUXK.md#reproduction) with the
original captures and sweep checkpoints. From the repository root run

```sh
results/step5/run scripts/28_integrate_pair.py
results/step5/run scripts/29_sae_ig.py
results/step5/run scripts/32_verify_feature_ig.py
results/step5/run scripts/30_prepare_panel.py
results/step5/run scripts/31_panel_validation.py
results/step5/run -m pytest -q tests/test_sae_ig.py tests/test_stage1_panel.py tests/test_feature_checkpoint.py
```

The [replay](../scripts/28_integrate_pair.py) retains two FP64 gradient
integrals locally. The [attribution runner](../scripts/29_sae_ig.py)
checks the replay, capture and model identities before scoring. It keeps
per-feature signed sums locally, indexed by checkpoint and grid. It can
run again without recomputing gradients. The [panel preparation script](../scripts/30_prepare_panel.py)
downloads missing PDB files and writes one input JSON per split. The
[validation runner](../scripts/31_panel_validation.py) reads the validation
split and the original three fit captures. The PCA basis and normalization
are fitted on the original 6,144 training rows. No checkpoint selection or
refitting uses the four new dimers.

After an interruption, add `--resume` to the validation command if the
report, sidecar and saved tensors are intact. This checks the input
identities and recomputes all completed metrics before continuing. The
original run stopped after three cases. The recovery run reproduced all
three sets of metrics exactly before starting 5Z28.
