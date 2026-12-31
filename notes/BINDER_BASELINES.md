# Stage 0.3 · Retrospective EGFR benchmark

## Analysis choices before computing performance

Use [Adaptyv EGFR round 2](https://github.com/adaptyvbio/egfr_competition_2/tree/7076113f1a68873ff9ebdbef5a7369b90f4d920f)
under [ODbL](https://opendatacommons.org/licenses/odbl/). The unit is one
distinct tested design. Exclude both positive controls and unknown binding
calls. Require agreement between the summary and all replicate calls. Use
the reported binary BLI outcome, including weak positives. No affinity
threshold or imputation. The endpoint is detectable binding in this assay.

The primary analysis is restricted to published AF2 ipTM ≥ 0.80. This is a
project cutoff chosen before computing performance. Also report the full
evaluable cohort and the subset without a match in the organizer's sequence
similarity screen. The competition mixes design strategies and includes
variants of existing binders. A missing database hit cannot certify de novo
origin. There is one target, so this is exploratory within-target evaluation.
Reserve target-held-out claims for a separate benchmark.

Use the released AF2 complexes and binder-only DE-STRESS secondary structure.
Report raw feature AUROC and average precision with ties pooled at the same
threshold. Higher feature values count as positive except for interaction PAE,
which is negated. Do not flip any feature based on performance.

- Structure panel. Use binder length, DSSP alpha helix and beta strand
  fractions, number of distinct cross-chain residue pairs within 5 Å by
  heavy atoms, summed binder-side buried surface area, mean loss of relative
  solvent accessibility over the binder, surface hydrophobic patch fraction,
  and target footprint overlap.
- Use Shrake–Rupley with 100 points and a 1.4 Å probe on the complex and
  on the same binder coordinates in isolation. Normalize RSA with Tien
  maxima and clip to [0,1]. Among isolated binder residues with RSA ≥ 0.2,
  report the fraction in the largest connected patch of residues with
  positive Kyte–Doolittle hydropathy (Cα distances ≤ 8 Å).
- There is no shared intended epitope annotation. Use Jaccard overlap with
  the native EGF footprint from [PDB 1IVO](https://www.rcsb.org/structure/1IVO)
  as a proxy, pooling the two observed receptor copies at 5 Å. Use zero
  for no contacts. This measures site overlap, not neutralization.
- Report AF2 ipTM, negative interaction PAE and binder-chain pLDDT from
  the complex separately. Independent monomer pLDDT is unavailable.
- Compare structure alone, AF2 scores alone and their combination using
  five-fold out-of-fold standardized logistic regression (L2, C=1) grouped
  by submitter within each cohort. No hyperparameter search. Use pooled
  out-of-fold predictions. Report percentile intervals from 2,000 submitter
  bootstrap resamples of the fixed scores, including paired differences.
  Intervals are conditional on the fitted folds and exclude refitting uncertainty.

## Follow-up classification and validation

After computing the initial mixed-cohort results, I found the competition
authors' [follow-up table](https://github.com/adaptyvbio/egfr2024_post_competition/blob/0cf1ed829c26c71e72d138ff91d647a298409821/adaptyv/data/all_submissions.csv).
The additional **de novo** analyses use its `de_novo` classification of
selected round 2 sequences. This field differs from the submitted design
category and from having no database match. Treat these analyses as exploratory.
They use the same cutoff, AF2 scores, assay calls, features and estimator
settings as the original analysis.

The [released summary](https://github.com/adaptyvbio/egfr_competition_2/tree/7076113f1a68873ff9ebdbef5a7369b90f4d920f/results)
contains 402 entries. Remove two positive controls before validating replicate
IDs because one control repeats its ID. All 400 submissions have two or more
consistent replicate calls. Exclude 22 without expression or a binding call.
All 378 remaining designs match their AF2 binder chain and DSSP sequence.
The follow-up matches 377 of those 378 by exact sequence with concordant binding
labels. The unclassified negative remains only in analyses that do not require
a design origin. All 213 high-ipTM designs matched.

## Results on 2026-12-27

Each cell is **AUROC / average precision**. Fitted panels use pooled predictions
for held-out submitters. Raw ipTM needs no fitting. High means AF2 ipTM ≥ 0.80.

| Cohort | Binders / measured | Raw ipTM | Structure | AF2 scores | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed, all | 53 / 378 | .636 / .215 | .682 / .233 | .563 / .153 | .690 / .220 |
| Mixed, high | 35 / 213 | .644 / .239 | .574 / .181 | .525 / .164 | .609 / .199 |
| Authors' de novo, all | 11 / 176 | .794 / .186 | .494 / .062 | .523 / .067 | .542 / .070 |
| Authors' de novo, high | 10 / 92 | .714 / .198 | .195 / .071 | .443 / .099 | .327 / .084 |
| No database match, all | 7 / 148 | .836 / .148 | .483 / .049 | .697 / .236 | .628 / .066 |

**The high-confidence de novo cohort has 82 measured negatives but only 10
positives from seven submitters.** Its average precision reference is .109.
Raw ipTM had AUROC .714 (95% interval .512–.851). Native EGF site overlap
had AUROC .595 (.330–.820) and AP .265 (.045–.498). The intervals are wide.
The mixed cohort includes 25 high-confidence positives classified as variants
of existing binders. Pooling those with the ten de novo positives would change
the question. These are AF2-conditioned results on an already selected
competition sample. A negative assay does not establish that the predicted pose
was wrong.

The fitted structure panel performed below chance on the high-confidence de
novo subset. One test fold had no positives. A **post hoc check** refitted
each panel for each distinct pair of held-out submitters, ensuring both
members of each positive-negative pair used the same fit. Across 820 comparisons
and 251 fits per panel, AUROCs were .222 for structure, .535 for AF2 scores
and .404 for the combination. The poor structure result persisted. Do not
reverse the fitted scores or infer a general inverse relationship. With so
few positive submitters, these fits are unstable and target generalization
remains untested.

The [full aggregate report](../results/egfr_r2_baselines.json) includes all
individual features, intervals, fold counts and paired differences. No
Protenix inference, attribution or SAE training entered this analysis.
The current de novo sample supports at most ten disjoint matched pairs
before matching on ipTM. Step 5's planned sample of 50–100 balanced cases
will require additional data.

## Reproduction

Install the CPU-only optional dependencies from the repository root with
`python3 -m pip install -e '.[binders]'`. Run
`python3 scripts/16_binder_baselines.py --workers 4`. Use `--offline` with
cached inputs and `--refresh` to rebuild the structural panel. The script
checks input digests, stores the local panel under `data/raw/adaptyv_egfr_r2`
and writes the aggregate JSON and provenance sidecar under `results/`.
Only the aggregate benchmark JSON is published here. To keep that snapshot
intact, use `--output results/egfr_r2_local.json` for a new run.
The analysis uses BioPython 1.87
and scikit-learn 1.7.1. The tied-score average precision convention is
checked against scikit-learn and differs from the older conservative tie
ordering used by the SKEMPI scripts.

## Step 5 · Matched cohort feasibility

Before running the matching check, use the same measured round 2 de novo
cohort and AF2 ipTM ≥ 0.80. Within a target, match one binder to one
measured negative without reusing either. Maximize the number of pairs
first, then minimize the total absolute ipTM difference. Sort by design
ID before assignment to make ties reproducible. No structure measurements
or IG values enter matching.

Use a maximum absolute gap of 0.02 as an exploratory choice. Report 0,
0.005, 0.01 and 0.05 as sensitivity checks. Also repeat the primary
analysis requiring both designs to have the same submitter, and separately
exclude the EGFR case used for numerical development. These are feasibility
checks. The final cohort must be selected using the relevant Protenix
configuration's own scores, without substituting AF2 scores for missing
values. Interpret the plan's 50–100 balanced cases as 25–50 distinct pairs.

### Pairing results on 2026-12-30 UTC

All 10 high-confidence binders had distinct measured negatives at the
same published AF2 ipTM. The release reports these scores to two decimal
places, so an exact match here means equal rounded values. Counting the
smaller class at each score independently verified the 10-pair maximum.
The positives occur at 0.89 (2), 0.91 (1), 0.92 (2), 0.93 (4) and 0.94 (1).
The same-submitter check at a gap of 0.02 yields eight pairs. Excluding
the development case alone leaves nine exact pairs. These checks describe
overlapping subsets and must not be added together.

The development case had AF2 ipTM 0.92 and [single-sequence Protenix
ipTM 0.227](../results/igv-gate-83b109ceef52/reports/egfr.json) at seed 0.
One case cannot estimate agreement between the two models. In particular,
the 20 AF2-matched designs are unsuitable as a fixed Protenix evaluation
set. Screening only AF2-high examples could also miss Protenix-high cases.

Across all 176 measured de novo designs there are 11 positives. With the
known below-threshold case, the same single-sequence configuration could
yield **at most 10 pairs** even before requiring close scores. That leaves
a shortfall of **at least 15 pairs** at the low end of the planned sample.
Next, add independent targets with measured positive and negative calls
before allocating a larger GPU run. Score candidates first and rematch
within target and model configuration before computing IG. The AF2 audit
does not test discrimination or the geometry/burial decomposition.

Run `python3 scripts/17_binder_matching.py` from the repository root
with the pinned benchmark cached. See the [aggregate report](../results/egfr_r2_matching.json). The accompanying `.pairs.csv` file is one
deterministic assignment among possible ties and contains no sequences.

## Step 5 expansion · Watson assay audit

The [public meta-analysis release](https://zenodo.org/records/15722219)
contains five sources labeled Watson et al. The [original study](https://www.bakerlab.org/wp-content/uploads/2023/07/s41586-023-06415-8_reference.pdf)
describes single-point biolayer interferometry for the de novo campaigns.
The hit criterion was at least 50% of the positive-control response at
10 µM. Some designs had insufficient material for that concentration.
Use the published binary labels and interpret a negative as below the
screen criterion. Concentration-specific exclusions need the original
per-design measurements. Keep these assays separate from EGFR.

The [audit](../scripts/21_cohort_audit.py) checked the pinned CSV for
unique IDs and binder sequences, target identity, one target sequence per
target, complete calls and exact sequence overlap with measured EGFR designs
(none). Separate MDM2 because those designs scaffold a known p53 motif.
The release lacks native scores for our frozen Protenix configuration.

| Target | Positive | Negative | Upper bound on pairs | ColabFold pairs |
|---|---:|---:|---:|---:|
| IL7Ra | 31 | 63 | 31 | 30 |
| InsulinR | 18 | 77 | 18 | 18 |
| Pdl1 | 12 | 83 | 12 | 12 |
| TrkA | 6 | 89 | 6 | 6 |
| Primary total | 67 | 312 | 67 | 66 |
| MDM2, excluded | 55 | 41 | 41 | 39 |

The exploratory last column uses the release's `colab_iptm_model_0`,
threshold 0.80, maximum gap 0.02, within-target matching and no reuse.
The full 379-design primary pool remains eligible for native scoring.
No binding discrimination result follows from the pair counts. Check
related targets before splitting. Each held-out target must be absent
from probe fitting and classifier training. The [dimer test](STAGE0_DIMERS.md)
addresses the independent residual question.

Run `python3 scripts/21_cohort_audit.py` with the EGFR data cached. It
downloads the pinned CSV if needed, checks its SHA-256 and writes
[the cohort report](../results/step5/cohort.json) plus provenance. Only aggregate counts are
included in the report.
