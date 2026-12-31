# Evaluating protein models with SAE features and integrated gradients

**Research question.** Among candidates with similar model scores, does
knowing which internal features contributed to the score tell us anything
about an independent outcome? If so, does using that information in one
round improve the next?

The CPU prototype tests comparisons between rounds on constructed inputs.
The [reconstruction pilot](../notes/STAGE1_SAE.md) found many unused
features. A [smaller joint dictionary](../notes/STAGE1_AUXK.md) met the
feature-use target. Its [first ipTM attribution](../notes/STAGE1_FEATURE_IG.md)
showed that even untrained dictionaries can pass the signed error check.
No improvement in generation has been demonstrated.
The first application is [Step 5 of the Protenix plan](../notes/PIVOT_SAE_IG_PLAN.md#6-staged-execution-plan--pre-registered-gates).
A protein language model (PLM) is a possible second application.

## What the models share

Each adapter specifies one scalar to explain, one internal activation
tensor, a baseline of the same shape and a function that replays the
downstream model with all other inputs fixed. Record model revision,
layer, input, masks, context, seed, baseline, score definition and
dictionary ID. Verify replay against native inference before attributing.

| Application | Scalar and context | Representation | Status |
|---|---|---|---|
| Cofolding | Protenix ipTM for one predicted structure with coordinates and masks fixed | Directed final pair activations z | Native IG passed [Gate A](../notes/PROTENIX_STAGE0.md#four-case-validation-results). [Primary linear split passed on three held-out dimers](../notes/STAGE0_DIMERS.md). |
| Masked PLM | Log probability assigned to the observed token at one masked position, with sequence context fixed | Token activations at one chosen layer | ESM-2 8M output replay and gradients checked on random masked inputs only. IG remains untested for this adapter. |

A PLM token score measures sequence preference. Protenix ipTM measures
confidence in relative placement. Compare each model against its own
baselines on the same independent task. Train dictionaries separately.
Feature indices and raw attribution units have no common scale across
models. Give a feature a biological name only after checking its association
with independent annotations on held-out data. Retain an unassigned group.

### ESM-2 replay check

The [offline check](../scripts/esm_replay_check.py) used the cached 8M
checkpoint, fair-esm 2.0.0, PyTorch 2.5.1 and seed 73. It replayed the
language model head from layer six on 192 random 32-residue contexts
with one mask each. The maximum logit discrepancy was 0.00001471. On the
last 128 examples, every masked log-probability gradient was finite and
nonzero. The [recorded minimum norm](../results/esm_replay_check.json)
was 0.6703. This tests the output connection only. PLM integration,
feature analysis and experimental evaluation remain untested.

## How to combine SAE and IG

A sparse autoencoder (SAE) represents the activation at each site using a
small set of active features. Integrated gradients (IG) assigns signed
credit for a score change relative to a reference. Freeze the dictionary
and express its affine decoder in the model's native units. With row vectors,
write each endpoint as

```text
h = f D + b + e
```

Here f is the encoded feature vector, each row of D is a feature direction,
b is the fixed decoder bias, and e is the exact reconstruction error.
Encode the baseline and the candidate separately. Interpolate both their
codes and their errors linearly. Because the decoder is affine, the decoded
path plus the error is exactly the original straight path in h. Intermediate
codes need not equal the encoder output at intermediate points.

Let G be the gradient of the original score with respect to h, averaged
over that path by numerical integration. The difference symbol Δ always
means candidate minus baseline.

```text
feature credit k     = Δf[k] × dot(D[k], G)
residual credit j    = (Δh − Δf D)[j] × G[j]
sum of both          = dot(Δh, G) ≈ score(candidate) − score(baseline)
```

The equality checks the accounting. The approximation checks integration.
Both can hold even if the residual explains the entire prediction. Report
signed sums and absolute mass separately. The prototype reports the L1
mass of residual credits divided by combined L1 mass, taking absolute
values before pooling sites or channels. It returns no fraction when both
masses vanish. This additional cancellation check is separate from the
[original signed residual criterion](../notes/PIVOT_SAE_IG_PLAN.md#31-why-sae--ig-together).

Use [explain](../src/igv/feature_ig.py) for small single-stream experiments.
For large inputs use `decompose` on chunks of sites after computing G in
full context. Save or stream the integrated gradient **before** multiplying
by Δh. Recovering it by division loses information at zero displacement.
Previously saved scalar Gate A reports cannot supply it. Every native
coordinate must be counted once. If the dictionary covers only selected
sites, put omitted sites in the residual. For a joint decoder count only
its z component for fixed-coordinate ipTM. Do not add a second full
attribution from another layer to the same score change.

### Minimal check

With PyTorch installed, run from the repository root.

```sh
PYTHONPATH=src python3 -m pytest -q tests/test_feature_ig.py tests/test_round_eval.py
```

The [analytic example](../tests/test_feature_ig.py) uses a hand-built
dictionary, a zero baseline and the score 0.2 plus the square of the sum
of the inputs. Two inputs score 0.84. Feature credits are +0.48 and +0.08
on one input and reversed on the other. Residual credit is +0.08 in both.
These values illustrate the accounting only. Another test checks the
formula against direct differentiation with a nonorthogonal decoder.

## Evidence required before using feedback

1. **Numerical reliability.** Check native replay, completeness, local
   errors and signed attribution stability on a finer grid. Repeat on
   feature and residual maps. Use the appropriate grid for each score.
   The small reference function does not locate ipTM frame changes.
2. **Feature quality.** Start with the existing inexpensive linear subspace
   test. Train a protein SAE only if Gate 0 passes. Compare against PCA,
   raw IG, SAE activations alone and a matched random dictionary. Check
   robustness across plausible baselines and dictionary seeds.
3. **Model dependence.** Perturb attributed features in frozen replay,
   holding the reconstruction error fixed. Compare predicted and observed
   score changes with activation-ranked and magnitude-matched controls.
   This tests model behavior. Biological relevance needs independent outcomes.
4. **External value.** Freeze the evaluation rules before opening test
   labels. Hold out entire targets and related families from dictionary
   learning, feature naming, model selection and fitting. Use matched pairs
   to study explanations. Estimate prospective precision on representative
   pools because balancing classes changes prevalence.

## Did round two actually improve?

Start by replaying a fully measured historical pool with two frozen ranking
rules. One uses conventional scores and structural controls. The other
adds the feature credits and residual summaries. Compare both at the same
selection budget. This can establish a selection gain only.

For a prospective generation study, use development rounds to choose the
feedback policy and freeze it. In each new held-out target and round, run
a control generator and one receiving the feedback, with matched starting
conditions, compute, candidate counts and measurement budgets. Preserve
duplicates across arms for paired analysis, apply the same within-pool
deduplication rule and track diversity separately. Evaluate both frozen
rankers on both pools.

| Pool | Baseline ranker | Ranker with feature credits |
|---|---|---|
| Control | A | B |
| Feedback | C | D |

Each cell is the fraction of selected candidates meeting an independently
defined experimental endpoint among the top k. B − A isolates reranking.
C − A tests changing generation with selection fixed. D − A measures the
combined effect. D − B − C + A measures interaction. Also compare the
success fraction in the full pools to detect changes hidden by selection.

[compare_rounds](../src/igv/round_eval.py) expects one row per candidate
with `target`, `round`, `pool` (control or feedback), `candidate`, `label`
(measured 0 or 1), `baseline_score` and `feature_score` (higher is better).
It returns one record per target and round, averaging over ties at k. It
requires complete measurements. With selective testing, use a separate
prospective randomized evaluation and retain sampling probabilities.
Untested candidates have unknown outcomes. Never label them as failures.

Predeclare k and a meaningful gain. Report per-target differences,
uncertainty clustered by target, assay failures and diversity. A higher
model score alone cannot establish success. If the new ranker improves
selection while the candidate pool stays unchanged, report a ranking
result and keep the generator unchanged.
