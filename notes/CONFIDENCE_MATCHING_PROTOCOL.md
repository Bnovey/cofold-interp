# Do confidence features recur in another SAE?

Development experiment 39. Fix these rules before computing similarities.
Use only the four validation complexes from [experiment 38](CONFIDENCE_RANKING.md).
Keep contacts and the reserved cases closed. Use its frozen ordinary fits
(keys 4 and 6, seeds 0 and 1) in both directions. Query each saved local
top three and separately each activation top three. Keep overlaps and count
each selection once in its own list. Report by complex. These queries were
selected on the evaluation complex, so only the *choice of counterpart*
is held out. The four complexes are the units of evidence.

## Where do they light up?

- Encode all ordered token pairs, including the diagonal. Compare activation
  strengths with Pearson correlation across pairs within each complex.
  Subtracting the constant reset reference would give the same correlation.
  A map needs at least 20 positive sites and nonzero variance.
- Leave one complex out. Require support on all three others for both
  features. Search the entire other fit for the largest mean correlation
  across those three, weighting complexes equally. Break ties by lower
  feature ID. Allow several queries to pick the same feature. Check also
  whether the best reverse search returns the query. Flag a forward gap
  below 0.05 to the runner-up as ambiguous. Keep the chosen match even if
  it is weak or fails on the excluded case. Never replace a missing match.
- Take the ten other eligible features closest to the chosen counterpart
  by mean absolute difference in active fraction across the three search
  cases, ties by lower ID. Freeze these with the match. On the excluded
  case report the median correlation of supported controls and their
  frequency distances. Require at least five supported controls.
- Call a pattern repeated if search and excluded correlations are both
  at least 0.5 and the excluded correlation beats the control median by
  at least 0.2. Call it clear if also reciprocal and unambiguous. Count
  unsupported comparisons separately and keep them in the denominator.
  These are descriptive cutoffs, not significance tests.

## What do they respond to?

Use only chain and input sequence annotations. For each side, fit mean
activation by category on the three search cases (pool pairs) and report
excluded R² against the excluded mean. Use the pooled mean for unseen
categories. Try same vs different chain, signed sequence offset within
chain (0, ±1, ±2–5, ±6–23, ±24 or more, across as a separate category),
first and second residue type separately, and each endpoint's position
(first 5, last 5, interior). Show the best predictor chosen by training R²
and its preferred category, plus actual excluded means. Treat a preferred
label as a useful description if excluded R² reaches 0.25 and its mean
exceeds the excluded overall mean. Report negative R² as failures.

As a stricter descriptive check, subtract each map's own excluded-case
mean within groups defined jointly by offset category and both residue
types. Report remaining variance and correlation after this subtraction.
This is an in-sample adjustment, potentially severe in small groups.
Flag residual correlation below 0.3 or no residual variation as little
evidence of shared pattern beyond those labels. No causal interpretation.

## Does it move confidence the same way?

Freeze assignments without using effects. Reuse unscaled full resets
from experiment 38, including IG selections. For missing counterparts
with supported maps, measure the same unscaled reset if replay is available,
checking the original baseline and a previously measured reset per fit.
Otherwise leave effects unknown. Never substitute predictions or scaled
controls. Report signed changes, with either magnitude at most 0.00001
unresolved. Compare directions separately for repeated and other patterns.
For pooled direction counts deduplicate reverse pairs and list overlaps
within each complex. Do not assume matching activations imply equal effects.
