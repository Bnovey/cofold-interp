# What do the other 16 confidence picks respond to?

**Seven maps were partly predictable on a different complex. Four more
showed a recurring preference. Five remain unresolved.** These are 16
selections of 13 distinct SAE features. Features 178 in seed 0 and 59 and
766 in seed 1 each appeared twice. The unit of evidence is still just four
development complexes.

The clearest new result is that some features respond to **both amino
acids in a pair**. On 1UDV, looking at just the first amino acid explained
21% of the variation in feature 178. Looking at just the second explained
29%. Using both together explained 60%. Adding sequence position and
predicted geometry brought it to 78%. Feature 59 in the other SAE showed
a similar pattern.

## A shared preference for pairs without lysine

On 1UDV, think of a table with one row and one column per residue. Both
178 and 59 often light up. A row or column for lysine is almost blank.
Other amino acids matter too. Both features respond strongly to pairs
with valine or histidine on this complex.

| 1UDV feature | Mean activation with lysine at either end | Without lysine | Actual change in ipTM after reset |
|---|---:|---:|---:|
| Seed 0, 178 | 0.0033 | 3.01 | +0.0217 |
| Seed 1, 59 | 0 | 2.32 | −0.0034 |

We checked this observation in both pairs of features that shared an
amino-acid explanation across SAEs, 178 with 59 and 761 with 351. For
each of the four features on each complex, pairs containing lysine had
the lowest average activation among the amino acids present. Their mean
activation was at most 13% of the mean on pairs without lysine. This
comparison excludes a residue paired with itself.

Why are they quiet? At each cell, a feature needs a positive score high
enough to enter the SAE's top 32. On pairs with lysine, these features'
own scores were lower and the competition was stronger. The drop in
their own scores accounted for 89–93% of the decrease in average margin
above the cutoff. This describes the encoder. It does not test what
would happen if we changed a protein's sequence.

The lysine comparison was prompted by these maps, so it is exploratory.
And recognizing a similar cue can still lead to opposite confidence
effects, as the two resets above show.

## All 16 selections

The notation 0/178 means seed 0, feature 178. R² measures how much better
our prediction was than guessing the average activation everywhere on
the excluded complex. A negative score means guessing the mean was better.

| Complex | Feature | R² | Result | What we can say |
|---|---|---:|---|---|
| 4DJG | 0/564 | 0.24 | Open | Relies heavily on the pair input. No stable single cue. |
| 4DJG | 0/422 | 0.20 | Open | Strongest at 10–15 Å here. Preference for leucine second varied across cases. |
| 4DJG | 1/213 | 0.31 | Map | Amino-acid identity helps, especially leucine second here. |
| 4DJG | 1/295 | 0.47 | Map | Strong on self pairs and around 20–25 Å here. Geometry helped most. |
| 4DJG | 1/766 | 0.13 | Cue | Higher with glutamate first. |
| 1UDV | 0/235 | −0.39 | Open | Sensitive to the pair input. Strength predicted poorly. |
| 1UDV | 0/178 | 0.78 | Map | Both amino acids matter. Quiet around lysine. |
| 1UDV | 1/59 | 0.75 | Map | Similar preference to 178. |
| 4RZK | 0/178 | 0.80 | Map | Both amino acids matter. Quiet around lysine. |
| 4RZK | 0/761 | 0.76 | Map | Strong second-residue preference, especially proline here. |
| 4RZK | 1/602 | 0.15 | Open | Most variation depends on the particular pair. |
| 4RZK | 1/47 | 0.27 | Open | Favors distant pairs, with large differences across complexes. |
| 5Z28 | 0/103 | −0.01 | Cue | Higher with glutamate first. |
| 5Z28 | 1/59 | 0.245 | Cue | Lower with lysine second. Missed the map threshold here. |
| 5Z28 | 1/766 | −2.65 | Cue | Higher with glutamate first. Overall strength predicted badly. |
| 5Z28 | 1/530 | 0.42 | Map | Amino-acid identity helps. Glycine second gives the highest mean here. |

**Map** means the full prediction met the transfer checks. The individual
examples of high activation in the last column are descriptions of that
case. Four of seven successful selections shared an explanation with a
matched feature in the other SAE. Counting reverse matches once leaves
three comparisons across two complexes, involving the two feature pairs
described above. For the other three selections the counterpart either
failed the prediction check or was a weak match.

**Cue** means only one recurring preference passed a separate exploratory
check. The two glutamate-sensitive features' original matches did not
share that cue reliably. The lysine cue for 59 was also present in 178.
On 5Z28 it just cleared the cutoff for 59, at −0.2003.

**Open** means neither check passed. When we replaced the model's pair
input by its mean, the maps of all five changed much more than when we
averaged both individual residue inputs. This helps locate the information
in the model but gives no unique meaning to those features.

## A useful clue for feature 47

Feature 47 and its counterpart 366 were the example left open in the
[previous study](CONFIDENCE_MATCHING.md). Both consistently favored
residues far apart in the predicted 3D structure. On 4RZK, feature 47's
average activation within a chain rose from 0.026 below 20 Å to 5.18 at
30 Å or more. Across chains it rose from zero to 4.15.

We compared pairs with the same ordered amino-acid types and similar
sequence separation. The table gives the average extra activation for
distant pairs after that adjustment. Positive means higher for distant
pairs. Each comparison had at least 236 matched observations, many of
which share residues.

| Complex | 47 within chain | 47 across chains | 366 within chain | 366 across chains |
|---|---:|---:|---:|---:|
| 4DJG | 5.52 | 5.58 | 3.35 | 3.62 |
| 1UDV | 3.16 | 0.79 | 2.51 | 0.72 |
| 4RZK | 5.22 | 4.06 | 2.77 | 1.82 |
| 5Z28 | 0.31 | 0.29 | 0.51 | 0.44 |

The direction held, but the size varied substantially. The full map for
47 met the R² threshold on only two complexes. A separate check using
a single distance split at 25 Å gave an adjusted correlation of 0.18 on
5Z28, below 0.20. Keep distance as a clue. We used the coordinates from
the same prediction, so we cannot establish that distance causes the
feature to activate. We did not use the contact output.

## Does predicting the map explain the confidence change?

For each of the seven successful selections we repeated the feature reset
using predicted activations in place of measured activations. We kept
the SAE's own reference, learned vector and the predicted structure fixed.
For comparison we shifted the same predicted values halfway along each
chain on both axes. This moves the pattern while preserving the edit size.

| Complex | Feature | Actual reset | Predicted map | Shifted map | Closer to actual |
|---|---|---:|---:|---:|---|
| 4DJG | 1/213 | +0.00942 | +0.01238 | +0.01195 | Shifted |
| 4DJG | 1/295 | −0.00529 | −0.00229 | −0.00230 | Tie |
| 1UDV | 0/178 | +0.02169 | +0.00901 | +0.00987 | Shifted |
| 1UDV | 1/59 | −0.00341 | −0.00956 | −0.00132 | Shifted |
| 4RZK | 0/178 | +0.04211 | +0.03505 | +0.02219 | Predicted |
| 4RZK | 0/761 | −0.01137 | −0.01203 | −0.00740 | Predicted |
| 5Z28 | 1/530 | −0.00674 | −0.00475 | +0.00358 | Predicted |

The predicted map got all seven directions right. The shifted map got
six. On absolute error, there were three wins each and one tie within 0.00001.
For the separate 4RZK examples 47 and 366, the predictions were closer
than their shifts, but understated both effects. **We can describe some
activation patterns better than we can explain their effects on ipTM.**

## How we checked

- [Experiment 41](CONFIDENCE_PATTERNS_PROTOCOL.md) fit an additive model
  using amino-acid identities, chain and sequence information, predicted
  distance and how central each residue is in its own chain. We trained
  on three complexes at a time. We required R² of at least 0.25 on the
  selected case and two other rotations, plus a 0.10 lead over the median
  of 99 shuffled predictions on the selected case. We removed each group
  of inputs in turn to check what helped. See the [results](../results/stage1/confidence_patterns.json).
- [Experiment 42](CONFIDENCE_PATTERN_CHECKS_PROTOCOL.md) checked the
  confidence resets, distance association and encoder inputs. See the
  [results](../results/stage1/confidence_pattern_checks.json).
- [Experiment 43](CONFIDENCE_COMPETITION_PROTOCOL.md) separated the feature
  score from the cutoff set by other features. See the
  [results](../results/stage1/confidence_competition.json).
- [Experiment 44](CONFIDENCE_CUES_PROTOCOL.md) looked for a recurring
  preference in the nine misses. We chose one cue on the other three
  cases and required adjusted correlation of at least 0.20 in the same
  direction on all four. See the [results](../results/stage1/confidence_cues.json).

The picks were already selected for their influence on these four
complexes. The thresholds are descriptive and the later checks were
informed by earlier results. The reserved test cases remain closed.
These findings describe a model score, with no claim about actual
binding or structural accuracy.

Run from the repository root with the local development caches.

```sh
results/step5/run scripts/41_confidence_patterns.py
results/step5/run scripts/42_confidence_pattern_checks.py
results/step5/run scripts/43_confidence_competition.py
results/step5/run scripts/44_confidence_cues.py
results/step5/run -m pytest -q tests/test_confidence_patterns.py
```
