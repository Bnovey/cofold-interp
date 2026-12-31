# Resume here — Protenix Stage 1 confidence study

Paused 2026-12-31 after experiment 44. The code, reports and result
summaries are in Git. The model weights, captures and development
environment remain local. Preserve those caches when resuming.

**Current result.** We can partly predict seven of the 16 previously
unexplained activation maps. Four more have narrower clues and five remain
unresolved. Start with the [report on all 16](CONFIDENCE_PATTERNS.md).
Keep confidence first and contacts paused. Explain the findings simply.

## Where we stopped

Stage 0 established that we could reproduce Protenix's confidence scores
from saved model states. In Stage 1 we trained SAEs to break the model's
internal representation into features. Each of the two ordinary fits
has 896 features, with up to 32 active per ordered residue pair.

We measured **ipTM**, Protenix's confidence in how the chains fit together.
For each intervention we kept the predicted structure fixed and moved one
feature's contribution to the pair representation back to its reference
value. We kept all other contributions and the reconstruction error fixed.
The measured effect is the new ipTM minus the original ipTM. This tells
us about the model's score. It cannot establish structural accuracy or
physical binding.

We used four development complexes (4DJG, 1UDV, 4RZK and 5Z28) and two
training seeds. The four final test complexes remain reserved. An earlier
[contact pilot](STAGE1_CONTACTS.md) exists. Further contact work is paused.
The formal Stage 1 and intervention criteria remain open.

## What the experiments established

- **Reconstruction.** The SAE beat fixed 32-component PCA on confidence
  attribution error for three of four complexes. Allowing PCA to choose
  its largest 32 coefficients separately for each pair gave lower error
  on all four. This comparison concerns how well we reconstruct the
  signal. Feature meaning is a separate question.
- **Direction.** Integrated gradients (IG) divides credit along a path
  where many features change together. A local gradient estimates the
  effect of a small change at the current prediction. On the same 24
  full resets chosen by IG, the local estimate got the direction right
  23 times and IG got it right 16 times.
- **Selection.** We saved the top three picks per method, complex and
  training seed before measuring new effects. Mean absolute ipTM changes
  were 0.01259 for local gradients, 0.00989 for activation, 0.00913 for
  IG and 0.00408 for size-matched random controls. After averaging seeds,
  local gradients beat IG and random controls on all four complexes.
  Activation won on 4RZK and 5Z28. Local gradients got the direction right
  on 24 of their own 24 picks. Only six picks overlapped with IG's list.
  These are four development examples, with repeated measurements.

**Two examples to keep in mind.** On 1UDV, seed 1, resetting feature 403
raised ipTM from 0.1723 to 0.2235. We predicted an increase of 0.0412. On 5Z28,
seed 0, the local estimate for feature 178 predicted a small decrease.
Activation ranking picked it and the reset raised ipTM from 0.1087 to
0.1540. A good ranking can still miss a large effect.

## What the features represent

For each complex we used the other three to find a counterpart in the
other SAE. Nineteen of 24 local picks had a repeating activation pattern,
including eight clear matches. The comparison based on the most active
features gave 23 repeats and ten clear matches. A simple label explained
eight local picks, in each case the type of the first residue in the pair.
In all eight, replacing the map with an amino-acid lookup learned on the
other complexes came closer to the measured change than shifting the same
values along the chains.

**Example.** On 1UDV, features 270 (seed 0) and 403 (seed 1) both light up
when the first residue is isoleucine. Resetting 270 lowered ipTM by 0.0066.
Resetting 403 raised it by 0.0513. They were close to alternative matches.
The lookup table reproduced both directions.

Count each matched pair once per complex. Eight of 16 repeated local pairs
had opposite signs. When we swapped the maps but kept each feature's own
learned vector and edit size, seven of those eight kept both original signs.
Equalizing edit size between the two SAEs gave the same result. For
seven pairs, which vector we used determined the sign with either map.
The exception was 270 and 403, where the map mattered too.

## What we learned about the remaining 16 picks

[Experiments 41–44](CONFIDENCE_PATTERNS.md) cover 13 distinct features.
On 1UDV, knowing both amino acids explained 60% of seed 0 feature 178's
activation variation, up from 21% using the first alone. It and seed 1
feature 59 both tend to go quiet when either amino acid is lysine.
Feature 47 and its match 366 responded more to distant pairs on all four
complexes, but by very different amounts. We still lack a reliable full
description for 47.

The seven successful predicted maps gave the right reset direction on
all seven picks. Shifting the same values elsewhere also got six right.
The predicted maps were closer in magnitude three times, the shifts three
times, with one tie. A useful map description alone still does not tell us
which details matter for confidence.

## Next confidence work

A useful next comparison is to separate the effect of each feature's
overall activation level from the effect of its location. Start with the
seven predicted maps and compare a constant mean, the original pattern
and multiple shuffled versions, preserving the reference and accounting
for edit size. Freeze the controls before measuring new effects. Treat
the five unresolved picks as open questions.

Before any reserved evaluation, fix the dictionary choice, reference,
controls, success criteria and handling of ambiguous or missing matches
in the [research plan](PIVOT_SAE_IG_PLAN.md). Keep both the formal gates
and the question of generalization separate from this small study.

## Files and checks

- [Experiments 41–44](CONFIDENCE_PATTERNS.md#how-we-checked) include all protocols, results and reproduction commands.
- [Matching protocol](CONFIDENCE_MATCHING_PROTOCOL.md), [swap protocol](CONFIDENCE_SWAP_PROTOCOL.md)
  and [equal-size follow-up](CONFIDENCE_SIZE_PROTOCOL.md)
- [Matched features](../results/stage1/confidence_matches.json),
  [annotations and effects](../results/stage1/confidence_matching.json)
  and [swap results](../results/stage1/confidence_swap.json)
- [Experiment 39](../scripts/39_confidence_matching.py) reads the saved picks.
  [Experiment 40](../scripts/40_confidence_swap.py) uses its results.
- [Ranking report](CONFIDENCE_RANKING.md) and [frozen protocol](CONFIDENCE_RANKING_PROTOCOL.md)
- [Saved picks](../results/stage1/confidence_picks.json) and [measured changes](../results/stage1/confidence_ranking.json).
  Model keys `4` and `6` correspond to training seeds 0 and 1.
- [Direction study](CONFIDENCE_DIRECTION.md) and [PCA comparison](STAGE1_CONFIDENCE_CHECKS.md)
- [Experiment 38](../scripts/38_confidence_ranking.py) shows how to load
  the [validation captures](../scripts/33_validation_iptm.py) and
  [frozen dictionaries](../scripts/34_validation_features.py).
  Use the saved results directly. Replaying experiment 38 rewrites them.

From the repository root, verify the confidence work with

```sh
results/step5/run -m pytest -q tests/test_confidence_checks.py tests/test_confidence_direction.py tests/test_confidence_ranking.py tests/test_confidence_matching.py tests/test_confidence_patterns.py
```

The full offline run after experiment 44 passed 1,070 tests with 55
skipped and one deselected. Run it with
`results/step5/run -m pytest -q -m "not network"`.
