# When does a feature change move confidence the wrong way?

**Short answer.** On these four examples, looking at how the model
responds right now predicted the direction of 23 out of 24 full feature
resets. Our previous method got 16 right. The [ranking experiment](CONFIDENCE_RANKING.md)
then tested whether the new method could pick influential features in advance.

## What we changed

We kept each predicted structure fixed. We picked one internal pattern
at a time and moved it toward its value in a reference input. We measured
whether Protenix became more or less confident about how the two chains
fit together. A full reset moves that one pattern all the way back to
its reference value. It leaves every other contribution in place.

The two calculations answer different questions.

- **Integrated gradients (IG)** divides the total change in confidence
  among features as the model moves from the reference to the prediction.
  Many features change together along that path.
- **Local gradient** starts at the prediction and estimates what happens
  if we move just one feature slightly. We also tested whether that
  estimate still gets the direction right for a larger change.

## Results

Each column uses the same 24 picks from four dimers, two training seeds
and three features per seed. Each count gives correct directions out of 24.

| How far we moved the feature | IG | Local gradient |
|---|---:|---:|
| 10% | 17 | 24 |
| Halfway | 17 | 24 |
| Full reset | 16 | 23 |

**Seven of the eight IG misses** were already pointing the wrong way at
10%. For example, on 5Z28, seed 1, feature 817, IG suggested confidence
would increase. The local gradient predicted a decrease. The measured
change was −0.00021 at 10%, −0.00074 halfway and −0.00092 at full reset.

**The remaining miss** behaved differently. For 5Z28, seed 1, feature 193,
confidence went down at 10% (−0.00006) and halfway (−0.00011), then up
at full reset (+0.00026). Both methods missed the final direction.

Protenix compares several reference alignments and uses the highest score.
The winning alignment changed in four full resets, all on 4RZK. Keeping
the original alignment would have given the same direction in all four.
No sampled switch explained any of the eight misses.

For the two secondary groups the local gradient got 22 of 24 directions
right for the most active features (one unresolved) and 24 of 24 for
the size-matched controls. These groups reuse the same dimers and some
of the same features. The [full results](../results/stage1/confidence_direction.json)
include every prediction and the [earlier study](STAGE1_CONFIDENCE_CHECKS.md)
describes how we chose the features.

## Design for the follow-up

**Can we pick the features that matter most before changing them?**
For each frozen dictionary, rank features by the size of the predicted
change from the local gradient. Reset the top three independently.
Compare actual absolute ipTM changes against the original IG picks,
the most active features and fresh size-matched controls. Record how
often the lists overlap. Report by dimer and seed. Freeze that comparison
before measuring any new resets.

Knowing whether a change goes up or down is useful even for tiny effects.
It does not tell us which effects are large. Use these validation data
to develop the test. Keep final test cases reserved and contact work on
hold. No binding or biological claim follows from the direction counts.

## Check defined before the new replays

Use the [existing 24 IG picks](STAGE1_CONFIDENCE_CHECKS.md), including the
eight direction misses, without selecting new features. Hold the predicted
coordinates, all other decoded contributions and the reconstruction error
fixed. Use the same four development dimers and two frozen dictionaries.
Do not look at final test cases or run further contact analysis.

1. Compare the previous full-path IG prediction with the derivative at
   the original prediction, projected onto the same reset direction. Both
   are computed before the new intervention. The second estimate is a
   local linear approximation.
2. Move 10%, 50% and 100% of the way toward the feature's baseline value.
   Always start from the original activation. Check that every full reset
   reproduces the previous shift. Compare predicted and actual signs
   at each step, scaling both predictions by the step size. Treat absolute
   changes at or below 0.00001 ipTM as unresolved for sign comparisons.
3. Record the winning alignment frame and the score for the original
   frame at each step. A change of winner alone does not establish that
   the switch changed the sign. Compare signs with and without switching.
   The sampled steps cannot exclude switches between observations.
4. As a secondary check, apply the endpoint derivative to the previous
   activation-ranked and norm-matched controls and compare with their
   recorded full shifts. Keep the three groups separate. Some picks overlap.

This is an exploratory diagnostic of the existing sample. A more accurate
sign prediction on previously selected features does not validate a new
feature ranking or establish biological meaning.

## Reproduction

Use the environment and captures from the [previous check](STAGE1_CONFIDENCE_CHECKS.md#reproduction).
The [runner](../scripts/37_confidence_direction.py) verifies the original
ipTM and all 24 full resets. For a change vector Δz that resets one
feature, the local estimate at fraction t is t times the dot product
of Δz with the ipTM gradient at the original prediction.

```sh
results/step5/run scripts/37_confidence_direction.py
results/step5/run -m pytest -q tests/test_confidence_direction.py
```
