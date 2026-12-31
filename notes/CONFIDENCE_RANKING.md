# Can we pick features that move confidence?

**Yes, on these four development examples.** The local gradient picked
features whose resets moved Protenix's confidence about three times as
much as equally large edits to randomly chosen features. Simply picking
the most active features was competitive and won on two of the four
complexes.

We held the predicted structure fixed. We estimated how much resetting
each feature would change ipTM, the model's confidence in how the chains
fit together. We picked the three largest estimates in either direction.
Then we reset each feature separately and measured the actual change.
A rise of 0.01 counts the same as a drop of 0.01.

## What we measured

Each column shows mean absolute change in ipTM. The two training runs
get equal weight within each complex. Higher means the chosen features
had a larger effect on the score.

| Complex | Local gradient | Integrated gradients | Most active | Matched random |
|---|---:|---:|---:|---:|
| 4DJG | **0.00551** | 0.00228 | 0.00299 | 0.00162 |
| 1UDV | **0.01737** | 0.01302 | 0.00643 | 0.00942 |
| 4RZK | 0.01991 | 0.01881 | **0.02060** | 0.00403 |
| 5Z28 | 0.00755 | 0.00242 | **0.00956** | 0.00126 |
| **Mean** | **0.01259** | 0.00913 | 0.00989 | 0.00408 |

On average the local picks moved confidence 38% more than the integrated
gradients (IG) picks, 27% more than the most active picks and 3.08 times
as much as matched random controls. The advantage over activation varied
by complex.

## Why getting the direction right is only part of the story

- **A good pick.** On 1UDV, training seed 1, the local gradient predicted
  that resetting feature 403 would raise ipTM by 0.0412. It rose by
  0.0513, from 0.1723 to 0.2235. IG also picked this feature.
- **A missed effect.** On 5Z28, seed 0, the local gradient predicted
  that resetting feature 178 would lower ipTM by 0.0019. It missed the
  local top three. The activation ranking picked it. The reset raised
  ipTM by 0.0453, from 0.1087 to 0.1540. That one feature explains much
  of the activation ranking's advantage on 5Z28.

The local gradient got the direction right on **24 of its own 24 picks**.
The [earlier 23 out of 24](CONFIDENCE_DIRECTION.md) used IG's picks.
Six picks were shared. Selecting the largest estimates favors strong
signals, so the two counts cannot establish an improvement in accuracy.

## How consistent were the two training runs?

Each row averages three separate interventions per method. The local
ranking beat IG in seven of eight rows, activation in six and matched
random controls in seven. There were no ties.

| Complex | Seed | Local gradient | IG | Most active | Matched random |
|---|---:|---:|---:|---:|---:|
| 4DJG | 0 | **0.00426** | 0.00314 | 0.00305 | 0.00179 |
| 4DJG | 1 | **0.00676** | 0.00143 | 0.00292 | 0.00144 |
| 1UDV | 0 | 0.01529 | 0.00760 | 0.00849 | **0.01655** |
| 1UDV | 1 | **0.01945** | 0.01844 | 0.00436 | 0.00228 |
| 4RZK | 0 | **0.02932** | 0.02428 | 0.02640 | 0.00583 |
| 4RZK | 1 | 0.01050 | 0.01333 | **0.01480** | 0.00223 |
| 5Z28 | 0 | 0.00740 | 0.00329 | **0.01753** | 0.00053 |
| 5Z28 | 1 | **0.00770** | 0.00155 | 0.00158 | 0.00199 |

Of 24 picks per method, local and activation shared four, and IG and
activation shared five. No random control overlapped any other list
within a run. We matched the size of each random edit to the corresponding
local edit by multiplying it by a factor between 0.946 and 1.297.
The [saved selections](../results/stage1/confidence_picks.json) include
all factors. Across the four methods, 96 slots required 82 distinct
interventions after accounting for overlap. We reproduced the earlier IG
and activation shifts to within 0.0000001 ipTM.

## Decision and limits

Keep local gradients for finding influential features and retain activation
as a comparison. Before opening the four reserved cases, check whether
independently trained dictionaries learn similar patterns. Compare where
features activate across examples, since feature numbers can change between
training runs. Check whether simple properties such as chain membership
or residue identity explain those patterns.

These are four development complexes and one random draw per matched
control. We tested selected features, so we cannot tell whether the local
ranking found the strongest effects among all 896 features. This study
measures changes in a model score. It leaves structural accuracy, physical
binding and the biological meaning of the features open. Contact work
remains on hold.

## Reproduction

The [protocol](CONFIDENCE_RANKING_PROTOCOL.md) was written before the new
resets. The [runner](../scripts/38_confidence_ranking.py) saves all picks
before replay, checks earlier results and writes [individual changes and
summaries](../results/stage1/confidence_ranking.json). Use the same
environment, frozen dictionaries and captures as the [direction study](CONFIDENCE_DIRECTION.md).

```sh
results/step5/run scripts/38_confidence_ranking.py
results/step5/run -m pytest -q tests/test_confidence_ranking.py
```
