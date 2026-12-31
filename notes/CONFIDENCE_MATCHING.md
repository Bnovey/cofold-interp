# Do the two SAEs find the same confidence features?

**Often they light up in the same places. Their effects on confidence can
still be opposite.** On four development complexes, 19 of 24 local-gradient
picks had a repeating pattern in the other SAE. Counting each pair once per
complex left 16 comparisons. Eight moved confidence in the same direction
and eight moved it in opposite directions. Even among the eight clearest
matches, four went each way.

## A concrete example

Imagine a table with one residue per row and one per column. Each cell is
an ordered pair. On **1UDV**, features 270 in seed 0 and 403 in seed 1
both light up along rows where the first residue is isoleucine. Both were
active in all 2,492 cells in those rows. Elsewhere, 270 was active in 5.4%
of cells and 403 in 1.8%. The two maps had a correlation of 0.94.

We kept the structure fixed and reset one feature at a time to its
reference value. Both started from the same ipTM of 0.1723. A positive
change means Protenix became more confident about how the chains fit.

| Feature | Actual change | Using only first residue type | Same predictions shifted to other rows |
|---|---:|---:|---:|
| Seed 0, 270 | −0.0066 | −0.0061 | −0.0035 |
| Seed 1, 403 | +0.0513 | +0.0491 | +0.0335 |

The middle estimate uses a simple lookup table learned on the other three
complexes. For each amino acid we took its average activation and used
that value everywhere it appeared first. This explained 94% and 96% of
the variation in the two maps. The same kind of input cue can therefore
account for much of two **opposite** score changes. Each lookup still uses
its own SAE's learned vector to turn those activations into an edit.
This experiment changed
internal numbers only. It says nothing about the effect of changing an
amino acid in a real protein.

The match was close to a tie. In both directions, the next candidate was
within 0.014 correlation. Another seed 1 feature, 811, also favored
isoleucine and matched 270. Resetting 811 lowered ipTM by 0.0037. A
recurring cue can show up in multiple features.

## How often did the patterns repeat?

For each complex we looked for matches using just the other three, then
checked those choices on the excluded complex. We searched in both directions.
Each row starts with six picks per method, three from each seed. The picks
themselves came from that complex in [experiment 38](CONFIDENCE_RANKING.md).
Only matching and fitting the labels were done out of sample.

| Complex | Local picks repeated | Clear matches among local picks | Simple label fits local pick | Most active picks repeated | Same / opposite effects¹ |
|---|---:|---:|---:|---:|---:|
| 4DJG | 4/6 | 1 | 1 | 6/6 | 2 / 1 |
| 1UDV | 6/6 | 2 | 3 | 6/6 | 2 / 2 |
| 4RZK | 5/6 | 3 | 2 | 6/6 | 2 / 3 |
| 5Z28 | 4/6 | 2 | 2 | 5/6 | 2 / 2 |
| **Total** | **19/24** | **8** | **8** | **23/24** | **8 / 8** |

¹ Distinct repeated local pairs within each complex. Three reverse selections
collapse into earlier pairs. Repeated selections across complexes are still
measurements on the same two SAEs. In only four of those 16 matches
did both features make their own SAE's local top three, one on 4DJG
and three on 1UDV. The search covered the whole other dictionary.

- **Repeated** required correlation of at least 0.50 both in the three-case
  search average and on the excluded complex, beating the median of ten
  alternatives by at least 0.20 there. We chose alternatives with similar
  activation rates on the search cases. All queries met the support rules.
- **Clear** also required that the other feature pick the original one back
  and that the forward winner lead by at least 0.05. Eight of the 19 repeats
  had a closer runner-up than this. Five did not match back. These groups
  overlap. A match can be clearer in one direction than the other.
- **Controls have limits.** The median difference in activation frequency
  for local controls was 4.6 percentage points, reaching 29 points for
  one control. As a post hoc check, keeping only alternatives within ten
  points left 20 local comparisons with at least five controls. Of those,
  15 repeated and five were weak. The other four lacked enough close controls.
- **Activation comparison.** Of the 23 repeats, ten were clear. A simple
  label fit 11 of the 24 picks. Across both lists together, 22 of 34
  distinct repeated pairs had the same sign and 12 had opposite signs.
  All six weak pairs had the same sign. We reused 44 unscaled resets and
  measured 34 more. No effect was missing or too small to classify.
  These counts give no reason to use map similarity alone to predict sign.

## What the features seem to represent

For each feature we compared simple explanations on the three search
complexes. We tested whether the residues were on the same chain, their
sequence separation, the amino acid at either end and whether either end
was near a sequence boundary. We checked the winning explanation on the
excluded case. It had to explain at least a quarter of activation variation
and its preferred category had to stay above average.

All eight successful local descriptions used the **first amino acid**.
The strongest average responses were to lysine on 4DJG, isoleucine on
1UDV, valine on 4RZK and glutamate on 5Z28. Other amino acids can activate these features too. The other 16 local picks have no reliable short label
from this test.

We also compared cells with the same ordered amino-acid types and sequence
separation group, separating across-chain pairs. After subtracting those
group averages, 11 of 19 repeated local selections still had correlation
of at least 0.30. This adjustment uses the excluded map itself and can
remove much of the variation. A high remaining correlation can concern
only a small part of the signal.

- **A clear match beyond these labels.** On 4RZK, seed 1 feature 47 and
  seed 0 feature 366 correlated at 0.80, versus −0.05 for the median
  alternative. After adjustment the correlation was 0.77, with over 60%
  of each map's variance left. Resets lowered ipTM by 0.0190 and 0.0063.
  What the shared pattern represents is still open.
- **A failed match.** On 5Z28, seed 1 feature 766 picked seed 0 feature
  564 with an average correlation of 0.74 on the other complexes. That
  fell to 0.42 on 5Z28. The same pair worked on 4DJG. A good match in one
  context can fail in another.

## What happens if we swap the patterns?

A reset has two parts. A map says **where and how much** to change each
cell. A vector learned by the SAE says **which internal numbers** to
change there. In [experiment 40](CONFIDENCE_SWAP_PROTOCOL.md) we gave
each feature its partner's reset map, keeping its own vector and total
edit size. We replayed each original first to check the calculation.

| Complex | Distinct repeated local pairs | Originally opposite | Still opposite with both signs preserved | Simple label closer than shifted control |
|---|---:|---:|---:|---:|
| 4DJG | 3 | 1 | 1 | 1/1 |
| 1UDV | 4 | 2 | 1 | 3/3 |
| 4RZK | 5 | 3 | 3 | 2/2 |
| 5Z28 | 4 | 2 | 2 | 2/2 |
| **Total** | **16** | **8** | **7** | **8/8** |

For example, 5Z28 features 178 and 59 correlated at 0.93. Their original
resets changed ipTM by +0.0453 and −0.0099. With maps swapped they gave
+0.0474 and −0.0057. This pair kept opposite signs on 1UDV and 4RZK too.
The eight pairs that originally agreed also kept both signs.

The one exception was 1UDV's 270 and 403. With maps swapped, 270 went
from −0.0066 to +0.0024, while 403 stayed strongly positive at +0.0519.
This first swap kept each feature’s own edit size, so the two edits
could still differ in size.

For all eight local picks with a useful label, using the lookup table
came closer to the full reset than shifting the same values halfway along
each chain. Median absolute error was 0.00037 versus 0.00732 ipTM.
These eight were selected for being easy to describe. This was one
shift per example, an exploratory check on the same complexes.

## Does the size of the edit explain the opposite signs?

We ran an [equal-size check](CONFIDENCE_SIZE_PROTOCOL.md) on the eight
pairs with opposite effects. For each pair we used the smaller original
edit size for all four combinations of map and learned vector.

**In seven of eight pairs, the sign followed the learned vector with
either map.** That includes one pair on 4DJG, one of two on 1UDV,
all three on 4RZK and both on 5Z28. For example, on 5Z28 the same map
from 178 raised ipTM by 0.0402 with its own vector and lowered it by
0.0057 with 59's vector. Changing only the vector reversed the sign.

For 1UDV's 270 and 403 the result still depended on both parts.

| Equal-size change in ipTM | Map from 270 | Map from 403 |
|---|---:|---:|
| Vector from 270 | −0.0061 | +0.0018 |
| Vector from 403 | +0.0519 | +0.0513 |

We also estimated the initial direction with local gradients. Seven of
eight pairs followed the vector by this measure too, with a different
exception. On 5Z28 the initial estimate for 178 with its own map was
negative, even though the equal-size reset raised confidence. On 1UDV
the initial estimate for 270 with 403's map was negative, but the actual
shift was positive. Small changes can give a misleading picture of a
large reset.

## Decision

Use simple residue preferences as provisional descriptions where they
transfer. Keep score effects specific to each trained SAE. A match in
where a feature activates is insufficient evidence for a shared role in
confidence. Four development complexes and two training seeds cannot
establish generality. The formal gates remain open. Keep the reserved
cases closed and contacts paused.

## Reproduction

The [matching rules](CONFIDENCE_MATCHING_PROTOCOL.md) were written before
scoring. The [matching runner](../scripts/39_confidence_matching.py)
saves [match choices](../results/stage1/confidence_matches.json) before
evaluating [maps and effects](../results/stage1/confidence_matching.json).
The [swap runner](../scripts/40_confidence_swap.py) checks the original
effects and saves [swaps, equal-size checks and lookup tests](../results/stage1/confidence_swap.json).
Use the local caches from the [handoff](STAGE1_HANDOFF.md).

```sh
results/step5/run scripts/39_confidence_matching.py
results/step5/run scripts/40_confidence_swap.py
results/step5/run -m pytest -q tests/test_confidence_matching.py
```
