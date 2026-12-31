# A narrower question for the nine misses

Exploratory analysis 44. The [main test](CONFIDENCE_PATTERNS_PROTOCOL.md)
tried to predict every activation. Here ask only whether a feature has
one recurring preference. This cannot change a failed main result into a
pass. The properties were chosen after viewing descriptive profiles.
Use the same development data and original matches. Exclude self pairs.

For each failed source, compare binary indicators for each amino acid at
each position, outermost or innermost fifth of each chain at either end,
and each of four predicted distance bands (below 10, 10 to under 15,
15 to under 25, 25 Å or more). Before computing correlations, subtract
group averages from both the activation and the indicator. For spatial
properties use ordered amino-acid combination and signed sequence-gap bin
(including the across-chain category) as groups. For identity use the
opposite residue type, distance bin and sequence-gap bin. This is an
in-sample association within each complex. It is not a prediction.

Choose the indicator and direction using only the other three complexes.
Maximize the smallest signed adjusted correlation across those three.
Break ties by label order, positive first. Require at least 0.20 in each
of those three and in the excluded complex with the chosen sign. Missing
or constant indicators score zero. Show the counterpart's correlation
with the same cue too. Count shared cues only for original repeated or
clear matches with that sign and threshold on all four cases. The cutoff
is descriptive. Many labels were screened on a small, familiar dataset.
