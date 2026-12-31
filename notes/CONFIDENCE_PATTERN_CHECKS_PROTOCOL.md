# Follow-up checks on the confidence maps

Experiment 42 is exploratory, after seeing [experiment 41](CONFIDENCE_PATTERNS_PROTOCOL.md).
Use the same four development captures and selections. Keep the original
rules and results for transfer unchanged.

## Do the approximations preserve confidence effects?

Replay the seven passing source maps and, separately, the motivating
4RZK pair 1/47 and 0/366. Require the original reset to reproduce within
0.0000001 ipTM. Replace the actual activation with experiment 41's full
prediction. Compare to shifting that predicted map by half a chain along
both axes as in experiment 40. Keep the reference, learned vector and
structure fixed. Report absolute errors against the actual reset, ties
within 0.00001 and sign agreement at the same threshold.

## Is the distance association specific to one chain or complex?

For 1/47 and 0/366 compare mean activation at representative distances
of at least 30 Å versus below 20 Å, separately within and between chains.
Exclude self. Compare again within groups of identical ordered amino-acid
types and signed sequence-gap bins, using only groups containing both
ranges. Weight group differences by the smaller of their two counts.
Show all four cases. Flag fewer than 20 matched observations as thin.
These ranges were chosen after looking at 4RZK.

## Which inputs does each feature use?

For every source and counterpart in experiment 41, replace each SAE
input block in turn by its average for that complex. Also try replacing
both single-residue blocks at once. Recompute all 896 scores and the
top 32 to allow competition to change. Compare activation maps with
normalized squared error (squared change over original centered sum of
squares). Zero means unchanged. One equals the error of predicting the
original mean everywhere. If one side (both singles together or the pair
block) gives at least twice the other's error and at least 0.50, flag it
as more disruptive. Require that flag on the selected complex and at least
two of the other three for a consistent pattern. Otherwise report mixed or
inconclusive. Input removal may give unrealistic combinations. Treat this
as a diagnostic of the encoder, separate from score replay and from what
a feature represents biologically.
