# Does edit size explain the opposite signs?

Exploratory extension to the swap study after seeing its results. Use
all eight distinct repeated local pairs with opposite full reset signs.
For each pair use the smaller of the two original pair-space L2 norms
as the common size. Cross the two reset maps and the two decoder vectors
to make four edits at this size. Reuse equal-size replays. Also compute
the local gradient projection at the original input for each of the four
edits. The latter describes the initial direction only.

For each size check whether both maps give each decoder its original
sign, whether both decoders instead follow each map's original sign, or
neither. Count as unresolved if any absolute change or full-size linear
estimate is at most 0.00001. Report by complex. This check is conditional
on the original opposite signs and cannot estimate their prevalence.
