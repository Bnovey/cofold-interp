# What was missing from the single-label test?

Experiment 41 is exploratory. Use exactly the 16 local selections from
[experiment 39](CONFIDENCE_MATCHING.md) without a useful label and their
already chosen counterparts. Count selections by complex and separately
identify repeated feature IDs within each fit. Use only the four development
captures and two frozen ordinary SAEs. Leave the reserved cases, contact
output and experimental structures alone.

## Can annotations predict the map on a different complex?

Use all ordered pairs including self. Fit simple additive tables of mean
effects for these groups of labels, with no ipTM or activation inputs at
prediction time.

- Identity of the first and second amino acids separately and together.
- Signed offset along a chain as in experiment 39, with across-chain pairs
  separate. Include first five, interior or last five at either end.
- Distance in the saved prediction between representative atoms, in
  5 Å bins through 40 Å with self separate. Also include how central each
  endpoint is in its own chain, by quintile of mean distance to that chain.
- Fit all three groups together as the primary model. Also leave one group
  out at a time. As a sensitivity check add one indicator per ordered amino
  acid combination to see whether specific combinations help.

Use one-hot ridge regression with an unpenalized intercept, penalty 100
in summed squared error units and negative predictions clipped to zero.
Fit on three complexes and score on the fourth. Keep negative R² scores.
Use the same rule for every feature. Report all four rotations for the
original feature, including complexes on which it was not a local pick.

A transferable description needs R² of at least 0.25 on the selected
complex and at least two of the three other rotations. Require it also
to beat the median of 99 scrambled maps by 0.10 on the selected case.
Scramble the predicted map by applying one random permutation of positions
to both axes and both chain copies, preserving chain blocks, self and
the distribution of predictions. Seed the generator with 41. These are
descriptive checks, not p-values. Inspect which groups matter by removing
each and reporting the drop in excluded R². Require a drop of at least
0.10 to highlight a group. Score the original counterpart separately.
A shared explanation requires experiment 39's repeat criterion plus both
passing here with a common highlighted group.

## What can we still say about a map that fails?

Report Pearson correlation separately. A correlation of at least 0.5 with
poor R² can suggest where a feature lights up without predicting its
strength. Decompose each observed map into row averages, column averages
and the remaining pair-specific variation. This is a description of the
same map, not a prediction. For context, break down activation by chain,
sequence gap, distance and amino acid. Do not promote a striking
within-case example to a transferable explanation.
