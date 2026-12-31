# Why are some maps quiet around lysine?

Exploratory check 43, prompted by low average activations on 1UDV and
4RZK in experiment 41. Use the same four development cases. Focus on
the two feature pairs with a shared identity result, 0/178 with 1/59
and 0/761 with 1/351. Do not use ipTM, change the sequence or refit SAEs.

For non-self ordered pairs compare those with lysine at either end
with those without lysine. Report support, mean activation, active
fraction, raw encoder score, and threshold to enter the top 32 (32nd
highest other score with a floor at zero). Also separate first-only
and second-only. Calculate the drop in mean score minus threshold.
It is the sum of the drop in the feature's own mean score and the
increase in mean threshold. Report both signed parts.

For context compare all 20 amino acids the same way, reporting lysine's
rank by lowest mean activation among present types. Show results by
complex and keep any absent groups missing. These are associations
among the existing pairs. A lower score in this subset does not tell
us what changing a residue would do. Reporting the other two cases
checks consistency within this small development set only.
