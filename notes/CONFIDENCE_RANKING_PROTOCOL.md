# How we will test feature selection

Freeze this comparison before new resets. This is a development study.
Use only 4DJG, 1UDV, 4RZK and 5Z28 and the two frozen ordinary SAE fits
(896 features, 32 active slots, training seeds 0 and 1). The earlier
IG and activation results are already known. Keep the final test set
and contacts out of this experiment.

1. For every feature, estimate the change in ipTM from a full reset by
   taking the dot product of the gradient at the original prediction
   with that feature's change to the pair representation. Sum across
   all sites before ranking by absolute value. Keep the top three.
   Break ties by lower feature index.
2. Retain the original top three by absolute signed integrated gradients
   (IG) and by activation norm from the [previous comparison](STAGE1_CONFIDENCE_CHECKS.md).
   Preserve overlaps. For each local pick, draw a fresh control uniformly
   from the five closest unused active features by reset norm, excluding
   the local top three. Use Python Random with seed 137 plus the base-36
   dimer ID and training seed. Scale each control to match its local
   pick's pair-space L2 norm. Report the scales and pairwise list overlaps.
3. Save all selections before replay. Start every intervention from the
   original prediction, replacing just one feature's decoded pair
   contribution with its reference contribution. Keep coordinates, other
   features and reconstruction error fixed. The controls use scaled changes.
4. For each dimer and seed, compare mean absolute measured ipTM change
   across the three picks. Larger means more influence. Report the eight
   paired comparisons and average the two seeds within each dimer before
   comparing across dimers. Count ties separately. Also report the overall
   mean with equal weight per dimer. As a secondary check, count correct
   signs for the local picks using the previous 0.00001 unresolved threshold.

Four dimers are four examples, regardless of the number of interventions.
This cannot establish statistical significance, feature meaning, changes
in structure or real binding. No claim that these are the globally best
three features follows from testing only selected candidates.
