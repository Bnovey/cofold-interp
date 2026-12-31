# Why can matching maps move confidence in opposite directions?

Exploratory follow-up 40, specified after seeing [experiment 39](CONFIDENCE_MATCHING_PROTOCOL.md)
and its full resets, before the swaps. Keep the same development inputs.
Use every distinct repeated pair selected by at least one local pick.
Count reverse selections once per complex. Do not use signs to select pairs.

For each feature the full reset is a map of reference minus activation,
multiplied by a learned vector (the decoder in native pair units). Replay
both originals and require agreement within 0.0000001 ipTM. Then take
each feature as the recipient and replace only its map with the partner's
reference-minus-activation map, scaled to the recipient's original L2 norm.
Keep the recipient vector and structure fixed. Report cosine similarity of
the two original maps and of the two vectors, the scale, and the new signed
ipTM shift. A zero norm means unavailable. On pairs with opposite original
effects, count whether both swapped signs follow their recipient, both
follow their donor, or the result is mixed. Retain the 0.00001 unresolved
threshold. The recipient keeps both its vector and its own edit size.

For local picks meeting the simple description rule in experiment 39,
replace activation by the corresponding category means fitted on the other
three complexes. Use the recipient reference and decoder. Leave this
approximation unscaled and compare with a control using the same predictions
shifted halfway around each chain on both axes (floor of half the length).
This preserves the distribution and edit size. Report absolute errors
relative to the full reset. Count ties within 0.00001. Also report activation
frequency and strength inside and outside the preferred category on each
evaluated map. This follow-up tests synthetic internal edits on the same
four examples. It cannot establish a unique mechanism or a biological effect.
