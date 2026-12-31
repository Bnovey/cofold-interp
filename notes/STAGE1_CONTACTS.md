# Stage 1 · Contact attribution

**Exploratory results · 2026-12-31 UTC.** The trained dictionaries
reduced absolute contact attribution error compared with PCA on the
same three dimers as in the confidence pilot. On 5Z28, PCA did better
on both outputs. Untrained dictionaries also showed substantial overlap
between the features ranked highest for contact and confidence.
The overlap alone cannot establish that Protenix learned a shared
mechanism.

## Attribution and accuracy answer different questions

Across 29,334 cross-chain pairs, contributions from the two directions
reproduced each contact probability change within 3e−13 on both grids.
The maximum difference from Protenix's FP32 contact probabilities was
6.5e−6 or less. All four trained dictionaries beat both untrained
controls on absolute error in each dimer. The error term still accounted
for 58–68% of absolute attribution before cancellation in ordinary fits.

The first numeric column shows reductions in absolute attribution error
versus PCA for ordinary seeds 0 and 1. Negative values favor PCA. The
other columns check predicted contacts and coordinates against the
experimental structures. AP means average precision. The reference
fraction is how common contacts are among resolved pairs.

| Dimer | Reduction vs PCA | Observed contacts / resolved pairs | Reference fraction | Contact AP | DockQ |
|---|---:|---:|---:|---:|---:|
| 4DJG | +18.4% / +17.8% | 59 / 2,303 | 2.56% | 0.928 | 0.807 |
| 1UDV | +7.1% / +6.3% | 52 / 7,568 | 0.69% | 0.012 | 0.030 |
| 4RZK | +13.8% / +10.7% | 32 / 7,569 | 0.42% | 0.982 | 0.937 |
| 5Z28 | −6.8% / −9.1% | 77 / 9,408 | 0.82% | 0.026 | 0.015 |

1UDV is a useful counterexample. Its trained dictionaries beat PCA when
explaining both outputs, yet Protenix's predicted interface agreed
poorly with the deposited structure. The explanation concerns what the
model computed. Agreement with the experiment is a separate measurement.
The [full report](../results/stage1/contact_ig.json) includes both chain
assignments, which gave similar scores in every case.

## How much do the two top-five lists overlap?

Each cell shows seeds 0 and 1. All cross-chain pairs qualified. The
columns give the mean fraction shared between lists for the same pair
and the expectation if we randomly reassign ipTM lists between pairs.
The last column measures agreement in direction among shared features
of the trained models.

| Dimer | Trained | Shuffled | Untrained | Untrained shuffled | Same sign |
|---|---:|---:|---:|---:|---:|
| 4DJG | 29.0% / 36.3% | 5.6% / 12.7% | 18.2% / 21.7% | 2.7% / 6.6% | 25.4% / 19.6% |
| 1UDV | 20.8% / 25.1% | 5.3% / 6.1% | 17.5% / 14.8% | 3.0% / 3.3% | 30.3% / 48.8% |
| 4RZK | 24.6% / 28.5% | 8.3% / 10.3% | 15.8% / 16.6% | 2.8% / 3.8% | 19.2% / 21.7% |
| 5Z28 | 17.3% / 23.6% | 4.2% / 7.2% | 17.2% / 11.6% | 3.0% / 1.8% | 27.5% / 60.0% |

In seven of eight paired comparisons, the trained dictionary showed a
larger excess over its shuffled expectation than the untrained dictionary.
5Z28 seed 0 was the exception. Seeds reuse the same dimers. These are
four development examples, not eight independent replications. Most pairs
are distant. For those pairs, suppressing a contact can agree with
greater confidence in the structure, so opposite signs need care.

## Protocol recorded before contact scoring

Use the four validation captures in panel order. Freeze the models, scales,
seeds and baseline convention from the [confidence pilot](STAGE1_FEATURE_IG.md).
The confidence comparison was mixed. Treat overlap as exploratory and keep
the four final test entries out of development.

### What drives a predicted contact?

For each cross-chain pair, sum the distogram probabilities in bins with
centers below 8 Å. Count A–B once. The pinned head adds the logits for
the two directed inputs. A pair's probability is independent of all
other pairs at this boundary, so differentiating the sum over the A–B
block gives each pair's gradient on its own two inputs. Verify symmetry
and agreement with the native head and its probability function on the
cached activations. Use an absolute tolerance of 1e−5.

Integrate on the straight activation path in double precision with
32 and 64 Gauss–Legendre nodes. Check that both directed contributions
sum to the individual probability change within 1e−6 for every pair.
Keep feature and residual maps below 5% relative L1 drift and check
the attribution sums against the native integrals. As in the confidence
pilot, compare total absolute channel error against PCA and both
untrained controls for both seeds and grids. This is a separate output.
Do not apply the ipTM signed threshold to a sum of contact probabilities.

### Do the same features appear in both explanations?

For each physical cross-chain pair and checkpoint, sum the two directed
credits per feature. Rank within each output by absolute credit. Compare
the top five nonzero features, excluding pairs with fewer than five
in either ranking. Report the number eligible, the mean fraction shared,
and sign agreement among shared features. For context calculate the
expected overlap after randomly reassigning ipTM lists to pairs within
the same dimer, using the exact feature frequencies. Use the refined
grids for this exploratory comparison. The two outputs share an encoder
and endpoint feature changes. Overlap alone cannot establish common
mechanisms. Count dimers separately.

### External structural check

Use the deposited A and B chains after verifying identity assembly
transforms. Map residues by sequence and numbering. Exclude missing
representative atoms. Use Cβ, or Cα for glycine, with a strict 8 Å
cutoff. Score contact probability ranking by average precision against
the fraction of positive pairs. Use the better of both chain assignments
by DockQ on the cached predicted coordinates and show both assignments
to expose sensitivity to homodimer symmetry. Report DockQ separately.
These are public structures that may have been seen in training.
No measurement here establishes experimental binding.

### Additional control after seeing the trained overlap

The top-five lists overlapped more often than after shuffling pairs.
This could follow from using the same sparse activation changes in both
explanations. Repeat the calculation with each untrained dictionary
using that same dictionary for both scores. Compare shared fractions
and their excess over the permutation expectation within each seed.
This is a post hoc diagnostic. Keep the original analysis visible.

## Reproduction

Use the [confidence validation environment](STAGE1_FEATURE_IG.md#four-case-confidence-validation)
with its verified maps and gradients. The [runner](../scripts/35_validation_contacts.py)
builds temporary structures from the saved coordinates. DockQ uses a
separate environment. The [contact calculation](../src/igv/contact_ig.py)
uses the analytic softmax derivative. A [test](../tests/test_contact_ig.py)
checks it against independent autograd calls on individual synthetic pairs.

```sh
uv venv --python results/step5/env/bin/python results/stage1/dockq-env
uv pip install --python results/stage1/dockq-env/bin/python DockQ==2.1.3
results/step5/run scripts/35_validation_contacts.py
results/step5/run -m pytest -q tests/test_contact_ig.py
```
