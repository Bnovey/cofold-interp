# Stage 1 · Sparse autoencoder pilot

The [follow-up on inactive features](STAGE1_USAGE.md) compares two changes
to the crosscoder and tests how sample size affects feature use.

## Scope and fixed choices

The [Stage 0 dimer result](STAGE0_DIMERS.md) clears the residual branch of
Gate 0. This pilot tests whether the training and evaluation code works on
cached Protenix base v1 activations. Using those same five captures lets us
start locally without a new model run. It is an extra check before the
planned mini prototype and larger corpus. Two training complexes cannot
establish dictionary quality or interpretability.

Fit only on 1G6U and 1UTG. Evaluate the frozen dictionaries separately on
2ZTA, 1AFO and 1ROP. Never use their rows for normalization, PCA, picking a
checkpoint or choosing hyperparameters. The test cases are already known
from Stage 0. Use fresh held-out families for the larger study.

- Train a TopK SAE on every single vector (384 channels, 3,072 features)
  and a joint TopK crosscoder on ordered pairs (384 + 384 + 128 channels,
  3,584 features). Keep at most 16 positive features per row in both.
- For ordered pairs exclude the diagonal. Keep every representative-atom
  distance below 15 Å and independently sample 5% of the rest, with a
  reproducible seed per complex. Include both within- and cross-chain pairs.
  Use the same sampling rule on test complexes. These rows measure
  reconstruction only. A future IG analysis must cover the full pair array.
- Subtract each training channel mean. Use one scale per stream so each
  contributes equally in expected squared norm and the average normalized
  channel has unit mean square. Treat the two single positions separately.
  Minimize mean squared error with Adam at 0.001, seed 0, normalized decoder
  rows, 100 epochs of 64 for singles and 16 epochs of 256 for pairs.
- Report per-complex R² relative to that complex's channel means, both in
  normalized space overall and separately by stream. Compare with rank-16
  PCA fit on the same normalized training rows. The rank matches the maximum
  active count, though the SAE has many more parameters. Count features
  with zero positive activations over all training rows after fitting.
  Also report mean active count and unused fraction per test complex.

Gate 1 requires held-out R² ≥ 0.85, dead fraction < 10% and IG residual
fraction < 0.25. This pilot measures reconstruction and feature use only.
Neither reconstruction nor the Stage 0 subspace residual measures the SAE's
IG residual. Do not interpret individual features from this run.

## Pilot results

**Gate 1 is blocked by inactive features.** Only 220 of 3,072 single
features and 1,309 of 3,584 joint features fired at least once when the
frozen dictionaries encoded the training set. Both models used 16 features
per row. The same small subset can serve many different rows.

| Dictionary | Training rows | Training R² | Unused before training | Unused after training |
|---|---:|---:|---:|---:|
| Single | 236 | 0.996 | 90.8% | 92.8% |
| Joint | 10,279 | 0.963 | 16.4% | 63.5% |

The initialization comparison was added after the first run revealed high
unused fractions. It uses the original random weights with the same
training normalization. Repeating the fit with the same seed after the
full Stage 0 verification reproduced both checkpoint hashes and every
original metric exactly. The single dictionary already had little coverage
at initialization. In the joint dictionary the unused fraction grew by
47.1 percentage points during training. The two training dimers give
limited diversity, and the pair rows share many of the same residues.
This comparison alone cannot distinguish the effects of corpus size,
architecture and optimization.

| Held-out dimer | Single R² | PCA on singles | Joint R² | PCA on joint inputs | Joint z R² | PCA z R² |
|---|---:|---:|---:|---:|---:|---:|
| 2ZTA | 0.989 | 0.987 | 0.922 | 0.784 | 0.851 | 0.661 |
| 1AFO | 0.982 | 0.979 | 0.888 | 0.706 | 0.820 | 0.633 |
| 1ROP | 0.986 | 0.982 | 0.891 | 0.711 | 0.798 | 0.620 |

Rank-16 PCA already reconstructs singles well. The joint model shows a
larger improvement over PCA. Its overall R² hides weaker reconstruction
of the pair channels. The last two columns measure just those channels
from each joint reconstruction. They matter because only the decoded
`z` channels can change fixed-coordinate ipTM and gPDE. Two of the three
are below 0.85 on that stream. This is an additional diagnostic.

Before investing in feature IG, reserve new validation and test families,
then compare feature use at initialization and after training on a broader
development sample. Use development data to choose width and sparsity.
Track pair-stream R² separately. Keep these five cases for regression checks.

## Reproduction

From the repository root with the [verified dimer captures](STAGE0_DIMERS.md#reproduction)
and the local CPU environment, run

```sh
results/step5/run scripts/23_sae_pilot.py
results/step5/run -m pytest -q tests/test_sae.py
```

For a fresh checkout, use the Python environment from the dimer check
or a separate environment with CPU PyTorch 2.7.1, NumPy 2.4.1 and SciPy
1.18.1 and invoke the [runner](../scripts/23_sae_pilot.py) with Python.
The runner checks the report digest against the verification sidecar,
recomputes the primary decision and checks capture hashes and settings.
The pair sampler uses the PDB identifier interpreted in base 36 as its seed.

The [report](../results/stage1/pilot.json) records metrics and checkpoint
hashes. Its [sidecar](../results/stage1/pilot.json.prov.json) identifies
the inputs. The local `single.pt` and `joint.pt` files under `results/stage1/`
contain the state, sparsity and PCA basis. The [decoder](../src/igv/sae.py)
uses normalized directions. Multiply each column by its saved scale to
recover the native decoder directions.
