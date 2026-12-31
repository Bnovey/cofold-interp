# Stage 0 · Protenix confidence head and IG validation

**Current decision, 2026-12-31 UTC.** [Gate A passed](#four-case-validation-results).
All eight new checks and 12 unchanged controls passed. The [Step 5 CPU check](#step-5-local-subspace-check)
and [primary dimer experiment](STAGE0_DIMERS.md) passed. All three secondary
gPDE checks passed. The [Stage 1 reconstruction pilot](STAGE1_SAE.md)
identified low feature use as the next obstacle.
The [introductory guide](../docs/PROTENIX.md) explains the model, the
scores and the distinction between completeness and stable attributions.

## Initial architecture audit

2026-12-27 · igv `6aacd73` · [Protenix v1.1.0](https://github.com/bytedance/Protenix/tree/d3b4db6a121dd4584edd85e93744239325a2b72e)
(`d3b4db6a121dd4584edd85e93744239325a2b72e`)

**The original Gate A would reject a working implementation.** With the input
embedding and predicted coordinates fixed, ipTM and gPDE have no computational
path from the final trunk single representation `s`. A missing gradient here
cannot count as evidence that the network learned to ignore sequence chemistry.
This note records the amendment to [Stage 0](PIVOT_SAE_IG_PLAN.md#6-staged-execution-plan--pre-registered-gates)
before any trained-model run. Later sections cover the CPU checks, CUDA gate,
[1VFB diagnostic](#1vfb-completeness-diagnostic) and
[adaptive amendment](#adaptive-gate-a).

## What the CPU check established

Run `bash scripts/check_protenix_head.sh` from the repository root with Git,
uv and network access. It checks the upstream commit, installs only the CPU test
dependencies in a temporary environment and removes that environment on exit.
The ordinary suite skips this [opt-in test](../tests/test_protenix_head.py).

The test passed with Python 3.12 and PyTorch 2.7.1. It uses the upstream
four-block head and distogram module with frozen synthetic weights, four tokens,
eight atoms and two coordinate samples. Fresh modules zero-initialize several
projections, so the test randomizes the readouts and one attention output to
exercise the paths. It uses no trained parameters or biological samples.

* With the [default configuration](https://github.com/bytedance/Protenix/blob/v1.1.0/configs/configs_base.py#L280-L293),
  [the head detaches all three embeddings](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/modules/confidence.py#L178-L183).
  Setting `stop_gradient=False` preserved all four outputs exactly.
* Replacing `s` with `-s` changed pLDDT logits. PAE and PDE logits remained
  bitwise identical. This distinguishes forward independence from a blocked backward pass.
* With detachment disabled, the following are actual CPU autograd results.
  The reductions use synthetic chain IDs and average over samples.

| Readout | Gradient through final `s` | Gradient through final `z` |
| --- | --- | --- |
| ipTM, gPDE, mean PAE, mean PDE | Unused (`None`) | Finite, nonzero FP32 |
| Mean pLDDT | Finite, nonzero FP32 | Finite, nonzero FP32 |

[PairformerBlock](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/modules/pairformer.py#L132-L224)
updates pairs using only pairs, then uses pairs to update singles. Repeating
the block preserves that direction. The [readouts](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/modules/confidence.py#L306-L348)
take PAE and symmetric PDE from pairs, and pLDDT and resolved logits from
singles. The separate `s_inputs` projection **does** feed the pair stream.
Recomputing coordinates would also change the question.

**Adopted Gate A amendment.** Check forward agreement first. For pair scores
with fixed masks and coordinates, require a finite nonzero FP32 gradient on
`z` and explicitly check that `s` is unused. Use pLDDT as a positive control
for both streams. A missing expected gradient should fail. Keep the original
<5% completeness criterion and report a degenerate score span separately.
This initial CPU check establishes graph connectivity only. The trained
checkpoint check below separately measures replay and completeness.

## Upstream contract

For one unbatched example, let T denote tokens, A atoms and K diffusion
samples. Leading batch axes are omitted. The [trunk](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/protenix.py#L170-L304)
returns the first three tensors. [Inference](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/protenix.py#L521-L598)
adds coordinates separately.

| Argument or output | Shape |
| --- | --- |
| `s_inputs` | T × 449 |
| `s_trunk` | T × 384 |
| `z_trunk` | T × T × 128 |
| `x_pred_coords` | K × A × 3 |
| pLDDT, PAE, PDE, resolved logits in return order | K × A × 50, K × T × T × 64, K × T × T × 64, K × A × 2 |

* The [head](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/modules/confidence.py#L134-L237)
  also reads `distogram_rep_atom_mask`, `atom_to_token_idx` and
  `atom_to_tokatom_idx`, each of length A. Inference passes `pair_mask=None`.
  Preserve the sample axis even for K = 1.
* [Native ipTM](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/sample_confidence.py#L680-L720)
  uses PAE probabilities, frame validity and chain IDs. [Native gPDE](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/sample_confidence.py#L92-L126)
  weights PDE by contact probabilities from a **separate distogram head on z**.
  Freezing these probabilities changes the derivative. A gPDE gradient alone
  could therefore mask a detached confidence head. Test PDE independently.
  `complex_pde`, `pae_interface` and `plddt_interface` are not named global
  Protenix summaries. Define their reductions, units and masks before comparison.
* FP32 is conditional. The [runner](https://github.com/bytedance/Protenix/blob/v1.1.0/runner/inference.py#L385-L407)
  disables head autocast through T = 2560 and permits it above that threshold.
  The [wrapper](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/utils/torch_utils.py#L199-L224)
  casts direct floating tensor arguments to FP32 when disabling autocast.
  Distances and final projections use explicit FP32 regions. BF16 trunk
  autocast alone does not specify every cached tensor's dtype.
* The [prediction wrapper](https://github.com/bytedance/Protenix/blob/v1.1.0/runner/inference.py#L203-L236)
  runs under no-grad. The CPU test calls the frozen head directly with
  ordinary Torch kernels and out-of-place operations. For future reproducibility,
  record seed, sample index, actual dtypes, MSA inputs, chain order, checkpoint
  and [Monte Carlo dropout](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/model/protenix.py#L388-L435).
  Evaluation mode alone does not control that random choice.

## Version and release checks

There is no literal `v1` tag. The last 1.x source tag inspected was `v1.1.0`.
The [upstream README](https://github.com/bytedance/Protenix/blob/v1.1.0/README.md#license)
covers code and model parameters under Apache 2.0. Source and checkpoint
versions differ. All four [upstream URLs](https://github.com/bytedance/Protenix/blob/v1.1.0/protenix/web_service/dependency_url.py#L15-L24)
returned HTTP 200 to HEAD requests. Sizes are server-reported bytes. Only
the base v1.0.0 checkpoint was subsequently downloaded and tested.

| Checkpoint | Bytes |
| --- | ---: |
| [protenix_base_default_v1.0.0](https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix_base_default_v1.0.0.pt) | 1,475,950,125 |
| [protenix_base_default_v0.5.0](https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix_base_default_v0.5.0.pt) | 1,474,265,486 |
| [protenix_mini_default_v0.5.0](https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix_mini_default_v0.5.0.pt) | 537,049,294 |
| [protenix_mini_esm_v0.5.0](https://protenix.tos-cn-beijing.volces.com/checkpoint/protenix_mini_esm_v0.5.0.pt) | 541,640,990 |

[Mini ESM](https://github.com/bytedance/Protenix/blob/v1.1.0/configs/configs_model_type.py#L209-L241)
defaults to `use_msa=False` and enables ESM2-3B. Compared with base, it also
changes model size, recycling and diffusion settings. A base versus mini ESM
difference alone cannot isolate an MSA effect.

* [Jedryszek et al., v2](https://arxiv.org/abs/2608.11475v2) released
  [analysis code](https://github.com/EvolvereLabs/Boltz-interp) and
  [three public Boltz-1 SAE repositories](https://huggingface.co/collections/evolve-away/boltz-saes)
  covering two trunk recycles and diffusion. Checkpoint files are listed.
* [Migliorini et al., PairSAE v1](https://arxiv.org/abs/2606.27440v1)
  links no implementation or weights in the PDF. Searches by project name
  on GitHub and Hugging Face and a check of the [first author's public repositories](https://github.com/giosueio?tab=repositories)
  found no matching release as of this audit. Public availability remains unconfirmed.

## Step 2 adapter

The [adapter](../src/igv/protenix_score.py) takes a dedicated loaded FP32
model with one model seed and an unbatched, pre-featurized dictionary on
the same device. It freezes the model, selects Torch triangle kernels,
disables Monte Carlo dropout and captures the inputs to the native
confidence call. It retains one coordinate sample with shape `[1,A,3]`.
The replay call carries its own metadata so captures from different complexes
can be used in any order. Replay temporarily changes the head's detach flag.
Use a dedicated model per concurrent worker.

`forward_trunk` requires the dataset, ordered chain-to-sequence mapping,
MSA mode and a checkpoint identifier unique to the weights. Supply a content
digest for the identifier when caching. Setting `cache_dir` enables atomic
tensor writes with provenance sidecars. The model configuration, feature
contents, device, Torch version, seed and zero-based sample index also
participate in the key. Replay holds the earlier embedding and coordinates
fixed. See [Step 2 in the plan](PIVOT_SAE_IG_PLAN.md#6-staged-execution-plan--pre-registered-gates)
for the three project-specific reductions. Their names do not imply numerical
equivalence with Boltz.

The [isolated CPU check](../scripts/check_protenix_head.sh) runs both the
mock capture tests and a comparison of scalar values and gradients against
the upstream head on synthetic data. ipTM and gPDE use the native summaries
as references. The remaining reductions use upstream bin expectations and
the masks defined in the plan. The test does not load a trained trunk.

The [Dockerfile](../docker/Dockerfile.protenix) targets Linux x86-64 with
CUDA 12.6 PyTorch and a separate `/cache/protenix` volume. The image includes
the model and adapter tests for prepared features. Checkpoints, raw input
preparation and the upstream training stack are outside this image. The
Dockerfile parsed and the Python dependencies resolved in a Linux-targeted
dry run. The [GPU run](#gate-a-results-on-gcp) verified the image build and measured
CUDA memory. Repeated-run GPU determinism remains untested.

## Trained checkpoint and Gate A

The [runner](../scripts/protenix_gate_a.py) strictly loaded all 4,174 state
entries from the published base v1.0.0 checkpoint in the isolated CPU
environment. Its multipart ETag matched the download. The runner checks
SHA-256 `2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04`
before loading. The base configuration uses 10 cycles, 200 diffusion steps,
one sample and FP32 Torch kernels. The synthetic check uses one cycle and
four diffusion steps on eight dummy tokens. Neither synthetic test counts
toward the two real cases.

The [numerical check](../src/igv/protenix_gate.py) compares replay against
native summaries and per-sample outputs with absolute and relative tolerances
of `1e-5`. It checks the gradient contract above. The plan left the baseline
unspecified, so this implementation broadcasts the channel means over tokens
for `s` and over both token axes for `z`. Gauss–Legendre quadrature integrates
the directional derivative along the joint straight path. The relative error
is the absolute difference between summed signed IG and the endpoint score
change, divided by the magnitude of that change. Empty masks and spans below
`1e-6` in score units are inconclusive. Both 5 and 32 nodes must give less
than 5% error. A 64-node diagnostic cannot override a failure.

**CPU smoke result, seed 0 — failed completeness.** The three available
scores matched native inference exactly and had the expected gradients.
Five nodes gave 7.34% relative error for gPDE. The 32-node result was within
tolerance. The predicted dummy coordinates had no eligible interface.
A separate [test](../tests/test_protenix_gate.py) substitutes the fixture's
fixed `ref_pos` for diffusion output to exercise both interface reductions.
Both agreed with native output within tolerance and had the expected gradients.

| Geometry | Score | Error at 5 | Error at 32 | Error at 64 |
|---|---|---:|---:|---:|
| Synthetic prediction | ipTM | 3.676% | 0.0608% | 0.0867% |
| Synthetic prediction | gPDE | 7.342% | 0.000015% | 0.000252% |
| Synthetic prediction | Complex PDE | 1.227% | 0.000019% | 0.000023% |
| Synthetic prediction | Interface PAE and pLDDT | Inconclusive | — | — |
| Fixed control | Interface PAE | 1.513% | <0.000001% | 0.000007% |
| Fixed control | Interface pLDDT | 0.218% | 0.000380% | 0.000329% |

### Reproduction

From the repository root, `python scripts/protenix_gate_a.py --dry-run`
prints the protocol without importing Protenix. With `CHECKPOINT` set to
the local base checkpoint path, the first command below runs the isolated
tests including the fixed control. The second also runs full inference on
the synthetic fixture and is expected to exit 1 for the recorded seed.

```sh
IGV_PROTENIX_CHECKPOINT="$CHECKPOINT" bash scripts/check_protenix_head.sh
bash scripts/check_protenix_head.sh --synthetic --checkpoint "$CHECKPOINT"
```

For each real case, the runner expects a prepared `.pt` mapping readable
by `torch.load(weights_only=True)`. Include `input_feature_dict` with
unbatched upstream tensors, `dataset`, ordered `chains` mapping chain IDs
to sequences, and `msa_mode`. Featurization is external. In the isolated
environment, use the following command with mounted inputs and output.

```sh
python scripts/protenix_gate_a.py --device cuda --checkpoint "$CHECKPOINT" \
  --features "$BUNDLE" --output "$REPORT"
```

Each JSON report has a provenance sidecar, score diagnostics, seconds per
quadrature pass and peak allocated CUDA bytes (null on CPU). A completed
case exits 0 for pass, 1 for failure or 2 for inconclusive. The runner
does not combine cases. See the [two-case decision](#gate-a-results-on-gcp).

## Local preparation for GCP

The two fixtures are **1VFB** (chains A, B and C, 352 tokens) and one
published **Adaptyv EGFR round 2** case (chains A and B, 709 tokens). The
EGFR fixture is the alphabetically first measured positive among author-labeled
de novo entries, `begonia.sp.13.EGFR_l88_s11832_mpnn1_model2`. Selection
uses no model scores. It is a numerical test case and makes no claim about
predictive accuracy. See [the competition attribution and license](BINDER_BASELINES.md).

[Local preparation](../scripts/prepare_protenix_gate.py) reads the cached
structures for chain sequences only. It uses the pinned Protenix loader in
single-sequence mode with no external MSA or template retrieval. The model
receives the upstream placeholder features. The 20 standard residue
definitions come from Biotite 1.4.0's bundled CCD. The pinned upstream
cache builder prepares their reference molecules in memory. These inputs
have their own provenance and need not match the full upstream CCD cache.

The CPU check verifies chain lengths, representative atom counts, finite
449-channel embeddings with the trained input layer and exact tensor
round trips through `torch.load(weights_only=True)`. The GPU run computes
the trunk and predicted coordinates. Each feature sidecar
records source, component dictionary, checkpoint, script and tensor hashes.
The two input files and the verified checkpoint are cached under
`data/protenix/`, outside Git.

Rebuild from the existing raw data and base checkpoint with
`bash scripts/check_protenix_head.sh --prepare`. It uses an isolated
temporary Python environment. To regenerate just the transfer archive,
run `python3 scripts/cloud/protenix_gcp.py`. This default path is local
and needs neither Docker nor CUDA. It includes the current worktree's
selected runtime files, tests, features, provenance and a checksum manifest.
The checkpoint travels separately to avoid a second large copy.

### GCP launch procedure

[The launcher](../scripts/cloud/protenix_gcp.py) targets project
`agrosbio`, VM `igv-gpu` in **`us-central1-c`**. The older zone in the
historical handoff is stale. The launcher checks that the GCE key can sign
through the SSH agent and that the A100 VM is stopped before starting it.
An empty agent on macOS can be unlocked interactively with
`ssh-add --apple-use-keychain ~/.ssh/google_compute_engine`.

Only invoke the following command when a paid run and loss of ephemeral
Local SSD contents at shutdown have been authorized. The run directory
and reports use the persistent home directory.

```sh
python3 scripts/cloud/protenix_gcp.py --run --discard-local-ssd
```

The [host script](../scripts/cloud/protenix_remote.sh) verifies hashes,
builds the isolated Docker image, checks CUDA, runs the tests and records
both cases even if a numerical check fails. It mounts input files read-only.
The launcher copies the reports and log into a fresh `results/igv-gate-*/`
directory and checks both sidecars. A failure takes precedence over an
inconclusive result. Both cases must pass. Missing reports are errors.
The remote command has a 60-minute timeout. The launcher attempts shutdown
in a finally block after a successful start. A lost connection, killed local
process or failed stop can leave the VM running. Confirm the instance
status after an interrupted run. The timeout alone does not stop billing.

## Gate A results on GCP

**Failed on both cases, 2026-12-28.** The frozen inference scores and
replay agreed for all ten comparisons. The largest absolute difference was
7.63 × 10⁻⁶. All expected endpoint gradients were finite, nonzero FP32.
The four pair readouts had no gradient through `s`, as specified.
All masks and score spans were usable. Only EGFR complex PDE and EGFR
interface pLDDT passed the required completeness checks at both 5 and 32
steps. The diagnostic 64-step check does not override either threshold.

The table reports relative completeness error. Δ is the replay endpoint
minus the baseline. Seconds per pass are averaged over 101 quadrature
nodes per score. Peak GiB is the maximum CUDA allocation measured during
quadrature, excluding any earlier peak in trunk inference.

| Case | Score | Δ | 5 | 32 | 64 | s/pass | Peak GiB | Result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1VFB | ipTM | -0.03738 | 120.32% | 141.30% | 101.32% | 0.479 | 7.39 | FAIL |
| 1VFB | gPDE | -1.87166 | 873.15% | 87.95% | 7.23% | 0.481 | 7.45 | FAIL |
| 1VFB | Complex PDE | 1.64865 | 144.91% | 0.24% | 0.02% | 0.479 | 7.39 | FAIL |
| 1VFB | Interface PAE | 0.46821 | 2723.02% | 6.53% | 0.31% | 0.479 | 7.39 | FAIL |
| 1VFB | Interface pLDDT | -4.06345 | 166.22% | 0.26% | <0.01% | 0.482 | 7.39 | FAIL |
| EGFR | ipTM | -0.61350 | 12.24% | 2.97% | 0.10% | 3.043 | 38.93 | FAIL |
| EGFR | gPDE | 1.55960 | 238.77% | 6.61% | 0.03% | 3.057 | 39.18 | FAIL |
| EGFR | Complex PDE | 10.28631 | 2.67% | 0.03% | <0.01% | 3.043 | 38.93 | PASS |
| EGFR | Interface PAE | 20.57938 | 10.25% | 0.38% | 0.05% | 3.043 | 38.93 | FAIL |
| EGFR | Interface pLDDT | -33.02066 | 1.94% | <0.01% | <0.01% | 3.052 | 38.93 | PASS |

**Interpretation.** More nodes helped several scores, but 1VFB ipTM
remained unstable. The endpoint change was −0.037377 and the 64-step
estimate was +0.000492. The 64-step gPDE error also exceeded 5% on 1VFB.
No conclusion about biological signal follows from this numerical failure.
The [follow-up](#1vfb-completeness-diagnostic) tests the gradient and
maximizing-row hypotheses on the 1VFB path.

**Run record.** Protenix v1.1.0, base v1.0.0, FP32, seed 0, 10 cycles,
200 diffusion steps, one predicted sample per case, single-sequence inputs,
and the per-channel mean baseline. The Docker build succeeded on the
original A100 80 GB VM. The container ran 27 tests successfully and skipped
the optional trained control previously checked locally. GCP recorded
21:01:56–21:48:42 UTC from start to stop, including build and transfers.
The VM was confirmed stopped. No temporary VM was created.

The launcher checked the [input manifest](../results/igv-gate-cb82522c2ccd/reports/SHA256SUMS)
and both provenance sidecars. See the [1VFB report](../results/igv-gate-cb82522c2ccd/reports/1vfb.json)
and [EGFR report](../results/igv-gate-cb82522c2ccd/reports/egfr.json).
The manifest describes the files at run time, including private local inputs
and earlier revisions of the code.

## 1VFB completeness diagnostic

**2026-12-29 · Gate A remains failed.** On 1VFB the fixed Gauss–Legendre
rules miss rapid changes in the directional derivative. The largest errors
occur when positive and negative contributions almost cancel. Refining
the same path locally recovers the endpoint differences. This test covers
one case and seed. EGFR was not rerun.

### What was checked

The [diagnostic](../scripts/protenix_completeness.py) reused the original
checkpoint, input bundle, image and inference settings. On a fresh capture
it held the predicted coordinates, masks and input embedding fixed and
moved both trunk tensors from their spatial means (α = 0) to their actual
values (α = 1). The largest absolute endpoint drift from the prior replay
was 0.000046. Every endpoint agreed within the gate tolerances.

At the original five nodes, compare the backward gradient dotted with the
path direction against forward-mode differentiation and centered differences
of the scalar score. For each score, divide the sum of absolute discrepancies
by the sum of absolute backward slopes. Across the five scores this ratio
was at most 0.000131% for forward mode, 0.173% for a finite-difference
half-width of 0.001 and 0.166% for 0.0001. No finite-difference pair changed
ipTM winner. These checks support the gradients at the sampled nodes.
Forward mode used the math attention kernel. The largest absolute change
from any of the 15 previously reported global IG sums was 0.00043.

### Where the fixed rules lose accuracy

- **ipTM takes the maximum across alignment rows.** The sampled score rose
  from 0.6190 to 0.6576, fell to 0.3733 and ended at 0.5816. The sum of
  absolute sampled changes was 0.5312, over 14 times the net change of
  −0.03738. We saw six switches of the maximizing row. Near α = 0.2112 the
  slope changed from −5.64 to −1.67. On the first eight-node pass over
  [0.15, 0.40], the signed residual was −0.08235. Each of the other four
  initial intervals had an absolute ipTM residual below 0.0002.
- **The switches explain most of the high-order ipTM error.** Estimate each
  crossing by interpolating the two competing row scores in its observed
  bracket. Their slope difference estimates the jump in the derivative.
  A jump of size J at t contributes J × (sum of weights right of t − (1 − t))
  to the signed error. Summing the six estimates gives −0.04958 of the
  measured −0.05281 at 32 nodes and +0.03722 of +0.03787 at 64. The latter
  is enough to explain why the 64-node result is near zero. The largest
  contributions at 64 were +0.02813 near 0.2112 and +0.00973 near 0.3199.
  At five nodes this approximation fails (+0.364 vs −0.045), so smooth
  curvature also matters. As a separate control, integrating each row at
  64 nodes then taking the maximum reconstructs a change of −0.03532.
  That control does not give IG of the original maximum.
- **gPDE has a narrow peak.** It rises from 3.358 to a sampled 9.626 near
  α = 0.0382 and ends at 1.486. The first five-point node at α = 0.04691
  already has slope −135.16. Its weighted contribution alone is −16.01,
  compared with a true net change of −1.872. The initial eight-node
  residuals were −0.1052 on [0.01, 0.05] and −0.0507 on [0.15, 0.40].
  Freezing the contact weights at the endpoint reduced the absolute 32-node
  residual from 1.646 to 0.00365. Varying just the contact weights with
  the pair errors frozen still gave 0.894. The changing weights are an
  important source of difficulty. These controls change the score and
  their residuals need not add up.
- **Other scores also reverse direction.** For example, interface PAE
  traversed 13.32 Å in absolute sampled changes for a net 0.468 Å.
  The second five-point node alone contributed +17.27 Å. Complex PDE,
  interface PAE and interface pLDDT all reached below 0.32% error at 64 nodes.

### Convergence on the same path

Relative error is |integrated slope − endpoint change| / |endpoint change|.
All entries below use the new capture. The last column sums the absolute
errors of the final intervals before division, so cancellation between
intervals cannot hide poor local fits.

| Score | 5 nodes | 32 nodes | 64 nodes | Refined | Sum of absolute local errors |
|---|---:|---:|---:|---:|---:|
| ipTM | 120.35% | 141.29% | 101.33% | 0.4272% | 0.7552% |
| gPDE | 873.13% | 87.94% | 7.23% | 0.0098% | 0.0103% |
| Complex PDE | 144.91% | 0.239% | 0.022% | 0.0016% | 0.0019% |
| Interface PAE | 2723.09% | 6.53% | 0.314% | 0.0176% | 0.0195% |
| Interface pLDDT | 166.22% | 0.263% | 0.010% | 0.0160% | 0.0228% |

The [integrator](../src/igv/protenix_path.py) started with eight nodes per
interval and boundaries at 0, 0.01, 0.05, 0.15, 0.40 and 1. It bisected the
interval with the worst absolute residual normalized by the full score
change until each score's summed local error fell below 1%. This took 17
splits. The final estimate uses 22 × 8 = 176 derivative evaluations.
Including superseded intervals and the global rules, the trace has 413
derivative evaluations and 23 value-only samples. The five backward and
finite-difference checks are separate.

**Decision before the amendment.** The adaptive diagnostic uses known subinterval score changes
to select further samples. It establishes numerical convergence on this
path, without establishing attribution stability or validating a cheaper
fixed budget. The original 5- and 32-node criteria still apply. Keep Step 5
on hold. A prospective replacement should specify a maximum cost, check
local errors and separately test convergence of attributions on held-out
cases before adoption.

### Run record and offline verification

The original 80 GB A100 ran from 16:42:22 to 16:49:57 UTC. The command
completed in about 346 seconds. The VM was confirmed stopped after transfer.
See the [report](../results/igv-path-c3151a1711ad/path.json),
[provenance](../results/igv-path-c3151a1711ad/path.json.prov.json) and
[offline audit results](../results/igv-path-c3151a1711ad/audit.json).
The full per-row journal and execution logs stay local.

The [offline audit](../scripts/audit_protenix_completeness.py) verifies
the hashes and recomputes all global and refined integrals from the journal.
The following commands require the original local `path.samples.jsonl`
and `SHA256SUMS` from this diagnostic, in addition to NumPy. For a new
capture, use the matching report and journal produced together by the
[diagnostic runner](../scripts/protenix_completeness.py).

```sh
(cd results/igv-path-c3151a1711ad && shasum -a 256 -c SHA256SUMS)
python3 scripts/audit_protenix_completeness.py \
  results/igv-path-c3151a1711ad/path.json \
  results/igv-gate-cb82522c2ccd/reports/1vfb.json
```

## Adaptive Gate A

**2026-12-29 · Prospective amendment.** See the [CUDA results](#adaptive-gate-a-results). The
December 28 fixed-rule gate remains failed. The diagnostic above measured
directional derivatives. A separate [adaptive implementation](../src/igv/protenix_adaptive.py)
now integrates the signed attribution of every element of each active
stream. The [runner](../scripts/protenix_gate_a.py) selects it with
`--adaptive`. Omitting the flag reproduces the original protocol.

### Decision rule

Freeze the checkpoint, single-sequence input, seed 0, sample, FP32 model,
coordinates, masks, baseline, score definitions and endpoint checks used
on December 28. Use both original cases and **3HFM** (chains H, L, Y in
that order, 558 tokens, 4,296 atoms). The latter was available in the
local benchmark cache and held out of the Protenix integration diagnosis.
It tests numerical generalization only. The three inputs have pinned
tensor digests. Require all 15 score-case combinations to pass. A missing
report, timeout, failure or inconclusive result keeps Step 5 on hold.

1. For each score separately, begin with edges at 0, 0.01, 0.05, 0.15,
   0.40 and 1. Use eight-point Gauss–Legendre integration on each interval.
   Accumulate each signed IG tensor in FP64 from FP32 reverse gradients
   multiplied by the fixed input displacement. For a panel, subtract its
   measured endpoint change from the sum of its attributions to get its
   residual. Endpoint changes guide sampling only. No rescaling is applied.
2. Divide the **sum of absolute panel residuals** by the magnitude of the
   full score change. While this ratio is at least 1%, bisect the panel
   with the largest absolute residual, breaking ties left to right.
   Fail if still outside tolerance after 24 splits. This per-score
   selection can differ from the shared grid in the 1VFB diagnostic.
3. Freeze the accepted grid. Verify once by halving **every** interval
   and evaluating eight fresh nodes on each half. Require both grids to
   have global completeness error below 5% and summed absolute local
   error below 1%. The local criterion is stricter by the triangle
   inequality. Report both for comparison with the original gate.
4. For each expected stream, require
   `sum(abs(IG_primary − IG_refined)) / sum(abs(IG_refined)) < 0.05`.
   Use the full signed tensors before reducing across tokens, pairs or
   channels. A zero reference norm fails this check. Check `z` for all
   scores and `s` separately for interface pLDDT. A failing comparison
   ends that score's test. There is no retry on a different grid.

The cap is 424 primary gradient nodes including discarded panels, plus
464 verification nodes and 57 interior value-only evaluations per score.
Endpoint and baseline checks are additional. The maximum of 888 quadrature
nodes is a ceiling, not an expected cost. The adaptive remote command
has a 120-minute limit for all three cases together, including build and
tests. This is distinct from VM uptime, which includes startup and file
transfers. The old Stage 0 spending estimate predates the amendment.
No new paid run is included in local preparation.

The report records interval boundaries, measured changes, signed residuals,
discarded panels, node counts, per-stream norms, total integration seconds
and peak allocated CUDA bytes. The runner closes a partial JSONL file after
each score and removes it after writing the report and provenance. The
launcher verifies the settings and recomputes the error and stability
checks for passing reports. Only scalar summaries leave the GPU.

### Reproduction and local checks

The first command prepares only 3HFM if needed. It leaves the original
bundles unchanged. The last command verifies and packages the three cases
locally into `data/protenix/gate_a_adaptive.tar.gz`. It needs neither
Docker nor CUDA.

```sh
bash scripts/check_protenix_head.sh --prepare --holdout
python3 scripts/protenix_gate_a.py --adaptive --dry-run
python3 scripts/cloud/protenix_gcp.py --adaptive
```

A future authorized GCP launch must include `--adaptive` in addition to
the two paid launch flags documented above. It uses the existing stopped
A100 and the same shutdown procedure.

The [analytic tests](../tests/test_protenix_adaptive.py) cover a switching
maximum, correct signed totals hiding unstable elementwise attributions,
and a broken gradient whose errors cancel globally. The latter exhausts
the budget and fails. The [trained synthetic CPU smoke test](../results/protenix_smoke_adaptive.json)
passed ipTM, gPDE and complex PDE with 120 quadrature nodes per score.
Global errors on both grids were below 0.024% and per-stream relative
L1 drift was below 0.103%. The predicted dummy coordinates had no
eligible interface, so the overall smoke result remains inconclusive.
Both interface scores passed adaptive completeness and attribution stability
in the separate [fixed-coordinate control](../tests/test_protenix_gate.py).
All 37 isolated CPU tests passed with the trained checkpoint available.
These controls do not count toward the 15 CUDA checks.

## Adaptive Gate A results

**2026-12-29 · Failed, 13 of 15 passed.** All global completeness errors
were below 5% on both grids. All four scores other than ipTM passed every
check on all three inputs. 1VFB also passed ipTM. Keep Step 5 on hold.

- **EGFR ipTM.** The signed total was within 0.47% on both grids. The L1
  difference between the two signed pair tensors was 0.45130 relative to
  a refined norm of 6.03999, or 7.47%, above the 5% limit. This is an
  aggregate change across entries. It does not identify which pairs moved.
- **3HFM ipTM.** The sum of absolute local errors rose from 0.865% to
  1.723% under refinement, exceeding 1%. The interval from 0.4 to 0.7
  accounted for 1.605 percentage points, about 93% of the refined local
  error. Pair attribution drift was within tolerance. The reports contain
  no winning-row traces, so a row switch remains a hypothesis on both cases.

Errors and drift are percentages. P is the primary grid and R is the
refined grid. The node count includes discarded panels and verification.

| Case | Score | Global P | Local P | Global R | Local R | z drift | s drift | Nodes | Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1VFB | iptm | 0.7018 | 0.7762 | 0.3934 | 0.8975 | 0.4553 | — | 632 | PASS |
| 1VFB | gpde | 0.0788 | 0.0791 | 0.0014 | 0.0028 | 0.0449 | — | 184 | PASS |
| 1VFB | complex_pde | 0.1962 | 0.1962 | 0.0246 | 0.0257 | 0.2774 | — | 120 | PASS |
| 1VFB | pae_interface | 0.7125 | 0.7192 | 0.0026 | 0.0045 | 0.0284 | — | 152 | PASS |
| 1VFB | plddt_interface | 0.1369 | 0.1694 | 0.0011 | 0.0030 | 0.0228 | 0.0088 | 120 | PASS |
| EGFR | iptm | 0.3697 | 0.7135 | 0.4668 | 0.8227 | 7.4719 | — | 184 | FAIL |
| EGFR | gpde | 0.3454 | 0.4969 | 0.0189 | 0.0198 | 0.2409 | — | 120 | PASS |
| EGFR | complex_pde | 0.0233 | 0.0235 | 0.0220 | 0.0220 | 0.3899 | — | 120 | PASS |
| EGFR | pae_interface | 0.8254 | 0.8254 | 0.1083 | 0.1095 | 1.5296 | — | 120 | PASS |
| EGFR | plddt_interface | 0.0072 | 0.0150 | 0.0069 | 0.0070 | 0.0173 | 0.0052 | 120 | PASS |
| 3HFM | iptm | 0.5001 | 0.8651 | 1.6968 | 1.7230 | 4.3022 | — | 216 | FAIL |
| 3HFM | gpde | 0.2053 | 0.2658 | 0.0075 | 0.0094 | 0.0437 | — | 184 | PASS |
| 3HFM | complex_pde | 0.0725 | 0.0725 | 0.0009 | 0.0020 | 0.1999 | — | 120 | PASS |
| 3HFM | pae_interface | 0.2709 | 0.2709 | 0.0008 | 0.0008 | 0.4420 | — | 120 | PASS |
| 3HFM | plddt_interface | 0.0014 | 0.0034 | 0.0002 | 0.0010 | 0.0039 | 0.0057 | 120 | PASS |

The A100 ran from 17:05:34 to 18:25:42 UTC including transfers. GCP
confirmed shutdown. All reports, sidecars and the input manifest were
retrieved. We checked the file hashes and recomputed each decision from
the panel residuals and signed tensor norms. The launcher returned 1
for the numerical failures. See [1VFB](../results/igv-gate-83b109ceef52/reports/1vfb.json),
[EGFR](../results/igv-gate-83b109ceef52/reports/egfr.json),
[3HFM](../results/igv-gate-83b109ceef52/reports/3hfm.json) and the
[input manifest](../results/igv-gate-83b109ceef52/reports/SHA256SUMS).
The JSON reports contain the settings and scalar measurements. Each
`.prov.json` sidecar records the environment and input hashes. The CUDA
container had no Git metadata, so the manifest identifies the exact source
files sent to the VM.

## ipTM frame-switch diagnostic

This is a retrospective check of the two failures above. It cannot turn
either result into a Gate A pass. Prepare the two-case archive locally with
`python3 scripts/cloud/protenix_gcp.py --iptm-diagnostic`. The paid mode adds
`--run --discard-local-ssd` and caps the remote command at 35 minutes.
It uses the saved primary panels and their exact halves, skipping the
discarded parents. The launcher checks the feature bytes against the prior
manifest and checks the new endpoints, panel residuals, integrated sums
and L1 norms against the adaptive reports.

[The diagnostic](../src/igv/protenix_switches.py) records which valid
alignment row wins at each boundary and GL8 node. Row indices count valid
frames from zero. They are not PDB residue numbers. When adjacent samples
disagree, bisect the bracket eight times and interpolate the competing
scores to estimate the crossing. If a third row wins during bisection,
follow both changes. The per-case limits are 192 extra forward probes
and 32 gradient jumps. The report flags budget exhaustion. A short-lived
winner between samples with the same winner can go undetected.

At a crossing, differentiate the incoming row minus the outgoing row
with respect to z and multiply elementwise by the path displacement.
That gives the jump in the signed IG integrand. Its contribution to
quadrature error is the jump times the excess quadrature weight after
the crossing compared with the actual length after it. Sum these signed
estimates before taking absolute values.

- For EGFR compare the observed primary minus refined tensor with the
  predicted difference. Divide the L1 norm left over by the refined norm.
- For 3HFM subtract the predicted signed error separately on each refined
  panel. Sum the absolute remainders and divide by the absolute score change.

These remainders measure how well a step approximation explains the
original errors. Smooth variation, missed switches and crossing-location
uncertainty can all contribute to the remainder. Neither remainder is a
validation measurement for a new integration rule.

### Findings on 2026-12-29

Both failures reproduced within the replay tolerances. Neither probe budget
was exhausted. The [EGFR trace](../results/igv-switch-f77bd139bf33/reports/egfr.json)
shows 10 switches. Two near 0.215 and 0.335 fall in the interval with the
largest map difference (0.15–0.40). Across the whole path, subtracting
the estimated switch contribution from the difference between the two
signed maps leaves an L1 norm of 0.02668 out of 0.45130. Relative to the
refined map, the original drift was 7.472% and the remainder was 0.442%.

The [3HFM trace](../results/igv-switch-f77bd139bf33/reports/3hfm.json)
shows eight switches. Three near 0.440, 0.473 and 0.566 occur in the
problem interval (0.40–0.70). Their estimated signed error was −0.010461
versus −0.010613 observed there. Across all refined intervals the sum of
absolute residuals was 1.724% of the score change. After accounting for
the jumps the remainder was 0.024%.

The [input manifest](../results/igv-switch-f77bd139bf33/reports/SHA256SUMS)
matched the local files. We independently checked the switch brackets,
GL8 weights, signed scalar estimates and local totals from the traces.
The GPU computed the tensor norms before discarding the maps. The VM
ran from 19:34:12 to 20:01:53 UTC and GCP confirmed shutdown.

**Decision.** Keep Gate A at 13/15. The next candidate is to locate
winner changes before integration and split the path there, retaining
the native maximum. Specify the search budget, validation grid and fresh
test case before running another validation. All three cases have now
informed method development.

## Prospective ipTM integration at frame changes

Frozen on 2026-12-29 before evaluating the new rule. Use seed 0 and the
same checkpoint, native maximum, per-channel mean baseline, fixed coordinates,
masks, FP32 replay and signed FP64 integration. No diagnostic traces or
previous crossing locations are inputs.

1. Probe the winning valid alignment row at the 129 points k/128 and the
   existing panel boundaries. For adjacent winners that differ, bisect
   eight times, following both sides if a third winner appears. Use the
   midpoint of each final bracket as an integration boundary. There are
   133 initial probes and at most 192 extra probes. More than 24 changes
   or exceeding the probe budget fails the check. Equal sampled winners
   can still conceal a brief intervening change.
2. Charge these boundaries against the original 24 splits. Spend remaining
   splits on the worst local residual as before. Evaluate the true maximum
   at every node. Freeze the resulting GL8 panels and independently bisect
   each once with fresh GL8 nodes. No retries. Both grids need global error
   below 5% and summed absolute panel error below 1%. Signed attribution
   drift must be below 5% for each active stream. The 888-node cap remains.
3. Recheck ipTM on 1VFB, EGFR and 3HFM. Use the unchanged adaptive method
   for the other four scores, retaining their 12 original results. Test
   all five scores on a new numerical holdout, the H and L chains alone
   from the cached 4FQI structure. This short two-chain case tests numerical
   behavior on a different input, not binding or target generalization.
   Require all eight new checks and the 12 unchanged checks. Missing,
   failed or inconclusive evidence keeps Step 5 on hold. Historical
   failures stand regardless of the outcome.

### Running the four-case check

With the three earlier inputs and pinned checkpoint in place, run the
following locally from the project root. The first command needs the
cached `data/raw/4fqi_hlab.pdb`. It extracts only H and L in that order
(230 tokens total). The second command checks the tensor digests and
the 12 prior control results, then builds the private transfer archive.
Neither command starts a VM.

```sh
bash scripts/check_protenix_head.sh --prepare --frame-holdout
python3 scripts/cloud/protenix_gcp.py --frame-aware
```

The paid run adds `--run --discard-local-ssd` to the second command and
caps the remote command at 90 minutes. It writes a new results directory.
The case runner accepts `--frame-aware` for all scores and an additional
`--iptm-only` for the three previous cases. The legacy `--adaptive` option
continues to reproduce the first adaptive protocol.

Each new ipTM report records the probe locations, winning valid-row
indices and final brackets under `scores.iptm.adaptive.frame_search`.
The verifier reconstructs the search and both integration grids from the
trace. The dry run, synthetic tests and trained CPU fixture exercise
the implementation. Only the four-case CUDA run can validate the change.

### First launch of the four-case check

On 2026-12-29 the original zone lacked capacity. A temporary A100 80 GB
in us-central1-a started at 22:58 UTC and was deleted with its boot disk
by 23:13 UTC. The container identified the GPU, then the first case logged
an NVML initialization warning and CUDA reported the device busy or
unavailable when transferring the model. No forward pass or IG measurement
was completed. The underlying reason for loss of device access is unknown.
This is an infrastructure failure. The previous numerical result stands.

The case process now checks GPU memory transfer, matrix multiplication
and synchronization before loading weights. Only a failed preflight can
start a fresh container, at most twice within the same command cap and
before any model work on that case. Numerical failures never trigger a retry.

## Four-case validation results

**Gate A passed on 2026-12-30 UTC.** The run on the original 80 GB A100
in us-central1-c completed all eight planned checks. It included one
ipTM check for each earlier case and all five scores for the new 4FQI
H/L case. We separately reverified the 12 unchanged non-ipTM results
from the [first adaptive run](#adaptive-gate-a-results). Together these
cover all 20 score–case combinations. The original 13/15 result stands.

All errors and drift values below are percentages. P and R denote
primary and refined grids. Global error measures the mismatch in the total,
local error sums absolute panel residuals, and drift compares the signed
attribution maps. The limits are 5%, 1% and 5% respectively. The
switch count includes only observed changes. Other scores skip that scan.

| Case | Score | Switches | Nodes | Global P | Local P | Global R | Local R | z drift | s drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [1VFB](../results/igv-gate-44d0d92272dd/reports/1vfb.json) | iptm | 6 | 264 | 0.031705 | 0.069134 | 0.018300 | 0.059759 | 0.005124 | — |
| [EGFR](../results/igv-gate-44d0d92272dd/reports/egfr.json) | iptm | 10 | 360 | 0.000500 | 0.001980 | 0.000715 | 0.002352 | 0.000468 | — |
| [3HFM](../results/igv-gate-44d0d92272dd/reports/3hfm.json) | iptm | 8 | 312 | 0.001040 | 0.003187 | 0.000482 | 0.003613 | 0.002919 | — |
| [4FQI_HL](../results/igv-gate-44d0d92272dd/reports/4fqi_hl.json) | iptm | 8 | 312 | 0.367479 | 0.367644 | 0.003645 | 0.007684 | 0.309979 | — |
| [4FQI_HL](../results/igv-gate-44d0d92272dd/reports/4fqi_hl.json) | gpde | — | 120 | 0.291058 | 0.386630 | 0.002436 | 0.002731 | 0.523208 | — |
| [4FQI_HL](../results/igv-gate-44d0d92272dd/reports/4fqi_hl.json) | complex_pde | — | 120 | 0.132873 | 0.132935 | 0.004569 | 0.004921 | 0.143792 | — |
| [4FQI_HL](../results/igv-gate-44d0d92272dd/reports/4fqi_hl.json) | pae_interface | — | 120 | 0.338297 | 0.661088 | 0.022895 | 0.023573 | 0.417189 | — |
| [4FQI_HL](../results/igv-gate-44d0d92272dd/reports/4fqi_hl.json) | plddt_interface | — | 120 | 0.192464 | 0.193929 | 0.006965 | 0.007539 | 0.315959 | 0.096633 |

The two earlier failures cleared their original thresholds. EGFR pair
attribution drift was 0.000468% after 10 detected switches. Refined
local error on 3HFM was 0.003613% after eight switches. On the new
holdout the largest local error was 0.661088% for primary interface PAE.

The [manifest](../results/igv-gate-44d0d92272dd/reports/SHA256SUMS)
matched the local inputs and source. The verifier checked provenance,
endpoint agreement, dependencies, the recorded search and both grids,
panel residuals and signed-map norms. The VM ran from 00:15:48 to
01:08:27 UTC. The runner requested local SSD discard and GCP confirmed
the stopped state.

These checks support numerical attribution on four fixed inputs with
one seed. They do not establish how well the method generalizes or
whether it predicts experimental binding. Step 5 requires enough matched
examples to evaluate that question. The later [dimer analysis](STAGE0_DIMERS.md) addresses the separate residual criterion.

## Step 5 local subspace check

On 2026-12-30 UTC the [CPU runner](../scripts/18_subspace_ig.py) passed
with the trained base checkpoint, the eight-token artificial fixture,
seed 0 and fixed-coordinate ipTM. It used a five-dimensional PCA basis
fitted to that same fixture and one random orthonormal basis of equal rank
(seed 73). These are numerical controls. Neither identifies a physical
property or tests generalization.

The split uses the [same adaptive panels](../src/igv/protenix_adaptive.py)
as the native calculation, including frame changes. Each panel contributes
two signed maps per basis, one value per ordered pair. Discarded panels
contribute nothing. The two maps must sum to native IG on each grid
(relative tolerance 1e−9, absolute tolerance 1e−10). Separately, each map
must change by less than 5% in relative L1 under refinement. A missing
scale is inconclusive. Native Gate A status remains separate.

The run used 144 quadrature nodes. The endpoint change was −0.002188303.
The refined native sum was −0.002188302. Both bases met the accounting
tolerance on both grids. The largest map drift was 0.00281%. This check
does not count toward Gate 0. The next test needs directions fitted on
separate development examples and validated against structural labels.

Run from the repository root with the local checkpoint, Git, uv and
network access for the pinned upstream environment.

```sh
bash scripts/check_protenix_head.sh --subspace-smoke \
  --checkpoint data/protenix/protenix_base_default_v1.0.0.pt
```

This writes [the smoke report](../results/stage0_subspace_smoke.json) and its provenance
sidecar. For analytic checks without upstream Protenix, run
`PYTHONPATH=src python3 -m pytest -q tests/test_subspace_ig.py` with PyTorch.
