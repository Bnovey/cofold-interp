# Pivot Plan: Sparse Feature Attribution (SAE + IG) for Co-Folding Interpretability and Protein Design

Original plan dated 2026-12-27, based on `6aacd73`.
See the [model diagram and roadmap](../docs/PROTENIX.md) for an introduction.

## Current investigation · Stage 1 pilot

**Priority update · confidence first.** Finish the confidence study before
any further contact analysis. The initial contact pilot remains exploratory.
Compare reconstruction methods to quantify the cost of using a sparse
dictionary. Assess interpretability separately by testing feature meaning,
reproducibility and actual effects on ipTM. The original gates and their
recorded outcomes remain unchanged.

**2026-12-31 UTC.** The [small-dimer ipTM test](STAGE0_DIMERS.md)
passed the residual criterion for Gate 0 branch (b). This is a limited
feasibility result. The three secondary gPDE checks passed. The native
Protenix binding comparison is unfinished. See the [expanded cohort audit](BINDER_BASELINES.md#step-5-expansion--watson-assay-audit).

**What does Protenix use when it gives a complex high confidence?** Start
with a narrower question. How much of the change in ipTM can we trace to
pair features that encode distances and burial? Is the remaining contribution
stable, and does it help distinguish measured binding from non-detection
when the model is equally confident?

- **Numerical check complete.** [Gate A passed](PROTENIX_STAGE0.md#four-case-validation-results)
  on four fixed inputs across five scores. This validates the integration
  method on those inputs. It says nothing yet about experimental binding.
- **Primary ipTM result.** The [dimer experiment](STAGE0_DIMERS.md) found
  substantial and stable attribution outside the eight selected directions
  on all three test cases. Adding the three structural probes to five PCs
  changed the absolute residual fraction by at most 1.12 percentage points.
  In particular the distance probe generalized poorly to 1ROP cross-chain
  pairs. The residual may still contain unmeasured geometry.
- **The [first SAE pilot](STAGE1_SAE.md) missed Gate 1.** Both dictionaries
  cleared the overall reconstruction threshold on each held-out dimer, but
  92.8% of single features and 63.5% of joint features were inactive on the
  training data.
- **[The smaller crosscoder](STAGE1_AUXK.md) improved feature use.**
  Its [first attribution check](STAGE1_FEATURE_IG.md) found that even the
  untrained controls passed the original signed criterion on 1MHO.
  About 53% of the trained dictionaries' absolute attribution remained
  in the error term before cancellation. Gate 1 remains open.
- **The binding question remains open.** Generation studies and publication
  work are deferred. The [broader framework](../docs/MODEL_EVALUATION.md)
  is background for later stages.

See [next actions](#9-immediate-next-steps). Sections 1–5 preserve the
original rationale and hypotheses. Section 6 records the protocol and
amendments. Later stages are conditional.

> `notes/PLAN.md` is the original proposal and remains unmodified. This document
> records the post-Phase-5 strategic discussion, honest critique, model
> comparison, and the staged execution plan for pivoting to **SAE + Feature-Level
> Integrated Gradients** starting on **Protenix-v1**.

Confidence markers follow `PLAN.md`: **[V]** verified from repo code/results or
primary source; **[S]** from web search summary, not yet verified directly
against upstream source; **[INF]** our inference or design hypothesis.

---

## 1. Where the Repo Stands Today (`6aacd73`)

Everything completed in the first 77 commits (2026-08-26 → 2026-10-01) is
documented in `notes/logging.md`, `notes/HANDOFF.md`, and `notes/ERRORS_LOG.md`
(43 logged findings). Summary of settled facts **[V]**:

- **Infrastructure solved:** Full-trunk Boltz-2 backward pass at $L=730$ fits in
  **55.2 GB** (down from 93.7 GB) with `IGV_TRI_ATTN_CKPT=1 IGV_AUTOCAST=bf16`
  (104 s/pass). `bf16` was exonerated on completeness; `random_weights` passed
  (Spearman `0.077` vs `0.30` gate); featurisation determinism verified (78/78
  tensors byte-identical); real predicted geometry (`x_pred`) wired into Stage
  03; featurisation and homopolymer caches keyed safely on dataset and chains.
- **Fast `z`-seam proven:** Layer IG directly into Boltz-2's checkpointed
  confidence head (`14_gate_a.py`, `15_pair_capture.py`) achieves exact
  completeness (`0.64%` at `m=5` on `1VFB`, `0.000000` abs error at `m=64` on
  `1JTG`) in **~5 s and ~8.7 GiB VRAM**.
- **Biology arm 1 — Pair-map attribution (`1JTG` Gate C) — NEGATIVE:**
  `Partial(A[i,j], coupling | A[i], A[j]) = +0.0019` (raw Spearman `-0.0335`,
  permutation $p = 0.78$). The pair map encodes **contact geometry, not binding
  energetics**: `Spearman(|A[i,j]|, centroid distance) = -0.527`.
- **Biology arm 2 — Position-level `(L, 20)` simplex reduction — NEGATIVE:**
  Paired against L2 norm across 4 SKEMPI complexes (`3S9D A`, `1JTG B`,
  `2JEL P`, `3HFM Y`): simplex mean `+0.1143` ($p = 0.54$) vs L2 mean `+0.1888`
  ($p = 0.16$); paired diff `-0.0744` ($p = 0.70$); only 1/8 cleared its
  shuffled null. Real Shrake-Rupley RSA absorbed the `1JTG` signal (`+0.211 →
  -0.005`); burial alone beat attribution on every measured complex. Under real
  geometry, `m=32` failed the 5% completeness gate on 3/4 complexes (needs
  `m=64`).
- **Boltz-2 affinity head audit — UNTESTABLE ON PPIs:** `schema.py:1065-1070`
  restricts affinity to ligands; `boltz2.py:704-711` calls `.detach()` on all
  three inputs to `affinity_module` (zero full-trunk gradient); `AffinityCropper`
  caps at 256 tokens; affinity featurisation forces `max_seqs=1` (no MSA) and
  disables templates; literature (`arXiv:2512.06592`) shows retraining it on
  PPIs underperforms ESM2/ProtT5.
- **MSA sensitivity diagnostic (`6aacd73`):** `scripts/msa_sensitivity.py`
  showed per-mutant ColabFold re-queries shift MSA profiles uniformly across
  columns via homolog-set membership changes (not locally at the mutated site),
  meaning brute-force scans must pin WT MSA. It also flagged that `mode="all"`
  returns only UniRef hits (71 homologs on `1JTG B`) whereas `mode="env"` adds
  ~137 environmental hits—an unresolved diversity confound.
- **Never run on GPU:** Stage 04 brute-force scan (**Question A**: shortcut vs.
  model's own scan), the Starr 2020 / `6M0J` DMS arm (wired & tested), and **any
  SAE work** (SAEs have only been cited in literature notes).

---

## 2. Why Pivot — Honest Critique & Paper Framing

### 2.1 Why "a general SAE + IG framework for co-folding" is NOT enough on its own

Evaluated strictly from a top-venue reviewer's perspective, pitching a broad
*"SAE + IG framework for co-folding models"* has five serious vulnerabilities:

1. **"This is Sparse Feature Circuits (Marks et al.) ported to proteins."**
   Combining SAEs with IG / attribution patching is a known LLM mech-interp
   recipe. Porting it to a new model is not a strong standalone methods
   contribution unless the domain forces a genuinely new formulation (e.g.,
   handling Pairformer `s` + `z` geometry without $L^2$ blow-up) **or** reveals
   a surprising empirical discovery.
2. **Crowded 2025–2026 neighborhood (`notes/logging.md` §11):**
   - **PairSAE** (Migliorini et al., `arXiv:2606.27440`) **[V]**: SAEs on
     Boltz-2 pair representations over PLINDER; found vanilla SAEs struggle with
     quadratic pair blow-up and concepts split across `s` and `z`; validated
     only against Boltz-2's *own* predicted affinity, with **no gradients** and
     **no experimental mutations**.
   - **Jedryszek et al.** (`arXiv:2608.11475`) **[V]**: Probes + SAEs + causal
     steering across Boltz-1's trunk/diffusion boundary. Crucial warning:
     **"decodable ≠ causal"** (a beta-strand probe with F1 = 0.82 had zero
     causal effect when steered).
   - **AlphaInterp** (Feldman & Skolnick, `PMC13131572`) **[V]**: AF3
     probing/patching on pair-representation PCs for `pTM` and distogram
     entropy; MSA diversity > depth; found pair-rep effective dimensionality is
     only **~17–24**.
   - **Two Stages of Folding** (Lu et al., NeurIPS 2026, `arXiv:2602.06020`)
     **[V]**: Linear probes + causal interventions (~1,000–1,500 GPU-h) on
     ESMFold/OpenFold/Boltz-1 (`seq2pair` blocks 0–10, `pair2seq` 25–48). No
     SAEs, no confidence/PAE/PDE analysis, no MSA ablation.
   - **Masters et al.** (*Nat Commun* 2025) **[V]**: Co-folding models are
     insensitive to binding-site mutations and largely memorize training poses.
   - **Wan et al.** (`arXiv:2603.05532`) **[V]**: Boltz-2 protein–ligand binding
     probability correlates only $r = 0.21\text{–}0.25$ with its own predicted
     affinity.
3. **Architectural confound on `boltz2_aff` (Track 2 trap):** Boltz-2's affinity
   head runs on `max_seqs=1`, templates off, 256-token ligand crop, and separate
   weights. Comparing `confidence` vs `affinity` without controlling for MSA
   depth and cropping risks discovering a trivial architectural difference.
4. **The low-rank manifold baseline:** If pair representations have effective
   dimensionality ~17–24 (AlphaInterp), reviewers will legitimately demand:
   *"Why did you need a 4,096-latent SAE when PCA + linear probes already
   explain 90% of the score?"* The SAE must earn its keep against a simple
   PCA/subspace baseline.
5. **Scope creep:** Trying to cover ligands + PPIs + MSA ablations + mutations +
   multi-model SAEs all at once risks doing everything thinly instead of nailing
   one crisp story.

### 2.2 The Stronger Framing: Anchor on One Sharp Mystery + One Design Payoff

Instead of pitching a framework looking for findings, pitch **one concrete,
high-stakes question** where SAE + IG (benchmarked honestly against PCA/linear
probes) is the **scalpel**:

> **Why Co-Folding Models Hallucinate *De Novo* Binders and Miss Binding-Site
> Mutations — and How Sparse Feature Attribution Can Filter and Guide Design**

Why this framing is much stronger:
- **Zero wasted prior work:** The repo's already-paid-for SKEMPI and Gate C
  negatives become the motivating empirical baseline (showing raw token/pair IG
  collapses to contact geometry and burial).
- **Clear differentiation:** None of PairSAE, Jedryszek et al., AlphaInterp, or
  Two Stages of Folding dissect **confidence-head gradients**, **wet-lab *de
  novo* binder hallucinations**, or **mutational blindness under MSA lock-in**.
- **Hedged against SAE failure:** Every SAE claim is compared directly against
  a free structural baseline (burial/RSA/hydrophobicity/epitope distance) and a
  **Subspace-IG (PCA + linear probes)** baseline. Even if a low-rank subspace
  captures most of the mechanism, the mechanistic diagnosis and design filter
  still stand as a clean result.
- **Direct practical utility:** Filtering high-`ipTM` wet-lab false positives in
  *de novo* binder design is one of the highest-value real bottlenecks in modern
  protein design (BindCraft, BoltzDesign1, PXDesign).

---

## 3. Core Method: *Decompose → Attribute → Intervene*

### 3.1 Why SAE + IG Together?

- **Raw IG alone fails on polysemantic representations:** Summing
  $z_{ij} \odot \nabla_{z_{ij}} F$ across 128 dense channels merges geometry,
  burial, conservation, and chemistry into one scalar. Whatever has the largest
  sensitivity in `complex_pde`/`ipTM` (contact geometry) swamps everything else.
- **SAE alone fails the causality bar:** Knowing a feature decodes a structural
  or chemical property does not mean the downstream head uses it ("decodable ≠
  causal", Jedryszek et al.).
- **SAE + Feature-Level IG combines both:** Splice a frozen sparse dictionary
  (SAE / crosscoder) at the trunk→head boundary while keeping the reconstruction
  residual $e$ in the forward pass so the model's exact prediction is preserved:

$$h = \hat{h} + e = W_{\text{dec}}\, f(h) + e$$

Run Integrated Gradients (via the fast confidence-head seam) with respect to
both the sparse latent activations $f_k$ and the error residual $e$:

$$F(x) - F(x_0) \approx \sum_{k} \text{IG}(f_k) + \text{IG}(e)$$

This yields:
1. **A concept-level attribution budget** for any confidence score (`ipTM`,
   `gPDE`, `PAE`, `pLDDT`): how much of the score is driven by interface
   complementarity vs. hydrophobic burial vs. monomer stability vs. MSA prior.
2. **A mandatory honesty metric — residual attribution fraction:**
   $$r_{\text{err}} = \frac{|\text{IG}(e)|}{\sum_k |\text{IG}(f_k)| + |\text{IG}(e)|}$$
   If $r_{\text{err}}$ is large, the SAE dictionary missed features the head
   actually uses.
3. **Surgical causal verification:** Ablate, clamp, or transplant the top
   IG-ranked latents at the seam and verify that the score shifts as predicted
   by $\text{IG}(f_k)$, outperforming norm-matched random/unattributed latents.

### 3.2 Solving Pairformer SAE Traps

PairSAE identified two failure modes of naive Pairformer SAEs: (i) $O(L^2)$
blow-up dominated by distant non-interacting residue pairs (~95% of entries),
and (ii) concepts distributed jointly across `s` and `z`. We avoid both by
training two targeted dictionaries on **frozen trunk outputs** (no trunk
backprop needed to harvest activations):

1. **`s`-SAE (single-token stream):** Trained on token representations
   $s_i \in \mathbb{R}^{d_s}$ (e.g., $d_s = 384$). Cheap, covers every residue
   with no $L^2$ scaling issue.
2. **Interface / Contact Crosscoder (`[s_i, s_j, z_ij]`):** Trained on
   concatenated pair tuples $[s_i, s_j, z_{ij}]$ sampled over **interacting
   pairs** (cross-chain interface pairs and intra-chain contacts $< 12\text{–}15\text{ Å}$)
   plus a small stratified background of distant pairs (~5–10%). This captures
   joint `s`+`z` interaction concepts without quadratic memory blow-up.
3. **Architecture:** TopK or BatchTopK SAE (eliminating L1 shrinkage bias and
   controlling exact sparsity $k$).

### 3.3 Three Competing Mechanistic Hypotheses to Test

Every experiment is designed to distinguish three concrete mechanisms for why
co-folding confidence fails on mutations and hallucinates binders:

- **H1 — MSA Override / Lock-In:** A rich/diverse MSA (`mode="env"`, or
  target-side MSA in *de novo* design) locks the Pairformer into an evolutionary
  consensus state, damping single-point mutations in feature space and propping
  up confidence on failed binders. *(Testable cleanly via Protenix `base`
  MSA-`env` / `all` / single-seq vs. MSA-free `mini_esm`.)*
- **H2 — Representation Gap (Pose Memorization):** Even without MSA, single-site
  chemical perturbations barely move interface features in `s`/`z`, and
  interface representations encode mainly coarse steric shape/burial.
- **H3 — Readout Gap:** Chemical/complementarity features *do* exist and move in
  the score's connected stream (`z` for pair scores), but the confidence head
  (`ipTM`/`gPDE`) routes near-zero gradient
  through them and reads primarily geometric/burial latents. *(Only if H3 holds
  is debiased chemical gradient steering viable!)*

---

## 4. Applying This to Protein Design: Track 1 vs. Track 2

We evaluated four concrete ways SAE + IG can guide protein design:
1. **Hallucination / false-positive filtering for *de novo* binders** (binary
   wet-lab bind vs. non-bind — where co-folding models *do* have real signal,
   unlike fine-grained $\Delta\Delta G$).
2. **Debiased feature steering during gradient design** (projecting out
   hydrophobic-patch / off-epitope / MSA-crutch latents during hallucination
   optimization; strictly conditional on H3).
3. **MSA-lock-in control & single-sequence designability** (separating
   target-MSA prior latents from binder-driven interface latents).
4. **Small-molecule pocket / enzyme redesign** (jointly steering pose confidence
   and `boltz2_aff` affinity latents).

These group cleanly into two tracks:

| Dimension | **Track 1 (SELECTED): PPI Binder Filtering & Steering** | **Track 2 (DEFERRED): Protein–Ligand Pocket Design** |
|---|---|---|
| **Core design problem** | Filter wet-lab false-positive high-`ipTM` *de novo* binders; diagnose mutation blindness; conditionally test debiased gradient steering. | Contrast `confidence` vs. `boltz2_aff` latents on ligand pockets to guide pocket mutagenesis without breaking pose. |
| **Public wet-lab benchmarks** | **Adaptyv Bio** (EGFR, PD-L1, etc. SPR/BLI outcomes), **BindCraft** experimental table, **Cao et al. (*Nature* 2022)** miniprotein binders, **`PXDesignBench`**, plus existing **SKEMPI 2.0** & **Starr `6M0J`**. | **Platinum** (~1,000+ protein–ligand pocket mutations with experimental $\Delta\Delta G$), **PDBbind**, kinase drug-resistance panels, **ProteinGym** ligand/enzyme DMS. |
| **Repo reuse** | **High (~85%):** all PPI loaders, RSA/conservation/distance confound panels, MSA tooling, metrics, provenance. | **Medium (~50–60%):** needs ligand YAML schema, `AffinityCropper`, `boltz2_aff.ckpt` seam, Platinum loader. |
| **Main scientific risk** | If H2 holds (no chemical features in trunk), debiased chemical steering won't work—**but** hallucination/MSA-crutch/off-epitope filtering and the mechanistic diagnosis still succeed. | `boltz2_aff` was trained mostly on *ligand* variation (may be weak on *protein* pocket mutations), and `max_seqs=1` + 256-token crop confounds head comparisons. |
| **Overlap with PairSAE** | **Low** (PairSAE is PLINDER ligands, no gradients, no binder filtering, no experimental mutations). | **Higher surface overlap** (both on Boltz-2 + protein–ligand pockets). |

**Decision:** Commit to **Track 1** first. Keep Track 2 strictly out of scope
until Track 1 lands (or as a separate follow-up after running a cheap Platinum +
`Gate A-aff` pre-check).

---

## 5. Model Selection: Starting on Protenix-v1 (and OpenFold3 Pros/Cons)

### 5.1 Open-Source Co-Folding Model Landscape

| Model | Architecture | License | Key Strengths for Track 1 | Key Caveats |
|---|---|---|---|---|
| **Protenix-v1** (ByteDance) **[S]** | AF3-style (PyTorch) | **Apache 2.0** | `base`/`mini`/`tiny` + **MSA-free `mini_esm`** ablation ladder; conditional FP32 confidence head; directly powers **`PXDesign` / `PXDesign-h` / `PXDesignBench`** binder design; untouched by SAE interp. | **Protenix-v2 weights (Apr 2026) are proprietary/closed — use v1 only.** Must run in a **separate container** from Boltz-2 (`constraints.txt` torch segfault hazard). |
| **Boltz-2 / Boltz-1** (MIT/Recursion) **[V]** | AF3-style (PyTorch) | **MIT** | Already wired, checkpointed, and debugged in this repo (`z`-seam runs in ~5 s). Ideal **second model** for cross-model universality. | Most crowded in interp literature (PairSAE, Jedryszek et al.). |
| **OpenFold3** (AlQuraishi Lab) **[S]** | Bitwise AF3 reproduction (PyTorch) | **Apache 2.0** | Fully open code, weights (`OpenBind-0`), and **open training data** (exact memorization checks!); v0.5.1 memory optimizations; clean academic baseline. | No native *de novo* binder pipeline (`PXDesign` equivalent); no `mini`/`tiny`/`mini_esm` ladder; fast-moving `v0.5.x` API. |
| **Chai-1** (Chai Discovery) **[S]** | AF3-style (PyTorch) | Non-commercial | Strong single-sequence performance and native pocket/contact restraints. | Restrictive non-commercial license; less hackable than Protenix/OpenFold3. |
| **AF2-Multimer / OpenFold2** **[V/S]** | Evoformer (no diffusion) | Apache 2.0 | Backbone of BindCraft / ColabDesign — useful external baseline for binder filtering. | Older generation (no all-atom diffusion / ligands). |
| **AlphaFold3** (DeepMind) **[V/S]** | AF3 (JAX) | Academic-only (gated) | Reference architecture. | JAX, restrictive license. |

### 5.2 OpenFold3 vs. Protenix-v1 — Trade-Off Summary

- **Why start on Protenix-v1:**
  1. Direct relevance to a SOTA *de novo* binder ecosystem (`PXDesign` /
     `PXDesign-h` / `PXDesignBench` literally filter and backprop through
     Protenix's confidence head).
  2. Built-in compute & mechanistic ablation ladder: prototype fast on `tiny` /
     `mini`, scale to `base`, and directly contrast **MSA-driven (`base`) vs.
     MSA-free PLM (`mini_esm`)** within one codebase.
  3. Zero overlap with PairSAE / Jedryszek et al.
- **Why keep OpenFold3 (and Boltz-2) in mind via a thin adapter:**
  - OpenFold3's open training dataset (`OpenBind-0`, June 2025 cutoff) is
    uniquely valuable if reviewers press on **training-set memorization**.
  - Keeping SAE, IG, grounding, and evaluation logic model-agnostic behind a
    thin `ModelSeam` interface lets us validate universality on **Boltz-2**
    (already wired) or **OpenFold3** in Stage 4 with minimal new code.

### 5.3 Hard Environment Rule **[V]**

Per `README.md` and `constraints.txt`, **never install `protenix` into the
existing Boltz-2 Docker image or virtualenv** — it replaces
`torch==2.7.1+cu126` and causes A100 segfaults. Protenix-v1 gets its own
isolated `docker/Dockerfile.protenix` (and separate cache volume), while sharing
the pure-Python/CPU library code under `src/igv/`.

---

## 6. Staged Execution Plan & Pre-Registered Gates

Every GPU spend is gated behind a cheap falsifiable check, following the
discipline established in Phase 5.

### Stage 0 — De-Risking, Environment, Dataset & Subspace-IG Pre-Gate
**Goal.** Verify confidence replay, establish experimental baselines and
test linear explanations before training any SAE. See the [budget note](#8-budget--timeline-estimate)
before planning more GPU work.

**Amendment, 2026-12-27, before trained-model runs.** The original Gate A
required nonzero gradients on both streams for every score. The [CPU audit](PROTENIX_STAGE0.md)
showed that this would reject a correct pair readout. The score-specific
rule below applies throughout this plan at fixed coordinates and masks.

For T protein tokens (typically one per residue), `s[i]` is a 384-number
description of token i in context. `z[i,j]` is a 128-number description of
the relationship from i to j. It can differ from `z[j,i]`. The complete arrays
have shapes `[T,384]` and `[T,T,128]`. The earlier `s_inputs[T,449]` is a
separate input to the head and remains fixed along the path. Pair updates
feed single updates. Final singles do not feed back into pair updates.

1. **Upstream inspection (complete, CPU) [V].**
   - Inspected Protenix source v1.1.0, commit `d3b4db6`. Verified shapes,
     conditional FP32 execution, checkpoint endpoints and release status in
     the audit. The runner disables head autocast through 2,560 tokens.
   - The default head detaches all three embeddings. Replay with
     `stop_gradient=False` preserved logits exactly in the synthetic test.
2. **Isolated container & thin adapter (CPU tests passed, image built and tested on CUDA).**
   - [Dockerfile](../docker/Dockerfile.protenix) pins the audited Protenix
     source and keeps its dependencies and cache separate from Boltz.
   - [Adapter](../src/igv/protenix_score.py) accepts a loaded FP32 model and
     one pre-featurized complex. `forward_trunk` returns
     `(s_inputs, s, z, x_pred, meta)` for one seeded diffusion sample.
     The optional cache includes the ordered chains, dataset, MSA mode,
     feature contents, configuration, checkpoint ID, sample and seed.
   - `confidence_from_seam(model, *seam, score_name)` returns one scalar.
     Use native ipTM and gPDE definitions, keeping the distogram live.
     For the three local reductions, define `complex_pde` as mean off-diagonal
     PDE in Å. For `pae_interface` average PAE over both directions of
     cross-chain representative-atom pairs <8 Å apart. For `plddt_interface`
     average atom pLDDT (0–100) over tokens touching those pairs on both sides.
     Hold the mask fixed. See the [test scope](PROTENIX_STAGE0.md#step-2-adapter).
3. **Wet-lab *de novo* binder benchmark curation (first dataset evaluated).**
   - [Adaptyv EGFR round 2 analysis](BINDER_BASELINES.md) covers 378
     measured designs. Of 176 labeled de novo by the authors, 92 had
     AF2 ipTM ≥ 0.80. Ten bound and 82 had no detected binding.
   - [Loader and structural panel](../src/igv/binders.py) and
     [evaluation](../src/igv/binder_metrics.py) establish AUROC and
     average precision before attribution. The EGF footprint is a site
     proxy. Only complex-derived binder pLDDT was available.
   - Retain the single-target result as exploratory. Additional targets
     are needed for held-out evaluation and enough matched de novo pairs.
     AF2 confidence cannot establish which examples will have high Protenix ipTM.
4. **Gate A-protenix (passed after splitting at frame changes).**
   - [Adaptive results, 2026-12-29](PROTENIX_STAGE0.md#adaptive-gate-a-results).
     All 15 totals passed. EGFR ipTM attribution drift was 7.47% (limit 5%).
     Refined 3HFM ipTM local error was 1.72% (limit 1%).
   - [Results and run metadata](PROTENIX_STAGE0.md#gate-a-results-on-gcp).
     The original 5- and 32-step decision rule below remains the basis
     of that failure. The amendment applies only to new runs.
   - Run the [validator](../scripts/protenix_gate_a.py) separately on two
     cases, the reference complex `1VFB` and one published *de novo* EGFR binder.
     Use the actual predicted `x_pred` for each case. The
     [synthetic CPU checks](PROTENIX_STAGE0.md#trained-checkpoint-and-gate-a)
     do not count toward this gate.
     - First verify forward agreement against frozen inference at the same
       sample, precision and masks. Hold `s_inputs` and `x_pred` fixed.
     - For ipTM, gPDE, complex PDE and interface PAE, require finite nonzero
       FP32 gradients on `z` and an unused `s` (`None`). Check PDE separately
       because gPDE can still have a distogram gradient if PDE is detached.
     - For interface pLDDT, require finite nonzero FP32 gradients on **both**
       `s` and `z`. Fail on a missing expected gradient. Flag empty masks
       or negligible score spans as inconclusive.
     - Use a straight path from the per-channel spatial means of `s` and
       `z`. Require relative IG completeness error $< 5\%$ at both `m=5`
       and `m=32`. Record `m=64` separately as a diagnostic.
     - Record peak VRAM and wall-clock time per seam pass.
   - **Amendment, 2026-12-29 · adaptive Gate A.** Preserve the score,
     endpoint, gradient, path, baseline and mask definitions. Before Step 5,
     run [the new protocol](PROTENIX_STAGE0.md#adaptive-gate-a) on 1VFB,
     the original EGFR case and the held-out 3HFM input, all at seed 0.
     Require all five scores on each case to pass. Use eight-point
     Gauss–Legendre panels with at most 24 bisections per score. Verify once
     on a second grid with every final interval halved. Both grids require
     <5% global error and <1% summed absolute local error relative to the
     full change. Require <5% relative L1 change in signed attributions
     separately for each active stream. A failed or inconclusive result,
     missing case or incomplete run keeps Step 5 on hold.
   - **Second amendment, 2026-12-29.** [Split ipTM at detected alignment
     changes](PROTENIX_STAGE0.md#prospective-iptm-integration-at-frame-changes).
     Recheck ipTM on the three existing inputs and run all five scores
     on the previously unseen 4FQI heavy and light chain pair. Require
     all eight new checks plus the 12 unchanged, verified non-ipTM results.
     The numerical thresholds and historical decisions stay fixed.

#### Step 5 · Subspace IG

**5a · Numerical check passed on an artificial input.** The [trained CPU
check](PROTENIX_STAGE0.md#step-5-local-subspace-check) verified the split
on both grids. The [real-dimer results](STAGE0_DIMERS.md) cover ipTM.

Start with fixed-coordinate ipTM
and the full directed pair representation `z`. Keep the spatial mean
baseline, masks, coordinates, `s_inputs` and frame-aware path from Gate A.
There is no gradient from final `s` to ipTM at this boundary. Repeat with
gPDE after the ipTM check, using its own adaptive path.

For each directed pair, let Δz be the change from baseline, G the integrated
gradient before multiplying by Δz, and B a matrix of orthonormal rows.
Compute two signed contributions.

```text
inside  = dot(Δz Bᵀ, G Bᵀ)
outside = dot(Δz − (Δz Bᵀ) B, G)
inside + outside = dot(Δz, G)
```

The [implementation](../src/igv/subspace_ig.py) projects each panel before
multiplication, discards superseded panels and accumulates both maps on
each grid. The saved Gate A totals cannot reconstruct G. Check native
completeness and stability as before. Separately check that each split
sums back to native IG and that each signed pair map changes by <5% in
relative L1 on refinement. A zero reference norm is inconclusive. Include
diagonal, same-chain and distant pairs in the total. Break out interface
pairs only after accounting for the whole score.

**5b · Test what the directions encode.** The [probe measurements](STAGE0_DIMERS.md#probe-results) are complete for the small-dimer test. Use five principal components
(PCs) as a variance baseline and random orthonormal directions of equal
rank as a control. Fit separate linear probes for representative-atom
distance and residue burial, then orthonormalize their coefficient vectors
in native channel units. For a directed pair (i,j), use the distance in Å
between Protenix representative atoms and two separate burial labels, one
for i and one for j. Compute burial as relative solvent accessibility in
the isolated chain minus accessibility in the complex at the same predicted
coordinates, using the [existing surface protocol](BINDER_BASELINES.md). Evaluate probe accuracy on unseen targets.
Only describe a span as distance- or burial-related if it predicts those
measurements out of sample. The first five PCs have no such meaning by
default. A residual can reflect missing geometry, noise or other structure.

Fit on development targets only. Freeze the descriptors, normalization,
rank, random seeds, interface mask and evaluation rules before the held-out
analysis. For each basis report signed sums and the fraction
`Σ|outside| / (Σ|inside| + Σ|outside|)`, taking absolute values per directed
pair. This fraction measures credit after pooling channels within a pair.
Keep activation variance, signed attribution variance and this fraction
separate. Specify the variance estimator, minimum useful effect and
uncertainty rule before applying the original Gate 0 criteria below.

**5c · Assemble the experimental comparison.** Aim for 25–50 distinct
matched pairs (50–100 measured designs). The [EGFR audit](BINDER_BASELINES.md#step-5--matched-cohort-feasibility)
found ten pairs at equal rounded AF2 ipTM. Even the best case for the
current single-sequence Protenix arm needs at least 15 more pairs from
other targets. The [additional cohort](BINDER_BASELINES.md#step-5-expansion--watson-assay-audit)
contains four targets and 379 designs after exclusions. Its 66 provisional
pairs use ColabFold. The Protenix count is unknown. Score eligible designs with each frozen configuration
first. Match within target on that configuration's own high ipTM without
reuse, before computing IG. Keep development examples out of evaluation.
Record assay, detection threshold, missing measurements and exclusions.
Use measured non-detection as the negative label.

**5d · Test added information.** Compare confidence and the [structural
panel](BINDER_BASELINES.md) with and without the IG summaries. Report
within-pair differences and held-out AUROC for measured detection, with
uncertainty clustered by target. Keep a single-target pilot exploratory.
Report numerical exclusions by class and target. Insufficient data or
unstable maps leave the decision open. Neither counts as evidence for
or against an SAE.

The original secondary comparisons remain pending. Compare base with
single sequence, `env` and `all` MSAs and compare separately with
`mini_esm`. The latter changes model as well as inputs. Retain the
planned 1JTG reference and ten SKEMPI variants for the activation-shift
analysis of `s` and `z`. Freeze the comparisons before evaluating them.

> **GATE 0 (Go / No-Go before training any SAE):**
> - **PASS:** Gate A passes the four-case protocol including attribution stability, **and** Subspace-IG
>   reveals at least one non-trivial signal across (a) high-`ipTM` binder
>   success vs. failure separation, (b) non-geometric / orthogonal IG variance,
>   or (c) clear MSA vs. `mini_esm` activation/IG divergence.
> - **KILL / PIVOT:** If `s`/`z` activations and seam-IG are indistinguishable
>   between high-`ipTM` true binders and false positives *and* 99% of IG variance
>   lies in a 5-PC distance subspace with no MSA/mutation divergence, **do not
>   train an SAE**—write up the cheap Subspace-IG diagnosis and stop.

---

### Stage 1 — Activation Harvesting & SAE / Crosscoder Training
**Cost:** **~$15–30 A100** | **Goal:** Train clean, generalizable sparse
dictionaries on Protenix-v1 representations.

The [local pilot](STAGE1_SAE.md) is an additional implementation check
using the five existing base-v1 captures. The planned larger study and its
quality thresholds below remain unchanged.

1. **Harvesting corpus (~500–1,000 diverse complexes, frozen forward passes):**
   - Mix of:
     - Natural PPIs (DIPS / PDB heterodimers, excluding held-out SKEMPI test
       complexes).
     - *De novo* protein binders (mix of designed successes and failures,
       strictly holding out test targets for Stage 3 evaluation to prevent data
       leakage!).
     - Matched MSA-ablation subset (~100 complexes run under `mode="env"`,
       `mode="all"`, single-sequence, and `mini_esm`).
   - Cache `(s, z_contact, x_pred, metadata)` to disk (only contact/interface
     pairs $< 15\text{ Å}$ plus 5% random distant pairs for `z`, keeping disk
     and RAM compact).
2. **Dictionary training (TopK / BatchTopK SAEs):**
   - Prototype end-to-end on `protenix-mini` first (fast iteration), then train
     final dictionaries on `protenix-base` (and `mini_esm` if Stage 0 flags H1):
     - **`s`-SAE:** input $d_s = 384$, expansion $8\times\text{–}16\times$
       (3,072–6,144 latents), sweep sparsity $k \in \{16, 32, 64\}$.
     - **Interface Crosscoder:** input $[s_i, s_j, z_{ij}]$ (normalized per
       stream so neither `s` nor `z` dominates reconstruction loss), expansion
       $4\times\text{–}8\times$, sweep $k \in \{16, 32, 64\}$.
3. **Automated biophysical grounding (CPU, free):**
   - Score every active latent by correlation / AUROC / enrichment against
     objective descriptors:
     - *Geometric:* C$\beta$/centroid distance, Shrake-Rupley RSA, buried
       surface area, secondary structure (helix/sheet/loop), chain boundary
       (intra vs. cross-chain).
     - *Chemical:* hydrophobicity (Kyte-Doolittle), aromaticity, net charge,
       H-bond / salt-bridge geometry, polar vs. apolar contact type.
     - *Evolutionary / Prior:* MSA depth, column conservation (Shannon entropy),
       MSA vs. single-seq activation delta ($\Delta f_k^{\text{MSA}}$).

> **GATE 1 (Dictionary Quality before Attribution):**
> - Variance explained ($R^2$) $\ge 0.85$ on held-out complexes; dead-latent
>   fraction $< 10\%$; and **crucially**, seam-IG residual fraction
>   $r_{\text{err}} = |\text{IG}(e)| / (\sum_k |\text{IG}(f_k)| + |\text{IG}(e)|) < 0.25$
>   on held-out complexes. If $r_{\text{err}} \ge 0.25$, expand dictionary width
>   or adjust stream normalization before trusting feature attribution.

---

### Stage 2 — Feature-Level IG & Causal Verification (Testing H1 / H2 / H3)
**Cost:** **~$10–20 A100** | **Goal:** Answer *what Protenix-v1 actually uses*
and verify every mechanistic claim causally.

At fixed geometry, only the decoded `z` component of a joint feature can
affect ipTM or gPDE. Use `s` for activation analyses and the pLDDT control.
An absent path from final `s` cannot support H3 or a causal claim about
single-stream features for pair scores.

1. **Pillar A — Attribution Budgets on *De Novo* Binders (Success vs. High-`ipTM` Failure):**
   - Compute $\text{IG}(f_k)$ and $\text{IG}(e)$ for `ipTM` and `gPDE` on held-out
     wet-lab binder targets.
   - Group latents by grounded category (epitope contact geometry, hydrophobic
     burial, polar/chemical complementarity, monomer stability, MSA-prior) and
     compare attribution budgets between **true wet-lab binders** and
     **high-`ipTM` false positives**.
2. **Pillar B — Dissecting Mutation Blindness (H1 vs. H2 vs. H3):**
   - On SKEMPI complexes (`1JTG`, `3S9D`, `2JEL`, `1VFB`) and `6M0J` interface
     positions, compute both activation shifts $\Delta f_k = f_k(\text{mut}) -
     f_k(\text{WT})$ and attribution $\text{IG}(f_k)$ across:
     - `protenix-base` (`mode="env"` vs. `mode="all"` vs. single-sequence)
     - `protenix-mini_esm` (MSA-free)
   - Clean diagnostic table:
     - **H1 confirmed** if single-seq / `mini_esm` shows large $\Delta f_k$ at
       hot spots that disappears under `mode="env"` MSA.
     - **H2 confirmed** if $\Delta f_k \approx 0$ on chemical latents even
       without MSA.
     - **H3 confirmed** if chemical latents move strongly ($\Delta f_k \neq 0$)
       on hot spots while $|\text{IG}(f_k)| \approx 0$ through `ConfidenceHead`.
3. **Causal Verification (Answering Jedryszek et al.'s "Decodable ≠ Causal"):**
   - **Top-$k$ ablation:** Zero out the top-$k$ IG-ranked latents at the seam
     and measure actual $|\Delta \text{ipTM}|$ / $|\Delta \text{gPDE}|$ vs. (i)
     norm-matched random active latents and (ii) top-$k$ highest-*activation*
     (non-IG) latents.
   - **MSA latent transplantation:** Transplant top IG-ranked MSA-dependent
     latents from `mode="env"` into single-sequence representations at the seam
     and test whether `ipTM` / `gPDE` shifts toward the rich-MSA score.

> **GATE 2 (Causal Faithfulness Gate):**
> Top-$k$ IG-ranked latent ablations must produce significantly larger
> $|\Delta \text{score}|$ than both norm-matched random latents and
> activation-ranked latents (paired bootstrap $p < 0.01$ across complexes), and
> signed ablation shifts must correlate positively with predicted $\text{IG}(f_k)$
> ($\rho \ge 0.7$).

---

### Stage 3 — Protein Design Application (Filtering + Conditional Debiased Steering)
**Cost:** **~$10–20 A100** | **Goal:** Prove measurable utility for protein
design on real experimental outcomes, evaluated against tough baselines.

1. **Stage 3a — Wet-Lab Binder Hallucination Filter (Primary Design Deliverable):**
   - Evaluate strictly on **held-out binder targets** (targets never seen during
     SAE training or feature grouping—target-level split!).
   - Compare binding-success AUROC, AUPRC, and Precision@10/20 across:
     1. Raw `ipTM`, `gPDE`, `PAE` (standard Protenix / `PXDesign` filter).
     2. Free structural baselines alone (burial/RSA, hydrophobic patch, epitope
        contacts, monomer pLDDT).
     3. **Subspace-IG baseline** (PCA + linear biophysical probes—mandatory check
        on whether the SAE actually beats a linear subspace!).
     4. **SAE-IG attribution budget filter** (raw confidence + penalizing
        MSA-crutch / hydrophobic-bloat / off-epitope attribution mass, or
        weighting interface-complementarity attribution mass).
   - Report paired bootstrap CIs and target-stratified performance.
2. **Stage 3b — Debiased Feature Steering (Conditional on H3 Passing in Stage 2):**
   - **Only run if Stage 2 finds genuine non-geometric / polar-complementarity
     latents in `s`/`z`.**
   - In a `PXDesign-h`-style sequence optimization loop (backprop to binder
     sequence logits on 2–3 benchmark targets), compare:
     - Baseline: optimize raw `ipTM` / `-gPDE`.
     - Steered: project out hydrophobic-bloat / off-epitope / MSA-crutch latent
       gradients, or add explicit sparse latent terms for target-epitope
       complementarity.
   - Evaluate generated sequences with independent orthogonal oracles
     (ProteinMPNN log-likelihood, Rosetta/FoldX interface $\Delta G$ & SAP
     hydrophobicity/solubility score, AF2-Multimer / Boltz-2 cross-folding
     consistency, and epitope contact precision).

---

### Stage 4 — Cross-Model Universality & Write-Up (Optional / High-Impact Extension)
**Cost:** **~$10–20 A100**

- Port the exact Stage 0 / Stage 2 evaluation onto **Boltz-2** (already wired in
  this repo) and/or **OpenFold3** (`OpenBind-0`, for exact training-cutoff
  memorization controls).
- Test whether the same feature breakdown (geometry vs. MSA prior vs. chemistry)
  and binder-filtering gains replicate across two independent AF3-class models.
- Also close out **Question A** on at least 1 complex (pinning WT MSA per
  Section 16) so the paper's narrative from naive IG → SAE + IG has zero loose
  ends.

---

## 7. Mandatory Controls & Honesty Checks (Pre-Registered)

Apply each control at the stage where it becomes relevant.

| Control | Why It Is Mandatory |
|---|---|
| **IG residual fraction $r_{\text{err}}$** | Prevents cherry-picking SAE latents while the real signal hides in $e = h - \hat{h}$. |
| **Completeness and stability** | Check signed feature plus residual IG against the score change and verify attribution convergence separately. See [adaptive Gate A](PROTENIX_STAGE0.md#adaptive-gate-a). |
| **PCA / Subspace-IG baseline** | Directly answers *"why did you need an SAE on a ~20D manifold?"* |
| **Free structural confound panel** | Distance, Shrake-Rupley RSA, hydrophobicity, epitope overlap, conservation—nothing claims victory unless it adds signal over free structure features. |
| **Target-level train/test split** | SAE training and filter calibration must never see held-out binder targets. |
| **Causal ablation vs. norm-matched random** | Enforces Jedryszek et al.'s causal standard ("decodable ≠ causal"). |
| **Determinism & cache-key guards** | Dataset + chain-sequence + MSA-mode cache keys on every harvested tensor; provenance `.prov.json` sidecars on every artifact. |

---

## 8. Budget & Timeline Estimate

**Historical estimates only.** The original table predates the extra
diagnostics, frame search and independent refinement pass. Re-estimate
from measured runtime per case and the number of eligible matched pairs
before a new paid run. These numbers are neither actual spend nor a
current budget authorization.

| Stage | Est. Time | Est. GPU Spend (A100) | Cumulative |
|---|---|---|---|
| Stage 0 (Protenix seam, binder loader, Gate A, Subspace-IG) | 2–3 days | ~$3–5 | ~$5 |
| Stage 1 (Harvest ~500–1,000 complexes + SAE/crosscoder training) | 3–4 days | ~$15–30 | ~$35 |
| Stage 2 (Feature-IG + H1/H2/H3 + Causal ablation) | 2–3 days | ~$10–20 | ~$55 |
| Stage 3 (Wet-lab binder filtering + conditional steering) | 3–4 days | ~$10–20 | ~$75 |
| Stage 4 (Cross-model check on Boltz-2 / OpenFold3) | 2–3 days | ~$10–20 | ~$95 |

Original estimate of total GPU spend: **~$55–95**, with clear kill gates at **$5** (Gate 0),
**$35** (Gate 1), and **$55** (Gate 2).

---

## 9. Immediate Next Steps

- [x] Audit the EGFR matched sample and quantify the shortfall.
- [x] Implement the two-way split on both adaptive grids and test the accounting.
- [x] Fit distance and burial probes on two dimers. Test them on three
  held-out dimers and compare with PCA and random directions.
- [x] Record ipTM integration time, memory, completeness, signed-map drift
  and the residual decision on both grids. [Branch (b) passed](STAGE0_DIMERS.md).
- [x] Audit the additional assay cohort for exact sequence duplicates and
  differences in experimental protocol.
- [x] Finish the three secondary gPDE checks and verify the full report.
  The three original ipTM results are unchanged.
- [x] Train the local single SAE and joint crosscoder on two dimers and
  evaluate on the three held-out dimers against PCA.
- [x] [Compare encoder normalization and matched training samples](STAGE1_USAGE.md)
  using only the two development dimers.
- [x] [Compare AuxK, dictionary width and active count](STAGE1_AUXK.md)
  with 1ARR added to the fit and 1MHO reserved for development validation.
  Carry forward 896 features with 32 active, with and without AuxK.
- [x] [Check 1MHO attribution](STAGE1_FEATURE_IG.md) against untrained
  dictionaries and PCA. Verify the residual through the full decoder.
- [x] Prepare [24 new dimers](stage1_panel.json) with separate fit,
  validation and test splits.
- [x] [Replicate overall reconstruction](STAGE1_FEATURE_IG.md#validation-results)
  on four new validation dimers with all four frozen dictionaries.
  Overall R² cleared 0.85 in every case. Pair R² ranged from 0.682 to 0.835.
- [x] **[Confidence attribution complete](STAGE1_FEATURE_IG.md#confidence-validation-results).**
  Mixed result. Both ordinary seeds beat untrained controls on all four
  cases and beat PCA on three. PCA had lower absolute error on 5Z28.
  Keep the comparison with contacts exploratory.
- [x] **[Contact attribution pilot complete](STAGE1_CONTACTS.md).**
  Compare 29,334 cross-chain pairs and check experimental interfaces.
  Untrained controls also showed overlap between both outputs.
- [x] [Compare individual feature resets against matched controls and
  activation ranking](STAGE1_CONFIDENCE_CHECKS.md). The top IG group beat
  activation ranking in two of eight case and seed combinations.
- [x] [Test direction at three reset sizes](CONFIDENCE_DIRECTION.md).
  Local gradients got 23/24 full reset directions right on existing IG
  picks. No observed frame switch explained a direction miss.
- [x] [Rank features with local gradients before changing them](CONFIDENCE_RANKING.md).
  Averaged over seeds, local picks beat IG and size-matched random
  controls on all four development complexes and activation on two.
- [x] [Compare confidence features across fits](CONFIDENCE_MATCHING.md).
  Activation patterns repeated for 19 of 24 local picks, with eight clear
  matches. First-residue type helped explain eight picks. Half of the
  16 distinct repeated pairs had opposite reset effects. Keep the effect
  of an individual feature specific to its trained dictionary.
- [x] [Investigate the 16 remaining confidence picks](CONFIDENCE_PATTERNS.md).
  Seven passed the map prediction check and four had a narrower recurring
  preference. Five remain open. Predicted and shifted maps each won three
  confidence comparisons with one tie.
- [ ] If refitting, track training inactivity and pair reconstruction on
  the broader development sample. Keep the four test cases reserved until
  both protocols and the dictionary choice are fixed.
- [ ] Lock the confidence model, baseline, controls and evaluation criteria.
  Report effects by independent complex, including unresolved comparisons.
  Do not treat an exploratory intervention on four cases as Gate 2.
- [ ] **On hold until confidence work is complete.** Resume contact analysis
  with controls for shared activation changes and separate observed contacts
  from the more numerous distant pairs.
- [ ] Before testing branch (a), freeze target splits, matching, effect
  thresholds and uncertainty rules. Screen with native Protenix scores
  and evaluate IG on eligible matched pairs.
- [ ] The MSA and variant comparisons in branch (c) remain deferred.

### Completed setup and numerical validation

- [x] Inspect `bytedance/Protenix` (`v1.1.0`) source: verify `ConfidenceHead` seam,
  tensor shapes, FP32 rules, and Apache 2.0 v1 checkpoint URLs (`base`, `mini`,
  `mini_esm`).
- [x] Check public releases. Jedryszek et al. released code and weights. PairSAE remains unconfirmed.
- [x] Evaluate the first public binder dataset and record structural baselines.
- [x] Draft the isolated Dockerfile, confidence adapter and CPU tests.
- [x] Verify trained checkpoint loading and frozen inference on synthetic CPU inputs.
- [x] Implement Gate A and record the synthetic completeness failure.
- [x] Prepare the two single-sequence inputs locally and test the GCP handoff offline.
- [x] Build the image on GCP and evaluate both real cases on CUDA. Gate A failed.
- [x] Diagnose the 1VFB integration error with independent gradients, finite differences and local integration.
- [x] Implement capped adaptive integration, signed attribution stability checks and a held-out 3HFM fixture locally.
- [x] Validate all 15 score-case combinations on CUDA. Adaptive Gate A failed on two ipTM checks. The table above predates the additional validation cost.
- [x] Trace EGFR and 3HFM ipTM on the original grids and quantify the contribution of alignment switches.
- [x] Implement bounded alignment search and split integration intervals at detected changes. Freeze the procedure, validation grid and 4FQI H/L holdout before testing.
- [x] Validate the eight new score-case combinations on CUDA and verify the 12 prior controls before proceeding to Step 5.
