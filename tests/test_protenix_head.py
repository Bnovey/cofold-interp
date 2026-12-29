"""Opt-in Stage 0 audit against upstream source. See notes/PROTENIX_STAGE0.md."""

import os

import pytest


@pytest.mark.skipif(
    os.environ.get("IGV_TEST_PROTENIX") != "1",
    reason="requires the isolated Protenix v1.1.0 source environment",
)
def test_confidence_head_dependencies(monkeypatch):
    monkeypatch.setenv("LAYERNORM_TYPE", "torch")
    import numpy as np
    import torch
    import torch.utils.checkpoint
    from configs.configs_base import loss_configs, model_configs
    from protenix import __version__
    from protenix.model import sample_confidence as confidence
    from protenix.model.modules.confidence import ConfidenceHead
    from protenix.model.modules.head import DistogramHead

    from igv.protenix_score import Seam, confidence_from_seam

    assert __version__ == "1.1.0"
    assert model_configs["model"]["confidence_head"]["stop_gradient"] is True
    torch.manual_seed(0)
    np.random.seed(0)  # upstream uses SciPy's truncated normal
    head = ConfidenceHead(max_atoms_per_token=24, blocks_per_ckpt=1).eval().requires_grad_(False)
    distogram = DistogramHead().eval().requires_grad_(False)
    # Fresh upstream modules zero-init their readouts and attention outputs.
    # Exercise these paths with synthetic weights, without loading a checkpoint.
    for weight in (
        head.plddt_weight,
        head.resolved_weight,
        head.linear_no_bias_pae.weight,
        head.linear_no_bias_pde.weight,
        distogram.linear.weight,
        head.pairformer_stack.blocks[0].attention_pair_bias.attention.linear_o.weight,
    ):
        weight.normal_(std=0.02)

    n, atoms, samples = 4, 8, 2
    s = torch.randn(n, 384, requires_grad=True)
    z = torch.randn(n, n, 128, requires_grad=True)
    fixed = dict(
        input_feature_dict={
            "distogram_rep_atom_mask": torch.arange(atoms) % 2 == 0,
            "atom_to_token_idx": torch.arange(atoms) // 2,
            "atom_to_tokatom_idx": torch.arange(atoms) % 2,
        },
        s_inputs=torch.randn(n, 449),
        pair_mask=None,
        x_pred_coords=torch.randn(samples, atoms, 3),
    )
    assert head.stop_gradient is True
    reference = head(s_trunk=s, z_trunk=z, **fixed)
    assert all(not out.requires_grad for out in reference)

    head.stop_gradient = False
    outputs = head(s_trunk=s, z_trunk=z, **fixed)
    torch.testing.assert_close(outputs, reference, rtol=0, atol=0)
    assert all(out.dtype == torch.float32 for out in outputs)
    plddt, pae, pde, resolved = outputs
    assert plddt.shape == (samples, atoms, 50)
    assert pae.shape == pde.shape == (samples, n, n, 64)
    assert resolved.shape == (samples, atoms, 2)

    # A missing gradient alone could be a detach. Change s and check values too.
    with torch.no_grad():
        changed = head(s_trunk=-s, z_trunk=z, **fixed)
    assert torch.equal(changed[1], pae) and torch.equal(changed[2], pde)
    assert not torch.equal(changed[0], plddt)

    def bins(name):
        cfg = loss_configs["loss"][name]
        return {key: cfg[key] for key in ("min_bin", "max_bin", "no_bins")}

    # Keep the distogram branch live, as in the upstream gPDE summary.
    contacts = confidence.compute_contact_prob(distogram(z), **bins("distogram"))
    errors = confidence.logits_to_score(pde, **bins("pde"))
    gpde = (contacts * errors).sum((-1, -2)) / contacts.sum()
    iptm = confidence.calculate_iptm(
        pae.softmax(-1), torch.ones(n, dtype=torch.bool), torch.tensor([0, 0, 1, 1]), **bins("pae")
    )
    atom_scores = confidence.logits_to_score(plddt, **bins("plddt"))

    for name, score in {
        "iptm": iptm.mean(),
        "gpde": gpde.mean(),
        "pde": errors.mean(),
        "pae": confidence.logits_to_score(pae, **bins("pae")).mean(),
        "plddt": atom_scores.mean(),
    }.items():
        ds, dz = torch.autograd.grad(score, (s, z), allow_unused=True, retain_graph=True)
        assert dz is not None and dz.dtype == torch.float32, name
        assert dz.isfinite().all() and dz.norm() > 0, name
        if name == "plddt":
            assert ds is not None and ds.dtype == torch.float32
            assert ds.isfinite().all() and ds.norm() > 0
        else:
            assert ds is None, name

    # Compare one selected sample against the pinned upstream score functions.
    # Replay must preserve the default stop-gradient setting on the original head.
    head.stop_gradient = True
    model = torch.nn.Module()
    model.confidence_head = head
    model.distogram_head = distogram
    meta = dict(
        fixed["input_feature_dict"],
        asym_id=torch.tensor([0, 0, 1, 1]),
        has_frame=torch.ones(n, dtype=torch.bool),
    )
    coords = fixed["x_pred_coords"][1:]
    seam = Seam(fixed["s_inputs"], s, z, coords, meta)
    reps = coords[0, meta["distogram_rep_atom_mask"]]
    mask = (meta["asym_id"][:, None] != meta["asym_id"]) & (torch.cdist(reps, reps) < 8)
    expected = {
        "iptm": iptm[1],
        "gpde": gpde[1],
        "complex_pde": errors[1][~torch.eye(n, dtype=torch.bool)].mean(),
        "pae_interface": confidence.logits_to_score(pae[1], **bins("pae"))[mask].mean(),
        "plddt_interface": atom_scores[1][mask.any(-1)[meta["atom_to_token_idx"]]].mean() * 100,
    }
    for name, reference_score in expected.items():
        replay = confidence_from_seam(model, *seam, name)
        torch.testing.assert_close(replay, reference_score)
        assert head.stop_gradient is True
        grad = torch.autograd.grad(replay, (s, z), allow_unused=True)
        ref_grad = torch.autograd.grad(
            reference_score, (s, z), allow_unused=True, retain_graph=True
        )
        torch.testing.assert_close(grad, ref_grad)
