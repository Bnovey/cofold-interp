"""Synthetic CPU tests. No checkpoint, upstream package or GPU required."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from igv import provenance
from igv.protenix_score import SCORES, confidence_from_seam, forward_trunk

torch = pytest.importorskip("torch")


class Head(torch.nn.Module):
    stop_gradient = True

    def forward(self, *, s_trunk, z_trunk, input_feature_dict, **kwargs):
        if self.stop_gradient:
            s_trunk, z_trunk = s_trunk.detach(), z_trunk.detach()
        idx = input_feature_dict["atom_to_token_idx"]
        plddt = (s_trunk[:, :50] + z_trunk.mean(1)[:, :50])[idx]
        return plddt[None], z_trunk[None, ..., :64], z_trunk[None, ..., 64:], None


class Model(torch.nn.Module):
    N_model_seed = 1

    def __init__(self):
        super().__init__()
        self.confidence_head = Head()
        self.distogram_head = torch.nn.Linear(128, 64)
        self.configs = SimpleNamespace(to_dict=lambda: {"cycles": 1})
        self.calls = 0

    def forward(self, *, input_feature_dict, mode, mc_dropout_apply_rate, disable_inplace, **kw):
        assert mode == "inference" and disable_inplace and mc_dropout_apply_rate == 0
        assert self.configs.triangle_attention == self.configs.triangle_multiplicative == "torch"
        assert not self.training and not torch.is_grad_enabled()
        assert not any(p.requires_grad for p in self.parameters())
        self.calls += 1
        input_feature_dict.pop("msa")
        return self.confidence_head(
            input_feature_dict=input_feature_dict,
            s_inputs=torch.randn(3, 449),
            s_trunk=torch.randn(3, 384) + random.random(),
            z_trunk=torch.randn(3, 3, 128) + np.random.random(),
            x_pred_coords=input_feature_dict["coords"],
        )


@pytest.fixture
def example():
    # Only tokens 0 and 1 form a cross-chain contact in sample 0.
    coords = torch.zeros(2, 4, 3)
    coords[:, :, 0] = torch.tensor([[0, 1, 4, 30], [0, 1, 20, 30]])
    feats = {
        "asym_id": torch.tensor([0, 1, 1]),
        "has_frame": torch.tensor([True, False, True]),
        "distogram_rep_atom_mask": torch.tensor([True, False, True, True]),
        "atom_to_token_idx": torch.tensor([0, 0, 1, 2]),
        "atom_to_tokatom_idx": torch.tensor([0, 1, 0, 0]),
        "coords": coords,
        "msa": torch.ones(2, 3, dtype=torch.long),
    }
    opts = dict(dataset="mock", chains={"A": "X", "B": "XX"}, msa_mode="env", checkpoint_id="v1")
    return Model(), feats, opts


def test_seeded_capture_and_cache(example, tmp_path):
    model, feats, opts = example
    before = torch.get_rng_state(), random.getstate(), np.random.get_state()
    seam = forward_trunk(model, feats, **opts, cache_dir=tmp_path)
    assert torch.equal(before[0], torch.get_rng_state())
    assert before[1] == random.getstate()
    np.testing.assert_equal(before[2], np.random.get_state())
    assert "msa" in feats and seam.x_pred.shape == (1, 4, 3)
    assert all(not t.requires_grad for t in seam[:4])
    torch.testing.assert_close(seam, forward_trunk(model, feats, **opts, cache_dir=tmp_path))
    assert model.calls == 1
    torch.testing.assert_close(seam, forward_trunk(model, feats, **opts))
    assert model.calls == 2
    (path,) = tmp_path.glob("*.pt")
    assert provenance.read(path)["arm"]["cache_key"] == path.stem
    provenance.write(path, stage="wrong", arm={"cache_key": "stale"})
    with pytest.raises(AssertionError, match="cache_key"):
        forward_trunk(model, feats, **opts, cache_dir=tmp_path)


def test_diagnostic_matches_original_replay(example):
    from igv.protenix_gate import _integral
    from igv.protenix_path import diagnose

    model, feats, opts = example
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        seam = forward_trunk(model, feats, **opts)
        events = []
        result = diagnose(model, seam, orders=(5,), refinements=0, record=events.append)
        saved = json.loads(json.dumps(events, allow_nan=False))
        assert [e["check"] for e in saved[:5]] == result["checks"]
        samples = {e["alpha"]: e for e in saved[5:]}
        for point in result["trace"]:
            sample = samples[point["alpha"]]
            n = len(sample["names"])
            assert dict(zip(sample["names"], sample["values_then_rows"][:n])) == point["values"]
            assert max(sample["values_then_rows"][n:]) == point["values"]["iptm"]
            if point["slopes"] is not None:
                assert sample["slopes_then_rows"][n + point["winner"]] == point["slopes"]["iptm"]
        origin = seam.s.mean(0, keepdim=True), seam.z.mean((0, 1), keepdim=True)
        delta = seam.s - origin[0], seam.z - origin[1]
        for name in SCORES:

            def score(s, z, name=name):
                return confidence_from_seam(model, *seam._replace(s=s, z=z), name)

            total = _integral(score, name, origin, delta, 5)
            assert result["rules"]["5"]["sum"][name] == pytest.approx(total, abs=1e-5)
        slopes = {p["alpha"]: p["slopes"] for p in result["trace"]}
        for check in result["checks"]:
            assert slopes[check["alpha"]] == pytest.approx(check["reverse"], abs=1e-5)
        end = result["trace"][-1]["values"]
        for control in ("fixed_contacts", "fixed_errors"):
            assert end[control] == pytest.approx(end["gpde"], abs=1e-5)
        assert model.confidence_head.stop_gradient
    finally:
        torch.set_num_threads(threads)


def test_cache_separates_inputs(example, tmp_path):
    model, feats, opts = example
    for change in (
        {},
        {"dataset": "other"},
        {"chains": {"B": "XX", "A": "X"}},
        {"chains": {"A": "Y", "B": "XX"}},
        {"msa_mode": "all"},
        {"checkpoint_id": "other"},
        {"seed": 123},
        {"sample_index": 1},
    ):
        forward_trunk(model, feats, **(opts | change), cache_dir=tmp_path)
    feats["msa"][0, 0] = 9
    forward_trunk(model, feats, **opts, cache_dir=tmp_path)
    assert model.calls == 9 and len(list(tmp_path.glob("*.pt"))) == 9


@pytest.mark.parametrize("name", SCORES)
def test_gradient_contract(example, name):
    model, feats, opts = example
    seam = forward_trunk(model, feats, **opts)
    for t in seam[:4]:
        t.requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        score = confidence_from_seam(model, *seam, name)
    assert score.shape == () and score.isfinite() and score.dtype == torch.float32
    di, ds, dz, dx = torch.autograd.grad(score, seam[:4], allow_unused=True)
    assert di is None and dx is None
    assert dz.isfinite().all() and dz.norm() > 0
    if name == "plddt_interface":
        assert ds.isfinite().all() and ds.norm() > 0
        assert ds[2].count_nonzero() == 0
    else:
        assert ds is None
    if name == "pae_interface":
        assert dz.abs().sum(-1).nonzero().tolist() == [[0, 1], [1, 0]]
    if name == "gpde":
        # First half of z cannot influence PDE directly in the mock.
        assert dz[..., :64].norm() > 0
    assert model.confidence_head.stop_gradient


def test_reductions_and_errors(example):
    model, feats, opts = example
    seam = forward_trunk(model, feats, **opts)
    seam.s.zero_()
    seam.z.zero_()
    for name in ("gpde", "complex_pde", "pae_interface"):
        assert confidence_from_seam(model, *seam, name).item() == pytest.approx(16)
    assert confidence_from_seam(model, *seam, "plddt_interface").item() == pytest.approx(50)
    with pytest.raises(ValueError, match="Unknown score"):
        confidence_from_seam(model, *seam, "unknown")
    with pytest.raises(TypeError, match="FP32"):
        confidence_from_seam(model, *seam._replace(z=seam.z.bfloat16()), "iptm")
    with pytest.raises(IndexError, match="sample"):
        forward_trunk(model, feats, **opts, sample_index=2)
    with torch.inference_mode(), pytest.raises(ValueError, match="inference_mode"):
        forward_trunk(model, feats, **opts)
    assert not model.confidence_head._forward_pre_hooks
    other = forward_trunk(model, feats, **opts, sample_index=1)
    for name in ("pae_interface", "plddt_interface"):
        with pytest.raises(ValueError, match="inter-chain"):
            confidence_from_seam(model, *other, name)
        assert model.confidence_head.stop_gradient
    other.meta["has_frame"].zero_()
    with pytest.raises(ValueError, match="frame"):
        confidence_from_seam(model, *other, "iptm")
