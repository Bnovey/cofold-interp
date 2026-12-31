"""End-to-end accounting on synthetic joint inputs and independent path checks."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from igv import feature_ig, protenix_gate, sae, sae_ig  # noqa: E402


def fixture():
    rng = torch.Generator().manual_seed(7)
    s = torch.randn(3, 2, generator=rng)
    z = torch.randn(3, 3, 3, generator=rng)
    model = sae.TopKSAE(torch.randn(7, generator=rng), torch.arange(1, 8).float(), 12, 4, seed=0)
    return model.eval().requires_grad_(False), s, z


def test_integrate_and_decompose_all_pairs(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    capture = runpy.run_path(str(scripts / "28_integrate_pair.py"))["Gradients"]()
    model, s, z = fixture()
    # Include diagonal and asymmetric terms. Credit depends on both endpoints.
    weights = torch.arange(27).reshape_as(z).float() / 27

    def score(s, z):
        return (weights * z.square()).sum()

    row = protenix_gate.check_score(
        score, "iptm", SimpleNamespace(s=s, z=z), float(score(s, z)), adaptive=True, project=capture
    )
    assert row["status"] == "PASS"
    grads = dict(zip(("primary", "refined"), capture.grids, strict=True))
    sums = {key: row["adaptive"][key]["ig_sum"] for key in grads}
    report, signed = sae_ig.attribute(model, s, z, grads, sums, chunk_size=2)
    assert report["pairs"] == 9
    z0 = z.mean((0, 1))
    s0 = s.mean(0)
    full = torch.cat([s[:, None, :].expand(3, 3, 2), s[None, :, :].expand(3, 3, 2), z], dim=-1)
    c0 = model.encode(torch.cat((s0, s0, z0)))
    delta_c = model.encode(full).double() - c0.double()
    native_decoder = model.decoder.double() * model.scale.double()
    for key, g in grads.items():
        torch.testing.assert_close(g, (weights * (z + z0)).double(), atol=2e-6, rtol=2e-6)
        ref = feature_ig.decompose(z - z0, delta_c, native_decoder[:, 4:], g)
        torch.testing.assert_close(signed[key], ref.features.sum((0, 1)), rtol=1e-5, atol=1e-6)
        local = ref.summary(row["span"])["residual_l1_fraction"]
        t = report["grids"][key]
        assert t["local_l1_residual_fraction"] == pytest.approx(local, abs=1e-6)
        assert t["max_pair_error"] < 1e-12
        err = abs(float(ref.residual.sum()))
        assert t["signed_residual_fraction"] == pytest.approx(
            err / (err + float(ref.features.sum((0, 1)).abs().sum())), abs=1e-6
        )
    assert max(report["relative_l1_drift"].values()) < 1e-5


def test_inconclusive_drift_and_rejected_mismatches():
    model, s, z = fixture()
    g = torch.ones_like(z, dtype=torch.double)
    d = z - z.mean((0, 1))
    grads = {"primary": g, "refined": g * 2}
    sums = {key: float((d * grad).sum()) for key, grad in grads.items()}
    result, _ = sae_ig.attribute(model, s, z, grads, sums)
    assert result["residual_check"] == "INCONCLUSIVE"
    assert result["relative_l1_drift"]["features"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="native integral"):
        sae_ig.attribute(model, s, z, grads, dict(sums, primary=2.0))
    with pytest.raises(ValueError, match="two full"):
        sae_ig.attribute(model, s, z, {"primary": g}, sums)
    assert sae_ig.fraction(0, 0) is None


def test_signed_cancellation_cannot_hide_local_error():
    # One feature copies the single value at i into the z reconstruction.
    s = torch.tensor([[0.0], [2.0]])
    z = torch.tensor([[[0.0], [2.0]], [[2.0], [0.0]]])
    model = sae.TopKSAE(torch.zeros(3), torch.ones(3), 1, 1, seed=0)
    with torch.no_grad():
        model.encoder.copy_(torch.tensor([[1.0, 0.0, 0.0]]))
        model.decoder.copy_(torch.tensor([[0.0, 0.0, 1.0]]))
    g = torch.tensor([[[1.0], [1.0]], [[2.0], [1.0]]])
    gradients = dict(primary=g, refined=g)
    result, _ = sae_ig.attribute(model.eval(), s, z, gradients, dict(primary=1.0, refined=1.0))
    t = result["grids"]["primary"]
    assert t["signed_residual_fraction"] == 0
    assert t["local_l1_residual_fraction"] == pytest.approx(4 / 9)
    assert result["residual_check"] == "PASS"


def test_full_rank_pca_explains_all_pair_changes(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    cls = runpy.run_path(str(scripts / "29_sae_ig.py"))["JointPCA"]
    rng = torch.Generator().manual_seed(38)
    x = torch.randn(100, 7, generator=rng, dtype=torch.double)
    model = cls(x, [2, 2, 3], 7).eval()
    _, s, z = fixture()
    s, z = s.double(), z.double()
    g = torch.randn(z.shape, generator=rng, dtype=torch.double)
    total = float((g * (z - z.mean((0, 1)))).sum())
    result, _ = sae_ig.attribute(
        model, s, z, dict(primary=g, refined=g), dict(primary=total, refined=total)
    )
    for t in result["grids"].values():
        assert t["local_l1_residual_fraction"] < 1e-12
        assert t["feature_sum"] == pytest.approx(total)
