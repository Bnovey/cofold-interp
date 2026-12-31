"""Controls for Stage 0 pair subspaces on the adaptive integration path."""

from types import SimpleNamespace

import pytest

from igv.protenix_gate import check_score
from igv.subspace_ig import PairSubspaces, pca_basis, projection_status

torch = pytest.importorskip("torch")


def test_pca_uses_centered_variation_and_checks_rank():
    x = torch.tensor([[1.0, 100.0], [2.0, 100.0], [0.0, 100.0]])
    assert pca_basis(x, 1).abs().tolist() == [[1.0, 0.0]]
    with pytest.raises(ValueError, match="rank"):
        pca_basis(x, 2)
    with pytest.raises(ValueError, match="orthonormal"):
        PairSubspaces({"bad": torch.ones(1, 2)})


def test_zero_displacement_channel_still_contributes_after_projection():
    # The original elementwise IG is zero. Its two projections cancel.
    basis = torch.ones(1, 2, dtype=torch.double) / 2**0.5
    project = PairSubspaces({"diag": basis})
    z = torch.tensor([[[2.0, 0.0]]])
    maps = project({"z": z}, {"z": z.flip(-1)})
    assert maps["diag/projected"].item() == pytest.approx(2.0)
    assert maps["diag/residual"].item() == pytest.approx(-2.0)
    assert project.summarize(maps)["diag"]["residual_pair_fraction"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="z-only"):
        project({"z": z, "s": z}, {"z": z})


def test_rotation_and_chunking_preserve_each_directed_pair():
    rng = torch.Generator().manual_seed(1)
    z, g = torch.randn(2, 3, 3, 4, generator=rng, dtype=torch.double)
    b = torch.eye(4, dtype=torch.double)[:2]
    rot = b.new_tensor([[0.6, -0.8], [0.8, 0.6]])
    first = PairSubspaces({"d": b}, chunk_size=2)({"z": z}, {"z": g})
    second = PairSubspaces({"d": rot @ b})({"z": z}, {"z": g})
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first["d/projected"], (z[..., :2] * g[..., :2]).sum(-1))
    torch.testing.assert_close(first["d/residual"], (z[..., 2:] * g[..., 2:]).sum(-1))


def test_accepted_panels_only_and_separate_status():
    seam = SimpleNamespace(
        s=torch.ones(2, 1), z=torch.tensor([[[0.0, 0.0], [2.0, 4.0]], [[2.0, 4.0], [0.0, 0.0]]])
    )

    def score(s, z):
        return (z[0, 1, 0] - 1.3).abs() - z[1, 0, 1] * 0.05

    project = PairSubspaces({"x": torch.eye(2)[:1]})
    row = check_score(score, "iptm", seam, 0.5, adaptive=True, project=project)
    plain = check_score(score, "iptm", seam, 0.5, adaptive=True)
    assert row["adaptive"]["discarded"]
    assert projection_status(row) == "PASS"
    for grid in ("primary", "refined"):
        assert row["adaptive"][grid] == plain["adaptive"][grid]
        sums = row["adaptive"]["projection"][grid]["x"]
        assert sums["projected_sum"] == pytest.approx(0.4, abs=0.003)
        assert sums["residual_sum"] == pytest.approx(-0.1)
    proj = row["adaptive"]["projection"]
    proj["stability"]["x/residual"]["relative_l1"] = None
    assert projection_status(row) == "INCONCLUSIVE"
    proj["stability"]["x/residual"]["relative_l1"] = 0.05
    assert projection_status(row) == "FAIL"
    proj["stability"]["x/residual"]["relative_l1"] = 0.001
    proj["refined"]["x"]["projected_sum"] += 0.01
    assert projection_status(row) == "FAIL"
    assert row["status"] == "PASS"
