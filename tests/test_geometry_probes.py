from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from igv import geometry_probes as gp
from igv.subspace_ig import PairSubspaces

torch = pytest.importorskip("torch")


def test_structural_labels_are_directional_and_use_fixed_coords():
    pytest.importorskip("Bio")
    xyz = torch.tensor([[[0.0, 0, 0], [3.0, 0, 0], [30.0, 0, 0]]])
    meta = {
        "atom_to_token_idx": torch.arange(3),
        "asym_id": torch.tensor([0, 1, 1]),
        "distogram_rep_atom_mask": torch.ones(3),
    }
    seam = SimpleNamespace(meta=meta, z=torch.arange(9).reshape(3, 3, 1), x_pred=xyz)
    features, labels = gp.observations(seam, "AAA", ["C"] * 3)
    assert features[:, 0].tolist() == [1, 2, 3, 5, 6, 7]
    assert labels[:, 0].tolist() == [3, 30, 3, 27, 30, 27]
    assert labels[1, 1] > 0 and labels[1, 2] == 0
    torch.testing.assert_close(labels[1, 1:], labels[4, 1:].flip(0))
    meta["atom_to_token_idx"] = torch.tensor([0, 2, 1])
    with pytest.raises(ValueError, match="representative"):
        gp.observations(seam, "AAA", ["C"] * 3)


def test_rank_and_ridge_generalization():
    rng = torch.Generator().manual_seed(23)
    x = torch.randn(120, 12, generator=rng, dtype=torch.double)
    y = 3 + x[:, :3] * 5
    fit = gp.fit([(x[:100], y[:100])])
    assert fit.bases["combined"].shape == fit.bases["random"].shape == (8, 12)
    PairSubspaces(fit.bases)
    assert all(v["r2"] > 0.99 for v in fit.evaluate(x[100:], y[100:]).values())
    assert all(v["spearman"] is None for v in fit.evaluate(x[100:], y[100:] * 0).values())
    with pytest.raises(ValueError, match="independent"):
        gp.fit([(x, y * 0)])


def test_residual_ratio_uses_native_variance_and_preserves_cancellation():
    project = PairSubspaces({"d": torch.eye(2)[:1]})
    inside = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
    maps = {"d/projected": inside, "d/residual": -0.75 * inside}
    stats = project.summarize(maps)["d"]
    assert stats["residual_variance_ratio"] == pytest.approx(9)
    assert stats["residual_pair_fraction"] == pytest.approx(3 / 7)
    maps["d/residual"] = -inside
    assert project.summarize(maps)["d"]["residual_variance_ratio"] is None


def test_gate_requires_all_targets_measurements_grids_and_primary_score():
    names = ("a", "b", "c")
    split = {"combined": dict(residual_variance_ratio=0.1, residual_pair_fraction=0.1)}
    native = dict(
        status="PASS", adaptive=dict(projection={"primary": split, "refined": deepcopy(split)})
    )
    row = dict(
        probes={k: {"spearman": 0.5} for k in gp.LABELS},
        iptm=dict(split_status="PASS", native=native),
    )
    results = {n: deepcopy(row) for n in names}
    assert gp.residual_decision(results, names)["status"] == "PASS"
    assert gp.residual_decision(results, names + ("d",))["status"] == "INCONCLUSIVE"
    results["c"]["iptm"]["native"]["adaptive"]["projection"]["primary"]["combined"][
        "residual_pair_fraction"
    ] = 0.099
    results["a"]["probes"]["distance"]["spearman"] = None
    results["b"]["gpde"] = results["b"].pop("iptm")
    assert len(gp.residual_decision(results, names)["reasons"]) == 3
    results["a"]["probes"]["distance"]["spearman"] = np.nan
    assert len(gp.residual_decision(results, names)["reasons"]) == 3
