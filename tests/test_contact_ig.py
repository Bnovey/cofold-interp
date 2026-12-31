"""Validate the contact integral independently using autograd on one pair at a time."""

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_cross_pair_integral_is_individual_not_double_counted():
    torch = pytest.importorskip("torch")
    from igv import contact_ig

    with torch.random.fork_rng():
        torch.manual_seed(73)
        head = SimpleNamespace(linear=torch.nn.Linear(4, 5).double().requires_grad_(False))
        z = torch.randn(4, 4, 4, dtype=torch.double)
    bins = torch.tensor([1.0, 7.0, 8.0, 9.0, 11.0])

    def native(x):
        logits = head.linear(x)
        return (logits + logits.transpose(0, 1)).softmax(-1)[:, :, :2].sum(-1)

    ij = contact_ig.cross_pairs(torch.tensor([1, 1, 2, 2]))
    g, sums, report = contact_ig.integrate(head, z, ij, bins, native(z))
    assert report["pairs"] == 4
    start = z.mean((0, 1)).expand_as(z)
    assert sums["refined"] == pytest.approx(float((native(z) - native(start))[ij].sum()))
    nodes, weights = np.polynomial.legendre.leggauss(16)
    ref = torch.zeros_like(z)
    for a, b in zip(*ij, strict=True):
        for t, w in zip(nodes, weights, strict=True):
            x = torch.lerp(start, z, float((t + 1) / 2)).requires_grad_()
            ref += torch.autograd.grad(native(x)[a, b], x)[0] * float(w / 2)
    for v in g.values():
        torch.testing.assert_close(v, ref, atol=1e-10, rtol=1e-9)
    with pytest.raises(ValueError):
        contact_ig.cross_pairs(torch.tensor([1, 1, 2]))


def test_signed_overlap_and_permutation_baseline():
    torch = pytest.importorskip("torch")
    from igv.contact_ig import rank, overlap

    x = torch.tensor([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0], [0.0, 0.0, 1.0]])
    y = torch.tensor([[1.0, -2.0, 0.0], [1.0, 0.0, 3.0], [1.0, 0.0, 2.0]])
    a, b = rank(x, 2), rank(y, 2)
    r = overlap(a, b, 3)
    assert r["eligible"] == 2
    assert r["shared"] == 0.75
    assert r["sign_agreement"] == pytest.approx(2 / 3)
    perms = [
        overlap(a, rank(y[[*perm, 2]], 2), 3)["shared"] for perm in itertools.permutations([0, 1])
    ]
    assert r["permuted"] == np.mean(perms)


def test_contact_results():
    folder = Path(__file__).resolve().parents[1] / "results/stage1"
    results = json.loads((folder / "contact_ig.json").read_text())["results"]
    ref = json.loads((folder / "validation_ig.json").read_text())["results"]
    assert list(results) == list(ref)
    for code, r in results.items():
        count = (ref[code]["tokens"] // 2) ** 2
        assert r["checks"]["pairs"] == count
        assert max(r["checks"]["max_pair_error"].values()) <= 1e-6
        assert r["checks"]["replay_error"] <= 1e-5
        choices = r["structure"]["assignments"]
        assert set(choices) == {"AB", "BA"}
        assert r["structure"]["selected"] == max(choices, key=lambda k: choices[k]["dockq"])
        for a in choices.values():
            assert 0 < a["positives"] < a["resolved"] <= count
            assert a["prevalence"] == a["positives"] / a["resolved"]
            assert 0 <= a["average_precision"] <= 1 and 0 <= a["dockq"] <= 1
        assert set(r["metrics"]) == set(ref[code]["metrics"])
        for k, m in r["metrics"].items():
            assert max(m["relative_l1_drift"].values()) < 0.05
            assert "residual_check" not in m
            if k != "pca32":
                assert 0 < m["overlap"]["eligible"] <= count
                for name in ("shared", "permuted", "sign_agreement"):
                    assert 0 <= m["overlap"][name] <= 1
            for g, values in m["grids"].items():
                assert values["max_pair_error"] <= 1e-10
                assert values["feature_sum"] + values["residual_sum"] == pytest.approx(
                    r["metrics"]["pca32"]["grids"][g]["native_sum"], abs=1e-9
                )
            if k in ref[code]["reductions"]:
                for g, controls in r["reductions"][k].items():
                    for key, value in controls.items():
                        expected = (
                            1
                            - m["grids"][g]["residual_l1"]
                            / r["metrics"][key]["grids"][g]["residual_l1"]
                        )
                        assert value == pytest.approx(expected)
