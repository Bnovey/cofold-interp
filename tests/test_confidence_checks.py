"""Feature resets at the frozen ipTM boundary, independent of contact inputs."""

import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return runpy.run_path(str(ROOT / "scripts/36_confidence_checks.py"))


def test_adaptive_basis_keeps_negative_coefficients(script):
    import torch

    basis = script["AdaptivePCA"](
        torch.zeros(48), torch.ones(48), torch.eye(48, dtype=torch.double)
    )
    x = torch.arange(-30, 18).float()[None, :]
    codes = basis.encode(x)
    assert torch.count_nonzero(codes) == 32
    assert codes[0, 0] == -30 and codes[0, -1] == 17
    assert codes.abs().sum() == x.abs().topk(32).values.sum()


def test_linear_score_reset_retains_error_and_matches_signed_attribution(script):
    import torch
    from igv.sae import TopKSAE

    rng = torch.Generator().manual_seed(91)
    s = torch.randn(4, 3, generator=rng)
    z = torch.randn(4, 4, 2, generator=rng)
    g = torch.randn(z.shape, generator=rng, dtype=torch.double)
    model = (
        TopKSAE(torch.ones(8) * 0.13, torch.arange(1, 9).float(), 18, 5, seed=11)
        .eval()
        .requires_grad_(False)
    )
    seam = SimpleNamespace(s=s, z=z, meta=dict(asym_id=torch.tensor([0, 0, 1, 1])))
    errors, signed, activity, norms = script["diagnose"](model, seam, {"refined": g})

    def score(x):
        return float((g * x).sum())

    assert errors["refined"]["total"] > 1
    rows = script["shifts"](model, seam, score, score(z), signed, activity, norms, 42)
    for group in rows.values():
        for row in group:
            assert row["actual"] == pytest.approx(row["predicted"], abs=1e-5)
    for a, b in zip(rows["ig"], rows["control"], strict=True):
        assert a["norm"] == pytest.approx(b["norm"])
    assert {r["feature"] for r in rows["ig"]}.isdisjoint(r["feature"] for r in rows["control"])


def test_confidence_report_matches_pilot():
    folder = ROOT / "results/stage1"
    pilot = json.loads((folder / "validation_ig.json").read_text())["results"]
    results = json.loads((folder / "confidence_checks.json").read_text())["results"]
    assert list(results) == list(pilot)
    for code, case in results.items():
        assert case["native"] == pytest.approx(pilot[code]["native"]["native"], abs=1e-5)
        models = case["models"]
        assert set(models) == {"4", "6", "pca32", "adaptive_pca", "completed_pca"}
        assert (
            32
            <= models["adaptive_pca"]["directions"]
            <= models["completed_pca"]["directions"]
            == 896
        )
        for name, model in models.items():
            assert set(model["errors"]) == {"primary", "refined"}
            for grid, err in model["errors"].items():
                assert err["within"] + err["cross"] == pytest.approx(err["total"])
                if name in pilot[code]["metrics"]:
                    assert err["total"] == pytest.approx(
                        pilot[code]["metrics"][name]["grids"][grid]["residual_l1"]
                    )
            if name not in ("4", "6"):
                continue
            resets = model["resets"]
            assert set(resets) == {"ig", "control", "activity"}
            for group in resets.values():
                assert len({r["feature"] for r in group}) == 3
                for r in group:
                    assert 0 <= case["native"] + r["actual"] <= 1
                    unresolved = min(abs(r["actual"]), abs(r["predicted"])) <= 1e-5
                    assert r["agree"] == (None if unresolved else r["actual"] * r["predicted"] > 0)
            for a, b in zip(resets["ig"], resets["control"], strict=True):
                assert a["norm"] == pytest.approx(b["norm"])
