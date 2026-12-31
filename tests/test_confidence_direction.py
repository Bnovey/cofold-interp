"""Check direction calls, independent interventions and replay identity."""

import json
from pathlib import Path
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return runpy.run_path(str(ROOT / "scripts/37_confidence_direction.py"))


def test_winner_can_reverse_the_sign(script):
    import torch

    def read(z):
        return torch.stack([0.5 - 0.2 * z, 0.1 + 0.6 * z])

    prior = dict(predicted=-0.2, actual=0.2)
    points = script["trace"](read, torch.tensor(0.0), torch.tensor(1.0), 0.5, 0, prior, -0.2)
    assert [p["fraction"] for p in points] == [0.1, 0.5, 1.0]
    assert [p["original_frame_shift"] for p in points] == pytest.approx(
        [-0.02, -0.1, -0.2], abs=1e-7
    )
    assert points[0]["winner"] == 0
    assert points[-1]["winner"] == 1
    assert points[-1]["local_agrees"] is False
    with pytest.raises(ValueError, match="reproduce"):
        script["trace"](
            read, torch.tensor(0.0), torch.tensor(1.0), 0.5, 0, dict(prior, actual=-0.2), -0.2
        )


def test_near_zero_handling(script):
    compare = script["agrees"]
    assert compare(1e-5, 0.01) is None
    assert compare(0.2, -1e-5) is None
    assert compare(-0.02, 0.01) is False
    assert compare(-0.01, -0.02) is True
    with pytest.raises(ValueError, match="Nonfinite"):
        compare(float("nan"), 0.2)


def test_direction_report_covers_every_original_pick():
    folder = ROOT / "results/stage1"
    prev = json.loads((folder / "confidence_checks.json").read_text())["results"]
    results = json.loads((folder / "confidence_direction.json").read_text())["results"]
    assert tuple(results) == tuple(prev)

    def sign(x, y):
        return None if abs(x) <= 1e-5 or abs(y) <= 1e-5 else (x > 0) == (y > 0)

    for code, case in results.items():
        assert case["base"] == prev[code]["native"]
        assert set(case["models"]) == {"4", "6"}
        for name, model in case["models"].items():
            prior = prev[code]["models"][name]["resets"]
            assert model.keys() == prior.keys()
            for kind, group in model.items():
                assert len(group) == 3
                for row, orig in zip(group, prior[kind], strict=True):
                    assert row["feature"] == orig["feature"]
                    assert row["ig"] == orig["predicted"]
                    assert row["full_actual"] == orig["actual"]
                    assert row["ig_agrees"] == orig["agree"]
                    assert row["local_agrees"] == sign(row["local"], row["full_actual"])
                    if kind != "ig":
                        continue
                    steps = row["steps"]
                    assert [s["fraction"] for s in steps] == [0.1, 0.5, 1.0]
                    assert steps[-1]["actual"] == pytest.approx(row["full_actual"], abs=1e-7)
                    for step in steps:
                        assert step["original_frame_shift"] <= step["actual"]
                        if step["winner"] == case["frame"]:
                            assert step["original_frame_shift"] == step["actual"]
                        for key in ("ig", "local"):
                            assert step[key + "_agrees"] == sign(
                                step["fraction"] * row[key], step["actual"]
                            )
