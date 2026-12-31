"""Synthetic and saved-result checks for the unresolved confidence selections."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stage1"
STAGES = ("patterns", "pattern_checks", "competition", "cues")


@pytest.fixture
def runners(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return [
        runpy.run_path(str(ROOT / f"scripts/{n}_confidence_{s}.py"))
        for n, s in enumerate(STAGES, 41)
    ]


def test_geometry_direction_and_ridge_exclusion(runners):
    p = runners[0]
    xyz = np.zeros((24, 3))
    xyz[:, 0] = np.arange(24) * 5
    ann = p["annotations"]("AL" * 6, np.repeat([1, 2], 12), xyz)
    assert ann["combination"][[1, 24]].tolist() == ["AL", "LA"]
    assert ann["distance"][[0, 1, 3, 9, 12]].tolist() == [-1, 5, 15, 40, 40]
    assert ann["first_depth"][0] == 4 and ann["second_depth"][5] == 0
    assert ann["offset"][12] == "across"
    blocks = p["design"]({k: ann for k in "abcd"})
    maps = {k: np.eye(24).reshape(-1, 1) + i for i, k in enumerate("abcd")}
    _, c, pred = next(p["rotations"](blocks, maps))
    maps[c] *= 99
    assert np.array_equal(pred, next(p["rotations"](blocks, maps))[2])
    # One-hot ridge has an explicit solution here since counts are balanced.
    x = blocks[c]["first_aa"]
    y = np.asarray(x @ np.array([[0.0], [2.0]]))
    fit = p["predict"](x, y, x)
    np.testing.assert_allclose(fit, 1 + (y - 1) * 288 / 388)
    assert p["scramble"](y, y)[0] < 0.9
    assert p["structure"](y[:, 0]) == dict(row=1, column=0, pair=0)


def test_distance_matching_and_encoder_replacements(runners):
    import torch
    from types import SimpleNamespace
    from igv.sae import TopKSAE

    _, checks, _, _ = runners
    labels = dict(
        distance=np.array([-1, 5, 10, 35, 40, 15]),
        combination=np.array(["AL"] * 4 + ["AA", "AL"]),
        offset=np.array(["0", "+1", "+1", "+1", "+1", "across"]),
        chain=np.array(["within"] * 5 + ["across"]),
    )
    out = checks["distance_check"](np.array([99.0, 1, 3, 8, 100, 2]), labels)
    assert out["within"]["matched"] == 1 and out["within"]["difference"] == 6
    assert out["across"]["difference"] is None and out["across"]["thin"]
    gen = torch.Generator().manual_seed(19)
    s = torch.randn((6, 2), generator=gen)
    z = torch.randn((6, 6, 2), generator=gen)
    model = TopKSAE(torch.zeros(6), torch.ones(6), 8, 3, seed=4).requires_grad_(False)

    def explicit(first, second, pair):
        x = torch.stack(
            [torch.cat((first[i], second[j], pair[i, j])) for i in range(6) for j in range(6)]
        )
        return model.encode(x).double()

    orig = explicit(s, s, z)
    idx = int(orig.var(0).argmax())
    y = orig[:, idx]
    errors = checks["probe"](SimpleNamespace(s=s, z=z), [model], [f"0/{idx}"], y.numpy()[:, None])
    avg = s.mean(0).expand_as(s)
    for name, args in dict(
        first=(avg, s, z),
        second=(s, avg, z),
        singles=(avg, avg, z),
        pair=(s, s, z.mean((0, 1)).expand_as(z)),
    ).items():
        delta = explicit(*args)[:, idx] - y
        assert errors[f"0/{idx}"]["errors"][name] == pytest.approx(
            float(delta.square().sum() / ((y - y.mean()) ** 2).sum())
        )


def test_thresholds_against_explicit_competitors_and_missing_lysine(runners):
    import torch

    comp = runners[2]
    s = torch.tensor([[1, 4, 6, 3], [1, 1, 2, 4], [-3, -4, -2, -1.0]])
    ids = [0, 3, 2, 1]
    for k in (1, 2, 3):
        expected = torch.stack(
            [torch.cat((s[:, :i], s[:, i + 1 :]), 1).topk(k).values[:, -1] for i in ids], 1
        )
        assert torch.equal(comp["cutoffs"](s, ids, k), expected.relu())
    labels = dict(
        first_aa=np.array(["A", "L"]), second_aa=np.array(["L", "A"]), offset=np.array(["+1", "-1"])
    )
    row = comp["describe"](labels, *([np.ones(2)] * 3))
    assert row["with_K"] is row["rank"] is row["drop"] is None


def test_cue_selection_cannot_use_excluded_case(runners):
    cues = runners[3]
    x = np.array([[1.0, 5], [3, 5], [7, 2], [7, 8]])
    np.testing.assert_allclose(
        cues["residual"](x, ["x", "x", "y", "y"]), [[-1, 0], [1, 0], [0, -3], [0, 3]]
    )
    scores = {c: dict(a=[-0.45, -0.6], b=[0.4, 0.4]) for c in "abc"}
    scores["d"] = dict(a=[0.2, -0.6], b=[0.99, 0.99])
    row = cues["choose"](scores, "d", 0, 1, "clear")
    assert row["cue"] == "a" and row["sign"] == -1 and not row["passes"]
    scores["d"]["a"][0] = -0.45
    assert cues["choose"](scores, "d", 0, 1, "clear")["shared"]
    assert not cues["choose"](scores, "d", 0, 1, "weak")["shared"]


def load(stage):
    return json.loads((OUT / f"confidence_{stage}.json").read_text())


def test_frozen_inputs_and_results():
    prior = load("matching")["results"]
    patterns, checks, comp, cues = map(load, STAGES)
    for n, name in enumerate(STAGES, 41):
        prov = load(name + ".json.prov")
        assert prov["arm"]["split"] == "validation"
        for p in [
            ROOT / f"scripts/{n}_confidence_{name}.py",
            ROOT / f"notes/CONFIDENCE_{name.upper()}_PROTOCOL.md",
            OUT / "confidence_matching.json",
            OUT / "confidence_patterns.json" if n != 41 else OUT / "confidence_matches.json",
        ]:
            assert prov["inputs"][p.name] == sha256(p.read_bytes()).hexdigest()
        assert tuple(load(name)) == tuple(prior) == ("4DJG", "1UDV", "4RZK", "5Z28")
    outcomes = Counter()
    for code, case in patterns.items():
        expected = {
            p["source"]: p["target"]
            for p in prior[code]["pairs"]
            if "local" in p["methods"] and not prior[code]["profiles"][p["source"]]["useful"]
        }
        assert {p["source"]: p["target"] for p in case["pairs"]} == expected
        passed = set()
        for name in expected:
            x = case["profiles"][name]
            assert sum(x["variation"].values()) == pytest.approx(1)
            assert x["r2"]["full"] == x["folds"][code]
            success = (
                x["folds"][code] >= max(0.25, x["control"] + 0.1)
                and sum(v >= 0.25 for v in x["folds"].values()) >= 3
            )
            assert x["passes"] == success
            if success:
                passed.add(name)
                outcomes[checks[code]["effects"][name]["winner"]] += 1
        assert set(cues[code]) == set(expected) - passed
        assert set(checks[code]["effects"]) == passed.union(
            {"1/47", "0/366"} if code == "4RZK" else set()
        )
        for name, row in checks[code]["effects"].items():
            assert row["actual"] == pytest.approx(prior[code]["effects"][name]["actual"], abs=1e-7)
            assert row["error"] == pytest.approx(abs(row["actual"] - row["prediction"]))
            assert row["same_sign"] == (row["actual"] * row["prediction"] > 0)
        for row in comp[code].values():
            a, b = row["without_K"], row["with_K"]
            assert row["drop"]["margin"] == pytest.approx(
                (a["raw"] - a["threshold"]) - (b["raw"] - b["threshold"])
            )
            assert row["rank"] == 1 + sum(v < b["mean"] for v in row["mean_by_type"].values())
        for row in cues[code].values():
            assert row["passes"] == all(row["sign"] * v >= 0.2 for v in row["source_r"].values())
    assert outcomes == dict(prediction=3, shift=3, tie=1)
