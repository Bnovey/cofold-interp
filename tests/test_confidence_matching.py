"""Independent checks of cross-fit map matching and confidence replay summaries."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stage1"


def test_search_only_sees_other_cases_and_handles_ties(monkeypatch):
    torch = pytest.importorskip("torch")
    from igv import confidence_matching as cm

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    assign = runpy.run_path(str(ROOT / "scripts/39_confidence_matching.py"))["assignments"]
    x = torch.arange(40).float()
    left = torch.stack([x, x.flip(0), torch.ones_like(x)], 1)
    right = torch.stack([x.flip(0), x, x], 1)
    original = left.double()
    stats = cm.map_stats(original, right)
    assert torch.equal(original, left.double())
    assert stats["corr"][0].tolist() == pytest.approx([-1, 1, 1])
    cases = {k: stats for k in "abc"}
    cases["d"] = cm.map_stats(left, right.flip(0))
    picks = {
        "d": {
            k: dict(seed=s, groups=dict(local=[dict(feature=0)], activity=[dict(feature=0)]))
            for s, k in enumerate(("4", "6"))
        }
    }
    forward, reverse = assign(picks, cases)["d"]
    assert forward["match"] == 1 and forward["runner_up"] == 2
    assert forward["methods"] == ["local", "activity"]
    assert forward["ambiguous"] and forward["reciprocal"]
    assert reverse["match"] == 1
    held = cm.evaluate(forward, cases["d"], 0, 0)
    assert held["held_r"] == pytest.approx(-1)
    assert held["reason"] == "controls"
    assert cm.search([stats], 0, 2) == dict(missing="query")
    sparse = left.clone()
    sparse[:21, 0] = 0
    assert cm.evaluate(forward, cm.map_stats(sparse, right), 0, 0)["reason"] == "excluded_map"
    assert cm.search([stats, cm.map_stats(left, right * 0)], 0, 0) == dict(missing="candidate")


def test_sequence_predictors_and_residualization():
    pytest.importorskip("torch")
    from igv import confidence_matching as cm

    chain = np.repeat([2, 5], 30)
    with pytest.raises(ValueError, match="contiguous"):
        cm.annotations("A" * 30, np.tile([2, 5], 30))
    x = cm.annotations("AI" * 15, chain)
    assert x["offset"][[0, 1, 2, 5, 6, 23, 24, 30, 60, 60 * 24]].tolist() == [
        "0",
        "+1",
        "+2-5",
        "+2-5",
        "+6-23",
        "+6-23",
        "+24+",
        "across",
        "-1",
        "-24+",
    ]
    assert x["first_aa"][60] == "I" and x["second_aa"][60] == "A"
    labels = cm.labels_for_cases(dict(train=x, test=cm.annotations("AIV" * 10, chain)))
    train = (x["first_aa"] == "I").astype(float)
    new = cm.annotations("AIV" * 10, chain)["first_aa"]
    held = np.where(new == "I", 1.0, np.where(new == "V", 0.5, 0.0))
    report = cm.describe([(train, labels["train"])], (held, labels["test"]))
    assert report["best"] == "first_aa" and report["useful"]
    assert report["predictors"]["first_aa"]["held_r2"] == 1
    assert cm.adjust(held, held, labels["test"])["r"] is None
    noise = np.repeat([-1.0, 1.0], 1800)
    adjusted = cm.adjust(held + noise, held - noise, labels["test"])
    assert adjusted["r"] == pytest.approx(-1)
    assert not adjusted["shared"]


def test_swap_norm_shift_and_sign_rules(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    swap = runpy.run_path(str(ROOT / "scripts/40_confidence_swap.py"))
    x = torch.arange(36).double().reshape(6, 6)
    y = swap["shift"](x)
    idx = [2, 0, 1, 5, 3, 4]
    assert torch.equal(y, x[idx][:, idx])
    swapped, scale = swap["swap"](x, 2 * y)
    assert torch.equal(swapped, y) and scale == 0.5
    assert swap["swap"](x, 0 * y) == (None, None)
    for values, outcome in [
        ([1, -1], "both_preserved"),
        ([-1, 1], "both_reversed"),
        ([None, 1], "unknown"),
        ([0.00001, 1], "unresolved"),
        ([1, 1], "mixed"),
    ]:
        assert swap["outcome"]([1, -1], values) == outcome


def test_common_size_holds_all_four_edits_equal(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = runpy.run_path(str(ROOT / "scripts/40_confidence_swap.py"))
    changes = dict(a=torch.tensor([[1.0, 0.0]]), b=torch.tensor([[0.0, 2.0]]))
    vectors = dict(a=torch.tensor([2.0, 0.0]), b=torch.tensor([0.0, 3.0]))
    gradient = torch.tensor([[[1.0, -2.0], [2.0, -1.0]]])

    def read(x, d):
        delta = x[:, :, None] * d
        assert float(delta.norm()) == pytest.approx(2)
        return float((delta * gradient).sum())

    pair = dict(features=["a", "b"], original=[2.0, -6.0], swapped=[4.0, -12.0])
    result = script["common_size"](pair, changes, vectors, gradient, read)
    assert result["actual"] == result["linear"] == [[2.0, 4.0], [-4.0, -2.0]]
    assert result["actual_follows"] == "decoder"
    assert script["follows"](pair["original"], [[1, -1], [2, -2]]) == "map"
    assert script["follows"](pair["original"], [[1, 1], [2, -2]]) == "neither"


def load(name):
    return json.loads((OUT / f"confidence_{name}.json").read_text())


def test_frozen_matches_and_measured_results():
    plan, report, swap = map(load, ("matches", "matching", "swap"))
    picks, ranking = load("picks"), load("ranking")["results"]
    for name, files in [
        (
            "matches",
            [
                ROOT / "notes/CONFIDENCE_MATCHING_PROTOCOL.md",
                ROOT / "src/igv/confidence_matching.py",
                ROOT / "scripts/39_confidence_matching.py",
                OUT / "confidence_picks.json",
            ],
        ),
        ("matching", [OUT / "confidence_matches.json", OUT / "confidence_ranking.json"]),
        (
            "swap",
            [
                OUT / "confidence_matching.json",
                ROOT / "notes/CONFIDENCE_SWAP_PROTOCOL.md",
                ROOT / "notes/CONFIDENCE_SIZE_PROTOCOL.md",
                ROOT / "scripts/40_confidence_swap.py",
            ],
        ),
    ]:
        prov = load(name + ".json.prov")
        assert prov["arm"]["split"] == "validation"
        for path in files:
            assert prov["inputs"][path.name] == sha256(path.read_bytes()).hexdigest()

    assert (
        tuple(plan)
        == tuple(report["results"])
        == tuple(swap["results"])
        == ("4DJG", "1UDV", "4RZK", "5Z28")
    )
    signs, swaps, controls = {}, Counter(), Counter()
    for code, case in report["results"].items():
        repeated = set()
        described = set()
        for method in ("local", "activity"):
            selected = [p for p in case["pairs"] if method in p["methods"]]
            expected = [
                (seed, r["feature"])
                for seed, k in enumerate(("4", "6"))
                for r in picks[code][k]["groups"][method]
            ]
            assert sorted((p["seed"], p["query"]) for p in selected) == sorted(expected)
            counts = Counter(p["status"] for p in selected)
            summary = report["summary"][method]["cases"][code]
            assert summary["repeated"] == counts["clear"] + counts["repeated"]
            assert summary["weak"] == counts["weak"]
            assert summary["unsupported"] == 0
        for p, chosen in zip(case["pairs"], plan[code], strict=True):
            assert all(p[k] == v for k, v in chosen.items())
            assert min(p["positive"]) >= 20
            assert len({c["feature"] for c in p["controls"]} | {p["match"]}) == 11
            baseline = median(r for r in p["control_r"] if r is not None)
            repeat = p["search_r"] >= 0.5 and p["held_r"] >= 0.5 and p["held_r"] - baseline >= 0.2
            assert repeat == (p["status"] != "weak")
            assert (p["status"] == "clear") == (
                repeat and p["gap"] >= 0.05 and p["reverse"] == p["query"]
            )
            a, b = p["source"], p["target"]
            assert a == f"{p['seed']}/{p['query']}" and b == f"{1-p['seed']}/{p['match']}"
            pair = tuple(sorted([a, b]))
            effects = [case["effects"][k]["actual"] for k in pair]
            assert min(map(abs, effects)) > 1e-5
            sign = "same" if effects[0] * effects[1] > 0 else "opposite"
            assert sign == p["direction"]
            signs[code, pair] = (repeat, sign)
            if "local" in p["methods"]:
                if repeat:
                    repeated.add(pair)
                if case["profiles"][a]["useful"]:
                    described.add(a)
        for key, effect in case["effects"].items():
            seed, k = map(int, key.split("/"))
            groups = ranking[code][("4", "6")[seed]]["resets"]
            known = {
                r["feature"]: r["actual"]
                for name in ("local", "activity", "ig")
                for r in groups[name]
            }
            assert (effect["experiment"] == 38) == (k in known)
            if k in known:
                assert effect["actual"] == known[k]
        replay = swap["results"][code]
        assert sorted(repeated) == [tuple(row["features"]) for row in replay["swaps"]]
        assert described == set(replay["approximations"])
        for r in replay["swaps"]:
            assert r["original"] == pytest.approx(
                [case["effects"][k]["actual"] for k in r["features"]], abs=1e-7
            )
            assert r["scales"][0] * r["scales"][1] == pytest.approx(1)
            old, new = r["original"], r["swapped"]
            assert min(map(abs, new)) > 1e-5
            assert ("common_size" in r) == (old[0] * old[1] < 0)
            if "common_size" in r:
                grid = r["common_size"]
                assert min(grid["original_norms"]) == grid["size"]
                i = grid["original_norms"].index(grid["size"])
                assert grid["actual"][i][i] == old[i]
                assert grid["actual"][i][1 - i] == new[i]
            preserved = sum(a * b > 0 for a, b in zip(old, new, strict=True))
            swaps[old[0] * old[1] > 0, ("both_reversed", "mixed", "both_preserved")[preserved]] += 1
        for r in replay["approximations"].values():
            diff = abs(r["actual"] - r["label_reset"]) - abs(r["actual"] - r["shifted_reset"])
            controls["tie" if abs(diff) <= 1e-5 else "label" if diff < 0 else "shift"] += 1
    for flag, key in [(True, "repeated"), (False, "weak")]:
        assert report["summary"]["directions"][key] == Counter(
            v for f, v in signs.values() if f == flag
        )
    for flag, key in [(True, "same"), (False, "opposite")]:
        assert swap["summary"][key] == {k: v for (f, k), v in swaps.items() if f == flag}
    assert controls == swap["summary"]["approximation"]


def test_equal_size_results_are_classified_by_rows_and_columns():
    report = load("swap")
    actual, linear = Counter(), Counter()
    for case in report["results"].values():
        for pair in case["swaps"]:
            if "common_size" not in pair:
                continue
            original = np.sign(pair["original"])
            grid = pair["common_size"]
            for key, counts in (("actual", actual), ("linear", linear)):
                values = np.array(grid[key])
                assert values.shape == (2, 2) and np.isfinite(values).all()
                if np.min(np.abs(values)) <= 1e-5:
                    label = "unresolved"
                elif (np.sign(values) == original[:, None]).all():
                    label = "decoder"
                elif (np.sign(values) == original[None, :]).all():
                    label = "map"
                else:
                    label = "neither"
                assert grid[key + "_follows"] == label
                counts[label] += 1
    assert actual == report["summary"]["actual_follows"]
    assert linear == report["summary"]["linear_follows"]
    assert sum(actual.values()) == sum(linear.values()) == 8
