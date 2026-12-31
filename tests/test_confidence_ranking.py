"""Independent checks of endpoint ranking, matched resets and summary statistics."""

import hashlib
from itertools import combinations
import json
from pathlib import Path
import runpy
from statistics import mean
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stage1"
METHODS = ("local", "ig", "activity", "control")


def test_projected_ranking_matches_explicit_resets(monkeypatch):
    torch = pytest.importorskip("torch")
    from igv.sae import TopKSAE

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = runpy.run_path(str(ROOT / "scripts/38_confidence_ranking.py"))
    rng = torch.Generator().manual_seed(28)
    model = TopKSAE(torch.zeros(8), torch.arange(1, 9).float(), 24, 6, seed=2).eval()
    model.requires_grad_(False)
    s = torch.randn(4, 3, generator=rng)
    z = torch.randn(4, 4, 2, generator=rng)
    g = torch.randn(z.shape, generator=rng, dtype=torch.double)
    seam = SimpleNamespace(s=s, z=z, meta=dict(asym_id=torch.tensor([0, 0, 1, 1])))

    def read(x):
        return float((x * g).sum())

    # Explicitly build every candidate change without the batched projection.
    x = torch.stack([torch.cat((s[i], s[j], z[i, j])) for i in range(4) for j in range(4)])
    codes = model.encode(x).double()
    origin = model.encode(torch.cat((s.mean(0), s.mean(0), z.mean((0, 1))))[None]).double()
    shifts = {}
    for k in range(24):
        delta = (origin[:, k] - codes[:, k]).reshape(4, 4, 1)
        change = delta * model.decoder[k, -2:].double() * model.scale[-2:]
        shifts[k] = dict(
            feature=k, local=read(change), full_actual=read(z + change.float()) - read(z)
        )
    order = sorted(shifts, key=lambda k: abs(shifts[k]["local"]), reverse=True)
    active = codes.norm(dim=0).argsort(descending=True, stable=True)[:3].tolist()
    prior = dict(ig=[shifts[k] for k in order[2:5]], activity=[shifts[k] for k in active])
    groups = script["select"](model, seam, g, prior, 123)
    assert [r["feature"] for r in groups["local"]] == order[:3]
    assert groups == script["select"](model, seam, g, prior, 123)
    results = script["replay"](model, seam, read, read(z), groups, prior)
    for rows in results.values():
        for r in rows:
            assert r["local_prediction"] == pytest.approx(
                shifts[r["feature"]]["local"] * r["scale"]
            )
            assert r["actual"] == pytest.approx(r["local_prediction"], abs=1e-6)
    prior["ig"][0]["full_actual"] += 0.01
    with pytest.raises(ValueError, match="reproduce"):
        script["replay"](model, seam, read, read(z), groups, prior)


def test_report_uses_frozen_picks_and_matches_original_measurements():
    picks = OUT / "confidence_picks.json"
    plan = json.loads(picks.read_text())
    prov = json.loads((OUT / "confidence_ranking.json.prov.json").read_text())
    assert prov["arm"]["split"] == "validation"
    for p in (
        picks,
        ROOT / "notes/CONFIDENCE_RANKING_PROTOCOL.md",
        OUT / "confidence_direction.json",
    ):
        assert prov["inputs"][p.name] == hashlib.sha256(p.read_bytes()).hexdigest()
    old = json.loads((OUT / "confidence_checks.json").read_text())["results"]
    report = json.loads((OUT / "confidence_ranking.json").read_text())
    results, summary = report["results"], report["summary"]
    assert tuple(results) == tuple(plan) == tuple(old) == ("4DJG", "1UDV", "4RZK", "5Z28")
    fits, signs = [], []
    for code, models in results.items():
        assert set(models) == {"4", "6"}
        for key, row in models.items():
            assert row["seed"] == plan[code][key]["seed"] == {"4": 0, "6": 1}[key]
            groups = row["resets"]
            assert set(groups) == set(METHODS)
            for kind, rows in groups.items():
                assert len(rows) == len({r["feature"] for r in rows}) == 3
                for r, p in zip(rows, plan[code][key]["groups"][kind], strict=True):
                    assert set(p) == {"feature", "local_prediction", "scale", "norm"}
                    assert p.items() <= r.items()
                    assert 0 <= old[code]["native"] + r["actual"] <= 1
                    assert r["norm"] > 0 and r["scale"] > 0
                    if kind != "control":
                        assert r["scale"] == 1
                if kind in ("ig", "activity"):
                    orig = old[code]["models"][key]["resets"][kind]
                    assert [r["feature"] for r in rows] == [r["feature"] for r in orig]
                    assert [r["actual"] for r in rows] == pytest.approx(
                        [r["actual"] for r in orig], abs=1e-7
                    )
                assert row["mean_abs"][kind] == pytest.approx(mean(abs(r["actual"]) for r in rows))
            for a, b in combinations(METHODS, 2):
                ids = {r["feature"] for r in groups[a]} & {r["feature"] for r in groups[b]}
                assert row["overlap"][f"{a}_{b}"] == len(ids)
            assert row["overlap"]["local_control"] == 0
            for pick, control in zip(groups["local"], groups["control"], strict=True):
                assert pick["norm"] == pytest.approx(control["norm"])
                a, b = pick["actual"], pick["local_prediction"]
                signs.append(None if min(abs(a), abs(b)) <= 1e-5 else a * b > 0)
            fits.append(row["mean_abs"])
        for k in METHODS:
            assert summary["by_case"][code][k] == pytest.approx(
                mean(m["mean_abs"][k] for m in models.values())
            )
    assert summary["local_sign"] == dict(
        correct=signs.count(True), wrong=signs.count(False), unresolved=signs.count(None)
    )
    for k in METHODS:
        assert summary["mean_abs"][k] == pytest.approx(mean(row[k] for row in fits))
    for unit, rows in (("fit", fits), ("case", summary["by_case"].values())):
        for k in METHODS[1:]:
            diffs = [r["local"] - r[k] for r in rows]
            assert summary[f"local_by_{unit}"][k] == dict(
                wins=sum(x > 0 for x in diffs),
                losses=sum(x < 0 for x in diffs),
                ties=diffs.count(0),
            )
