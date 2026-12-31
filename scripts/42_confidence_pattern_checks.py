"""Check map approximations against ipTM and probe dependence on each encoder input."""

import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
from scipy.sparse import hstack, vstack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
PATTERN = runpy.run_path(str(HERE / "41_confidence_patterns.py"))
SWAP = runpy.run_path(str(HERE / "40_confidence_swap.py"))
OUT, NATIVE = PATTERN["OUT"], PATTERN["NATIVE"]
PROTOCOL = HERE.parent / "notes/CONFIDENCE_PATTERN_CHECKS_PROTOCOL.md"
EXAMPLE = ("1/47", "0/366")


def distance_check(y, labels):
    d = labels["distance"]
    groups = np.char.add(labels["combination"], labels["offset"])
    _, ids = np.unique(groups, return_inverse=True)

    def stats(mask):
        count = np.bincount(ids[mask], minlength=ids.max() + 1)
        total = np.bincount(ids[mask], weights=y[mask], minlength=len(count))
        return (
            count,
            total / np.maximum(count, 1),
            dict(n=int(mask.sum()), mean=float(y[mask].mean()) if mask.any() else None),
        )

    result = {}
    for block in ("within", "across"):
        mask = labels["chain"] == block
        n, a, near = stats(mask & (d >= 0) & (d < 20))
        m, b, far = stats(mask & (d >= 30))
        w = np.minimum(n, m)
        result[block] = dict(
            near=near,
            far=far,
            matched=int(w.sum()),
            thin=bool(w.sum() < 20),
            difference=float(np.average(b - a, weights=w)) if w.sum() else None,
        )
    return result


def classify(errors):
    a, b = errors["singles"], errors["pair"]
    if a >= 0.5 and a >= 2 * b:
        return "singles"
    if b >= 0.5 and b >= 2 * a:
        return "pair"
    return "mixed"


def probe(seam, models, names, original):
    s, z = seam.s, seam.z
    n = len(s)
    single = s.mean(0)
    pair = z.mean((0, 1))
    result = {}
    for seed, model in enumerate(models):
        idx = [i for i, name in enumerate(names) if int(name.split("/")[0]) == seed]
        ids = [int(names[i].split("/")[1]) for i in idx]
        y = torch.from_numpy(original[:, idx])
        ss = (y - y.mean(0)).square().sum(0)
        errors = {key: torch.zeros_like(ss) for key in ("first", "second", "singles", "pair")}
        for rows in torch.arange(n * n).split(512):
            i, j = rows // n, rows % n
            a, b, c = s[i], s[j], z[i, j]
            avg = single.expand_as(a)
            replacements = dict(
                first=(avg, b, c),
                second=(a, avg, c),
                singles=(avg, avg, c),
                pair=(a, b, pair.expand_as(c)),
            )
            for key, blocks in replacements.items():
                changed = model.encode(torch.cat(blocks, 1))[:, ids].double()
                errors[key] += (changed - y[rows]).square().sum(0)
        for j, i in enumerate(idx):
            ratios = {k: float(v[j] / ss[j]) for k, v in errors.items()}
            result[names[i]] = dict(errors=ratios, larger=classify(ratios))
    return result


def replay(heads, seam, model, k, y, pred, base, prior):
    s, z = seam.s, seam.z
    origin = torch.cat((s.mean(0), s.mean(0), z.mean((0, 1))))[None]
    ref = model.encode(origin)[0, k].double()
    dim = z.size(-1)
    vector = model.decoder[k, -dim:].double() * model.scale[-dim:].double()

    def read(activation):
        change = (ref - activation)[:, :, None] * vector
        return float(SWAP["DIRECTION"]["frames"](heads, seam, z + change.float()).max()) - base

    actual = read(torch.from_numpy(y).reshape(len(s), len(s)))
    if abs(actual - prior) > 1e-7:
        raise ValueError("Changed original reset")
    grid = torch.from_numpy(pred).reshape(len(s), len(s))
    estimate = read(grid)
    control = read(SWAP["shift"](grid))
    diff = abs(estimate - actual) - abs(control - actual)
    winner = "tie" if abs(diff) <= 1e-5 else ("prediction" if diff < 0 else "shift")
    return dict(
        actual=actual,
        prediction=estimate,
        shift=control,
        error=abs(estimate - actual),
        shift_error=abs(control - actual),
        winner=winner,
        same_sign=SWAP["DIRECTION"]["agrees"](estimate, actual),
    )


@torch.no_grad()
def run():
    picks, names, maps, labels, sources, records, models = PATTERN["load"]()
    path = OUT / "confidence_patterns.json"
    arm = dict(PATTERN["MATCH"]["ARM"], subset="unexplained_local")
    if provenance.assert_provenance(path, **arm)["inputs"] != sources:
        raise ValueError("Changed experiment 41 inputs")
    for p in (path, Path(__file__), PROTOCOL, HERE / "40_confidence_swap.py"):
        sources[p.name] = _sha256(p)
    cases = json.loads(path.read_text())
    matching = json.loads((OUT / "confidence_matching.json").read_text())["results"]
    heads = runpy.run_path(str(HERE / "20_dimer_ig.py"))["heads"]()
    blocks = PATTERN["design"](labels)
    results = {}
    x = {c: hstack([b[k] for k in PATTERN["FULL"]], format="csr") for c, b in blocks.items()}
    for record in records:
        code = record["name"]
        seam, digest = NATIVE["capture"](record)
        if sources[code] != digest:
            raise ValueError("Changed validation capture")
        # Reconstruct just the full model to avoid repeating all sensitivity fits.
        train = [c for c in maps if c != code]
        pred = PATTERN["predict"](
            vstack([x[c] for c in train]), np.vstack([maps[c] for c in train]), x[code]
        )
        scores = PATTERN["score"](maps[code], pred)
        case = cases[code]
        effects = {}
        queries = [p["source"] for p in case["pairs"] if case["profiles"][p["source"]]["passes"]]
        for name in queries + (list(EXAMPLE) if code == "4RZK" else []):
            i = names.index(name)
            if abs(scores[i] - case["profiles"][name]["r2"]["full"]) > 1e-9:
                raise ValueError("Changed prediction")
            seed, k = map(int, name.split("/"))
            prior = matching[code]
            effects[name] = replay(
                heads,
                seam,
                models[seed],
                k,
                maps[code][:, i],
                pred[:, i],
                prior["base"],
                prior["effects"][name]["actual"],
            )
            print(code, name, effects[name], flush=True)
        inputs = probe(seam, models, names, maps[code])
        distance = {
            name: distance_check(maps[code][:, names.index(name)], labels[code]) for name in EXAMPLE
        }
        results[code] = dict(effects=effects, inputs=inputs, distance=distance)
    for code, case in cases.items():
        flags = {}
        for name in case["profiles"]:
            flag = results[code]["inputs"][name]["larger"]
            count = sum(other["inputs"][name]["larger"] == flag for other in results.values())
            flags[name] = flag if count >= 3 else "mixed"
        results[code]["consistent"] = flags
    PATTERN["save"]("confidence_pattern_checks", results, sources)


if __name__ == "__main__":
    run()
