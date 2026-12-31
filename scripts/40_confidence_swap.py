"""Cross activation maps between fits while keeping each recipient's edit size and decoder."""

from collections import Counter
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import confidence_matching as cm, provenance
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
MATCH = runpy.run_path(str(HERE / "39_confidence_matching.py"))
OUT, NATIVE, RANK = (MATCH[k] for k in ("OUT", "NATIVE", "RANK"))
DIRECTION = RANK["DIRECTION"]
PROTOCOL = HERE.parent / "notes/CONFIDENCE_SWAP_PROTOCOL.md"


def local_pairs(case):
    return sorted(
        {
            tuple(sorted((p["source"], p["target"])))
            for p in case["pairs"]
            if "local" in p["methods"] and p["status"] in ("clear", "repeated")
        }
    )


def swap(recipient, donor):
    if not recipient.norm() or not donor.norm():
        return None, None
    scale = float(recipient.norm() / donor.norm())
    return scale * donor, scale


def shift(prediction):
    n = prediction.shape[0]
    length = n // 2
    idx = torch.arange(n).reshape(2, length).roll(length // 2, 1).flatten()
    return prediction[idx][:, idx]


def category_map(maps, labels, code, name, profile):
    key = profile["best"]
    fit = profile["predictors"][key]
    names, ids = labels[code][key]
    values = np.concatenate([v[name].numpy().ravel() for c, v in maps.items() if c != code])
    groups = np.concatenate([x[key][1] for c, x in labels.items() if c != code])
    counts = np.bincount(groups, minlength=len(names))
    means = np.divide(
        np.bincount(groups, weights=values, minlength=len(names)),
        counts,
        out=np.full(len(names), values.mean()),
        where=counts > 0,
    )
    y = maps[code][name]
    prediction = torch.from_numpy(means[ids]).reshape_as(y)
    r2 = 1 - float((y - prediction).square().sum() / (y - y.mean()).square().sum())
    if abs(r2 - fit["held_r2"]) > 1e-9:
        raise ValueError("Label fit changed")
    mask = torch.from_numpy(names[ids] == fit["preferred"]).reshape_as(y)

    def describe(v):
        return dict(pairs=v.numel(), active=int((v > 0).sum()), mean=float(v.mean()))

    return prediction, dict(
        label=key, preferred=fit["preferred"], inside=describe(y[mask]), outside=describe(y[~mask])
    )


def outcome(original, swapped):
    if None in swapped:
        return "unknown"
    comparisons = [DIRECTION["agrees"](a, b) for a, b in zip(original, swapped, strict=True)]
    if None in comparisons:
        return "unresolved"
    if all(comparisons):
        return "both_preserved"
    return "both_reversed" if not any(comparisons) else "mixed"


def follows(original, grid):
    """Rows hold the decoder fixed, columns hold the map fixed."""
    if any(abs(x) <= DIRECTION["LIMIT"] for row in grid for x in row):
        return "unresolved"
    if all(x * original[i] > 0 for i, row in enumerate(grid) for x in row):
        return "decoder"
    if all(x * original[j] > 0 for row in grid for j, x in enumerate(row)):
        return "map"
    return "neither"


def common_size(pair, changes, vectors, gradient, read):
    names = pair["features"]
    norms = [float(changes[k].norm() * vectors[k].norm()) for k in names]
    size = min(norms)
    actual, linear = [], []
    for i, recipient in enumerate(names):
        direction = vectors[recipient]
        actual.append([])
        linear.append([])
        for j, donor in enumerate(names):
            change, _ = swap(changes[recipient], changes[donor])
            change = change * (size / norms[i])
            if norms[i] == size:
                value = pair["original" if i == j else "swapped"][i]
            else:
                value = read(change, direction)
            actual[i].append(value)
            linear[i].append(float((gradient * change[:, :, None] * direction).sum()))
    return dict(
        original_norms=norms,
        size=size,
        actual=actual,
        linear=linear,
        actual_follows=follows(pair["original"], actual),
        linear_follows=follows(pair["original"], linear),
    )


def evaluate(case, code, seam, models, maps, labels, heads):
    s, z = seam.s, seam.z
    origin = torch.cat((s.mean(0), s.mean(0), z.mean((0, 1))))[None]
    base = case["base"]

    def read(change, direction):
        new_z = z + (change[:, :, None] * direction).float()
        return float(DIRECTION["frames"](heads, seam, new_z).max()) - base

    pairs = local_pairs(case)
    described = sorted(
        {
            p["source"]
            for p in case["pairs"]
            if "local" in p["methods"] and "source" in p and case["profiles"][p["source"]]["useful"]
        }
    )
    vectors, changes, refs, original = {}, {}, {}, {}
    for name in sorted(set(described).union(*pairs)):
        seed, k = map(int, name.split("/"))
        m = models[seed]
        dim = z.size(-1)
        vectors[name] = m.decoder[k, -dim:].double() * m.scale[-dim:].double()
        refs[name] = float(m.encode(origin)[0, k])
        changes[name] = refs[name] - maps[code][name]
        original[name] = read(changes[name], vectors[name])
        if abs(original[name] - case["effects"][name]["actual"]) > 1e-7:
            raise ValueError("Original reset changed")

    def cosine(a, b):
        return float((a * b).sum() / (a.norm() * b.norm())) if a.norm() and b.norm() else None

    rows = []
    for a, b in pairs:
        swapped, scales = [], []
        for recipient, donor in ((a, b), (b, a)):
            x, scale = swap(changes[recipient], changes[donor])
            swapped.append(None if x is None else read(x, vectors[recipient]))
            scales.append(scale)
        old = [original[a], original[b]]
        rows.append(
            dict(
                features=[a, b],
                original=old,
                swapped=swapped,
                scales=scales,
                map_cosine=cosine(changes[a], changes[b]),
                decoder_cosine=cosine(vectors[a], vectors[b]),
                original_agreement=DIRECTION["agrees"](*old),
                outcome=outcome(old, swapped),
            )
        )
    with torch.enable_grad():
        leaf = z.detach().requires_grad_()
        value = DIRECTION["frames"](heads, seam, leaf).max()
        if abs(float(value.detach()) - base) > 1e-7:
            raise ValueError("Changed baseline")
        (gradient,) = torch.autograd.grad(value, leaf)
    gradient = gradient.double()
    for row in rows:
        if row["original_agreement"] is False:
            row["common_size"] = common_size(row, changes, vectors, gradient, read)
    approximations = {}
    for name in described:
        pred, details = category_map(maps, labels, code, name, case["profiles"][name])
        predicted = read(refs[name] - pred, vectors[name])
        control = read(refs[name] - shift(pred), vectors[name])
        actual = original[name]
        diff = abs(predicted - actual) - abs(control - actual)
        winner = "tie" if abs(diff) <= DIRECTION["LIMIT"] else ("label" if diff < 0 else "shift")
        approximations[name] = dict(
            **details,
            actual=actual,
            label_reset=predicted,
            shifted_reset=control,
            label_error=abs(predicted - actual),
            shifted_error=abs(control - actual),
            winner=winner,
        )
    return dict(swaps=rows, approximations=approximations)


@torch.no_grad()
def run():
    records, sources, previous, _, models = MATCH["inputs"]()
    path = OUT / "confidence_matching.json"
    frozen = OUT / "confidence_matches.json"
    verified = provenance.assert_provenance(path, **MATCH["ARM"])["inputs"]
    sources[frozen.name] = _sha256(frozen)
    if any(verified[k] != v for k, v in sources.items()):
        raise ValueError("Changed matching inputs")
    sources[path.name] = _sha256(path)
    cases = json.loads(path.read_text())["results"]
    if tuple(cases) != NATIVE["CASES"]:
        raise ValueError("Expected the four validation cases")
    wanted = [set() for _ in models]
    for case in cases.values():
        for name in case["profiles"]:
            seed, k = map(int, name.split("/"))
            wanted[seed].add(k)
    labels, maps = {}, {}
    for record in records:
        code = record["name"]
        seam, digest = NATIVE["capture"](record)
        if previous[code] != digest or verified[code] != digest:
            raise ValueError("Changed validation capture")
        sources[code] = digest
        labels[code] = cm.annotations(
            record["sequences"][0]["proteinChain"]["sequence"], seam.meta["asym_id"]
        )
        maps[code] = {}
        for seed, model in enumerate(models):
            active = MATCH["encode"](seam, model)
            for k in wanted[seed]:
                maps[code][f"{seed}/{k}"] = active[:, k].double().reshape(len(seam.s), -1)
            del active
    labels = cm.labels_for_cases(labels)
    heads = runpy.run_path(str(HERE / "20_dimer_ig.py"))["heads"]()
    results = {}
    for record in records:
        code = record["name"]
        seam, digest = NATIVE["capture"](record)
        if digest != sources[code]:
            raise ValueError("Capture changed during replay")
        results[code] = evaluate(cases[code], code, seam, models, maps, labels, heads)
        print(code, results[code], flush=True)
    summary = {
        name: Counter(
            p["outcome"]
            for case in results.values()
            for p in case["swaps"]
            if p["original_agreement"] == v
        )
        for v, name in ((True, "same"), (False, "opposite"), (None, "unresolved"))
    }
    summary["approximation"] = Counter(
        p["winner"] for case in results.values() for p in case["approximations"].values()
    )
    for key in ("actual_follows", "linear_follows"):
        summary[key] = Counter(
            p["common_size"][key]
            for case in results.values()
            for p in case["swaps"]
            if "common_size" in p
        )
    for p in (Path(__file__), PROTOCOL, HERE.parent / "notes/CONFIDENCE_SIZE_PROTOCOL.md"):
        sources[p.name] = _sha256(p)
    dest = OUT / "confidence_swap.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(dict(results=results, summary=summary), indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(dest)
    provenance.write(
        dest, "stage1_confidence_swap", arm=dict(MATCH["ARM"], swap="norm_matched"), inputs=sources
    )
    print(summary)


if __name__ == "__main__":
    run()
