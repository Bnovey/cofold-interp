"""Look for single recurring associations among the failed whole-map predictions."""

import json
from pathlib import Path
import runpy
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE / "41_confidence_patterns.py"))
PROTOCOL = HERE.parent / "notes/CONFIDENCE_CUES_PROTOCOL.md"


def residual(x, groups):
    _, ids = np.unique(groups, return_inverse=True)
    means = np.zeros((ids.max() + 1, x.shape[1]))
    np.add.at(means, ids, x)
    means /= np.bincount(ids)[:, None]
    return x - means[ids]


def unit(x):
    length = np.linalg.norm(x, axis=0)
    return np.divide(x, length, out=np.zeros_like(x), where=length > 1e-10)


def correlations(maps, labels):
    use = labels["distance"] >= 0
    data = {k: v[use] for k, v in labels.items()}

    def group(*keys):
        g = np.full(use.sum(), "")
        for k in keys:
            g = np.char.add(np.char.add(g, "|"), data[k].astype(str))
        return g

    result = {}

    def add(cues, groups):
        x = np.column_stack(list(cues.values())).astype(float)
        corr = unit(residual(x, groups)).T @ unit(residual(maps[use], groups))
        result.update(zip(cues, corr, strict=True))

    for a, b in [("first_aa", "second_aa"), ("second_aa", "first_aa")]:
        add(
            {a + "_" + aa: data[a] == aa for aa in "ACDEFGHIKLMNPQRSTVWY"},
            group(b, "distance", "offset"),
        )
    d = data["distance"]
    spatial = dict(
        under10=d < 10,
        from10to15=(d >= 10) & (d < 15),
        from15to25=(d >= 15) & (d < 25),
        over25=d >= 25,
    )
    for pos in ("first_depth", "second_depth"):
        for level in (0, 4):
            spatial[pos + str(level)] = data[pos] == level
    add(spatial, group("combination", "offset"))
    return result


def choose(all_scores, code, i, j, status):
    train = [s for c, s in all_scores.items() if c != code]
    choices = [(key, sign) for key in sorted(train[0]) for sign in (1, -1)]

    def worst(choice):
        key, sign = choice
        return min(s[key][i] * sign for s in train)

    key, sign = max(choices, key=worst)
    source = {c: s[key][i] for c, s in all_scores.items()}
    partner = {c: s[key][j] for c, s in all_scores.items()}
    passed = all(sign * v >= 0.2 for v in source.values())
    shared = (
        passed
        and status in ("clear", "repeated")
        and all(sign * v >= 0.2 for v in partner.values())
    )
    return dict(
        cue=key, sign=sign, source_r=source, partner_r=partner, passes=passed, shared=shared
    )


def run():
    picks, names, maps, labels, sources, _, _ = P["load"]()
    path = P["OUT"] / "confidence_patterns.json"
    arm = dict(P["MATCH"]["ARM"], subset="unexplained_local")
    if provenance.assert_provenance(path, **arm)["inputs"] != sources:
        raise ValueError("Changed map inputs")
    cases = json.loads(path.read_text())
    scores = {c: correlations(maps[c], labels[c]) for c in maps}
    results = {}
    for c, rows in picks.items():
        results[c] = {}
        for a, b, status in rows:
            if cases[c]["profiles"][a]["passes"]:
                continue
            row = choose(scores, c, names.index(a), names.index(b), status)
            results[c][a] = dict(partner=b, **row)
            print(c, a, row)
    for p in (path, Path(__file__), PROTOCOL):
        sources[p.name] = _sha256(p)
    P["save"]("confidence_cues", results, sources)


if __name__ == "__main__":
    run()
