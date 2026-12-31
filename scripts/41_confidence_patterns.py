"""Predict unexplained confidence maps from sequence and fixed predicted geometry."""

from pathlib import Path
import json
import runpy
import sys

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import confidence_matching as cm, provenance
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
MATCH = runpy.run_path(str(HERE / "39_confidence_matching.py"))
OUT, NATIVE = MATCH["OUT"], MATCH["NATIVE"]
PROTOCOL = HERE.parent / "notes/CONFIDENCE_PATTERNS_PROTOCOL.md"
GROUPS = dict(
    identity=("first_aa", "second_aa"),
    sequence=("offset", "first_position", "second_position"),
    geometry=("distance", "first_depth", "second_depth"),
)
FULL = tuple(k for g in GROUPS.values() for k in g)
MODELS = dict(
    full=FULL,
    **GROUPS,
    first=("first_aa",),
    second=("second_aa",),
    combinations=FULL + ("combination",),
)
for group, keys in GROUPS.items():
    MODELS["without_" + group] = tuple(k for k in FULL if k not in keys)


def queries(cases):
    return {
        c: [
            (p["source"], p["target"], p["status"])
            for p in case["pairs"]
            if "local" in p["methods"] and not case["profiles"][p["source"]]["useful"]
        ]
        for c, case in cases.items()
    }


def annotations(seq, chain, xyz):
    labels = cm.annotations(seq, chain)
    n = len(seq)
    if xyz.shape != (2 * n, 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid representative coordinates")
    d = cdist(xyz, xyz)
    depth = []
    for start in (0, n):
        avg = d[start : start + n, start : start + n].mean(1)
        rank = avg.argsort(kind="stable").argsort()
        depth.extend(rank * 5 // n)
    depth = np.array(depth)
    bins = np.searchsorted(np.arange(5, 41, 5), d.ravel(), side="right")
    labels["distance"] = np.where(np.eye(2 * n, dtype=bool).ravel(), -1, 5 * bins)
    labels["first_depth"] = np.repeat(depth, n * 2)
    labels["second_depth"] = np.tile(depth, n * 2)
    labels["combination"] = np.char.add(labels["first_aa"], labels["second_aa"])
    return labels


def design(labels):
    # A fixed category vocabulary, with zero columns for unseen levels.
    blocks = {}
    for c, cols in cm.labels_for_cases(labels).items():
        blocks[c] = {}
        for key, (names, ids) in cols.items():
            blocks[c][key] = sparse.csr_matrix(
                (np.ones(len(ids)), (np.arange(len(ids)), ids)), shape=(len(ids), len(names))
            )
    return blocks


def predict(x, y, test):
    """Fit all feature columns at once. Never center on the test labels."""
    avg = np.asarray(x.mean(axis=0)).ravel()
    mean = y.mean(axis=0)
    gram = (x.T @ x).toarray() - x.shape[0] * np.outer(avg, avg)
    gram.flat[:: len(gram) + 1] += 100
    beta = np.linalg.solve(gram, x.T @ (y - mean))
    return np.maximum(0, test @ beta + (mean - avg @ beta))


def rotations(blocks, maps):
    for name, keys in MODELS.items():
        matrix = {c: sparse.hstack([b[k] for k in keys], format="csr") for c, b in blocks.items()}
        for c in maps:
            train = [k for k in maps if k != c]
            yield name, c, predict(
                sparse.vstack([matrix[k] for k in train]),
                np.vstack([maps[k] for k in train]),
                matrix[c],
            )


def score(y, pred):
    ss = ((y - y.mean(0)) ** 2).sum(0)
    if (ss == 0).any():
        raise ValueError("Constant activation map")
    return 1 - ((y - pred) ** 2).sum(0) / ss


def scramble(y, pred):
    n = int(len(y) ** 0.5) // 2
    if n * n * 4 != len(y):
        raise ValueError("Expected two equal chain copies")
    rng = np.random.default_rng(41)
    grid = pred.reshape(n * 2, n * 2, -1)
    scores = []
    for _ in range(99):
        order = rng.permutation(n)
        idx = np.r_[order, order + n]
        scores.append(score(y, grid[idx[:, None], idx].reshape(pred.shape)))
    return np.median(scores, axis=0)


def structure(y):
    m = y.reshape((int(len(y) ** 0.5), -1))
    row = m.mean(1).var() / m.var()
    col = m.mean(0).var() / m.var()
    return dict(row=row, column=col, pair=max(0.0, 1 - row - col))


def means(y, labels):
    result = {}
    for k in (
        "first_aa",
        "second_aa",
        "chain",
        "offset",
        "distance",
        "first_depth",
        "second_depth",
    ):
        levels, ids = np.unique(labels[k], return_inverse=True)
        avg = np.bincount(ids, weights=y) / np.bincount(ids)
        result[k] = dict(zip(map(str, levels), np.round(avg, 5).tolist(), strict=True))
    return result


def load():
    records, sources, previous, _, models = MATCH["inputs"]()
    report = OUT / "confidence_matching.json"
    prior = provenance.assert_provenance(report, **MATCH["ARM"])["inputs"]
    frozen = OUT / "confidence_matches.json"
    sources[frozen.name] = _sha256(frozen)
    if any(prior[k] != v for k, v in sources.items()):
        raise ValueError("Changed matching inputs")
    for path in (Path(__file__), PROTOCOL, report):
        sources[path.name] = _sha256(path)
    cases = json.loads(report.read_text())["results"]
    if tuple(cases) != NATIVE["CASES"]:
        raise ValueError("Unexpected split")
    picks = queries(cases)
    names = sorted({k for rows in picks.values() for a, b, _ in rows for k in (a, b)})
    labels, maps = {}, {}
    for record in records:
        c = record["name"]
        seam, digest = NATIVE["capture"](record)
        if digest != previous[c] or digest != prior[c]:
            raise ValueError("Changed capture")
        sources[c] = digest
        mask = seam.meta["distogram_rep_atom_mask"].bool()
        if not torch.equal(seam.meta["atom_to_token_idx"][mask], torch.arange(len(seam.s))):
            raise ValueError("Changed representative order")
        seq = record["sequences"][0]["proteinChain"]["sequence"]
        labels[c] = annotations(seq, seam.meta["asym_id"], seam.x_pred[0, mask].double().numpy())
        columns = {}
        for seed, model in enumerate(models):
            active = MATCH["encode"](seam, model)
            for name in names:
                fit, k = map(int, name.split("/"))
                if seed == fit:
                    columns[name] = active[:, k].double().numpy()
            del active
        maps[c] = np.column_stack([columns[k] for k in names])
        if ((maps[c] > 0).sum(0) < 20).any():
            raise ValueError("Insufficient support")
        print(c, "encoded")
    return picks, names, maps, labels, sources, records, models


def analyze(picks, names, maps, labels):
    scores = {c: {} for c in maps}
    predictions = {}
    for model, c, pred in rotations(design(labels), maps):
        scores[c][model] = score(maps[c], pred)
        if model == "full":
            predictions[c] = pred
    results = {}
    for c, rows in picks.items():
        ids = sorted({names.index(k) for a, b, _ in rows for k in (a, b)})
        baseline = scramble(maps[c][:, ids], predictions[c][:, ids])
        profiles = {}
        for i, control in zip(ids, baseline, strict=True):
            y = maps[c][:, i]
            pred = predictions[c][:, i]
            r2 = {k: v[i] for k, v in scores[c].items()}
            folds = {k: v["full"][i] for k, v in scores.items()}
            success = (
                r2["full"] >= 0.25
                and sum(v >= 0.25 for v in folds.values()) >= 3
                and r2["full"] - control >= 0.1
            )
            drops = {k: r2["full"] - r2["without_" + k] for k in GROUPS}
            profiles[names[i]] = dict(
                r2=r2,
                folds=folds,
                control=control,
                correlation=np.corrcoef(y, pred)[0, 1] if pred.std() > 0 else None,
                passes=bool(success),
                highlight=[k for k, d in drops.items() if d >= 0.1],
                drops=drops,
                variation=structure(y),
                means=means(y, labels[c]),
            )
        pairs = []
        for a, b, status in rows:
            x, z = profiles[a], profiles[b]
            common = sorted(set(x["highlight"]) & set(z["highlight"]))
            shared = bool(
                x["passes"] and z["passes"] and common and status in ("clear", "repeated")
            )
            pairs.append(dict(source=a, target=b, match=status, shared=shared))
            print(
                c,
                a,
                b,
                status,
                *(round(x["r2"][k], 2) for k in MODELS),
                round(x["correlation"] or 0, 2),
                x["passes"],
                x["highlight"],
                shared,
                [round(v, 2) for v in x["variation"].values()],
            )
        results[c] = dict(pairs=pairs, profiles=profiles)
    return results, predictions


def save(name, data, sources):
    path = OUT / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    provenance.write(
        path, "stage1_" + name, arm=dict(MATCH["ARM"], subset="unexplained_local"), inputs=sources
    )


if __name__ == "__main__":
    picks, names, maps, labels, sources, _, _ = load()
    print(*MODELS)
    results, _ = analyze(picks, names, maps, labels)
    save("confidence_patterns", results, sources)
