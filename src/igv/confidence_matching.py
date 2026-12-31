"""Match frozen SAE maps across fits without using confidence scores."""

from statistics import median

import numpy as np
import torch


def map_stats(left, right):
    """Columns are features, rows are identical ordered pairs in both fits."""
    units, counts, valid = [], [], []
    for maps in (left, right):
        if not torch.isfinite(maps).all() or (maps < 0).any():
            raise ValueError("Expected finite nonnegative activation maps")
        counts.append((maps > 0).sum(0))
        x = maps.double()
        x = x - x.mean(0)
        norm = x.norm(dim=0)
        valid.append((counts[-1] >= 20) & (norm > 0))
        units.append(x / norm.clamp_min(1e-30))
    return dict(
        corr=units[0].T @ units[1],
        counts=torch.stack(counts),
        valid=torch.stack(valid),
        n=len(left),
    )


def search(training, seed, query):
    """This function only receives statistics for the search complexes."""
    eligible = torch.stack([s["valid"] for s in training]).all(0)
    if not eligible[seed, query]:
        return dict(missing="query")
    other = 1 - seed
    ids = eligible[other].nonzero().flatten().tolist()
    if not ids:
        return dict(missing="candidate")
    correlations = [s["corr"].T if seed else s["corr"] for s in training]
    scores = torch.stack([r[query] for r in correlations]).mean(0).tolist()
    ids.sort(key=lambda k: (-scores[k], k))
    match = ids[0]
    reverse = torch.stack([r[:, match] for r in correlations]).mean(0)
    back = int(reverse.masked_fill(~eligible[seed], -torch.inf).argmax())
    gap = scores[match] - scores[ids[1]] if len(ids) > 1 else None
    freq = torch.stack([s["counts"][other].double() / s["n"] for s in training])
    dist = (freq - freq[:, match, None]).abs().mean(0).tolist()
    controls = sorted(ids[1:], key=lambda k: (dist[k], k))[:10]
    return dict(
        match=match,
        search_r=scores[match],
        candidates=len(ids),
        runner_up=ids[1] if gap is not None else None,
        gap=gap,
        ambiguous=gap is not None and gap < 0.05,
        reverse=back,
        reciprocal=back == query,
        controls=[dict(feature=k, distance=dist[k]) for k in controls],
    )


def evaluate(plan, held, seed, query):
    if "missing" in plan:
        return dict(status="unsupported", reason="search_" + plan["missing"])
    k = plan["match"]
    corr = held["corr"].T if seed else held["corr"]
    support = held["valid"]
    counts = held["counts"]
    row = dict(positive=[int(counts[seed, query]), int(counts[1 - seed, k])])
    if not (support[seed, query] and support[1 - seed, k]):
        return dict(**row, status="unsupported", reason="excluded_map")
    r = float(corr[query, k])
    controls = [
        float(corr[query, c["feature"]]) if support[1 - seed, c["feature"]] else None
        for c in plan["controls"]
    ]
    row.update(held_r=r, control_r=controls)
    valid = [v for v in controls if v is not None]
    if len(valid) < 5:
        return dict(**row, status="unsupported", reason="controls")
    baseline = median(valid)
    repeated = min(plan["search_r"], r) >= 0.5 and r - baseline >= 0.2
    clear = plan["reciprocal"] and not plan["ambiguous"]
    status = ("clear" if clear else "repeated") if repeated else "weak"
    return dict(**row, control_median=baseline, status=status)


def annotations(sequence, chain):
    """Two contiguous copies of one sequence, in capture order."""
    length = len(sequence)
    chain = np.asarray(chain).reshape(-1)
    if (
        len(chain) != length * 2
        or len(np.unique(chain)) != 2
        or any(len(np.unique(c)) != 1 for c in np.split(chain, 2))
    ):
        raise ValueError("Expected two contiguous identical chains")
    i, j = np.indices((len(chain), len(chain))).reshape(2, -1)
    within = chain[i] == chain[j]
    pos = np.arange(len(chain)) % length
    offset = pos[j] - pos[i]
    bins = np.array(["-24+", "-6-23", "-2-5", "-1", "0", "+1", "+2-5", "+6-23", "+24+"])
    group = np.searchsorted([-24, -6, -2, -1, 0, 1, 5, 23], offset)
    aa = np.array(list(sequence * 2))
    end = np.select([pos < 5, pos >= length - 5], ["first5", "last5"], default="interior")
    return dict(
        chain=np.where(within, "within", "across"),
        offset=np.where(within, bins[group], "across"),
        first_aa=aa[i],
        second_aa=aa[j],
        first_position=end[i],
        second_position=end[j],
    )


def labels_for_cases(labels):
    """Use consistent category IDs so a missing amino acid has a defined fallback."""
    cases = list(labels)
    result = {code: {} for code in cases}
    for key in labels[cases[0]]:
        values = [labels[c][key] for c in cases]
        names, ids = np.unique(np.concatenate(values), return_inverse=True)
        for c, idx in zip(
            cases, np.split(ids, np.cumsum(list(map(len, values)))[:-1]), strict=True
        ):
            result[c][key] = (names, idx)
    return result


def describe(training, held):
    """Each entry pairs a vector of activations with its category arrays."""
    y, labels = held
    train = np.concatenate([v for v, _ in training])
    total = ((y - y.mean()) ** 2).sum()
    if total == 0:
        return None
    fits = {}
    for key, (names, ids) in labels.items():
        idx = np.concatenate([x[key][1] for _, x in training])
        counts = np.bincount(idx, minlength=len(names))
        means = np.divide(
            np.bincount(idx, weights=train, minlength=len(names)),
            counts,
            out=np.full(len(names), train.mean()),
            where=counts > 0,
        )
        best = np.where(counts, means, -np.inf).argmax()
        preferred = y[ids == best]
        fits[key] = dict(
            train_r2=float(
                1 - ((train - means[idx]) ** 2).sum() / ((train - train.mean()) ** 2).sum()
            ),
            held_r2=float(1 - ((y - means[ids]) ** 2).sum() / total),
            preferred=str(names[best]),
            held_count=len(preferred),
            held_mean=float(preferred.mean()) if len(preferred) else None,
        )
    best = max(fits, key=lambda k: fits[k]["train_r2"])
    fit = fits[best]
    useful = fit["held_r2"] >= 0.25 and fit["held_mean"] is not None and fit["held_mean"] > y.mean()
    return dict(best=best, useful=bool(useful), mean=float(y.mean()), predictors=fits)


def adjust(x, y, labels):
    group = np.zeros(len(x), dtype=int)
    for key in ("offset", "first_aa", "second_aa"):
        names, ids = labels[key]
        group = group * len(names) + ids
    counts = np.bincount(group)[group]
    residuals, fractions = [], []
    for v in (x, y):
        residual = v - np.bincount(group, weights=v)[group] / counts
        fractions.append(float(residual @ residual / ((v - v.mean()) @ (v - v.mean()))))
        residuals.append(residual)
    r = None if min(fractions) < 1e-14 else float(np.corrcoef(*residuals)[0, 1])
    return dict(remaining=fractions, r=r, shared=r is not None and r >= 0.3)
