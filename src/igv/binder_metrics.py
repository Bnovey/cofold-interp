"""Aggregate, within-EGFR evaluation. No fitted models or per-design predictions exported."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from igv.binders import CONFIDENCE, HIGH_IPTM, STRUCTURE

SEED = 42
FOLDS = 5
RESAMPLES = 2000
PANELS = {
    "structure": STRUCTURE,
    "confidence": CONFIDENCE,
    "combined": STRUCTURE + CONFIDENCE,
}


def _splits(labels, groups):
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(labels)), labels, groups))


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def _oof(x, y, splits):
    """Every prediction comes from a fold that has never seen that submitter."""
    scores = np.full(len(y), np.nan)
    for train, test in splits:
        model = _model().fit(x[train], y[train])
        scores[test] = model.predict_proba(x[test])[:, 1]
    return scores


def _leave_pair_out(rows):
    """Post hoc AUROC sensitivity check for the small de novo high-ipTM cohort.

    Each positive-negative comparison uses a single fit excluding both
    submitters. Cache only which row pairs share a training set.
    """
    groups = rows.username.to_numpy()
    labels = rows.label.to_numpy()
    pairs = {}
    for i in np.flatnonzero(labels == 1):
        for j in np.flatnonzero(labels == 0):
            held = frozenset((groups[i], groups[j]))
            pairs.setdefault(held, []).append((i, j))
    count = sum(map(len, pairs.values()))
    results = {}
    for name, fields in PANELS.items():
        x = rows[list(fields)].to_numpy(dtype=float)
        wins = 0.0
        for held, comparisons in pairs.items():
            train = ~np.isin(groups, list(held))
            model = _model().fit(x[train], labels[train])
            idx = np.asarray(comparisons)
            scores = model.decision_function(x[idx.ravel()]).reshape(idx.shape)
            wins += (scores[:, 0] > scores[:, 1]).sum()
            wins += 0.5 * (scores[:, 0] == scores[:, 1]).sum()
        results[name] = float(wins / count)
    return {"pairs": count, "fits_per_panel": len(pairs), "auroc": results}


def _weights(labels, groups, resamples):
    # Row zero is the original cohort. Each later row resamples whole submitters.
    _, idx = np.unique(groups, return_inverse=True)
    n = idx.max() + 1
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=resamples)
    w = np.vstack([np.ones(len(labels), dtype=int), counts[:, idx]])
    positives = w @ labels
    return w[(positives > 0) & (positives < w.sum(axis=1))]


def _curves(scores, labels, weights):
    """Weighted AUROC and average precision at distinct score thresholds.

    Combining score ties is important for integer counts and rounded AF2 scores.
    The same weight matrix is reused in every paired bootstrap comparison.
    """
    order = np.argsort(-scores)
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    pos = np.add.reduceat((weights * labels)[:, order], starts, axis=1)
    neg = np.add.reduceat(weights[:, order], starts, axis=1) - pos
    tp = pos.cumsum(axis=1)
    fp = neg.cumsum(axis=1)
    precision = tp / np.maximum(tp + fp, 1)
    auc = ((tp - 0.5 * pos) * neg).sum(axis=1) / (tp[:, -1] * fp[:, -1])
    ap = (precision * pos).sum(axis=1) / tp[:, -1]
    return np.column_stack([auc, ap])


def _summary(values):
    lower, upper = np.quantile(values[1:], [0.025, 0.975], axis=0)
    return {
        key: {"estimate": float(values[0, j]), "ci95": [float(lower[j]), float(upper[j])]}
        for j, key in enumerate(("auroc", "average_precision"))
    }


def _evaluate(rows):
    labels = rows.label.to_numpy(dtype=int)
    groups = rows.username.to_numpy()
    if set(labels) != {0, 1} or not np.isfinite(rows[list(STRUCTURE + CONFIDENCE)]).all().all():
        raise ValueError("Require binary outcomes and complete finite features")
    splits = _splits(labels, groups)
    weights = _weights(labels, groups, RESAMPLES)
    values = {
        k: _curves(rows[k].to_numpy(dtype=float), labels, weights) for k in STRUCTURE + CONFIDENCE
    }
    for key, fields in PANELS.items():
        oof = _oof(rows[list(fields)].to_numpy(dtype=float), labels, splits)
        values[key] = _curves(oof, labels, weights)
    for key in ("iptm", "structure", "confidence"):
        values[f"combined_minus_{key}"] = values["combined"] - values[key]

    return {
        "n": len(rows),
        "positive": int(labels.sum()),
        "negative": int(len(rows) - labels.sum()),
        "prevalence": float(labels.mean()),
        "submitters": int(rows.username.nunique()),
        "positive_submitters": int(rows.loc[rows.label == 1, "username"].nunique()),
        "valid_bootstraps": len(weights) - 1,
        "folds": [{"n": len(test), "positive": int(labels[test].sum())} for _, test in splits],
        "metrics": {k: _summary(v) for k, v in values.items()},
    }


def benchmark(panel):
    """Report original cohorts plus separate, exploratory author-labeled cohorts."""
    de_novo = panel[panel.de_novo.eq("De novo")]
    high = de_novo[de_novo.iptm >= HIGH_IPTM]
    return {
        "source": "Adaptyv Bio EGFR round 2 (ODbL), released AF2 predictions",
        "settings": {
            "high_iptm_min": HIGH_IPTM,
            "seed": SEED,
            "bootstrap_samples": RESAMPLES,
            "folds": FOLDS,
            "group": "username",
            "structure": list(STRUCTURE),
            "confidence": list(CONFIDENCE),
        },
        "unmatched_followup": int(panel.de_novo.isna().sum()),
        "de_novo_high_iptm": _evaluate(high),
        "de_novo_high_iptm_posthoc_leave_pair_out": _leave_pair_out(high),
        "de_novo_measured": _evaluate(de_novo),
        "high_iptm": _evaluate(panel[panel.iptm >= HIGH_IPTM]),
        "all_measured": _evaluate(panel),
        "no_database_match": _evaluate(panel[panel.no_match]),
    }
