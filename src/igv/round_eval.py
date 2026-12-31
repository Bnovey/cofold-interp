"""Fixed-budget comparisons on fully measured candidate pools.

Call with held-out rows only. Both selectors must already be frozen and scored
on both pools. Identifiers index one candidate within a target and round.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _precision(scores, labels, k):
    """Expected precision for uniform tie breaking at the selection boundary."""
    cutoff = np.partition(scores, -k)[-k]
    above, tied = scores > cutoff, scores == cutoff
    return (labels[above].sum() + (k - above.sum()) * labels[tied].mean()) / k


def compare_rounds(rows: pd.DataFrame, *, k: int) -> pd.DataFrame:
    """Separate selection and generation effects within each target and round.

    Each block has equal-sized 'control' and 'feedback' candidate pools.
    Scores are larger-is-better. Each label is an independently measured 0/1.
    No implicit dropping of missing outcomes or unmatched blocks.
    """
    keys = ["target", "round"]
    cols = keys + ["pool", "candidate", "label", "baseline_score", "feature_score"]
    if type(k) is not int or k < 1:
        raise ValueError("Expected a positive integer selection budget")
    if rows.empty or rows[cols].isna().any().any() or not rows.label.isin([0, 1]).all():
        raise ValueError("Require complete pools with measured binary outcomes")
    if not np.isfinite(rows[["baseline_score", "feature_score"]].to_numpy(dtype=float)).all():
        raise ValueError("Scores must be finite")
    if rows.duplicated(keys + ["pool", "candidate"]).any():
        raise ValueError("Repeated candidate within a pool")
    records = []
    for (target, round_id), block in rows.groupby(keys, sort=True, observed=True):
        sizes = block.groupby("pool", observed=True).size()
        if set(sizes.index) != {"control", "feedback"} or sizes.nunique() != 1 or sizes.min() < k:
            raise ValueError("Require both pools with equal size and at least k candidates")
        result = dict(target=target, round=round_id, pool_size=int(sizes.iloc[0]), k=k)
        for pool, part in block.groupby("pool", observed=True):
            y = part.label.to_numpy(dtype=float)
            result[f"{pool}_yield"] = float(y.mean())
            for ranker in ("baseline", "feature"):
                scores = part[f"{ranker}_score"].to_numpy(dtype=float)
                result[f"{pool}_{ranker}"] = float(_precision(scores, y, k))
        a, b = result["control_baseline"], result["control_feature"]
        c, d = result["feedback_baseline"], result["feedback_feature"]
        result.update(
            selection_gain=b - a,
            generation_gain=c - a,
            combined_gain=d - a,
            interaction=d - b - c + a,
            pool_yield_gain=result["feedback_yield"] - result["control_yield"],
        )
        records.append(result)
    return pd.DataFrame(records)
