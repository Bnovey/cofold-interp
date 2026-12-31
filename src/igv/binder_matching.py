"""One-to-one confidence matching for retrospective assay cohorts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from igv.binders import HIGH_IPTM

MAX_GAP = 0.02
GAPS = (0.0, 0.005, 0.01, MAX_GAP, 0.05)


def match(rows, *, max_gap=MAX_GAP, same_submitter=False):
    """Maximize pair count, then minimize total gap within a single scoring arm.

    rows must contain one measured design per target and ID. Never mix scores
    from different models or prediction configurations in the same call.
    """
    if not 0 <= max_gap <= 1:
        raise ValueError("Invalid maximum ipTM gap")
    cols = ["target", "name", "username", "label", "iptm"]
    if (
        rows[cols].isna().any().any()
        or rows.duplicated(["target", "name"]).any()
        or not rows.label.isin([0, 1]).all()
        or not rows.iptm.between(0, 1).all()
    ):
        raise ValueError(
            "Expected unique designs with complete metadata, binary labels and valid ipTM"
        )
    high = rows.loc[rows.iptm >= HIGH_IPTM].sort_values(["target", "name"])
    records = []
    for target, group in high.groupby("target"):
        pos = group[group.label == 1]
        neg = group[group.label == 0]
        if pos.empty or neg.empty:
            continue
        gaps = np.abs(pos.iptm.to_numpy()[:, None] - neg.iptm.to_numpy()[None, :])
        # Allow roundoff at inclusive decimal cutoffs, while keeping exact ties exact.
        allowed = gaps <= (max_gap + 1e-12 if max_gap else 0)
        if same_submitter:
            allowed &= pos.username.to_numpy()[:, None] == neg.username.to_numpy()[None, :]
        # Every assignment has min(n+, n-) entries. One invalid edge costs
        # more than all valid gaps combined. Drop invalid edges after solving.
        cost = np.where(allowed, gaps, min(gaps.shape) + 1)
        for i, j in zip(*linear_sum_assignment(cost)):
            if allowed[i, j]:
                p, n = pos.iloc[i], neg.iloc[j]
                records.append(
                    (target, p["name"], n["name"], float(p.iptm), float(n.iptm), float(gaps[i, j]))
                )
    return pd.DataFrame(
        records, columns=["target", "positive", "negative", "positive_iptm", "negative_iptm", "gap"]
    )


def summarize(pairs):
    return dict(
        pairs=len(pairs),
        designs=2 * len(pairs),
        max_gap=float(pairs.gap.max()) if len(pairs) else None,
        mean_gap=float(pairs.gap.mean()) if len(pairs) else None,
        mean_signed_gap=(
            float((pairs.positive_iptm - pairs.negative_iptm).mean()) if len(pairs) else None
        ),
    )
