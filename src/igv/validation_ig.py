"""Paired ipTM comparisons for the Stage 1 validation panel."""

from __future__ import annotations

import math

from igv.protenix_adaptive import DRIFT_LIMIT

GRIDS = ("primary", "refined")
CONTROLS = ("pca32", "untrained0", "untrained1")
PRIMARY = ("4", "6")
SENSITIVITY = ("5", "7")


def compare(metrics):
    """Keep each seed, grid and comparator separate. Smaller absolute error wins."""
    if set(metrics) != set(PRIMARY + SENSITIVITY + CONTROLS):
        raise ValueError("Expected four frozen dictionaries and three controls")
    reductions = {}
    for name in PRIMARY + SENSITIVITY:
        reductions[name] = {}
        for grid in GRIDS:
            error = metrics[name]["grids"][grid]["residual_l1"]
            ratios = {}
            for key in CONTROLS:
                reference = metrics[key]["grids"][grid]["residual_l1"]
                if not all(math.isfinite(v) and v >= 0 for v in (error, reference)):
                    raise ValueError("Invalid absolute residual")
                ratios[key] = 1 - error / reference if reference else None
            reductions[name][grid] = ratios

    def decision(names):
        for name in names + CONTROLS:
            drift = metrics[name]["relative_l1_drift"]
            if any(
                drift[k] is None or not 0 <= drift[k] < DRIFT_LIMIT
                for k in ("features", "residual")
            ):
                return "INCONCLUSIVE"
        passed = True
        for name in names:
            for grid in GRIDS:
                frac = metrics[name]["grids"][grid]["signed_residual_fraction"]
                wins = reductions[name][grid].values()
                if frac is None or None in wins:
                    return "INCONCLUSIVE"
                if not 0 <= frac <= 1:
                    raise ValueError("Invalid signed fraction")
                passed &= frac < 0.25 and min(wins) > 0
        return "SUPPORTED" if passed else "MIXED_OR_NEGATIVE"

    return dict(ordinary=decision(PRIMARY), auxk=decision(SENSITIVITY), reductions=reductions)


def verdict(results, cases):
    """Missing cases can never yield a favorable decision."""
    if set(results) != set(cases):
        return "INCONCLUSIVE"
    outcomes = {r["ordinary"] for r in results.values()}
    if "INCONCLUSIVE" in outcomes:
        return "INCONCLUSIVE"
    return "SUPPORTED" if outcomes == {"SUPPORTED"} else "MIXED_OR_NEGATIVE"


def pair_maps(model, s, z, gradients, signed, metrics, chunk=512):
    """Save both grids for a TopK model, checking residuals via its ordinary decoder.

    Rows are ordered i*n+j. The union of active endpoint codes has at most 2k
    members. Each row has one shared index vector for both grids, zero padded
    in the values. All omitted features have exactly zero credit.
    """
    import torch

    n, width = len(s), z.size(-1)
    z0 = z.mean((0, 1))
    s0 = s.mean(0)
    base = torch.cat((s0, s0, z0))[None]
    c0 = model.encode(base).double()
    y0 = model(base)[:, -width:]
    directions = model.decoder[:, -width:].double() * model.scale[-width:].double()
    shape = (n * n, min(2 * model.k, len(directions)))
    ids = torch.empty(shape, dtype=torch.int32)
    values = {g: torch.empty(shape, dtype=torch.double) for g in GRIDS}
    sums = {g: [0.0, 0.0] for g in GRIDS}
    for idx in torch.arange(n * n).split(chunk):
        pair = z.flatten(0, 1)[idx]
        x = torch.cat((s[idx // n], s[idx % n], pair), dim=-1)
        codes = model.encode(x)
        dc = codes.double() - c0
        selected = dc.abs().topk(shape[1], sorted=False).indices
        ids[idx] = selected.int()
        error = (pair - z0) - (model.decode(codes)[:, -width:] - y0)
        for g in GRIDS:
            grad = gradients[g].flatten(0, 1)[idx]
            values[g][idx] = (dc * (grad @ directions.T)).gather(1, selected)
            e = error * grad
            sums[g][0] += float(e.sum())
            sums[g][1] += float(e.abs().sum())
    diff = {}
    for g in GRIDS:
        v = values[g]
        pooled = torch.zeros_like(signed[g]).scatter_add_(0, ids.long().flatten(), v.flatten())
        torch.testing.assert_close(pooled, signed[g], rtol=1e-9, atol=1e-10)
        t = metrics["grids"][g]
        if not math.isclose(float(v.abs().sum()), t["feature_l1"], rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError("Incomplete signed pair map")
        diff[g] = max(abs(sums[g][0] - t["residual_sum"]), abs(sums[g][1] - t["residual_l1"]))
        if not diff[g] <= 1e-6:
            raise ValueError("Full decoder residual does not reproduce")
    return dict(tokens=n, features=len(directions), indices=ids, **values), diff
