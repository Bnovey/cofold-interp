"""Prospective Gate A quadrature and signed attribution convergence checks."""

from __future__ import annotations

import math

import numpy as np

EDGES = (0.0, 0.01, 0.05, 0.15, 0.4, 1.0)
ORDER = 8
MAX_SPLITS = 24
LOCAL_LIMIT = 0.01
DRIFT_LIMIT = 0.05
INITIAL = len(EDGES) - 1
# Include discarded parents and the independent pass on twice as many panels.
MAX_NODES = ORDER * (INITIAL + 2 * MAX_SPLITS + 2 * (INITIAL + MAX_SPLITS))


def protocol():
    return {
        "quadrature": "adaptive-gl-v1",
        "edges": list(EDGES),
        "order": ORDER,
        "max_splits": MAX_SPLITS,
        "max_quadrature_nodes_per_score": MAX_NODES,
        "absolute_panel_error_limit": LOCAL_LIMIT,
        "validation": "bisect every accepted interval once",
        "relative_l1_limit": DRIFT_LIMIT,
    }


def _summarize(panels, maps, span):
    total = sum(float(t.sum()) for t in maps.values())
    return {
        "ig_sum": total,
        "relative_error": abs(total - span) / abs(span),
        "absolute_panel_residual_over_span": sum(abs(p["residual"]) for p in panels) / abs(span),
        "panels": panels,
    }


def _compare(primary, refined):
    result = {}
    for key, reference in refined.items():
        norm = float(reference.abs().sum())
        difference = float((primary[key] - reference).abs().sum())
        # A missing scale cannot demonstrate stability of an expected stream.
        result[key] = {
            "reference_l1": norm,
            "difference_l1": difference,
            "relative_l1": difference / norm if norm else None,
        }
    return result


def failure(result, limit):
    for key in ("primary", "refined"):
        row = result[key]
        if not row["relative_error"] < limit:
            return f"{key} completeness error exceeded the limit"
        if not row["absolute_panel_residual_over_span"] < LOCAL_LIMIT:
            return f"{key} sum of absolute panel errors exceeded the limit"
    for stream, drift in result["stability"].items():
        if drift["relative_l1"] is None or not drift["relative_l1"] < DRIFT_LIMIT:
            return f"Unstable or undefined {stream} attribution"
    return None


def integrate(value_at, gradients_at, delta, baseline, endpoint):
    """Adapt one score independently, then test a fixed finer grid without retries.

    Each leaf holds one FP64 signed IG tensor per active stream. Discard a
    parent before evaluating its children. The verification pass streams
    into one accumulator. No gradient graph survives a call to gradients_at.
    """
    import torch

    span = endpoint - baseline
    values = {0.0: baseline, 1.0: endpoint}
    nodes, weights = np.polynomial.legendre.leggauss(ORDER)
    count = 0

    def boundary(t):
        if t not in values:
            values[t] = value_at(t)
        return values[t]

    def zeros():
        return {k: torch.zeros_like(d, dtype=torch.float64) for k, d in delta.items()}

    def panel(a, b):
        nonlocal count
        change = boundary(b) - boundary(a)
        maps = zeros()
        half = (b - a) / 2
        for t, weight in zip((b + a) / 2 + half * nodes, half * weights):
            grads = gradients_at(float(t))
            count += 1
            for k, acc in maps.items():
                acc.add_(grads[k], alpha=float(weight))
            del grads
        for k, acc in maps.items():
            acc.mul_(delta[k])
        total = sum(float(t.sum()) for t in maps.values())
        if not math.isfinite(total):
            raise FloatingPointError("Non-finite panel integral")
        return {"a": a, "b": b, "span": change, "residual": total - change}, maps

    leaves = [panel(a, b) for a, b in zip(EDGES, EDGES[1:])]
    discarded = []
    while len(discarded) < MAX_SPLITS:
        errors = [abs(p["residual"]) for p, _ in leaves]
        if sum(errors) / abs(span) < LOCAL_LIMIT:
            break
        index = int(np.argmax(errors))
        parent = leaves.pop(index)[0]
        discarded.append(parent)
        a, b = parent["a"], parent["b"]
        mid = (a + b) / 2
        leaves[index:index] = [panel(a, mid), panel(mid, b)]

    primary = zeros()
    panels = [p for p, _ in leaves]
    for _, maps in leaves:
        for k in primary:
            primary[k].add_(maps[k])
    del leaves, maps
    result = {
        "primary": _summarize(panels, primary, span),
        "discarded": discarded,
        "quadrature_nodes": count,
        "interior_boundary_evaluations": len(values) - 2,
    }
    if result["primary"]["absolute_panel_residual_over_span"] >= LOCAL_LIMIT:
        return result

    refined = zeros()
    finer = []
    for p in panels:
        a, b = p["a"], p["b"]
        mid = (a + b) / 2
        for left, right in ((a, mid), (mid, b)):
            info, maps = panel(left, right)
            finer.append(info)
            for k in refined:
                refined[k].add_(maps[k])
            del maps
    result.update(
        refined=_summarize(finer, refined, span),
        stability=_compare(primary, refined),
        quadrature_nodes=count,
        interior_boundary_evaluations=len(values) - 2,
    )
    return result


def verify_pass(row, name, limit, min_span, atol, rtol):
    """Check evidence behind a downloaded PASS without loading tensors or Torch."""

    def require(ok):
        if not ok:
            raise ValueError(f"Invalid adaptive pass for {name}")

    span = row["replay"] - row["baseline"]
    require(math.isfinite(span) and abs(span) >= min_span and span == row["span"])
    require(math.isfinite(row["native"]))
    require(abs(row["native"] - row["replay"]) <= atol + rtol * abs(row["native"]))
    streams = {"s", "z"} if name == "plddt_interface" else {"z"}
    for key in ("s", "z"):
        norm = row["gradient_l2"][key]
        require(0 < norm < math.inf if key in streams else norm is None)

    info = row["adaptive"]
    require(set(info["stability"]) == streams)
    require(failure(info, limit) is None)
    for item in info["stability"].values():
        require(0 < item["reference_l1"] < math.inf and item["difference_l1"] >= 0)
        require(item["relative_l1"] == item["difference_l1"] / item["reference_l1"])

    intervals = list(zip(EDGES, EDGES[1:]))
    require(len(info["discarded"]) <= MAX_SPLITS)
    for p in info["discarded"]:
        a, b = p["a"], p["b"]
        i = intervals.index((a, b))
        mid = (a + b) / 2
        intervals[i : i + 1] = [(a, mid), (mid, b)]
    count = len(info["discarded"])
    for key in ("primary", "refined"):
        grid = info[key]
        panels = grid["panels"]
        require([(p["a"], p["b"]) for p in panels] == intervals)
        count += len(panels)
        require(math.isclose(sum(p["span"] for p in panels), span, abs_tol=1e-12))
        signed = sum(p["residual"] for p in panels)
        absolute = sum(abs(p["residual"]) for p in panels)
        require(math.isclose(grid["ig_sum"], span + signed, abs_tol=1e-10))
        require(math.isclose(grid["absolute_panel_residual_over_span"], absolute / abs(span)))
        require(grid["relative_error"] == abs(grid["ig_sum"] - span) / abs(span))
        if key == "primary":
            intervals = [
                half for a, b in intervals for half in ((a, (a + b) / 2), ((a + b) / 2, b))
            ]
    require(info["quadrature_nodes"] == count * ORDER <= MAX_NODES)
    require(info["interior_boundary_evaluations"] == len(intervals) - 1)
