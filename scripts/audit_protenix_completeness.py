#!/usr/bin/env python3
"""Recompute the 1VFB integration checks from scalar samples without Torch or a GPU."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance


def estimate_switches(x, rows, orders):
    """Estimate the step part of the ipTM slope at each observed change of maximum.

    Interpolate the difference of the two competing rows across their bracket.
    Its secant gives the jump height. Each step contributes its height times
    (quadrature weight to the right minus exact length to the right).
    This decomposition is approximate and does not correct the attribution.
    """
    winners = rows.argmax(axis=1)
    rules = {}
    for m in orders:
        nodes, weights = np.polynomial.legendre.leggauss(int(m))
        rules[m] = ((1 + nodes) / 2, weights / 2)
    switches = []
    for i in np.flatnonzero(np.diff(winners)):
        left, right = x[i : i + 2]
        old, new = winners[i : i + 2]
        before, after = rows[i : i + 2, new] - rows[i : i + 2, old]
        jump = (after - before) / (right - left)
        crossing = left - before / jump
        switches.append(
            {
                "bracket": [left, right],
                "crossing": crossing,
                "slope_jump": jump,
                "estimated_signed_residual": {
                    m: jump * (weights[nodes > crossing].sum() - (1 - crossing))
                    for m, (nodes, weights) in rules.items()
                },
            }
        )
    return switches


def audit(path, original):
    result = json.loads(path.read_text())
    old = json.loads(original.read_text())
    meta = provenance.assert_provenance(path, dataset="1VFB", synthetic=False)
    prior = provenance.assert_provenance(original, **meta["arm"])
    samples = path.with_suffix(".samples.jsonl").read_bytes()
    if (
        hashlib.sha256(samples).hexdigest() != result["samples_sha256"]
        or hashlib.sha256(original.read_bytes()).hexdigest() != meta["inputs"]["report_sha256"]
        or any(
            prior["inputs"][k] != meta["inputs"][k]
            for k in ("checkpoint_sha256", "features_sha256")
        )
    ):
        raise ValueError("Diagnostic, samples and original report must match")
    header, *events = map(json.loads, samples.splitlines())
    checks = [e["check"] for e in events if "check" in e]
    if header["inputs"] != meta["inputs"] or checks != result["checks"]:
        raise ValueError("Journal does not match the diagnostic")
    points = {e["alpha"]: e for e in events if "alpha" in e}
    names = points[0]["names"]
    n = len(names)
    x = np.array(sorted(points))
    values = np.array([points[a]["values_then_rows"] for a in x])
    rows = values[:, n:]
    winners = rows.argmax(axis=1)
    iptm = names.index("iptm")
    np.testing.assert_array_equal(values[:, iptm], rows.max(axis=1))
    span = values[-1] - values[0]
    np.testing.assert_allclose(span[:n], [result["span"][k] for k in names])
    switches = estimate_switches(x, rows, result["rules"])
    if len(switches) != result["observed_winner_changes"]:
        raise ValueError("Inconsistent ipTM winner count")

    def slopes(a):
        i = int(np.abs(x - a).argmin())
        if abs(x[i] - a) > 1e-12 or points[x[i]]["slopes_then_rows"] is None:
            raise ValueError(f"Missing derivative at {a}")
        d = points[x[i]]["slopes_then_rows"]
        np.testing.assert_equal(d[iptm], d[n + winners[i]])
        return np.asarray(d)

    def integrate(a, b, m):
        nodes, weights = np.polynomial.legendre.leggauss(m)
        width = (b - a) / 2
        return width * weights @ np.stack([slopes(t) for t in (a + b) / 2 + width * nodes])

    composite = result["composite"]
    estimates = {m: integrate(0, 1, int(m)) for m in result["rules"]}
    estimates["composite"] = sum(
        integrate(p["a"], p["b"], composite["order"]) for p in composite["panels"]
    )
    for m, estimate in estimates.items():
        report = composite if m == "composite" else result["rules"][m]
        np.testing.assert_allclose(estimate[:n], [report["sum"][k] for k in names], atol=1e-10)
        np.testing.assert_allclose(
            (rows[0] + estimate[n:]).max() - rows[0].max(),
            report["iptm_after_integrating_rows"],
            atol=1e-10,
        )

    # Compare the same five directional derivatives. Avoid dividing by individual
    # slopes that may be close to zero at flat points.
    forward = np.stack([slopes(c["alpha"])[:n] for c in checks])
    reverse = np.array([[c["reverse"][k] for k in names] for c in checks])
    comparisons = {"forward": forward}
    for j, fd in enumerate(checks[0]["finite_differences"]):
        comparisons[str(fd["h"])] = np.array(
            [[c["finite_differences"][j]["slopes"][k] for k in names] for c in checks]
        )
    scores = {}
    for i, k in enumerate(names):
        y = values[:, i]
        scores[k] = {
            "span": span[i],
            "sampled_range": [y.min(), y.max()],
            "sampled_total_variation": np.abs(np.diff(y)).sum(),
            "relative_L1_vs_reverse": {
                key: np.abs(arr[:, i] - reverse[:, i]).sum() / np.abs(reverse[:, i]).sum()
                for key, arr in comparisons.items()
            },
            "signed_residual": {m: total[i] - span[i] for m, total in estimates.items()},
        }
        if k in old["scores"]:
            prev = old["scores"][k]
            scores[k]["original_sum_drift"] = {
                m: estimates[m][i] - info["ig_sum"] for m, info in prev["quadrature"].items()
            }
    return {
        "sample_count": len(points),
        "switches": switches,
        "estimated_switch_residual": {
            m: sum(s["estimated_signed_residual"][m] for s in switches) for m in result["rules"]
        },
        "scores": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.path, args.original), indent=2, allow_nan=False))
