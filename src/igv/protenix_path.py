"""Diagnostics for the existing, fixed-coordinate Protenix completeness test.

Forward AD differentiates all readouts in the path direction in one head pass.
No adaptive estimates replace the pre-registered gate or produce attributions.
"""

from __future__ import annotations

import numpy as np

from igv.protenix_gate import MIN_SPAN, STEPS
from igv.protenix_score import SCORES, _confidence_outputs, _contacts, _iptm_rows, _reduce_score


def _rule(a, b, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (b + a) / 2 + (b - a) / 2 * nodes, (b - a) / 2 * weights


def _path_functions(model, seam):
    import torch

    s, z = seam.s.detach(), seam.z.detach()
    base = (s.mean(0, keepdim=True), z.mean((0, 1), keepdim=True))
    delta = (s - base[0], z - base[1])
    centers = torch.arange(64, device=z.device, dtype=torch.float32) * 0.5 + 0.25
    fixed = _contacts(model, z).detach()
    fixed = fixed / fixed.sum()
    with torch.no_grad():
        endpoint = _confidence_outputs(model, *seam)
        fixed_errors = endpoint[2][0].to(z.device).softmax(-1) @ centers
        del endpoint

    def at(alpha):
        return tuple(b + float(alpha) * d for b, d in zip(base, delta))

    def read(x, y):
        outputs = _confidence_outputs(model, *seam._replace(s=x, z=y))
        scores = {
            name: _reduce_score(model, y, seam.x_pred, seam.meta, outputs, name) for name in SCORES
        }
        rows = _iptm_rows(outputs[1][0].to(y.device), seam.meta, centers)
        errors = outputs[2][0].to(y.device).softmax(-1) @ centers
        scores["fixed_contacts"] = (errors * fixed).sum()
        contacts = _contacts(model, y)
        scores["fixed_errors"] = (fixed_errors * contacts).sum() / contacts.sum()
        return scores, rows

    return at, delta, read


def _evaluate(functions, alpha, tangent):
    import torch
    from torch.autograd import forward_ad as ad

    at, delta, read = functions
    # Fused SDPA lacks forward derivatives. Check against the original kernels
    # independently with reverse AD and unmodified finite differences.
    with (
        torch.no_grad(),
        ad.dual_level(),
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
    ):
        x = at(alpha)
        if tangent:
            x = [ad.make_dual(t, d) for t, d in zip(x, delta)]
        scores, rows = read(*x)
        primal, deriv = ad.unpack_dual(torch.cat([torch.stack(list(scores.values())), rows]))
        v = primal.cpu().double().numpy()
        d = deriv.cpu().double().numpy() if tangent else None
        if not np.isfinite(v).all() or (tangent and not np.isfinite(d).all()):
            raise ValueError(f"Non-finite path sample at {alpha}")
        return v, d


def _crosscheck(functions, alpha, names, steps=(1e-3, 1e-4)):
    """Match the Gate A reverse pass, including its FP64 directional sum."""
    import torch

    at, delta, read = functions
    x = [t.requires_grad_() for t in at(alpha)]
    scores, rows = read(*x)
    check = {
        "alpha": float(alpha),
        "values": {k: float(scores[k].detach()) for k in names},
        "winner": int(rows.detach().argmax()),
        "reverse": {},
        "finite_differences": [],
    }
    for i, name in enumerate(names):
        grads = torch.autograd.grad(
            scores[name], x, retain_graph=i + 1 < len(names), allow_unused=True
        )
        check["reverse"][name] = sum(
            float((g * d).sum(dtype=torch.float64)) for g, d in zip(grads, delta) if g is not None
        )
    del scores, rows, grads
    with torch.no_grad():
        for h in steps:
            if not 0 < h < min(alpha, 1 - alpha):
                continue
            left, lr = read(*at(alpha - h))
            right, rr = read(*at(alpha + h))
            check["finite_differences"].append(
                {
                    "h": h,
                    "winners": [int(lr.argmax()), int(rr.argmax())],
                    "slopes": {k: (float(right[k]) - float(left[k])) / (2 * h) for k in names},
                }
            )
    return check


def integrate_path(evaluate, names, *, orders=STEPS, refinements=24, order=8, target=0.01):
    """Compare global GL rules with local errors measured against exact subspans.

    evaluate(alpha, tangent) returns values and optional slopes, with the
    valid alignment rows appended after the named scalar scores.
    """
    n = len(names)
    points = {}

    def get(a, tangent=False):
        a = float(a)
        if a not in points or (tangent and points[a][1] is None):
            points[a] = evaluate(a, tangent)
        return points[a]

    def named(v):
        return {k: float(x) for k, x in zip(names, v[:n])}

    start, end = get(0)[0], get(1)[0]
    span = end - start
    scale = np.maximum(np.abs(span[:n]), MIN_SPAN)
    last = int(end[n:].argmax())

    def summarize(total):
        reconstructed = start[n:] + total[n:]
        return {
            "sum": named(total),
            "relative_error": named(np.abs(total[:n] - span[:n]) / scale),
            "iptm_after_integrating_rows": float(reconstructed.max() - start[n:].max()),
            "endpoint_row_error": float(total[n + last] - span[n + last]),
            "largest_row_error": float(np.abs(total[n:] - span[n:]).max()),
        }

    def panel(a, b, m):
        nodes, w = _rule(a, b, m)
        total = w @ np.stack([get(t, True)[1] for t in nodes])
        residual = total[:n] - (get(b)[0] - get(a)[0])[:n]
        return (a, b, total, residual)

    global_rules = {str(m): summarize(panel(0.0, 1.0, m)[2]) for m in orders}
    # Monitor the original scores only. Never choose segments by the sign of their error.
    edges = [0.0, 0.01, 0.05, 0.15, 0.4, 1.0]
    parts = [panel(a, b, order) for a, b in zip(edges, edges[1:])]

    def describe(parts):
        return [
            {"a": a, "b": b, "span": named(get(b)[0] - get(a)[0]), "residual": named(r)}
            for a, b, _, r in parts
        ]

    initial = describe(parts)
    active = [i for i, k in enumerate(names) if k in SCORES and abs(span[i]) >= MIN_SPAN]
    for i in range(refinements + 1):
        errors = np.abs(np.stack([p[3] for p in parts])) / scale
        if i == refinements or not active or errors.sum(0)[active].max() < target:
            break
        ix = int(errors[:, active].max(1).argmax())
        a, b, _, _ = parts[ix]
        mid = (a + b) / 2
        parts[ix : ix + 1] = [panel(a, mid, order), panel(mid, b, order)]

    trace = []
    for a, (v, d) in sorted(points.items()):
        rows = v[n:]
        trace.append(
            {
                "alpha": a,
                "values": named(v),
                "slopes": None if d is None else named(d),
                "winner": int(rows.argmax()),
                "margin": float(rows.max() - np.partition(rows, -2)[-2]) if len(rows) > 1 else None,
            }
        )
    changes = sum(x["winner"] != y["winner"] for x, y in zip(trace, trace[1:]))
    return {
        "span": named(span),
        "rules": global_rules,
        "initial_panels": initial,
        "composite": {
            **summarize(sum(p[2] for p in parts)),
            "absolute_panel_residual_over_span": named(errors.sum(0)),
            "panels": describe(parts),
            "order": order,
        },
        "observed_winner_changes": changes,
        "trace": trace,
    }


def diagnose(model, seam, *, refinements=24, orders=STEPS, record=None):
    functions = _path_functions(model, seam)
    names = (*SCORES, "fixed_contacts", "fixed_errors")
    checks = []
    for a in _rule(0.0, 1.0, 5)[0]:
        check = _crosscheck(functions, a, names)
        checks.append(check)
        if record is not None:
            record({"check": check})

    def sample(a, tangent):
        values, slopes = _evaluate(functions, a, tangent)
        if record is not None:
            # Include each row so the effect of the maximum can be checked offline.
            record(
                {
                    "alpha": a,
                    "names": names,
                    "values_then_rows": values.tolist(),
                    "slopes_then_rows": slopes.tolist() if tangent else None,
                }
            )
        return values, slopes

    result = integrate_path(sample, names, orders=orders, refinements=refinements)
    result["checks"] = checks
    return result
