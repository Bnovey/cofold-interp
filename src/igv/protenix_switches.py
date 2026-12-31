"""Diagnostic only. Decompose ipTM quadrature error on two frozen Gate A grids."""

from __future__ import annotations

import math

from igv.protenix_adaptive import ORDER
from igv.protenix_gate import ATOL, MIN_SPAN, RTOL, _gradients
from igv.protenix_path import _rule
from igv.protenix_score import _confidence_outputs, _iptm_rows

DEPTH = 8
MAX_PROBES = 192
MAX_SWITCHES = 32


def _weight_error(a, b, left, right, crossing):
    # The bracket contains no interior quadrature nodes. Include a node at
    # the right endpoint even when the interpolated crossing ties that node.
    x, w = _rule(a, b, ORDER)
    assert a <= left < right <= b
    return float(w[x >= right].sum()) - (b - crossing)


def _switches(samples, probe, budget):
    """Bisect every observed change, allowing a third winner inside a bracket."""

    def split(a, b, depth):
        i, j = samples[a].argmax(), samples[b].argmax()
        if i == j:
            return
        if depth and budget[0] > 0:
            mid = (a + b) / 2
            samples[mid] = probe(mid)
            budget[0] -= 1
            yield from split(a, mid, depth - 1)
            yield from split(mid, b, depth - 1)
            return
        before = float(samples[a][i]) - float(samples[a][j])
        after = float(samples[b][j]) - float(samples[b][i])
        t = a + (b - a) * before / (before + after)
        yield a, b, t, int(i), int(j)

    points = sorted(samples)
    for a, b in zip(points, points[1:]):
        yield from split(a, b, DEPTH)


def decompose(evaluate, delta, edges, baseline, endpoint, record=None):
    """evaluate(alpha, mode) gives rows and optionally a max or row-difference gradient."""
    import torch

    span = endpoint - baseline
    if (
        abs(span) < MIN_SPAN
        or not (edges[0] == 0 and edges[-1] == 1)
        or any(a >= b for a, b in zip(edges, edges[1:]))
    ):
        raise ValueError("Invalid frozen grid or negligible span")
    primary = torch.zeros_like(delta, dtype=torch.float64)
    refined = torch.zeros_like(primary)
    predicted = torch.zeros_like(primary)
    panels = []
    budget = [MAX_PROBES]
    count = 0
    boundaries = {}

    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2
        for x in (a, mid, b):
            if x not in boundaries:
                boundaries[x] = evaluate(x, None)[0]
        samples = {x: boundaries[x] for x in (a, mid, b)}

        def panel(lo, hi):
            acc = torch.zeros_like(primary)
            for x, w in zip(*_rule(lo, hi, ORDER)):
                rows, grad = evaluate(float(x), "max")
                samples[float(x)] = rows
                acc.add_(grad, alpha=float(w))
                del grad
            acc.mul_(delta)
            start = baseline if lo == 0 else float(samples[lo].max())
            end = endpoint if hi == 1 else float(samples[hi].max())
            return dict(a=lo, b=hi, residual=float(acc.sum()) - (end - start), estimated=0.0), acc

        coarse, difference = panel(a, b)
        primary.add_(difference)
        children = []
        for lo, hi in ((a, mid), (mid, b)):
            child, fine = panel(lo, hi)
            children.append(child)
            refined.add_(fine)
            difference.sub_(fine)
            del fine

        # A discontinuity contributes a vector step. Integrate that step
        # analytically, keeping its sign before comparing the two tensor maps.
        local = torch.zeros_like(primary)
        switches = []
        for left, right, t, i, j in _switches(samples, lambda x: evaluate(x, None)[0], budget):
            event = dict(left=left, right=right, crossing=t, old=i, new=j)
            switches.append(event)
            count += 1
            if count > MAX_SWITCHES:
                continue
            rows, grad = evaluate(t, (i, j))
            jump = grad.double().mul_(delta)
            del grad
            slope = float(jump.sum())
            child = children[int(left >= mid)]
            p = _weight_error(a, b, left, right, t)
            r = _weight_error(child["a"], child["b"], left, right, t)
            coarse["estimated"] += p * slope
            child["estimated"] += r * slope
            local.add_(jump, alpha=p - r)
            event.update(
                slope_jump=slope,
                gap=float(rows.max() - min(rows[i], rows[j])),
                primary_weight_error=p,
                refined_weight_error=r,
            )
            del jump
        predicted.add_(local)
        trace = [
            dict(alpha=x, winner=int(rows.argmax()), iptm=float(rows.max()))
            for x, rows in sorted(samples.items())
        ]
        item = dict(
            primary=coarse,
            refined=children,
            switches=switches,
            trace=trace,
            difference_l1=float(difference.abs().sum()),
            unexplained_l1=float((difference - local).abs().sum()),
        )
        del difference, local
        panels.append(item)
        if record:
            record(item)

    def summary(parts, total):
        return dict(
            ig_sum=float(total.sum()),
            relative_error=abs(float(total.sum()) - span) / abs(span),
            local_error=sum(abs(p["residual"]) for p in parts) / abs(span),
            unexplained_local_error=sum(abs(p["residual"] - p["estimated"]) for p in parts)
            / abs(span),
        )

    difference = primary - refined
    return dict(
        panels=panels,
        observed_switches=count,
        probes=MAX_PROBES - budget[0],
        budget_exhausted=budget[0] == 0 or count > MAX_SWITCHES,
        primary=summary([p["primary"] for p in panels], primary),
        refined=summary([c for p in panels for c in p["refined"]], refined),
        reference_l1=float(refined.abs().sum()),
        difference_l1=float(difference.abs().sum()),
        unexplained_l1=float((difference - predicted).abs().sum()),
    )


def diagnose(model, seam, prior, record):
    import torch

    s, z = seam.s.detach(), seam.z.detach()
    bs, bz = s.mean(0, keepdim=True).expand_as(s), z.mean((0, 1), keepdim=True).expand_as(z)
    ds, dz = s - bs, z - bz
    centers = torch.arange(64, device=z.device, dtype=torch.float32) * 0.5 + 0.25

    def evaluate(t, mode):
        with torch.set_grad_enabled(mode is not None):
            x, y = (s, z) if t == 1 else (bs + t * ds, bz + t * dz)
            if mode is not None:
                x.requires_grad_()
                y.requires_grad_()
            pae = _confidence_outputs(model, *seam._replace(s=x, z=y))[1]
            rows = _iptm_rows(pae[0].to(z.device), seam.meta, centers)
            if not rows.isfinite().all():
                raise ValueError("Non-finite ipTM row")
            grad = None
            if mode is not None:
                score = rows.max(dim=-1).values if mode == "max" else rows[mode[1]] - rows[mode[0]]
                grad = _gradients(score, x, y, "iptm")[1]
            return rows.detach().cpu().double().numpy(), grad

    baseline = float(evaluate(0, None)[0].max())
    replay = float(evaluate(1, None)[0].max())
    native = seam.meta["native"]["iptm"]
    for current, ref in (
        (replay, native),
        (replay, prior["replay"]),
        (baseline, prior["baseline"]),
    ):
        if not math.isfinite(current) or not abs(current - ref) <= ATOL + RTOL * abs(ref):
            raise ValueError("Diagnostic endpoints disagree with native or historical ipTM")
    panels = prior["adaptive"]["primary"]["panels"]
    edges = [panels[0]["a"]] + [p["b"] for p in panels]
    result = decompose(evaluate, dz, edges, baseline, replay, record)
    return dict(native=native, replay=replay, baseline=baseline, **result)
