"""Numerical validation at the frozen Protenix confidence boundary.

Only scalar diagnostics leave the gate. Coordinates, masks and s_inputs stay
fixed. The baseline broadcasts each channel's mean across tokens or pairs.
"""

from __future__ import annotations

import math
import time

import numpy as np

from igv import protenix_adaptive
from igv.protenix_score import SCORES, confidence_from_seam, _confidence_outputs, _iptm_rows

MIN_SPAN = 1e-6
LIMIT = 0.05
STEPS = (5, 32, 64)
ATOL = 1e-5
RTOL = 1e-5


class InvalidReplay(ValueError):
    """Numerical failure, distinct from a missing interface or collapsed span."""


def _scalar(value):
    import torch

    if value.ndim or value.dtype != torch.float32 or not torch.isfinite(value):
        raise InvalidReplay("Expected a finite FP32 scalar")
    return float(value.detach())


def _gradients(score, s, z, name, *, endpoint=False):
    import torch

    if not score.requires_grad:
        raise InvalidReplay("Score is detached")
    grads = torch.autograd.grad(score, (s, z), allow_unused=True)
    for stream, grad in zip(("s", "z"), grads):
        if stream == "s" and name != "plddt_interface":
            if grad is not None:
                raise InvalidReplay("Pair score unexpectedly depends on s")
            continue
        if grad is None:
            raise InvalidReplay(f"Missing {stream} gradient")
        if grad.dtype != torch.float32 or not grad.isfinite().all():
            raise InvalidReplay(f"Invalid {stream} gradient")
        if endpoint and not grad.count_nonzero():
            raise InvalidReplay(f"Zero {stream} gradient at endpoint")
    return grads


def _integral(score_fn, name, origin, delta, steps):
    """Integrate the directional derivative, equivalent to summing all signed IG."""
    import torch

    nodes, weights = np.polynomial.legendre.leggauss(steps)
    total = 0.0
    for alpha, weight in zip((nodes + 1) / 2, weights / 2):
        s, z = [(b + float(alpha) * d).requires_grad_() for b, d in zip(origin, delta)]
        value = score_fn(s, z)
        _scalar(value)
        grads = _gradients(value, s, z, name)
        # Accumulate in FP64 without retaining an activation map per quadrature node.
        for grad, d in zip(grads, delta):
            if grad is not None:
                total += float(weight) * float((grad * d).sum(dtype=torch.float64))
        del value, grads, s, z
    if not math.isfinite(total):
        raise InvalidReplay("Non-finite integral")
    return total


def _measure(device, fn):
    import torch

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    value = fn()
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    return value, elapsed, peak


def frame_reader(model, seam):
    """Read the native winner with the same valid-frame mask and tie rule as ipTM."""
    import torch

    centers = torch.arange(64, device=seam.z.device, dtype=torch.float32) * 0.5 + 0.25

    @torch.no_grad()
    def read(s, z):
        pae = _confidence_outputs(model, *seam._replace(s=s, z=z))[1]
        rows = _iptm_rows(pae[0].to(z.device), seam.meta, centers)
        if not rows.isfinite().all():
            raise InvalidReplay("Non-finite ipTM alignment scores")
        return int(rows.argmax())

    return read


def _adaptive(score_fn, name, origin, delta, baseline, actual, winner, project):
    import torch

    def at(t):
        return tuple(b + t * d for b, d in zip(origin, delta))

    def value_at(t):
        with torch.no_grad():
            return _scalar(score_fn(*at(t)))

    def gradients_at(t):
        s, z = (x.requires_grad_() for x in at(t))
        value = score_fn(s, z)
        _scalar(value)
        gs, gz = _gradients(value, s, z, name)
        return {"z": gz, "s": gs}

    direction = {"z": delta[1]}
    if name == "plddt_interface":
        direction["s"] = delta[0]

    def winner_at(t):
        return winner(*at(t))

    return protenix_adaptive.integrate(
        value_at,
        gradients_at,
        direction,
        baseline,
        actual,
        winner_at=winner_at if winner is not None else None,
        project=project,
    )


def check_score(score_fn, name, seam, native, *, adaptive=False, winner=None, project=None):
    """Check native value and dependency contract before spending time on IG."""
    import torch

    if project is not None and not adaptive:
        raise ValueError("Projection requires adaptive integration")
    if winner is not None and (name != "iptm" or not adaptive):
        raise ValueError("Frame search is defined only for adaptive ipTM")
    if native is None:
        return {"status": "INCONCLUSIVE", "reason": "No eligible pairs, frames or interface"}
    result = {"status": "FAIL"}
    try:
        if not math.isfinite(native):
            raise InvalidReplay("Non-finite inference reference")
        result["native"] = native
        s, z = (t.detach().requires_grad_() for t in (seam.s, seam.z))
        value = score_fn(s, z)
        actual = _scalar(value)
        result["replay"] = actual
        if abs(actual - native) > ATOL + RTOL * abs(native):
            raise InvalidReplay("Frozen inference and replay disagree")
        gradients = _gradients(value, s, z, name, endpoint=True)
        result["gradient_l2"] = {
            key: None if grad is None else float(grad.double().norm())
            for key, grad in zip(("s", "z"), gradients)
        }
        del gradients, value
        with torch.no_grad():
            origin = (
                s.mean(0, keepdim=True).expand_as(s),
                z.mean((0, 1), keepdim=True).expand_as(z),
            )
            delta = (s - origin[0], z - origin[1])
            baseline = _scalar(score_fn(*origin))
        span = actual - baseline
        result.update(baseline=baseline, span=span)
        if abs(span) < MIN_SPAN:
            return dict(result, status="INCONCLUSIVE", reason="Negligible endpoint difference")

        if adaptive:
            info, elapsed, peak = _measure(
                z.device,
                lambda: _adaptive(score_fn, name, origin, delta, baseline, actual, winner, project),
            )
            info.update(seconds=elapsed, peak_allocated_bytes=peak)
            result["adaptive"] = info
            reason = protenix_adaptive.failure(info, LIMIT)
            if reason:
                result["reason"] = reason
            else:
                result["status"] = "PASS"
            return result

        result["quadrature"] = {}
        for m in STEPS:
            total, elapsed, peak = _measure(
                z.device, lambda: _integral(score_fn, name, origin, delta, m)
            )
            error = abs(total - span) / abs(span)
            result["quadrature"][str(m)] = {
                "ig_sum": total,
                "relative_error": error,
                "passes": error < LIMIT,
                "seconds_per_pass": elapsed / m,
                "peak_allocated_bytes": peak,
            }
        # m=64 is diagnostic only. No selecting a passing resolution after the run.
        if all(result["quadrature"][m]["passes"] for m in ("5", "32")):
            result["status"] = "PASS"
        else:
            result["reason"] = "Relative error must be below 5% at both m=5 and m=32"
    except (InvalidReplay, FloatingPointError) as exc:
        result["reason"] = str(exc)
    return result


def run_gate(model, seam, *, adaptive=False, record=None, frame_aware=False, iptm_only=False):
    """Check one capture. A single case cannot establish a multi-case pass."""
    native = seam.meta["native"]
    results = {}
    if iptm_only and not frame_aware:
        raise ValueError("Reduced validation is only defined for frame-aware ipTM")
    for name in (("iptm",) if iptm_only else SCORES):

        def replay(s, z):
            return confidence_from_seam(model, *seam._replace(s=s, z=z), name)

        winner = frame_reader(model, seam) if frame_aware and name == "iptm" else None
        results[name] = check_score(
            replay, name, seam, native[name], adaptive=adaptive or frame_aware, winner=winner
        )
        if record is not None:
            record(name, results[name])
    statuses = {r["status"] for r in results.values()}
    status = next(x for x in ("FAIL", "INCONCLUSIVE", "PASS") if x in statuses)
    return {"status": status, "scores": results}
