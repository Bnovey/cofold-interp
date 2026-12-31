"""Feature IG for a frozen affine decoder at one model boundary.

The last axis holds channels, with arbitrary leading site axes. Use a decoder
in native activation units with one direction per row. A fixed bias cancels
between endpoints. Keep the unexplained part in the original coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class Attribution:
    features: Tensor
    residual: Tensor
    native: Tensor

    def summary(self, score_change: float) -> dict:
        """Use only when this stream covers the full varying model input."""
        import math

        if not math.isfinite(score_change):
            raise ValueError("Expected a finite score change")
        f, r = self.features, self.residual
        feature_l1, residual_l1 = float(f.abs().sum()), float(r.abs().sum())
        mass = feature_l1 + residual_l1
        total = float(f.sum()) + float(r.sum())
        return {
            "score_change": score_change,
            "native_sum": float(self.native.sum()),
            "feature_sum": float(f.sum()),
            "residual_sum": float(r.sum()),
            "accounting_error": abs(total - float(self.native.sum())),
            "completeness_error": abs(total - score_change),
            "residual_l1_fraction": residual_l1 / mass if mass else None,
        }


def decompose(
    delta_h: Tensor, delta_codes: Tensor, decoder: Tensor, mean_gradient: Tensor
) -> Attribution:
    """Allocate a path-integrated gradient, before multiplication by delta_h.

    Inputs may be chunks of positions or directed pairs. Compute the score
    gradient in full context before slicing. delta_codes = encode(h1)-encode(h0).
    """

    inputs = (delta_h, delta_codes, decoder, mean_gradient)
    if (
        delta_h.ndim < 1
        or delta_h.shape != mean_gradient.shape
        or delta_codes.ndim != delta_h.ndim
        or delta_codes.shape[:-1] != delta_h.shape[:-1]
        or decoder.shape != (delta_codes.shape[-1], delta_h.shape[-1])
    ):
        raise ValueError("Incompatible site, feature or channel shapes")
    if any(
        x.device != delta_h.device or not x.is_floating_point() or not x.numel() for x in inputs
    ):
        raise ValueError("Use nonempty floating tensors on one device")
    h, c, d, g = (x.detach().double() for x in inputs)
    result = Attribution(c * (g @ d.T), (h - c @ d) * g, h * g)
    if not all(x.isfinite().all() for x in (result.features, result.residual, result.native)):
        raise FloatingPointError("Non-finite attribution")
    return result


def explain(
    score, encode, decoder: Tensor, baseline: Tensor, endpoint: Tensor, *, edges=(0.0, 1.0), order=8
) -> Attribution:
    """Small single-stream reference implementation on a specified GL grid.

    score must be a differentiable scalar function of a native activation.
    encode maps activations to feature amplitudes. It is used only at the
    endpoints. Supply appropriate panel edges and check convergence separately.
    """
    import numpy as np
    import torch

    edges = tuple(float(t) for t in edges)
    if (
        not edges
        or edges[0] != 0
        or edges[-1] != 1
        or not all(a < b for a, b in zip(edges, edges[1:]))
    ):
        raise ValueError("Panel edges must strictly increase from 0 to 1")
    if (
        baseline.shape != endpoint.shape
        or baseline.device != endpoint.device
        or baseline.dtype != endpoint.dtype
        or not endpoint.is_floating_point()
    ):
        raise ValueError(
            "Baseline and endpoint must have matching shape, device and floating dtype"
        )
    h0, h1 = baseline.detach(), endpoint.detach()
    with torch.no_grad():
        c0, c1 = encode(h0), encode(h1)
        if c0.shape != c1.shape:
            raise ValueError("Encoder must use a fixed feature dictionary")
        dc = c1.double() - c0.double()
    nodes, weights = np.polynomial.legendre.leggauss(order)
    grad = torch.zeros_like(h0, dtype=torch.float64)
    with torch.enable_grad():
        for left, right in zip(edges, edges[1:]):
            half = (right - left) / 2
            for node, w in zip(nodes, weights):
                t = (left + right) / 2 + half * float(node)
                x = torch.lerp(h0, h1, t).requires_grad_()
                y = score(x)
                if y.ndim or not y.requires_grad or not y.isfinite():
                    raise ValueError("Expected a finite differentiable scalar score")
                (g,) = torch.autograd.grad(y, x)
                grad.add_(g, alpha=half * float(w))
    return decompose(h1.double() - h0.double(), dc, decoder, grad)
