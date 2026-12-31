"""Feature and error attribution for a joint dictionary and a pair-only score."""

import math

import torch

from igv.feature_ig import decompose
from igv.protenix_adaptive import DRIFT_LIMIT


def fraction(error, features):
    total = error + features
    return error / total if total else None


@torch.no_grad()
def attribute(model, s, z, gradients, native_sums, *, chunk_size=512):
    """Decompose full-context gradient integrals in bounded chunks of directed pairs.

    Singles affect the codes at both endpoints. Only the decoded z block
    contributes to the fixed-coordinate score. Preserve diagonal pairs.
    """
    grids = ("primary", "refined")
    n, width = s.shape
    if (
        model.training
        or chunk_size < 1
        or not n
        or z.ndim != 3
        or z.shape[:2] != (n, n)
        or model.decoder.size(1) != 2 * width + z.size(-1)
        or set(gradients) != set(grids)
        or set(native_sums) != set(grids)
        or any(g.shape != z.shape or g.device != z.device for g in gradients.values())
    ):
        raise ValueError("Expected a frozen joint encoder and two full directed pair grids")
    decoder = model.decoder[:, 2 * width :].double() * model.scale[2 * width :].double()
    s0 = s.mean(0, keepdim=True)
    z0 = z.mean((0, 1), keepdim=True)
    baseline = torch.cat((s0, s0, z0.view(1, -1)), dim=1)
    c0 = model.encode(baseline).double()
    dz = (z - z0).flatten(0, 1)
    totals = {
        key: dict(
            feature_l1=0.0, residual_l1=0.0, residual_sum=0.0, native_sum=0.0, max_pair_error=0.0
        )
        for key in grids
    }
    signed = {key: decoder.new_zeros(len(decoder)) for key in grids}
    drift = dict(features=0.0, residual=0.0)
    for start in range(0, n * n, chunk_size):
        part = slice(start, min(start + chunk_size, n * n))
        idx = torch.arange(start, part.stop, device=z.device)
        x = torch.cat((s[idx // n], s[idx % n], z.flatten(0, 1)[part]), dim=1)
        dc = model.encode(x).double() - c0
        pair = {}
        for key in grids:
            a = decompose(dz[part], dc, decoder, gradients[key].flatten(0, 1)[part])
            pair[key] = a
            signed[key] += a.features.sum(0)
            t = totals[key]
            t["feature_l1"] += float(a.features.abs().sum())
            t["residual_l1"] += float(a.residual.abs().sum())
            t["residual_sum"] += float(a.residual.sum())
            t["native_sum"] += float(a.native.sum())
            assigned = a.features.sum(1) + a.residual.sum(1)
            error = float((assigned - a.native.sum(1)).abs().max())
            t["max_pair_error"] = max(t["max_pair_error"], error)
        for field in drift:
            drift[field] += float(
                (getattr(pair["primary"], field) - getattr(pair["refined"], field)).abs().sum()
            )
    for key, t in totals.items():
        f = signed[key]
        t["feature_sum"] = float(f.sum())
        t["pooled_feature_l1"] = float(f.abs().sum())
        t["signed_residual_fraction"] = fraction(abs(t["residual_sum"]), t["pooled_feature_l1"])
        t["local_l1_residual_fraction"] = fraction(t["residual_l1"], t["feature_l1"])
        total = t["feature_sum"] + t["residual_sum"]
        if t["max_pair_error"] > 1e-10 or not all(
            math.isclose(v, native_sums[key], rel_tol=1e-9, abs_tol=1e-10)
            for v in (total, t["native_sum"])
        ):
            raise ValueError(f"{key} attribution does not match native integral")
    stability = {}
    for field, name in (("features", "feature_l1"), ("residual", "residual_l1")):
        ref = totals["refined"][name]
        stability[field] = drift[field] / ref if ref else None
    defined = all(d is not None and d < DRIFT_LIMIT for d in stability.values())
    ratios = [t["signed_residual_fraction"] for t in totals.values()]
    status = "INCONCLUSIVE"
    if defined and None not in ratios:
        status = "PASS" if max(ratios) < 0.25 else "FAIL"
    return dict(
        pairs=n * n, grids=totals, relative_l1_drift=stability, residual_check=status
    ), signed
