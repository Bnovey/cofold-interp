"""Independent cross-chain contact probabilities and signed feature overlap."""

import numpy as np
import torch

from igv import sae_ig, validation_ig as check
from igv.protenix_adaptive import DRIFT_LIMIT


def cross_pairs(asym):
    ids, counts = torch.unique_consecutive(asym, return_counts=True)
    if len(ids) != 2 or counts[0] != counts[1]:
        raise ValueError("Expected two equally sized chains")
    a, b = (asym == ids[0]).nonzero().flatten(), (asym == ids[1]).nonzero().flatten()
    return a.repeat_interleave(len(b)), b.repeat(len(a))


@torch.no_grad()
def integrate(head, z, ij, bins, native):
    """The symmetric linear head couples ij only to ji. Different pairs are disjoint."""
    i, j = ij
    w = head.linear.weight.double()
    bias = head.linear.bias
    z0 = z.mean((0, 1))
    dz = z - z0
    origin = 2 * torch.nn.functional.linear(z0.double(), w, None if bias is None else bias.double())
    step = (dz[i, j].double() + dz[j, i].double()) @ w.T
    mask = (bins < 8).double()
    start = origin.softmax(-1) @ mask
    end = (origin + step).softmax(-1) @ mask
    torch.testing.assert_close(native, native.T, atol=1e-5, rtol=0)
    torch.testing.assert_close(end, native[i, j].double(), atol=1e-5, rtol=0)
    errors, gradients, sums = {}, {}, {}
    for key, order in zip(check.GRIDS, (32, 64), strict=True):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        integral = torch.zeros_like(step)
        for t, weight in zip((nodes + 1) / 2, weights / 2, strict=True):
            p = (origin + t * step).softmax(-1)
            # Derivative of the selected softmax mass with respect to each logit.
            integral.add_(p * (mask - (p @ mask)[:, None]), alpha=float(weight))
        grad = integral @ w
        change = (grad * dz[i, j]).sum(1) + (grad * dz[j, i]).sum(1)
        torch.testing.assert_close(change, end - start, atol=1e-6, rtol=0)
        errors[key] = float((change - (end - start)).abs().max())
        g = torch.zeros_like(z, dtype=torch.double)
        g[i, j] = g[j, i] = grad
        gradients[key], sums[key] = g, float(change.sum())
    return (
        gradients,
        sums,
        dict(
            pairs=len(i),
            baseline=float(start),
            max_pair_error=errors,
            replay_error=float((end - native[i, j]).abs().max()),
        ),
    )


def rank(values, k):
    idx = values.abs().argsort(dim=1, descending=True, stable=True)[:, :k]
    return idx, values.gather(1, idx).sign()


def overlap(left, right, features):
    """Expected overlap with a uniform random permutation, including fixed points."""
    (a, x), (b, y) = left, right
    good = x.ne(0).all(1) & y.ne(0).all(1)
    if not good.any():
        return dict(eligible=0, shared=None, permuted=None, sign_agreement=None)
    a, b, x, y = a[good], b[good], x[good], y[good]
    match = a[:, :, None] == b[:, None, :]
    count = int(match.sum())
    same = int((match & (x[:, :, None] == y[:, None, :])).sum())
    frequency = [torch.bincount(m.flatten(), minlength=features).double() / len(m) for m in (a, b)]
    return dict(
        eligible=len(a),
        shared=count / a.numel(),
        permuted=float(frequency[0] @ frequency[1]) / a.size(1),
        sign_agreement=same / count if count else None,
    )


@torch.no_grad()
def compare_maps(model, s, z, ij, grad, confidence, expected_l1, k=5):
    """Rank both heads on the same checkpoint and the same unordered pair."""
    n = len(s)
    if confidence["tokens"] != n or confidence["features"] != len(model.decoder):
        raise ValueError("Wrong confidence map dimensions")
    s0, z0 = s.mean(0), z.mean((0, 1))
    c0 = model.encode(torch.cat((s0, s0, z0))[None]).double()
    d = model.decoder[:, -z.size(-1) :].double() * model.scale[-z.size(-1) :].double()
    chunks = []
    total = 0.0
    for i, j in zip(ij[0].split(512), ij[1].split(512), strict=True):
        contact, iptm = (d.new_zeros((len(i), len(d))) for _ in range(2))
        for a, b in ((i, j), (j, i)):
            x = torch.cat((s[a], s[b], z[a, b]), dim=1)
            values = (model.encode(x).double() - c0) * (grad[a, b] @ d.T)
            total += float(values.abs().sum())
            contact += values
            idx = a * n + b
            iptm.scatter_add_(1, confidence["indices"][idx].long(), confidence["refined"][idx])
        chunks.append((*rank(contact, k), *rank(iptm, k)))
    np.testing.assert_allclose(total, expected_l1, rtol=1e-8, atol=1e-10)
    a, x, b, y = [torch.cat(col) for col in zip(*chunks, strict=True)]
    return overlap((a, x), (b, y), len(d))


@torch.no_grad()
def attribute(models, seam, gradients, sums, ij, maps):
    rows = {}
    for key, model in models.items():
        row, _ = sae_ig.attribute(model, seam.s, seam.z, gradients, sums)
        if any(v is None or v >= DRIFT_LIMIT for v in row["relative_l1_drift"].values()):
            raise ValueError("Unstable contact attribution")
        if key != "pca32":
            row["overlap"] = compare_maps(
                model,
                seam.s,
                seam.z,
                ij,
                gradients["refined"],
                maps[key],
                row["grids"]["refined"]["feature_l1"],
            )
        # The signed ipTM threshold is specific to the confidence pilot.
        del row["residual_check"]
        row["pairs"] = len(ij[0])
        rows[key] = row
    return dict(metrics=rows, reductions=check.compare(rows)["reductions"])
