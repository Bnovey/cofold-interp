"""Stage 0, Step 5. Split signed z credit at each directed pair."""

from __future__ import annotations

import math

from igv import feature_ig
from igv.protenix_adaptive import DRIFT_LIMIT


def pca_basis(rows, rank):
    """Fit on development rows only. Return orthonormal directions in native units."""
    import torch

    if rows.ndim != 2 or not rows.is_floating_point() or not 0 < rank <= min(rows.shape):
        raise ValueError("Expected floating observations by channels and a valid rank")
    x = rows.detach().double()
    if not x.isfinite().all():
        raise ValueError("Nonfinite PCA input")
    x = x - x.mean(0)
    values, vectors = torch.linalg.eigh(x.T @ x)
    if values[-rank] <= values[-1] * torch.finfo(x.dtype).eps * x.shape[1]:
        raise ValueError("Insufficient rank for PCA")
    return vectors[:, -rank:].flip(1).T.contiguous()


class PairSubspaces:
    """Evaluate alternative bases on identical panels without storing channel maps.

    Each basis is a separate explanation of the same score. Never add across bases.
    """

    def __init__(self, bases, chunk_size=4096):
        import torch

        if not bases or chunk_size < 1:
            raise ValueError("Supply bases and a positive chunk size")
        self.chunk_size = chunk_size
        self.bases = {}
        for name, rows in bases.items():
            if rows.ndim != 2 or not rows.numel() or not rows.is_floating_point():
                raise ValueError("Expected nonempty floating basis rows")
            b = rows.detach().double().clone()
            eye = torch.eye(len(b), device=b.device, dtype=b.dtype)
            if not torch.allclose(b @ b.T, eye, atol=1e-6, rtol=0):
                raise ValueError("Basis rows must be orthonormal")
            self.bases[name] = b

    def __call__(self, delta, gradients):
        import torch

        if set(delta) != {"z"} or set(gradients) != {"z"}:
            raise ValueError("Expected a z-only score")
        z, g = delta["z"], gradients["z"]
        if z.ndim != 3 or z.shape != g.shape or z.shape[0] != z.shape[1]:
            raise ValueError("Expected matching directed pair tensors")
        maps = {}
        for name, basis in self.bases.items():
            if basis.shape[1] != z.shape[-1] or basis.device != z.device:
                raise ValueError("Basis must match z channels and device")
            inside = torch.empty(z.shape[:2], dtype=torch.float64, device=z.device)
            outside = torch.empty_like(inside)
            for start in range(0, inside.numel(), self.chunk_size):
                part = slice(start, start + self.chunk_size)
                h = z.flatten(0, 1)[part].double()
                grad = g.flatten(0, 1)[part]
                a = feature_ig.decompose(h, h @ basis.T, basis, grad)
                inside.view(-1)[part] = a.features.sum(-1)
                outside.view(-1)[part] = a.residual.sum(-1)
            maps[name + "/projected"] = inside
            maps[name + "/residual"] = outside
        return maps

    def summarize(self, maps):
        result = {}
        for name in self.bases:
            a, b = maps[name + "/projected"], maps[name + "/residual"]
            left, right = float(a.abs().sum()), float(b.abs().sum())
            native_var = float((a + b).var(unbiased=False))
            result[name] = dict(
                residual_variance_ratio=(
                    float(b.var(unbiased=False)) / native_var if native_var else None
                ),
                projected_sum=float(a.sum()),
                residual_sum=float(b.sum()),
                projected_pair_l1=left,
                residual_pair_l1=right,
                residual_pair_fraction=right / (left + right) if left + right else None,
            )
        return result


def projection_status(row):
    """Separate Step 5 check. Gate A alone does not validate grouped maps."""
    if row["status"] != "PASS":
        return row["status"]
    info = row["adaptive"]
    result = info["projection"]
    for grid in ("primary", "refined"):
        for groups in result[grid].values():
            total = groups["projected_sum"] + groups["residual_sum"]
            if not math.isclose(total, info[grid]["ig_sum"], rel_tol=1e-9, abs_tol=1e-10):
                return "FAIL"
    drift = [item["relative_l1"] for item in result["stability"].values()]
    if any(x is not None and not x < DRIFT_LIMIT for x in drift):
        return "FAIL"
    if not drift or None in drift:
        return "INCONCLUSIVE"
    return "PASS"
