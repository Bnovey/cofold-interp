"""Stage 0. Structural labels and linear projections from frozen Protenix pairs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import spearmanr

from igv.skempi import MAX_ASA_TIEN
from igv.subspace_ig import pca_basis

if TYPE_CHECKING:
    from torch import Tensor

LABELS = ("distance", "burial_i", "burial_j")


def burial(coords, elements, tokens, chains, sequence):
    """Shrake-Rupley isolated-chain minus complex RSA in token order."""
    from Bio.PDB import ShrakeRupley
    from Bio.PDB.Atom import Atom
    from Bio.PDB.Model import Model
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Residue import Residue

    n = len(sequence)
    if (
        len(chains) != n
        or coords.shape != (len(elements), 3)
        or len(tokens) != len(elements)
        or not np.array_equal(np.unique(tokens), np.arange(n))
        or not np.isfinite(coords).all()
        or len(set(chains)) < 2
    ):
        raise ValueError("Invalid atom or chain mapping")
    model = Model(0)
    residues = []
    for t, chain in enumerate(chains):
        if chain not in model:
            model.add(Chain(chain))
        res = Residue((" ", t, " "), sequence[t], " ")
        model[chain].add(res)
        residues.append(res)
    for idx, (xyz, symbol, tok) in enumerate(zip(coords, elements, tokens)):
        symbol = symbol.upper()
        if symbol not in {"C", "N", "O", "S"}:
            raise ValueError("Expected standard protein heavy atoms")
        name = f"{symbol}{idx}"
        residues[tok].add(Atom(name, xyz, 0.0, 1.0, " ", name, idx, element=symbol))

    sr = ShrakeRupley(n_points=100, probe_radius=1.4)

    def rsa():
        return np.clip([res.sasa / MAX_ASA_TIEN[aa] for aa, res in zip(sequence, residues)], 0, 1)

    sr.compute(model, level="R")
    bound = rsa()
    for chain in model:
        sr.compute(chain, level="R")
    return rsa() - bound


def observations(seam, sequence, elements):
    """Use all ordered off-diagonal pairs for fitting, never for the IG mask."""
    import torch

    meta = seam.meta
    tok = meta["atom_to_token_idx"].long()
    reps = meta["distogram_rep_atom_mask"].bool()
    n = len(sequence)
    if not torch.equal(tok[reps], torch.arange(n)) or seam.z.shape[:2] != (n, n):
        raise ValueError("Invalid representative atom order")
    coords = seam.x_pred[0].double()
    b = torch.from_numpy(
        burial(coords.numpy(), elements, tok.tolist(), meta["asym_id"].tolist(), sequence)
    )
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    d = torch.cdist(coords[reps], coords[reps])
    return seam.z[i, j].double(), torch.stack((d[i, j], b[i], b[j]), dim=1)


@dataclass
class Probes:
    mean_x: Tensor
    mean_y: Tensor
    weights: Tensor
    bases: dict[str, Tensor]

    def evaluate(self, x, y):
        pred = (x - self.mean_x) @ self.weights + self.mean_y
        result = {}
        for name, a, b in zip(LABELS, pred.T, y.T):
            total = float(((b - b.mean()) ** 2).sum())
            rho = (
                float(spearmanr(a.numpy(), b.numpy()).statistic)
                if total and a.max() > a.min()
                else None
            )
            result[name] = dict(
                spearman=rho, r2=1 - float(((a - b) ** 2).sum()) / total if total else None
            )
        return result


def fit(training):
    import torch

    x, y = [torch.cat(rows).double() for rows in zip(*training)]
    if x.ndim != 2 or y.shape != (len(x), 3) or not x.isfinite().all() or not y.isfinite().all():
        raise ValueError("Invalid training observations")
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    scatter = x.T @ x
    if not scatter.trace() > 0:
        raise ValueError("Constant training channels")
    w = torch.linalg.solve(
        scatter + 0.001 * scatter.diag().mean() * torch.eye(x.size(1), dtype=x.dtype), x.T @ y
    )
    pcs = pca_basis(x, 5)
    both = torch.cat([w, pcs.T], dim=1)
    if torch.linalg.matrix_rank(both) != 8:
        raise ValueError("Expected eight independent directions")
    rng = torch.Generator().manual_seed(73)
    random = torch.randn(both.shape, generator=rng, dtype=torch.double)
    bases = {
        k: torch.linalg.qr(v).Q.T.contiguous()
        for k, v in {"probes": w, "combined": both, "random": random}.items()
    }
    return Probes(mx, my, w, dict(bases, pca=pcs))


def residual_decision(results, targets):
    """Apply the prospective small-dimer criterion. Never relabel failed runs as null effects."""
    reasons = []
    if not targets or len(set(targets)) != len(targets) or set(targets) != set(results):
        return {"status": "INCONCLUSIVE", "reasons": ["incomplete target set"]}
    for label, threshold in zip(LABELS, (0.5, 0.2, 0.2)):
        vals = [results[t]["probes"][label]["spearman"] for t in targets]
        if any(v is None or not np.isfinite(v) for v in vals) or np.median(vals) < threshold:
            reasons.append(f"{label} ranking check")
    for name in targets:
        case = results[name].get("iptm")
        if not case or case["split_status"] != "PASS" or case["native"]["status"] != "PASS":
            reasons.append(f"{name} numerical check")
            continue
        for grid in ("primary", "refined"):
            row = case["native"]["adaptive"]["projection"][grid]["combined"]
            for key in ("residual_variance_ratio", "residual_pair_fraction"):
                value = row[key]
                if value is None or not np.isfinite(value) or value < 0.10:
                    reasons.append(f"{name} {grid} {key}")
    return {"status": "INCONCLUSIVE" if reasons else "PASS", "reasons": reasons}
