"""Cross-check the 1MHO error attribution via full native-unit decoder outputs."""

import json
import math
from pathlib import Path
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, sae
from protenix_gate_a import _sha256


@torch.no_grad()
def verify():
    torch.set_num_threads(3)
    replay = runpy.run_path(str(Path(__file__).with_name("28_integrate_pair.py")))
    score = runpy.run_path(str(Path(__file__).with_name("29_sae_ig.py")))
    seam, gradients, _, _ = score["verified_integrals"](replay)
    out = replay["OUT"]
    report = out / "feature_ig.json"
    vectors = out / "signed_iptm.pt"
    sources = provenance.assert_provenance(report, **replay["ARM"])["inputs"]
    for key, path in (("vectors", vectors), ("iptm_gradients.pt", replay["CACHE"])):
        if sources[key] != _sha256(path):
            raise ValueError(f"Changed {key}")
    signed = torch.load(vectors, map_location="cpu", weights_only=True)
    s, z = seam.s, seam.z
    width = z.size(-1)
    s0, z0 = s.mean(0), z.mean((0, 1))
    baseline = torch.cat((s0, s0, z0))[None]
    dz = (z - z0).flatten(0, 1)
    rows = json.loads(report.read_text())["results"]
    if [r["index"] for r in rows] != [4, 5, 6, 7]:
        raise ValueError("Missing trained dictionaries")
    for row in rows:
        i = row["index"]
        path = out / "auxk_fits" / f"{i}.pt"
        if _sha256(path) != row["checkpoint"]:
            raise ValueError(f"Changed checkpoint {i}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = sae.TopKSAE(state["center"], state["scale"], 896, 32, seed=0)
        model.load_state_dict(state)
        model.eval()
        # Run both endpoints through the ordinary FP32 model, including its bias.
        y0 = model(baseline)[:, -width:]
        changes = []
        for idx in torch.arange(len(dz)).split(512):
            x = torch.cat((s[idx // len(s)], s[idx % len(s)], z.flatten(0, 1)[idx]), dim=1)
            changes.append(model(x)[:, -width:] - y0)
        error = dz - torch.cat(changes)
        for grid, gradient in gradients.items():
            t = row["grids"][grid]
            e = error * gradient.flatten(0, 1)
            v = signed[i][grid]
            a, b, pooled = float(e.sum()), float(e.abs().sum()), float(v.abs().sum())
            checks = dict(
                residual_sum=a,
                residual_l1=b,
                feature_sum=float(v.sum()),
                pooled_feature_l1=pooled,
                signed_residual_fraction=abs(a) / (abs(a) + pooled),
                local_l1_residual_fraction=b / (b + t["feature_l1"]),
            )
            for key, value in checks.items():
                if not math.isclose(value, t[key], rel_tol=0, abs_tol=1e-6):
                    raise ValueError(f"Disagreement on checkpoint {i} {grid} {key}")
            print(i, grid, "maximum difference", max(abs(t[k] - v) for k, v in checks.items()))


if __name__ == "__main__":
    verify()
