"""Rebuild the training split, replay saved SAE metrics and fit two linear controls."""

import json
from pathlib import Path
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, sae, subspace_ig
from protenix_gate_a import _sha256


def main():
    torch.set_num_threads(2)
    sweep = runpy.run_path(str(Path(__file__).with_name("26_sae_auxk.py")))
    path = sweep["OUT"] / "auxk.json"
    load, digests = sweep["inputs"](True)
    prov = provenance.assert_provenance(path, **sweep["ARM"])
    if prov["inputs"] != digests:
        raise ValueError("Unexpected inputs or source files")
    results = json.loads(path.read_text())["results"]
    if [r["settings"] for r in results] != list(sweep["grid"]()):
        raise ValueError("Missing or reordered sweep results")
    streams = sweep["STREAMS"]
    rows = {c: load(c, digests[c])["joint"] for c in sweep["TRAIN"]}
    train = sweep["balanced"](rows, sweep["ROWS"], sweep["DRAW_SEED"])
    valid = load(sweep["VALID"], digests[sweep["VALID"]])["joint"]
    center, scale = sae.normalization(train, list(streams.values()))
    basis = subspace_ig.pca_basis((train - center) / scale, 32)
    controls = {}
    for i, row in enumerate(results):
        ckpt = sweep["CACHE"] / f"{i}.pt"
        if _sha256(ckpt) != row["sha256"]:
            raise ValueError(f"Changed checkpoint {i}")
        cfg = row["settings"]
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if not torch.equal(state["center"], center) or not torch.equal(state["scale"], scale):
            raise ValueError(f"Wrong training statistics for checkpoint {i}")
        model = sae.TopKSAE(
            center.clone(), scale.clone(), cfg["features"], cfg["k"], seed=cfg["seed"]
        )
        model.load_state_dict(state)
        model.eval()
        for label, x in (("training", train), ("validation", valid)):
            if sae.evaluate(model, x, streams) != row[label]:
                raise ValueError(f"Cannot reproduce {label} metrics for checkpoint {i}")
        if model.k not in controls:
            controls[model.k] = sae.evaluate(model, valid, streams, basis[: model.k])["pca_r2"]
    output = path.with_name("auxk_pca.json")
    output.write_text(json.dumps(controls, indent=2, allow_nan=False) + "\n")
    provenance.write(
        output,
        "stage1_auxk_replay",
        arm=sweep["ARM"],
        inputs={p.name: _sha256(p) for p in (path, Path(__file__), Path(subspace_ig.__file__))},
    )
    print(f"Replayed {len(results)} checkpoints. Validation PCA R²", controls)


if __name__ == "__main__":
    main()
