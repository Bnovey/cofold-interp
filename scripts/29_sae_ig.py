"""Evaluate all four frozen 896/32 dictionaries on the same verified ipTM integral."""

import json
from pathlib import Path
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import feature_ig, provenance, sae, sae_ig, subspace_ig
from igv import protenix_adaptive, protenix_gate as gate
from igv.protenix_score import Seam
from protenix_gate_a import _sha256


def verified_integrals(paths):
    source = paths["inputs"]()
    report, cache = paths["REPORT"], paths["CACHE"]
    for path, expected in ((cache, source), (report, dict(source, gradients=_sha256(cache)))):
        if provenance.assert_provenance(path, **paths["ARM"])["inputs"] != expected:
            raise ValueError(f"Changed replay inputs for {path}")
    row = json.loads(report.read_text())
    original = torch.load(paths["CAPTURE"], map_location="cpu", weights_only=True)
    seam = Seam(*original["seam"])
    if row["status"] != "PASS" or row["native"] != seam.meta["native"]["iptm"]:
        raise ValueError("Require a passing native ipTM replay on this capture")
    protenix_adaptive.verify_pass(
        row, "iptm", gate.LIMIT, gate.MIN_SPAN, gate.ATOL, gate.RTOL, frame_tokens=len(seam.s)
    )
    gradients = torch.load(cache, map_location="cpu", weights_only=True)
    native_sums = {g: row["adaptive"][g]["ig_sum"] for g in ("primary", "refined")}
    return seam, gradients, native_sums, source


class JointPCA(torch.nn.Module):
    """Rank-matched alternative in the same normalized joint coordinates."""

    def __init__(self, train, widths, rank):
        super().__init__()
        self.center, self.scale = sae.normalization(train, widths)
        self.decoder = subspace_ig.pca_basis((train - self.center) / self.scale, rank)

    def encode(self, rows):
        return ((rows - self.center) / self.scale).double() @ self.decoder.T


def main():
    torch.set_num_threads(3)
    paths = runpy.run_path(str(Path(__file__).with_name("28_integrate_pair.py")))
    sweep = runpy.run_path(str(Path(__file__).with_name("26_sae_auxk.py")))
    out = paths["OUT"]
    seam, gradients, native_sums, source = verified_integrals(paths)
    report = out / "auxk.json"
    prov = provenance.assert_provenance(report, **sweep["ARM"])
    if (
        sweep["VALID"] != paths["CODE"]
        or paths["CODE"] in sweep["TRAIN"]
        or prov["inputs"][paths["CODE"]] != source["capture"]
        or prov["inputs"]["sae.py"] != _sha256(Path(sae.__file__))
    ):
        raise ValueError("Wrong dictionary split, capture or implementation")
    candidates = json.loads(report.read_text())["results"]
    if [c["settings"] for c in candidates] != list(sweep["grid"]()):
        raise ValueError("Unexpected checkpoint manifest")
    load, digests = sweep["inputs"](False)
    if any(prov["inputs"][key] != value for key, value in digests.items()):
        raise ValueError("Training inputs differ from the original sweep")
    rows = {c: load(c, digests[c])["joint"] for c in sweep["TRAIN"]}
    train = sweep["balanced"](rows, sweep["ROWS"], sweep["DRAW_SEED"])
    # Reproduce the two-thread statistics used to train the dictionaries.
    torch.set_num_threads(2)
    pca = JointPCA(train, list(sweep["STREAMS"].values()), 32)
    torch.set_num_threads(3)
    results = []
    vectors = {}
    for i, entry in enumerate(candidates):
        cfg = entry["settings"]
        if (cfg["features"], cfg["k"]) != (896, 32):
            continue
        path = sweep["CACHE"] / f"{i}.pt"
        if _sha256(path) != entry["sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not torch.equal(state["center"], pca.center) or not torch.equal(
            state["scale"], pca.scale
        ):
            raise ValueError("Dictionary normalization does not reproduce")
        model = sae.TopKSAE(
            state["center"], state["scale"], cfg["features"], cfg["k"], seed=cfg["seed"]
        )
        model.load_state_dict(state)
        metrics, signed = sae_ig.attribute(
            model.eval().requires_grad_(False), seam.s, seam.z, gradients, native_sums
        )
        results.append(dict(index=i, settings=cfg, checkpoint=entry["sha256"], **metrics))
        vectors[i] = signed
        print(i, cfg, metrics, flush=True)
    if len(results) != 4:
        raise ValueError("Expected both seed pairs")
    controls = {}
    for key, model in [
        ("pca32", pca),
        ("untrained0", sae.TopKSAE(pca.center, pca.scale, 896, 32, seed=0)),
        ("untrained1", sae.TopKSAE(pca.center, pca.scale, 896, 32, seed=1)),
    ]:
        controls[key], vectors[key] = sae_ig.attribute(
            model.eval().requires_grad_(False), seam.s, seam.z, gradients, native_sums
        )
    arm = dict(**paths["ARM"], features=896, k=32, fit=list(sweep["TRAIN"]))
    for path in (
        report,
        paths["REPORT"],
        paths["CACHE"],
        Path(__file__),
        Path(feature_ig.__file__),
        Path(sae_ig.__file__),
        Path(subspace_ig.__file__),
        Path(sae.__file__),
    ):
        source[path.name] = _sha256(path)
    codes = out / "signed_iptm.pt"
    torch.save(vectors, codes)
    provenance.write(codes, "stage1_signed_iptm_features", arm=arm, inputs=source)
    output = out / "feature_ig.json"
    output.write_text(
        json.dumps(dict(results=results, controls=controls), indent=2, allow_nan=False) + "\n"
    )
    provenance.write(
        output, "stage1_feature_ig", arm=arm, inputs=dict(source, vectors=_sha256(codes))
    )


if __name__ == "__main__":
    main()
