"""Stage 1 reconstruction pilot on the verified Stage 0 base-v1 captures."""

import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, sae, subspace_ig
from igv.geometry_probes import residual_decision
from igv.protenix_score import Seam
from protenix_gate_a import CHECKPOINT_SHA256, MODEL, _sha256

TRAIN = ("1G6U", "1UTG")
TEST = ("2ZTA", "1AFO", "1ROP")
REPORT = Path("results/step5/dimers.json")
OUT = Path("results/stage1")
SAMPLING = dict(cutoff=15.0, background=0.05)
COMMON = dict(k=16, seed=0, lr=0.001)
CONFIG = {
    "single": (dict(s=384), dict(**COMMON, features=3072, epochs=100, batch_size=64)),
    "joint": (
        dict(s_i=384, s_j=384, z=128),
        dict(**COMMON, features=3584, epochs=16, batch_size=256),
    ),
}


def load_rows(code, expected):
    path = Path(f"data/protenix/step5/{code}-0.pt")
    prov = provenance.assert_provenance(path, code=code, seed=0, model=MODEL, msa_mode="single")
    if (
        _sha256(path) != expected
        or prov["inputs"]["sha256"] != expected
        or prov["inputs"]["checkpoint_sha256"] != CHECKPOINT_SHA256
        or prov["params"] != {"cycles": 10, "steps": 200}
    ):
        raise ValueError(f"Unexpected capture for {code}")
    seam = Seam(*torch.load(path, map_location="cpu", weights_only=True)["seam"])
    if seam.s.shape[-1] != 384 or seam.z.shape[-1] != 128:
        raise ValueError("Unexpected channel dimensions")
    return dict(single=seam.s, joint=sae.pair_rows(seam, seed=int(code, 36), **SAMPLING))


def pilot(rows, name, streams, settings, arm, inputs):
    train = torch.cat([rows[c][name] for c in TRAIN])
    print(f"Fitting {name} on {len(train)} rows", flush=True)
    model = sae.fit(train, list(streams.values()), **settings)
    pcs = subspace_ig.pca_basis((train - model.center) / model.scale, model.k)
    initial = sae.TopKSAE(
        model.center, model.scale, settings["features"], model.k, seed=settings["seed"]
    )

    def compare(data):
        scores = sae.evaluate(model, data, streams, pcs)
        control = sae.evaluate(initial, data, streams, pcs)
        scores["initial_unused_fraction"] = control["unused_fraction"]
        scores["initial_r2"] = control["sae_r2"]
        return scores

    result = dict(
        streams=streams,
        settings=settings,
        training=compare(train),
        held_out={c: compare(rows[c][name]) for c in TEST},
    )
    checkpoint = OUT / f"{name}.pt"
    torch.save(dict(state=model.state_dict(), k=model.k, pcs=pcs), checkpoint)
    provenance.write(
        checkpoint,
        "stage1_dictionary",
        arm=dict(**arm, dictionary=name),
        inputs=inputs,
        params=dict(**settings, streams=streams, sampling=SAMPLING),
    )
    result["checkpoint_sha256"] = _sha256(checkpoint)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return result


def main():
    torch.set_num_threads(2)
    arm = dict(fit=list(TRAIN), test=list(TEST), model=MODEL, seed=0, msa_mode="single")
    previous = provenance.assert_provenance(REPORT, **arm)
    verified = provenance.assert_provenance(REPORT.with_name("cross_chain.json"), **arm)
    report = json.loads(REPORT.read_text())
    digest = _sha256(REPORT)
    if verified["inputs"]["report"] != digest:
        raise ValueError("Run scripts/22_verify_dimers.py on the current report first")
    if (
        set(TRAIN) & set(TEST)
        or residual_decision(report["results"], TEST) != report["residual_branch"]
        or report["residual_branch"]["status"] != "PASS"
    ):
        raise ValueError("Require disjoint complexes and a passing Stage 0 residual branch")
    captures = {code: previous["inputs"][code] for code in TRAIN + TEST}
    rows = {code: load_rows(code, digest) for code, digest in captures.items()}
    inputs = dict(captures, checkpoint=CHECKPOINT_SHA256, report=digest)
    for path in (Path(__file__), Path(sae.__file__), Path(subspace_ig.__file__)):
        inputs[path.name] = _sha256(path)
    OUT.mkdir(parents=True, exist_ok=True)
    results = {
        name: pilot(rows, name, streams, settings, arm, inputs)
        for name, (streams, settings) in CONFIG.items()
    }
    output = OUT / "pilot.json"
    output.write_text(
        json.dumps(dict(results=results, ig_residual=None), indent=2, allow_nan=False) + "\n"
    )
    provenance.write(output, "stage1_reconstruction_pilot", arm=arm, inputs=inputs, params=SAMPLING)


if __name__ == "__main__":
    main()
