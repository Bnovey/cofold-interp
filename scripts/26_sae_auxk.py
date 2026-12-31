"""Fit the paired AuxK sweep first, then score every frozen fit on a new dimer."""

import argparse
import json
from pathlib import Path
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, sae
from protenix_gate_a import MODEL, _sha256

OUT = Path("results/stage1")
CACHE = OUT / "auxk_fits"
PILOT = Path(__file__).with_name("23_sae_pilot.py")
CAPTURE = Path(__file__).with_name("19_capture_dimers.py")
TRAIN = ("1G6U", "1UTG", "1ARR")
VALID = "1MHO"
STREAMS = dict(s_i=384, s_j=384, z=128)
ROWS = 2048
DRAW_SEED = 73
SHARED = dict(epochs=8, batch_size=256, lr=0.001, inactive_batches=8, aux_weight=1 / 32)
ARM = dict(model=MODEL, msa_mode="single", seed=0, fit=list(TRAIN), validation=VALID)


def grid():
    for width in (896, 1792, 3584):
        for k in (16, 32):
            for seed in (0, 1):
                for aux_k in (0, 32):
                    yield dict(features=width, k=k, seed=seed, aux_k=aux_k)


def balanced(rows, n, seed):
    rng = torch.Generator().manual_seed(seed)
    if set(rows) != set(TRAIN) or n < 1 or any(len(r) < n for r in rows.values()):
        raise ValueError("Expected enough examples from each training dimer only")
    return torch.cat([rows[c][torch.randperm(len(rows[c]), generator=rng)[:n]] for c in TRAIN])


def inputs(include_validation):
    pilot = runpy.run_path(str(PILOT))
    source = provenance.assert_provenance(
        OUT / "pilot.json", fit=list(TRAIN[:2]), model=MODEL, msa_mode="single", seed=0
    )
    if (
        set(TRAIN + (VALID,)) & set(source["arm"]["test"])
        or VALID in TRAIN
        or source["inputs"][PILOT.name] != _sha256(PILOT)
        or source["params"] != pilot["SAMPLING"]
    ):
        raise ValueError("Unexpected pilot split or loader")
    digests = {
        path.name: _sha256(path) for path in (PILOT, CAPTURE, Path(__file__), Path(sae.__file__))
    }
    expected = runpy.run_path(str(CAPTURE))["DEVELOPMENT"]
    for code in TRAIN + ((VALID,) if include_validation else ()):
        if code in expected:
            path = Path(f"data/protenix/step5/{code}-0.pt")
            prov = provenance.assert_provenance(
                path, code=code, model=MODEL, msa_mode="single", seed=0
            )
            if (
                prov["stage"] != "stage1_development"
                or prov["inputs"]["pdb_sha256"] != expected[code]
            ):
                raise ValueError(f"Unexpected development capture for {code}")
            digests[code] = prov["inputs"]["sha256"]
        else:
            digests[code] = source["inputs"][code]
    return pilot["load_rows"], digests


def save(path, data, digests):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    provenance.write(
        path,
        "stage1_auxk_" + path.stem,
        inputs=digests,
        arm=ARM,
        params=dict(**SHARED, rows_per_dimer=ROWS, draw_seed=DRAW_SEED, streams=STREAMS),
    )


def fit():
    load, digests = inputs(False)
    rows = {c: load(c, digests[c])["joint"] for c in TRAIN}
    x = balanced(rows, ROWS, DRAW_SEED)
    CACHE.mkdir(parents=True, exist_ok=True)
    records = []
    for index, settings in enumerate(grid()):
        print("Fitting", index + 1, settings, flush=True)
        model = sae.fit(x, list(STREAMS.values()), **SHARED, **settings)
        metrics = sae.evaluate(model, x, STREAMS)
        print("Training", metrics, flush=True)
        path = CACHE / f"{index}.pt"
        torch.save(model.state_dict(), path)
        records.append(dict(settings=settings, training=metrics, sha256=_sha256(path)))
    save(CACHE / "fits.json", records, digests)


def evaluate():
    load, digests = inputs(True)
    manifest = CACHE / "fits.json"
    source = provenance.assert_provenance(manifest, **ARM)
    if source["inputs"] != {k: v for k, v in digests.items() if k != VALID}:
        raise ValueError("Fit inputs changed")
    records = json.loads(manifest.read_text())
    if [r["settings"] for r in records] != list(grid()):
        raise ValueError("Incomplete or changed sweep")
    x = load(VALID, digests[VALID])["joint"]
    for index, record in enumerate(records):
        path = CACHE / f"{index}.pt"
        if _sha256(path) != record["sha256"]:
            raise ValueError("Checkpoint mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = record["settings"]
        model = sae.TopKSAE(
            state["center"], state["scale"], cfg["features"], cfg["k"], seed=cfg["seed"]
        )
        model.load_state_dict(state)
        record["validation"] = sae.evaluate(model.eval(), x, STREAMS)
    save(OUT / "auxk.json", dict(results=records), digests)
    print(f"Scored {len(records)} frozen fits on {len(x)} {VALID} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    torch.set_num_threads(2)
    if parser.parse_args().stage == "fit":
        fit()
    else:
        evaluate()
