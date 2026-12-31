"""Frozen 896/32 reconstruction on the panel validation split. Never read test rows."""

import argparse
import json
import os
from pathlib import Path
import random
import runpy
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, protenix_score, sae, subspace_ig
from prepare_protenix_gate import prepare_ccd
import protenix_gate_a as gate

OUT = Path("results/stage1")
DATA = Path("data/protenix/stage1")
INPUT = DATA / "validation.json"
MANIFEST = Path("notes/stage1_panel.json")
ARM = dict(split="validation", model=gate.MODEL, msa_mode="single")


def validation_inputs():
    panel = json.loads(MANIFEST.read_text())
    prep = runpy.run_path(str(Path(__file__).with_name("30_prepare_panel.py")))
    prep["validate"](panel)
    expected = [r for r in panel["entries"] if r["split"] == "validation"]
    preflight = json.loads((OUT / "panel.json").read_text())["validation"]
    prov = provenance.assert_provenance(INPUT, **ARM)
    if (
        prov["inputs"]["manifest"] != gate._sha256(MANIFEST)
        or gate._sha256(INPUT) != preflight["sha256"]
    ):
        raise ValueError("Validation inputs changed after preflight")
    records = json.loads(INPUT.read_text())
    if [r["name"] for r in records] != [r["code"] for r in expected]:
        raise ValueError("Unexpected validation split")
    for row, record in zip(expected, records, strict=True):
        sequence = prep["read_sequence"](row)
        if record["sequences"] != [dict(proteinChain=dict(sequence=sequence, count=2))]:
            raise ValueError("Validation sequences differ from manifest")
    return records


def dictionaries():
    sweep = runpy.run_path(str(Path(__file__).with_name("26_sae_auxk.py")))
    load, digests = sweep["inputs"](False)
    source = OUT / "auxk.json"
    prov = provenance.assert_provenance(source, **sweep["ARM"])
    if any(prov["inputs"][key] != value for key, value in digests.items()):
        raise ValueError("Changed model or dictionary training inputs")
    x = sweep["balanced"](
        {c: load(c, digests[c])["joint"] for c in sweep["TRAIN"]}, sweep["ROWS"], sweep["DRAW_SEED"]
    )
    streams = sweep["STREAMS"]
    center, scale = sae.normalization(x, list(streams.values()))
    pcs = subspace_ig.pca_basis((x - center) / scale, 32)
    variants = {}
    rows = json.loads(source.read_text())["results"]
    if [row["settings"] for row in rows] != list(sweep["grid"]()):
        raise ValueError("Unexpected dictionary manifest")
    for i, row in enumerate(rows):
        cfg = row["settings"]
        if (cfg["features"], cfg["k"]) != (896, 32):
            continue
        ckpt = sweep["CACHE"] / f"{i}.pt"
        if gate._sha256(ckpt) != row["sha256"]:
            raise ValueError("Checkpoint changed")
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if not torch.equal(state["center"], center) or not torch.equal(state["scale"], scale):
            raise ValueError("Normalization changed")
        model = sae.TopKSAE(center.clone(), scale.clone(), 896, 32, seed=cfg["seed"])
        model.load_state_dict(state)
        variants[i] = (cfg, model.eval().requires_grad_(False))
    return variants, streams, pcs


def recover(path, inputs, records):
    """Re-evaluate completed cases from the same run's saved trunk tensors."""
    previous = provenance.assert_provenance(path, **ARM, seed=0)["inputs"]
    for key, value in inputs.items():
        if key != Path(__file__).name and previous.get(key) != value:
            raise ValueError(f"Changed recovery input {key}")
    completed = json.loads(path.read_text())["results"]
    if list(completed) != [r["name"] for r in records[: len(completed)]]:
        raise ValueError("Unexpected validation checkpoint order")
    return completed


def replay_cached(code, seq, features):
    """Temporary paths can change the config digest. Require identical metrics below."""
    digest = protenix_score._digest
    expected = dict(
        dataset=code,
        chains=digest([("A", seq), ("B", seq)]),
        features=digest(features),
        seed=0,
        sample=0,
        msa_mode="single",
        checkpoint=gate.CHECKPOINT_SHA256,
        torch=str(torch.__version__),
        device="cpu",
    )
    for path in sorted((DATA / "cache").glob("*.pt")):
        prov = provenance.assert_provenance(path, cache_key=path.stem)
        identity = prov["inputs"]
        if any(identity.get(k) != v for k, v in expected.items()):
            continue
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if stored["key"] != path.stem or digest(identity) != path.stem:
            raise ValueError("Corrupt validation cache")
        return protenix_score.Seam(*stored["seam"])
    raise ValueError(f"No matching validation cache for {code}")


def run(root, resume=False):
    from protenix.data.inference.infer_dataloader import InferenceDataset

    records = validation_inputs()
    variants, streams, pcs = dictionaries()
    weights = DATA.parent / f"{gate.MODEL}.pt"
    if gate._sha256(weights) != gate.CHECKPOINT_SHA256:
        raise ValueError("Wrong model")
    inputs = {
        p.name: gate._sha256(p)
        for p in (
            INPUT,
            MANIFEST,
            OUT / "auxk.json",
            Path(__file__),
            Path(protenix_score.__file__),
            Path(sae.__file__),
            Path(subspace_ig.__file__),
        )
    }
    inputs.update(checkpoint=gate.CHECKPOINT_SHA256, ccd=prepare_ccd(root))
    cfg = gate._config(False)
    cfg.input_json_path, cfg.dump_dir = str(INPUT), str(root)
    cfg.use_msa = cfg.use_template = False
    dataset = InferenceDataset(cfg)
    model = gate._load_model(weights, "cpu", False)
    output = OUT / "validation.json"
    previous = recover(output, inputs, records) if resume else {}
    rows = {}
    for record in records:
        code = record["name"]
        print("Starting", code, flush=True)
        seq = record["sequences"][0]["proteinChain"]["sequence"]
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        data, _, _ = dataset.process_one(record)
        if code in previous:
            seam = replay_cached(code, seq, data["input_feature_dict"])
        else:
            seam = protenix_score.forward_trunk(
                model,
                data["input_feature_dict"],
                dataset=code,
                chains=dict(A=seq, B=seq),
                msa_mode="single",
                checkpoint_id=gate.CHECKPOINT_SHA256,
                seed=0,
                cache_dir=DATA / "cache",
            )
        x = sae.pair_rows(seam, seed=int(code, 36))
        rows[code] = {
            i: dict(settings=settings, **sae.evaluate(dictionary, x, streams, pcs))
            for i, (settings, dictionary) in variants.items()
        }
        if code in previous:
            if json.loads(json.dumps(rows[code])) != previous[code]:
                raise ValueError(f"Changed reconstruction metrics for {code}")
            print("Verified", code, flush=True)
            continue
        tmp = output.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(complete=len(rows) == len(records), results=rows), indent=2, allow_nan=False
            )
            + "\n"
        )
        tmp.replace(output)
        provenance.write(output, "stage1_validation", arm=dict(**ARM, seed=0), inputs=inputs)
        print("Finished", code, len(x), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["PROTENIX_ROOT_DIR"] = tmp
        run(Path(tmp), args.resume)
