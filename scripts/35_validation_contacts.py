"""Contact probability attribution and independent structure checks on validation only."""

import json
import os
from pathlib import Path
import random
import runpy
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import contact_ig, provenance, sae_ig, validation_ig
from protenix_gate_a import _sha256, _config

HERE = Path(__file__).resolve().parent
PILOT = runpy.run_path(str(HERE / "34_validation_features.py"))
NATIVE = PILOT["NATIVE"]
PANEL = PILOT["PANEL"]
OUT = PANEL["OUT"]
DOCKQ = OUT / "dockq-env/bin/DockQ"
# Residue numbers corresponding to the first SEQRES position. Verify every ATOM residue.
FIRST = {"4DJG": 100, "1UDV": 1, "4RZK": 77, "5Z28": 3}


def reference(path, sequence, first):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1

    lines = [
        line.split() for line in path.read_text().splitlines() if line.startswith("REMARK 350")
    ]
    transform = [v[4:] for v in lines if len(v) > 2 and v[2].startswith("BIOMT")]
    if not any(v[-3:] == ["CHAINS:", "A,", "B"] for v in lines) or not np.array_equal(
        np.array(transform, dtype=float), np.eye(3, 4)
    ):
        raise ValueError("Expected deposited chains A and B with identity transform")
    model = PDBParser(QUIET=True).get_structure("ref", path)[0]
    xyz = np.full((2, len(sequence), 3), np.nan)
    for i, chain in enumerate("AB"):
        for res in model[chain]:
            hetero, num, ins = res.id
            if hetero.strip():
                continue
            idx = num - first
            if ins.strip() or not (0 <= idx < len(sequence)) or seq1(res.resname) != sequence[idx]:
                raise ValueError(f"Ambiguous sequence mapping {path.name} {chain} {num}")
            atom = "CA" if sequence[idx] == "G" else "CB"
            if atom in res and res[atom].occupancy > 0:
                xyz[i, idx] = res[atom].coord
    return np.linalg.norm(xyz[0, :, None] - xyz[1, None, :], axis=-1)


def structural_check(root, code, seq, seam, atoms, p):
    from biotite.structure.io.pdb import PDBFile
    from sklearn.metrics import average_precision_score

    path = Path("data/raw/stage1") / f"{code}.pdb"
    first = FIRST[code]
    dist = reference(path, seq, first)
    rep = seam.meta["distogram_rep_atom_mask"].bool().numpy()
    if (
        not np.array_equal(atoms.distogram_rep_atom_mask.astype(bool), rep)
        or list(atoms.atom_name[rep]) != ["CA" if x == "G" else "CB" for x in seq * 2]
        or list(atoms.res_id[rep]) != list(range(1, len(seq) + 1)) * 2
        or list(atoms.chain_id[rep]) != list("A" * len(seq) + "B" * len(seq))
    ):
        raise ValueError("Unexpected representative atoms")
    atoms.coord = seam.x_pred[0].numpy()
    atoms.res_id = atoms.res_id + first - 1
    predicted = root / f"{code}.pdb"
    file = PDBFile()
    file.set_structure(atoms)
    file.write(predicted)
    assignments = {}
    for label, d in (("AB", dist), ("BA", dist.T)):
        dest = root / f"{code}_{label}.json"
        subprocess.run(
            [
                str(DOCKQ),
                str(predicted),
                str(path),
                "--no_align",
                "--mapping",
                f"AB:{label}",
                "--json",
                str(dest),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        info = json.loads(dest.read_text())
        if info["best_mapping_str"] != f"AB:{label}" or len(info["best_result"]) != 1:
            raise ValueError("Unexpected DockQ mapping")
        mask = np.isfinite(d)
        target = d[mask] < 8
        if not 0 < target.sum() < target.size:
            raise ValueError("Missing reference class")
        assignments[label] = dict(
            dockq=info["GlobalDockQ"],
            resolved=int(target.size),
            positives=int(target.sum()),
            prevalence=float(target.mean()),
            average_precision=float(average_precision_score(target, p[mask])),
        )
    best = max(assignments, key=lambda name: assignments[name]["dockq"])
    return dict(selected=best, assignments=assignments)


def control_maps(code, seam, models, saved, source):
    """Post hoc overlap check with shared but untrained encoder activations."""
    path = NATIVE["OUT"] / f"{code}.pt"
    if _sha256(path) != source["gradients"]:
        raise ValueError("Changed confidence gradients")
    gradients = torch.load(path, map_location="cpu", weights_only=True)
    sums = {g: saved["native"]["adaptive"][g]["ig_sum"] for g in gradients}
    maps = {}
    for key in ("untrained0", "untrained1"):
        model = models[key]
        row, signed = sae_ig.attribute(model, seam.s, seam.z, gradients, sums)
        if row != saved["metrics"][key]:
            raise ValueError(f"Changed ipTM control {code} {key}")
        maps[key], _ = validation_ig.pair_maps(model, seam.s, seam.z, gradients, signed, row)
    return maps


@torch.no_grad()
def run(root):
    from protenix.data.inference.infer_dataloader import InferenceDataset
    from protenix.model import sample_confidence as native

    records, common = NATIVE["inputs"]()
    conf = OUT / "validation_ig.json"
    previous = provenance.assert_provenance(conf, **PILOT["ARM"])["inputs"]
    confidence = json.loads(conf.read_text())
    if not confidence["complete"] or any(previous[k] != v for k, v in common.items()):
        raise ValueError("Missing matching confidence results")
    paths = [
        Path(__file__),
        HERE / "34_validation_features.py",
        conf,
        OUT / "auxk.json",
        *(Path(m.__file__) for m in (contact_ig, sae_ig, validation_ig, native)),
    ]
    source = dict(common)
    for path in paths:
        digest = _sha256(path)
        if path.name in previous and previous[path.name] != digest:
            raise ValueError(f"Changed input {path.name}")
        source[path.name] = digest
    source["ccd"] = PANEL["prepare_ccd"](root)
    cfg = _config(False)
    cfg.input_json_path, cfg.dump_dir = str(PANEL["INPUT"]), str(root)
    cfg.use_msa = cfg.use_template = False
    dataset = InferenceDataset(cfg)
    head = runpy.run_path(str(HERE / "20_dimer_ig.py"))["heads"]().distogram_head
    params = native.get_bin_params(cfg.loss.distogram)
    bins = native.get_bin_centers(**params)
    _, _, models = PILOT["dictionaries"]()
    torch.set_num_threads(3)
    results = {}
    for record in records:
        code = record["name"]
        seq = record["sequences"][0]["proteinChain"]["sequence"]
        seam, digest = NATIVE["capture"](record)
        path = NATIVE["OUT"] / f"{code}_pairs.pt"
        if digest != previous[code]["capture"] or _sha256(path) != previous[code]["maps"]:
            raise ValueError("Changed confidence inputs")
        source[code] = previous[code]
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        data, atoms, _ = dataset.process_one(record)
        cached = PANEL["replay_cached"](code, seq, data["input_feature_dict"])
        if not torch.equal(cached.z, seam.z) or not torch.equal(cached.x_pred, seam.x_pred):
            raise ValueError("Featurization differs from saved capture")
        ij = contact_ig.cross_pairs(seam.meta["asym_id"])
        p = native.compute_contact_prob(head(seam.z), **params)
        grads, sums, checks = contact_ig.integrate(head, seam.z, ij, bins, p)
        structure = structural_check(
            root, code, seq, seam, atoms, p[ij].reshape(len(seq), -1).numpy()
        )
        maps = torch.load(path, map_location="cpu", weights_only=True)
        maps.update(control_maps(code, seam, models, confidence["results"][code], source[code]))
        scores = contact_ig.attribute(models, seam, grads, sums, ij, maps)
        results[code] = dict(checks=checks, structure=structure, **scores)
        print(code, checks, structure, flush=True)
        del maps, grads
    output = OUT / "contact_ig.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(results=results), indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    arm = dict(**{k: v for k, v in PILOT["ARM"].items() if k != "score"}, score="contact")
    version = subprocess.check_output(
        [
            str(DOCKQ.with_name("python")),
            "-c",
            "from importlib.metadata import version; print(version('DockQ'))",
        ],
        text=True,
    ).strip()
    provenance.write(
        output,
        "validation_contact_ig",
        arm=arm,
        inputs=source,
        params=dict(**params, threshold=8, orders=[32, 64], dockq=version, top=5),
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["PROTENIX_ROOT_DIR"] = tmp
        run(Path(tmp))
