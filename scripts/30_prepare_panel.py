"""Verify the frozen 24-dimer split and prepare separate single-sequence input files."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance
from protenix_gate_a import _config, _sha256, MODEL, VERSION
from prepare_protenix_gate import prepare_ccd

MANIFEST = Path("notes/stage1_panel.json")
RAW = Path("data/raw/stage1")
OUT = Path("data/protenix/stage1")
SPLITS = dict(fit=16, validation=4, test=4)


def validate(panel):
    previous, entries = panel["previous"], panel["entries"]
    if {r["code"] for r in previous} != {"1AFO", "1ARR", "1G6U", "1MHO", "1ROP", "1UTG", "2ZTA"}:
        raise ValueError("Unexpected pilot set")
    if Counter(r["split"] for r in entries) != SPLITS:
        raise ValueError("Invalid split counts")
    for key in ("code", "pfam", "uniprot", "cluster30"):
        seen = set()
        for r in previous + entries:
            ids = r[key] if isinstance(r[key], list) else [r[key]]
            if (r in entries and not ids) or any(not x or x in seen for x in ids):
                raise ValueError(f"Missing or repeated {key} at {r['code']}")
            seen.update(ids)


def read_sequence(row):
    from Bio.SeqUtils import seq1
    import requests

    code = row["code"]
    path = RAW / f"{code}.pdb"
    if not path.exists():
        response = requests.get(f"https://files.rcsb.org/download/{code}.pdb", timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != row["sha256"]:
            raise ValueError(f"Download changed for {code}")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(response.content)
    if _sha256(path) != row["sha256"]:
        raise ValueError(f"Unexpected digest for {code}")
    chains = {}
    units = set()
    for line in path.read_text().splitlines():
        if line.startswith("SEQRES"):
            chains.setdefault(line[11], []).extend(line[19:].split())
        if "AUTHOR DETERMINED BIOLOGICAL UNIT:" in line:
            units.add(line.split(":")[-1].strip())
    if (
        units != {"DIMERIC"}
        or len(chains) != 2
        or "A" not in chains
        or len(set(map(tuple, chains.values()))) != 1
    ):
        raise ValueError(f"Expected two identical chains and dimer annotation for {code}")
    sequence = seq1("".join(chains["A"]))
    if len(sequence) != row["length"] or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError(f"Invalid protein sequence for {code}")
    return sequence


def prepare(root):
    import numpy as np
    import random
    import torch
    from protenix import __version__
    from protenix.data.inference.infer_dataloader import InferenceDataset

    if __version__ != VERSION:
        raise ValueError("Wrong Protenix version")
    panel = json.loads(MANIFEST.read_text())
    validate(panel)
    records = {key: [] for key in SPLITS}
    unique = set()
    for row in panel["entries"]:
        seq = read_sequence(row)
        if seq in unique:
            raise ValueError("Duplicate sequence")
        unique.add(seq)
        records[row["split"]].append(
            dict(name=row["code"], sequences=[dict(proteinChain=dict(sequence=seq, count=2))])
        )
    inputs = dict(manifest=_sha256(MANIFEST), script=_sha256(Path(__file__)), ccd=prepare_ccd(root))
    checks = {}
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = _config(False)
    cfg.use_msa = cfg.use_template = False
    cfg.dump_dir = str(root)
    for split, entries in records.items():
        tmp = root / f"{split}.json"
        tmp.write_text(json.dumps(entries, indent=2) + "\n")
        cfg.input_json_path = str(tmp)
        dataset = InferenceDataset(cfg)
        for case in entries:
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            data, _, _ = dataset.process_one(case)
            f = data["input_feature_dict"]
            length = len(case["sequences"][0]["proteinChain"]["sequence"])
            if torch.unique_consecutive(f["asym_id"], return_counts=True)[1].tolist() != [
                length
            ] * 2 or f["msa"].shape != (1, 2 * length):
                raise ValueError(f"Unexpected featurization for {case['name']}")
        path = OUT / tmp.name
        path.write_bytes(tmp.read_bytes())
        checks[split] = dict(cases=[c["name"] for c in entries], sha256=_sha256(path))
        provenance.write(
            path,
            "stage1_panel_inputs",
            arm=dict(model=MODEL, split=split, msa_mode="single"),
            inputs=inputs,
        )
    report = Path("results/stage1/panel.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(checks, indent=2) + "\n")
    provenance.write(
        report, "stage1_panel_preflight", arm=dict(model=MODEL, msa_mode="single"), inputs=inputs
    )
    print(checks)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["PROTENIX_ROOT_DIR"] = tmp
        prepare(Path(tmp))
