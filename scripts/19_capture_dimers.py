"""Capture small public dimers for the Stage 0 geometry experiment on CPU."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance
from igv.protenix_score import forward_trunk
import protenix_gate_a as gate
from prepare_protenix_gate import prepare_ccd

DATA = Path("data/protenix/step5")
WEIGHTS = DATA.parent / f"{gate.MODEL}.pt"
# Explicit opt-in only. Preserve the five original Stage 0 defaults.
DEVELOPMENT = {
    "1ARR": "0fdf4f78537033f9f3c8a1dbd6047128258c84628d3307ac4361a03ccc1585f1",
    "1MHO": "e8d68cec814c9ea6f79506c672fe37772c066e9a2bbfec13aa893b34c07adbae",
}
PDB = {
    "1G6U": "1446c2e3875ee7a9d094ec403747ac094ba20b1a7325d4b8005d05d29fbf3f55",
    "2ZTA": "c71d709f5d11a73156f2610cd94dead5812b1e045e8581b8d23c04ff4de749a2",
    "1AFO": "f2cf0724e1911dd4714d29bd9fdf8b8bc78bb9ff7e2c5db1a1e2062574d020c3",
    "1ROP": "974fcb64705502da2f728071e4ad281c0e88d1ae8f25b244ba112c24ca88ba67",
    "1UTG": "e720ee571f99c1ace6f5de4e29b8f39b5e030587acb2ba6aabc7c4cb5cbb0fab",
}


def sequence(code):
    import requests
    from Bio.SeqUtils import seq1

    path = Path("data/raw/step5") / f"{code}.pdb"
    if not path.exists():
        import hashlib

        response = requests.get(f"https://files.rcsb.org/download/{code}.pdb", timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != PDB[code]:
            raise ValueError("Unexpected PDB download")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    if gate._sha256(path) != PDB[code]:
        raise ValueError("PDB digest changed")
    lines = path.read_text().splitlines()
    if not any("AUTHOR DETERMINED BIOLOGICAL UNIT: DIMERIC" in line for line in lines):
        raise ValueError("Expected dimeric assembly")
    seqs = {}
    for line in lines:
        if line.startswith("SEQRES"):
            seqs.setdefault(line[11], []).extend(line[19:].split())
    if len(set(map(tuple, seqs.values()))) != 1:
        raise ValueError("Expected a homodimer")
    # Only model standard protein residues, excluding the 2ZTA N-terminal cap.
    seq = seq1("".join(seqs["A"][1:] if code == "2ZTA" else seqs["A"]))
    if "X" in seq:
        raise ValueError("Nonstandard residue")
    return seq


def capture(root, codes, seed):
    import numpy as np
    import torch
    from protenix.data.inference.infer_dataloader import InferenceDataset

    torch.set_num_threads(3)
    if gate._sha256(WEIGHTS) != gate.CHECKPOINT_SHA256:
        raise ValueError("Expected the audited base checkpoint")
    ccd = prepare_ccd(root)
    records = [
        {"name": code, "sequences": [{"proteinChain": {"sequence": sequence(code), "count": 2}}]}
        for code in codes
    ]
    path = root / "cases.json"
    path.write_text(json.dumps(records))
    cfg = gate._config(False)
    cfg.input_json_path = str(path)
    cfg.dump_dir = str(root)
    cfg.use_msa = cfg.use_template = False
    dataset = InferenceDataset(cfg)
    model = gate._load_model(WEIGHTS, "cpu", False)
    DATA.mkdir(exist_ok=True, parents=True)
    for record in records:
        code = record["name"]
        seq = record["sequences"][0]["proteinChain"]["sequence"]
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        data, atoms, _ = dataset.process_one(record)
        f = data["input_feature_dict"]
        if torch.unique_consecutive(f["asym_id"], return_counts=True)[1].tolist() != [
            len(seq)
        ] * 2 or f["msa"].shape != (1, 2 * len(seq)):
            raise ValueError("Expected two copies and single-sequence input")
        print("starting", code, 2 * len(seq), flush=True)
        start = time.monotonic()
        seam = forward_trunk(
            model,
            f,
            dataset=code,
            chains={"A": seq, "B": seq},
            msa_mode="single",
            checkpoint_id=gate.CHECKPOINT_SHA256,
            seed=seed,
            cache_dir=DATA / "cache",
        )
        output = DATA / f"{code}-{seed}.pt"
        torch.save(
            dict(seam=tuple(seam), sequence=seq * 2, elements=atoms.element.tolist()), output
        )
        provenance.write(
            output,
            "stage1_development" if code in DEVELOPMENT else "stage0_dimer",
            inputs=dict(
                pdb_sha256=PDB[code],
                checkpoint_sha256=gate.CHECKPOINT_SHA256,
                ccd_sha256=ccd,
                sha256=gate._sha256(output),
            ),
            params=dict(
                cycles=model.configs.model.N_cycle, steps=model.configs.sample_diffusion.N_step
            ),
            arm=dict(code=code, seed=seed, msa_mode="single", model=gate.MODEL),
        )
        print("finished", code, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = list(PDB)
    PDB.update(DEVELOPMENT)
    parser.add_argument("--cases", nargs="+", choices=list(PDB), default=defaults)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["PROTENIX_ROOT_DIR"] = tmp
        capture(Path(tmp), args.cases, args.seed)
