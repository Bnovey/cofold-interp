"""Prepare fixed Stage 0 numerical fixtures offline, keeping the holdout separate."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import tempfile
import zipfile
from pathlib import Path

from igv import provenance
from igv.protenix_score import _digest
from protenix_gate_a import CHECKPOINT_SHA256, MODEL, VERSION, _config, _sha256

RAW = Path("data/raw")
DEST = Path("data/protenix/gate_a")
EXAMPLE = "begonia.sp.13.EGFR_l88_s11832_mpnn1_model2"
REFERENCE_SHA = "e95e6f68eb94395d3967723203c231006f10647c17e9cccd402cc936cffc788b"
HOLDOUT_SHA = "92a6153cd4970117914d0767ee52838c860b1c9e6a05833b3f390bf502a2b3e1"


FRAME_HOLDOUT_SHA = "d3a23d95d5a2817cd1cee12a9cccb73884b1d1d74de2af03aa9dccc1b5679b76"


def fixtures(holdout=False, frame_holdout=False):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1

    def chains(raw, order):
        model = PDBParser(QUIET=True).get_structure("example", io.StringIO(raw.decode()))[0]
        result = {}
        for cid in order:
            seq = seq1("".join(res.resname for res in model[cid] if res.id[0] == " "))
            if not seq or "X" in seq:
                raise ValueError(f"Unexpected residue in chain {cid}")
            result[cid] = seq
        return result

    if frame_holdout:
        raw = (RAW / "4fqi_hlab.pdb").read_bytes()
        if hashlib.sha256(raw).hexdigest() != FRAME_HOLDOUT_SHA:
            raise ValueError("4FQI source changed")
        yield "4fqi_hl", "4FQI_HL", chains(raw, "HL"), raw
        return

    if holdout:
        raw = (RAW / "3hfm.pdb").read_bytes()
        if hashlib.sha256(raw).hexdigest() != HOLDOUT_SHA:
            raise ValueError("3HFM source changed")
        yield "3hfm", "3HFM", chains(raw, "HLY"), raw
        return

    from igv.binders import fetch, load_labels

    ref = (RAW / "1vfb.pdb").read_bytes()
    if hashlib.sha256(ref).hexdigest() != REFERENCE_SHA:
        raise ValueError("1VFB source changed")
    yield "1vfb", "1VFB", chains(ref, "ABC"), ref

    root = RAW / "adaptyv_egfr_r2"
    fetch(root, offline=True)
    rows = load_labels(root)
    first = rows[(rows.de_novo == "De novo") & (rows.label == 1)].sort_values("name").iloc[0]
    if first["name"] != EXAMPLE:
        raise ValueError("Unexpected competition fixture")
    with zipfile.ZipFile(root / "structure_predictions.zip") as archive:
        raw = archive.read(f"structure_predictions/{EXAMPLE}.pdb")
    pair = chains(raw, "AB")
    if pair["A"] != first.sequence:
        raise ValueError("Competition example does not match its published record")
    yield "egfr", f"adaptyv_egfr_r2/{EXAMPLE}", pair, raw


def prepare_ccd(root):
    """Generate the standard-residue cache locally. Never load a downloaded pickle."""
    from Bio.Data.IUPACData import protein_letters_1to3
    from biotite.structure.info import get_from_ccd
    from biotite.structure.io.pdbx import CIFBlock, CIFCategory, CIFColumn, CIFFile
    from scripts.gen_ccd_cache import _get_component_rdkit_mol_processing

    path = root / "common/components.cif"
    path.parent.mkdir(parents=True)
    file = CIFFile()
    for code in sorted(x.upper() for x in protein_letters_1to3.values()):
        block = CIFBlock()
        for category in ("chem_comp", "chem_comp_atom", "chem_comp_bond"):
            data = get_from_ccd(category, code)
            block[category] = CIFCategory(
                {
                    key: CIFColumn(c.as_array(str), None if c.mask is None else c.mask.array)
                    for key, c in data.items()
                }
            )
        file[code] = block
    file.write(path)
    from protenix.data.core import ccd

    for code in file:
        mol = _get_component_rdkit_mol_processing((code, path))
        if mol is None or not mol.ref_mask.all():
            raise ValueError(f"Missing component reference for {code}")
        ccd._ccd_rdkit_mols[code] = mol
    return _sha256(path)


def prepare(root, holdout=False, frame_holdout=False):
    import numpy as np
    import torch
    from protenix.data.inference.infer_dataloader import InferenceDataset
    from protenix.model.protenix import update_input_feature_dict
    from protenix.model.modules.embedders import InputFeatureEmbedder

    torch.set_num_threads(1)
    checkpoint = DEST.parent / f"{MODEL}.pt"
    if _sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected base checkpoint at {checkpoint}")
    ccd_sha = prepare_ccd(root)
    cases = list(fixtures(holdout, frame_holdout))
    records = [
        {
            "name": case,
            "sequences": [
                {"proteinChain": {"sequence": seq, "count": 1}} for seq in chains.values()
            ],
        }
        for case, _, chains, _ in cases
    ]
    path = root / "cases.json"
    path.write_text(json.dumps(records))
    cfg = _config(False)
    cfg.input_json_path = str(path)
    cfg.dump_dir = str(root)
    cfg.use_msa = cfg.use_template = False
    dataset = InferenceDataset(cfg)
    embedder = InputFeatureEmbedder(**cfg.model.input_embedder, esm_configs=cfg.esm).eval()
    # Map the checkpoint and touch only the input module on this CPU machine.
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")["model"]
    prefix = "module.input_embedder."
    embedder.load_state_dict(
        {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)},
        strict=True,
    )
    DEST.mkdir(parents=True, exist_ok=True)
    for record, (case, name, chains, raw) in zip(records, cases):
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        data, _, _ = dataset.process_one(record)
        features = data["input_feature_dict"]
        n = sum(map(len, chains.values()))
        counts = torch.unique_consecutive(features["asym_id"], return_counts=True)[1]
        if (
            counts.tolist() != list(map(len, chains.values()))
            or features["msa"].shape != (1, n)
            or features["distogram_rep_atom_mask"].sum().item() != n
        ):
            raise ValueError(f"{case} chain lengths, alignment or atom mapping mismatch")
        with torch.no_grad():
            embedded = embedder(
                update_input_feature_dict(dict(features)), inplace_safe=False, chunk_size=32
            )
        if embedded.shape != (n, 449) or not embedded.isfinite().all():
            raise ValueError(f"{case} failed input embedding check")
        bundle = dict(input_feature_dict=features, dataset=name, chains=chains, msa_mode="single")
        output = DEST / f"{case}.pt"
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            staged = Path(tmp) / output.name
            torch.save(bundle, staged)
            loaded = torch.load(staged, map_location="cpu", weights_only=True)
            torch.testing.assert_close(
                features, loaded["input_feature_dict"], equal_nan=False, atol=0, rtol=0
            )
            staged.replace(output)
        provenance.write(
            output,
            "protenix_features",
            inputs={
                "pdb_sha256": hashlib.sha256(raw).hexdigest(),
                "ccd_sha256": ccd_sha,
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "preparation_sha256": _sha256(Path(__file__)),
                "tensor_digest": _digest(features),
                "features_sha256": _sha256(output),
            },
            params={
                "seed": 0,
                "templates": False,
                "protenix": VERSION,
                "input_embedder": MODEL,
                "tokens": int(data["N_token"].item()),
                "atoms": int(data["N_atom"].item()),
            },
            arm={"dataset": name, "msa_mode": "single"},
        )
        print(case, data["N_token"].item(), data["N_atom"].item(), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frame-holdout", action="store_true", help="Prepare only 4FQI H and L")
    mode.add_argument("--holdout", action="store_true", help="Prepare only the unseen 3HFM case")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        os.environ["PROTENIX_ROOT_DIR"] = root
        prepare(Path(root), args.holdout, args.frame_holdout)
