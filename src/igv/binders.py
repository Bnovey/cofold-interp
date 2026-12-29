"""Retrospective Adaptyv EGFR round 2 benchmark on the released AF2 complexes."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from igv.skempi import HYDROPHOBICITY_KD, MAX_ASA_TIEN

REVISION = "7076113f1a68873ff9ebdbef5a7369b90f4d920f"
_BASE = f"https://raw.githubusercontent.com/adaptyvbio/egfr_competition_2/{REVISION}/results/"
SOURCES = {
    "all_submissions.csv": (
        "https://media.githubusercontent.com/media/adaptyvbio/egfr2024_post_competition/"
        "0cf1ed829c26c71e72d138ff91d647a298409821/adaptyv/data/all_submissions.csv"
    ),
    "result_summary.csv": _BASE + "result_summary.csv",
    "replicate_summary.csv": _BASE + "replicate_summary.csv",
    "destress_binder_only.csv": _BASE + "destress_binder_only.csv",
    "structure_predictions.zip": (
        "https://adaptyvbio-egfr-design-competition-2.s3.eu-central-1.amazonaws.com/"
        "structure_predictions.zip"
    ),
    "1ivo.pdb": "https://files.rcsb.org/download/1IVO.pdb",
}
SHA256 = {
    "all_submissions.csv": "47a15837c53e638b0b4eaadbf69f9f32bd84e9b3827f6f494844b83f63a913ab",
    "result_summary.csv": "b98dd231fa663e10e2768ad0cb7c8b33ba993bc809bd6168390ac87120ce3b7b",
    "replicate_summary.csv": "a9209c25f8b891c2ead4cd4fe2573da8e6a5397c8c6b45b3a7e179a8211bf6a8",
    "destress_binder_only.csv": "a970aec4cc6be6d86b2177e6f5a5bcdc6fe6ac93810ff181be368561785fe4ec",
    "structure_predictions.zip": "02d1728f972a0474db29ea5c96bd917fa7a1e3689e6644fcf3c514b518586491",
    "1ivo.pdb": "379b94ebbbb3c0653c85edc13bd2d9dddda5c553e95e7558560f5153c89c6e2f",
}
HIGH_IPTM = 0.80
STRUCTURE = (
    "length",
    "alpha_fraction",
    "strand_fraction",
    "contact_count",
    "buried_area",
    "mean_delta_rsa",
    "patch_fraction",
    "egf_overlap",
)
CONFIDENCE = ("iptm", "negative_pae", "complex_binder_plddt")
CONTROLS = {"Cetuximab_scFv", "Human_EGF"}


def fetch(root: Path, *, offline: bool = False) -> None:
    """Cache the pinned competition release. Never silently replace a changed file."""
    root.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = root / name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
                raise ValueError(f"Checksum mismatch for {path}")
            continue
        if offline:
            raise FileNotFoundError(path)
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != SHA256[name]:
            raise ValueError(f"Checksum mismatch for {url}")
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            tmp.write(response.content)
        os.replace(tmp.name, path)


def load_labels(root: Path) -> pd.DataFrame:
    """One row per measured submission. Reject ambiguous joins and replicate conflicts."""
    summary = pd.read_csv(root / "result_summary.csv", dtype={"binding": str})
    reps = pd.read_csv(root / "replicate_summary.csv", dtype={"binding": str})
    dssp = pd.read_csv(root / "destress_binder_only.csv")
    if summary.name.duplicated().any() or summary.sequence.duplicated().any():
        raise ValueError("Duplicate design name or sequence")
    if not summary.binding.isin(["true", "false", "unknown"]).all():
        raise ValueError("Unexpected binding call")
    # One positive control has duplicate replicate IDs. Controls never enter the cohort.
    designs = summary.loc[~summary.name.isin(CONTROLS)].copy()
    reps = reps.loc[~reps.name.isin(CONTROLS)]
    calls = designs.set_index("name").binding
    if (
        set(reps.name) != set(calls.index)
        or reps.groupby("name").size().min() < 2
        or reps.duplicated(["name", "replicate"]).any()
        or not reps.name.map(calls).eq(reps.binding).all()
    ):
        raise ValueError("Missing, duplicated or inconsistent replicates")
    if not designs.binding.eq("unknown").eq(designs.expression.eq("none")).all():
        raise ValueError("Expression and assay status disagree")
    measured = designs.loc[designs.binding != "unknown"].copy()
    measured["label"] = measured.binding.eq("true").astype(int)
    measured["length"] = measured.sequence.str.len()
    measured["no_match"] = measured.similarity_check.isna()
    measured["negative_pae"] = -measured.pae_interaction
    measured["complex_binder_plddt"] = measured.plddt
    secondary = dssp.rename(
        columns={
            "full_sequence": "sequence",
            "ss_prop_alpha_helix": "alpha_fraction",
            "ss_prop_beta_strand": "strand_fraction",
        }
    )[["sequence", "alpha_fraction", "strand_fraction"]]
    rows = measured.merge(secondary, on="sequence", how="left", validate="one_to_one")
    fields = ["name", "username", "sequence", "label", "no_match", *STRUCTURE[:3], *CONFIDENCE]
    if rows[fields].isna().any().any() or not rows.iptm.between(0, 1).all():
        raise ValueError("Incomplete design metadata or missing DSSP match")
    # Submission names changed between releases. Import only the authors'
    # cohort label by exact sequence, keeping the original assay calls and AF2 scores.
    followup = pd.read_csv(
        root / "all_submissions.csv",
        usecols=["round", "selected", "sequence", "de_novo", "binding"],
    )
    selected = followup.loc[
        (followup["round"] == 2) & followup.selected.isin(["Top 100", "Adaptyv selection"]),
        ["sequence", "de_novo", "binding"],
    ]
    rows = rows[fields].merge(
        selected, on="sequence", how="left", validate="one_to_one", indicator=True
    )
    matched = rows["_merge"].eq("both")
    if not rows.loc[matched, "de_novo"].isin(["De novo", "Existing binder"]).all():
        raise ValueError("Unrecognized follow-up cohort")
    if (
        not rows.loc[matched, "binding"]
        .map({"Yes": 1, "No": 0})
        .eq(rows.loc[matched, "label"])
        .all()
    ):
        raise ValueError("Follow-up and original assay disagree")
    return rows[fields + ["de_novo"]]


def _heavy(chain):
    atoms = [a for r in chain if r.id[0] == " " for a in r if a.element != "H"]
    return np.array([a.coord for a in atoms]), np.array([a.parent.id[1] for a in atoms])


def _contacts(left, right):
    a, i = _heavy(left)
    b, j = _heavy(right)
    hits = cKDTree(a).query_ball_tree(cKDTree(b), r=5.0)
    return {(int(i[k]), int(j[m])) for k, neighbors in enumerate(hits) for m in neighbors}


def _reference(path):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1

    ref = PDBParser(QUIET=True).get_structure("1ivo", str(path))[0]
    footprint = set()
    residues = {}
    for chain in ("A", "B"):
        residues.update({r.id[1]: seq1(r.resname) for r in ref[chain] if r.id[0] == " "})
        for ligand in ("C", "D"):
            footprint.update(i for i, _ in _contacts(ref[chain], ref[ligand]))
    if not footprint:
        raise ValueError("Empty EGF reference footprint")
    return footprint, residues


def _patch_fraction(sequence, exposed, ca):
    from scipy.sparse.csgraph import connected_components

    hydrophobic = np.array([HYDROPHOBICITY_KD[aa] > 0 for aa in sequence])
    points = ca[hydrophobic & exposed]
    if not len(points):
        return 0.0
    tree = cKDTree(points)
    graph = tree.sparse_distance_matrix(tree, 8.0, output_type="coo_matrix")
    _, labels = connected_components(graph, directed=False)
    return np.bincount(labels).max() / int(exposed.sum())


def _structure(job):
    from Bio.PDB import PDBParser, ShrakeRupley
    from Bio.SeqUtils import seq1

    path, name, sequence, footprint, reference = job
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(f"structure_predictions/{name}.pdb")
    model = PDBParser(QUIET=True).get_structure("af2", io.StringIO(raw.decode()))[0]
    binder, receptor = model["A"], model["B"]
    if set(model.child_dict) != {"A", "B"} or seq1("".join(r.resname for r in binder)) != sequence:
        raise ValueError(f"Binder sequence or chain mismatch for {name}")
    # AF2 PDB numbering can include chain offsets. Match by sequence position.
    target = seq1("".join(r.resname for r in receptor))
    if any(target[pos - 1] != aa for pos, aa in reference.items()):
        raise ValueError(f"Unaligned receptor for {name}")
    positions = {r.id[1]: k for k, r in enumerate(receptor, 1)}
    pairs = _contacts(binder, receptor)
    site = {positions[j] for _, j in pairs}

    sr = ShrakeRupley(probe_radius=1.4, n_points=100)
    sr.compute(model, level="R")
    bound = np.array([r.sasa for r in binder])
    sr.compute(binder, level="R")
    free = np.array([r.sasa for r in binder])
    maximum = np.array([MAX_ASA_TIEN[aa] for aa in sequence])
    rsa = np.minimum(1, free / maximum)
    ca = np.array([r["CA"].coord for r in binder])
    return {
        "contact_count": len(pairs),
        "buried_area": (free - bound).sum(),
        "mean_delta_rsa": (rsa - np.minimum(1, bound / maximum)).mean(),
        "patch_fraction": _patch_fraction(sequence, rsa >= 0.2, ca),
        "egf_overlap": len(site & footprint) / len(site | footprint),
    }


def structural_panel(root: Path, rows: pd.DataFrame, workers: int = 1) -> pd.DataFrame:
    footprint, residues = _reference(root / "1ivo.pdb")
    jobs = [
        (root / "structure_predictions.zip", r.name, r.sequence, footprint, residues)
        for r in rows.itertuples()
    ]
    if workers == 1:
        records = list(map(_structure, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(_structure, jobs))
    return rows.drop(columns="sequence").join(pd.DataFrame(records, index=rows.index))
