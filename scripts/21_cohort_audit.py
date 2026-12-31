"""Count eligible assay records without substituting another model's scores for Protenix."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import binder_matching, binders, provenance

CSV = Path("data/raw/step5/final_dataset.csv")
URL = "https://zenodo.org/records/15722219/files/final_dataset.csv?download=1"
SHA = "ced0e4cdc8b97989066eeb061dd8910cf9b8d919c6535ec6064a0681dc15bfba"
TARGETS = ("IL7Ra", "InsulinR", "Mdm2", "Pdl1", "TrkA")
FIELDS = [
    "source",
    "target_id",
    "A_seq",
    "B_seq",
    "binder",
    "binder_id",
    "binder_chain",
    "target_chains",
    "colab_iptm_model_0",
]


def audit(data, egfr):
    x = data.loc[data.source.isin([t + " Watson et al" for t in TARGETS])].copy()
    if (
        x.empty
        or x[FIELDS].isna().any().any()
        or not x.binder.isin([True, False]).all()
        or not x.binder_chain.eq("A").all()
        or not x.target_chains.eq('["B"]').all()
        or set(x.target_id) != set(TARGETS)
        or not (x.target_id + " Watson et al").eq(x.source).all()
        or x.groupby("target_id").B_seq.nunique().max() != 1
        or x.B_seq.nunique() != len(TARGETS)
        or x.binder_id.duplicated().any()
        or x.A_seq.duplicated().any()
    ):
        raise ValueError("Check the Watson cohort mapping, binary calls and duplicates")
    overlap = x.A_seq.isin(egfr)
    x = x.loc[~overlap].copy()
    x["username"] = "Watson"
    rows = x.rename(
        columns={
            "target_id": "target",
            "binder_id": "name",
            "binder": "label",
            "colab_iptm_model_0": "iptm",
        }
    )
    pairs = binder_matching.match(rows)
    groups = {}
    for t, g in rows.groupby("target"):
        pos = int(g.label.sum())
        groups[t] = dict(
            measured=len(g),
            positive=pos,
            negative=len(g) - pos,
            upper_bound=min(pos, len(g) - pos),
            colabfold_pairs=int((pairs.target == t).sum()),
        )
    # Mdm2 is a p53 scaffolding exercise with a different design protocol.
    eligible = [g for t, g in groups.items() if t != "Mdm2"]
    return dict(
        primary={
            key: sum(g[key] for g in eligible)
            for key in ("measured", "positive", "negative", "upper_bound", "colabfold_pairs")
        },
        by_target=groups,
        removed_egfr_overlap=int(overlap.sum()),
        measured=len(rows),
        positive=int(rows.label.sum()),
        negative=int(rows.label.eq(False).sum()),
        upper_bound=sum(v["upper_bound"] for v in groups.values()),
        colabfold_pairs=len(pairs),
        native_protenix_pairs=None,
    )


def main():
    if not CSV.exists():
        import requests

        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != SHA:
            raise ValueError("Unexpected release")
        CSV.parent.mkdir(exist_ok=True, parents=True)
        CSV.write_bytes(r.content)
    with CSV.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected local CSV")
    root = Path("data/raw/adaptyv_egfr_r2")
    binders.fetch(root, offline=True)
    egfr = binders.load_labels(root)
    report = audit(pd.read_csv(CSV, usecols=FIELDS), egfr.sequence)
    output = Path("results/step5/cohort.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    provenance.write(
        output,
        "stage0_cohort",
        inputs=dict(url=URL, sha256=SHA, egfr=binders.SHA256),
        params=dict(high=binders.HIGH_IPTM, gap=binder_matching.MAX_GAP),
        arm=dict(source="Watson", score="colab_iptm_model_0"),
    )
    print(report)


if __name__ == "__main__":
    main()
