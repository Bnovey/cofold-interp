#!/usr/bin/env python3
"""Estimate EGFR pairing capacity from pinned local labels and published AF2 scores."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import binders, provenance
from igv.binder_matching import GAPS, MAX_GAP, match, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/adaptyv_egfr_r2"))
    parser.add_argument("--output", type=Path, default=Path("results/egfr_r2_matching.json"))
    args = parser.parse_args()
    if args.output.suffix != ".json":
        parser.error("Choose a JSON report path")
    binders.fetch(args.root, offline=True)
    rows = binders.load_labels(args.root)
    cohort = rows[rows.de_novo.eq("De novo")].assign(target="EGFR")
    high = cohort[cohort.iptm >= binders.HIGH_IPTM]
    prior = Path("results/igv-gate-83b109ceef52/reports/egfr.json")
    if args.output.resolve() in (prior.resolve(), provenance.sidecar_path(prior).resolve()):
        parser.error("Output would overwrite the validation evidence")
    arm = provenance.assert_provenance(
        prior, model="protenix_base_default_v1.0.0", msa_mode="single", synthetic=False
    )["arm"]
    gate = json.loads(prior.read_text())
    if arm != gate["arm"] or not arm["dataset"].startswith("adaptyv_egfr_r2/"):
        raise ValueError("Expected EGFR numerical development fixture")
    fixture = arm["dataset"].split("/", 1)[1]
    af2 = float(cohort.loc[cohort.name == fixture, "iptm"].item())
    native = float(gate["scores"]["iptm"]["native"])
    settings = dict(
        high_iptm_min=binders.HIGH_IPTM,
        primary_max_gap=MAX_GAP,
        sensitivity_gaps=list(GAPS),
        scipy=scipy.__version__,
    )
    primary = match(cohort)
    report = dict(
        source="Adaptyv Bio EGFR round 2 (ODbL), author-classified de novo, AF2",
        settings=settings,
        measured=len(cohort),
        measured_positive=int(cohort.label.sum()),
        high_positive=int(high.label.sum()),
        high_negative=int((high.label == 0).sum()),
        primary=summarize(primary),
        sensitivity=[dict(limit=g, **summarize(match(cohort, max_gap=g))) for g in GAPS],
        same_submitter=summarize(match(cohort, same_submitter=True)),
        excluding_development_case=summarize(match(cohort[cohort.name != fixture])),
        development_case=dict(af2_iptm=af2, protenix_single_sequence_iptm=native),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pairs_path = args.output.with_suffix(".pairs.csv")
    primary.to_csv(pairs_path, index=False)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    inputs = dict(sha256=binders.SHA256, gate_sha256=hashlib.sha256(prior.read_bytes()).hexdigest())
    for path in (args.output, pairs_path):
        provenance.write(
            path,
            "binder_matching",
            inputs=inputs,
            params=settings,
            arm=dict(dataset="adaptyv_egfr_round2", model="AF2", target="EGFR"),
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
