#!/usr/bin/env python3
"""Run the retrospective EGFR round 2 benchmark. See notes/BINDER_BASELINES.md."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import Bio
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import binders, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/adaptyv_egfr_r2"))
    parser.add_argument("--output", type=Path, default=Path("results/egfr_r2_baselines.json"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Recompute the structural panel")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")

    binders.fetch(args.root, offline=args.offline)
    rows = binders.load_labels(args.root)
    print(f"{len(rows)} evaluable designs", flush=True)
    cache = args.root / "panel.parquet"
    arm = dict(
        dataset="adaptyv_egfr_round2",
        model="AF2",
        target="EGFR",
        biopython=Bio.__version__,
        panel_version=1,
    )
    inputs = dict(source=binders.SOURCES, sha256=binders.SHA256)
    if cache.exists() and not args.refresh:
        import pandas as pd

        prov = provenance.assert_provenance(cache, **arm)
        if prov["inputs"] != inputs or prov["params"]["sha256"] != digest(cache):
            raise ValueError("Stale or corrupted panel. Recompute with --refresh.")
        panel = pd.read_parquet(cache)
    else:
        panel = binders.structural_panel(args.root, rows, args.workers)
        panel.to_parquet(cache, index=False)
        provenance.write(
            cache, "binder_structures", inputs=inputs, arm=arm, params={"sha256": digest(cache)}
        )
    print("Structural panel ready", flush=True)
    from igv.binder_metrics import benchmark

    report = benchmark(panel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    provenance.write(
        args.output,
        "binder_baselines",
        arm=arm,
        inputs={**inputs, "panel_sha256": digest(cache)},
        params={"sklearn": sklearn.__version__, **report["settings"]},
    )
    print(args.output)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
