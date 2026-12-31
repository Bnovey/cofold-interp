#!/usr/bin/env python3
"""CPU smoke test on the trained Protenix head with artificial inputs only."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import protenix_gate_a as gate
from igv import provenance
from igv.protenix_gate import check_score, frame_reader
from igv.protenix_score import confidence_from_seam, forward_trunk
from igv.subspace_ig import PairSubspaces, pca_basis, projection_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/stage0_subspace_smoke.json"))
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoint.resolve():
        parser.error("Choose an output distinct from the checkpoint")
    if gate._sha256(args.checkpoint) != gate.CHECKPOINT_SHA256:
        parser.error("Expected the audited Protenix base checkpoint")
    os.environ["LAYERNORM_TYPE"] = "torch"
    import torch

    torch.set_num_threads(1)
    model = gate._load_model(args.checkpoint, "cpu", synthetic=True)
    fixture = gate._synthetic()

    def capture(seed):
        return forward_trunk(
            model,
            fixture["input_feature_dict"].copy(),
            dataset=fixture["dataset"],
            chains=fixture["chains"],
            msa_mode=fixture["msa_mode"],
            checkpoint_id=gate.CHECKPOINT_SHA256,
            seed=seed,
        )

    # In-sample numerical control only.
    seam = capture(0)
    rows = seam.z.flatten(0, 1)
    basis = pca_basis(rows, 5)
    rng = torch.Generator().manual_seed(73)
    random = torch.linalg.qr(torch.randn(rows.shape[1], 5, generator=rng, dtype=torch.double)).Q.T
    project = PairSubspaces({"pca": basis, "random": random})

    def score(s, z):
        return confidence_from_seam(model, *seam._replace(s=s, z=z), "iptm")

    row = check_score(
        score,
        "iptm",
        seam,
        seam.meta["native"]["iptm"],
        adaptive=True,
        winner=frame_reader(model, seam),
        project=project,
    )
    arm = dict(
        model=gate.MODEL,
        protenix=gate.VERSION,
        score="iptm",
        synthetic=True,
        seed=0,
        rank=5,
        random_seed=73,
        pca_fit="same_fixture",
        device="cpu",
    )
    report = dict(settings=arm, native_check=row, projection_status=projection_status(row))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    provenance.write(
        args.output,
        "stage0_subspace_smoke",
        inputs={"checkpoint_sha256": gate.CHECKPOINT_SHA256},
        arm=arm,
    )
    print(args.output, report["projection_status"])
    return 0 if report["projection_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
