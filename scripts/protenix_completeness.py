#!/usr/bin/env python3
"""Trace the fixed 1VFB Gate A integral on one fresh capture, leaving Gate A untouched."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance
from igv.protenix_path import diagnose
from igv.protenix_score import forward_trunk
from protenix_gate_a import CHECKPOINT_SHA256, MODEL, VERSION, _load_model, _sha256

FEATURES_SHA256 = "7a766626c134ff6ac0b294d4a213d5111a69b61ddc5e58af4581306cc0d7de7d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("data/protenix"))
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["LAYERNORM_TYPE"] = "torch"
    import torch
    from protenix.utils.torch_utils import to_device

    checkpoint = args.inputs / f"{MODEL}.pt"
    features = args.inputs / "gate_a/1vfb.pt"
    journal = args.output.with_suffix(".samples.jsonl")
    for path in (args.output, provenance.sidecar_path(args.output), journal):
        if path.exists() or path.is_symlink():
            parser.error(f"Use a fresh output path. Found {path}")
    original = json.loads(args.original.read_text())
    if original["arm"]["dataset"] != "1VFB" or original["settings"]["synthetic"]:
        parser.error("Expected a real 1VFB Gate A report")
    if _sha256(checkpoint) != CHECKPOINT_SHA256 or _sha256(features) != FEATURES_SHA256:
        parser.error("Checkpoint or features do not match the original run")
    inputs = {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "features_sha256": FEATURES_SHA256,
        "report_sha256": _sha256(args.original),
        "code": {
            p.name: _sha256(p)
            for p in [
                Path(__file__),
                Path(sys.modules[diagnose.__module__].__file__),
                Path(sys.modules[forward_trunk.__module__].__file__),
            ]
        },
    }
    bundle = torch.load(features, weights_only=True, map_location="cpu")
    start = time.monotonic()
    print("Loading frozen model", flush=True)
    model = _load_model(checkpoint, "cuda", False)
    bundle["input_feature_dict"] = to_device(bundle["input_feature_dict"], torch.device("cuda"))
    seam = forward_trunk(model, **bundle, checkpoint_id=CHECKPOINT_SHA256, seed=0)
    print("Captured", seam.meta["native"], time.monotonic() - start, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("x") as stream:

        def record(event):
            print(json.dumps(event, allow_nan=False), file=stream, flush=True)

        record({"inputs": inputs, "native": seam.meta["native"]})
        result = diagnose(model, seam, record=record)
    result["samples_sha256"] = _sha256(journal)
    result["native"] = seam.meta["native"]
    result["seconds"] = time.monotonic() - start
    result["endpoint_differences"] = {
        k: result["trace"][-1]["values"][k] - v["replay"] for k, v in original["scores"].items()
    }
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    provenance.write(
        args.output,
        "protenix_completeness",
        inputs=inputs,
        params={
            **original["settings"],
            "protenix": VERSION,
            "diagnostic": "forward AD and panel refinement",
            "max_refinements": 24,
        },
        arm=original["arm"],
    )
    print("Finished", result["seconds"], result["composite"]["relative_error"])


if __name__ == "__main__":
    main()
