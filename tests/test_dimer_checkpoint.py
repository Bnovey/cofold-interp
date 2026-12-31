"""Verify the published Stage 0 evidence without rerunning Protenix."""

import json
from pathlib import Path

from igv.geometry_probes import residual_decision
from igv.protenix_adaptive import verify_pass
from igv.protenix_gate import ATOL, LIMIT, MIN_SPAN, RTOL
from igv.subspace_ig import projection_status


def test_dimer_checkpoint():
    path = Path(__file__).resolve().parents[1] / "results/step5/dimers.json"
    report = json.loads(path.read_text())
    results = report["results"]
    lengths = {"2ZTA": 66, "1AFO": 80, "1ROP": 126}
    assert residual_decision(results, tuple(lengths)) == report["residual_branch"]
    assert report["residual_branch"]["status"] == "PASS"
    for code, length in lengths.items():
        for score in ("iptm", "gpde"):
            row = results[code][score]
            verify_pass(
                row["native"],
                score,
                LIMIT,
                MIN_SPAN,
                ATOL,
                RTOL,
                frame_tokens=length if score == "iptm" else None,
            )
            assert projection_status(row["native"]) == row["split_status"] == "PASS"
