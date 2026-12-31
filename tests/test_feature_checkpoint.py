"""Verify the published confidence diagnostic without requiring local checkpoints."""

import json
from pathlib import Path

import pytest

from igv import protenix_adaptive as adaptive, protenix_gate as gate

FOLDER = Path(__file__).resolve().parents[1] / "results/stage1"


def test_feature_checkpoint():
    native = json.loads((FOLDER / "iptm_replay.json").read_text())
    adaptive.verify_pass(
        native, "iptm", gate.LIMIT, gate.MIN_SPAN, gate.ATOL, gate.RTOL, frame_tokens=176
    )
    evidence = json.loads((FOLDER / "feature_ig.json").read_text())
    sweep = json.loads((FOLDER / "auxk.json").read_text())["results"]
    assert [r["index"] for r in evidence["results"]] == [4, 5, 6, 7]
    assert set(evidence["controls"]) == {"pca32", "untrained0", "untrained1"}
    for r in evidence["results"]:
        assert r["checkpoint"] == sweep[r["index"]]["sha256"]
        assert r["settings"] == sweep[r["index"]]["settings"]
    for r in [*evidence["results"], *evidence["controls"].values()]:
        assert r["pairs"] == 176**2
        assert r["residual_check"] == "PASS"
        assert set(r["relative_l1_drift"]) == {"features", "residual"}
        assert all(0 <= drift < adaptive.DRIFT_LIMIT for drift in r["relative_l1_drift"].values())
        assert set(r["grids"]) == {"primary", "refined"}
        for grid, t in r["grids"].items():
            assert t["max_pair_error"] < 1e-10
            assert t["native_sum"] == pytest.approx(native["adaptive"][grid]["ig_sum"], abs=1e-10)
            assert t["feature_sum"] + t["residual_sum"] == pytest.approx(t["native_sum"], abs=1e-10)
            e = abs(t["residual_sum"])
            assert t["signed_residual_fraction"] == e / (e + t["pooled_feature_l1"])
            assert t["local_l1_residual_fraction"] == t["residual_l1"] / (
                t["residual_l1"] + t["feature_l1"]
            )
            assert t["signed_residual_fraction"] < 0.25
            assert t["local_l1_residual_fraction"] > 0.5
