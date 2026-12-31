"""Analytic row maxima for the ipTM diagnostic."""

import numpy as np
import pytest

from igv.protenix_switches import decompose

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("crossing", [0.23, 0.5, 0.731])
def test_step_predicts_signed_tensor_and_scalar_errors(crossing):
    # Directional slope jumps by just one despite large opposite feature changes.
    gradients = torch.tensor([[1.0, 0.0], [-10.0, 12.0]], dtype=torch.float64)

    def evaluate(x, mode):
        rows = np.array([x, 2 * x - crossing])
        if mode is None:
            return rows, None
        if mode == "max":
            return rows, gradients[rows.argmax()]
        return rows, gradients[mode[1]] - gradients[mode[0]]

    events = []
    result = decompose(evaluate, torch.ones(2), [0.0, 0.4, 1.0], 0.0, 2 - crossing, events.append)
    assert events == result["panels"]
    assert result["observed_switches"] == 1
    assert result["difference_l1"] > 0
    assert result["unexplained_l1"] < 1e-12
    for grid in ("primary", "refined"):
        assert result[grid]["unexplained_local_error"] < 1e-12


def test_no_switch_does_not_explain_a_smooth_error():
    def evaluate(x, mode):
        return np.array([x**32, -1]), torch.tensor([32 * x**31], dtype=torch.float64)

    d = decompose(evaluate, torch.ones(1), [0.0, 1.0], 0.0, 1.0)
    assert d["observed_switches"] == 0 and d["probes"] == 0
    assert d["difference_l1"] == d["unexplained_l1"] > 0
    assert d["primary"]["local_error"] == d["primary"]["unexplained_local_error"] > 0


def test_frozen_grid_with_trained_head():
    import os
    import runpy
    from pathlib import Path
    from igv.protenix_score import forward_trunk, confidence_from_seam
    from igv.protenix_gate import check_score, run_gate
    from igv.protenix_switches import diagnose

    if os.getenv("IGV_TEST_PROTENIX") != "1" or not os.getenv("IGV_PROTENIX_CHECKPOINT"):
        pytest.skip("needs pinned checkpoint and upstream")
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/protenix_gate_a.py"))
    checkpoint = Path(os.environ["IGV_PROTENIX_CHECKPOINT"])
    assert cli["_sha256"](checkpoint) == cli["CHECKPOINT_SHA256"]
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = cli["_load_model"](checkpoint, "cpu", True)
        seam = forward_trunk(model, **cli["_synthetic"](), checkpoint_id=cli["CHECKPOINT_SHA256"])

        def replay(s, z):
            return confidence_from_seam(model, *seam._replace(s=s, z=z), "iptm")

        prior = check_score(replay, "iptm", seam, seam.meta["native"]["iptm"], adaptive=True)
        result = diagnose(model, seam, prior, None)
        assert result["difference_l1"] == pytest.approx(
            prior["adaptive"]["stability"]["z"]["difference_l1"], abs=1e-8
        )
        report = run_gate(model, seam, frame_aware=True, iptm_only=True)
        assert set(report["scores"]) == {"iptm"}
        row = report["scores"]["iptm"]
        assert row["replay"] == prior["replay"] and row["baseline"] == prior["baseline"]
        assert "frame_search" in row["adaptive"]
    finally:
        torch.set_num_threads(previous)
