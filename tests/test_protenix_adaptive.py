"""Known answers and negative controls for adaptive Gate A."""

import json
from types import SimpleNamespace

import pytest

from igv import protenix_adaptive as rule
from igv.protenix_gate import ATOL, LIMIT, MIN_SPAN, RTOL, check_score


@pytest.fixture
def seam():
    torch = pytest.importorskip("torch")
    # Along the mean-to-endpoint path both off-diagonal entries are 1 + alpha.
    return SimpleNamespace(
        s=torch.tensor([[1.0], [5.0]]), z=torch.tensor([[[0.0], [2.0]], [[2.0], [0.0]]])
    )


def test_linear_streams_and_budget(seam):
    def score(s, z):
        return s[0, 0] - z[0, 1, 0]

    row = check_score(score, "plddt_interface", seam, -1, adaptive=True)
    json.dumps(row, allow_nan=False)
    assert row["status"] == "PASS" and "quadrature" not in row
    info = row["adaptive"]
    assert info["quadrature_nodes"] == 120
    assert info["interior_boundary_evaluations"] == 9
    assert info["primary"]["ig_sum"] == pytest.approx(-3)
    assert info["refined"]["ig_sum"] == pytest.approx(-3)
    assert info["stability"]["s"]["reference_l1"] == pytest.approx(2)
    assert info["stability"]["z"]["reference_l1"] == pytest.approx(1)
    assert info["discarded"] == []
    rule.verify_pass(row, "plddt_interface", LIMIT, MIN_SPAN, ATOL, RTOL)
    del info["stability"]["s"]
    with pytest.raises(ValueError, match="Invalid adaptive pass"):
        rule.verify_pass(row, "plddt_interface", LIMIT, MIN_SPAN, ATOL, RTOL)


def test_kink_refines_and_counts_discarded_nodes(seam):
    def score(s, z):
        x = z[0, 1, 0] - 1
        return (x - 0.3).abs()

    row = check_score(score, "iptm", seam, 0.7, adaptive=True)
    assert row["status"] == "PASS", row
    info = row["adaptive"]
    splits = len(info["discarded"])
    assert 0 < splits <= rule.MAX_SPLITS
    assert info["quadrature_nodes"] == 120 + 32 * splits <= rule.MAX_NODES
    assert set(info["stability"]) == {"z"}
    for key in ("primary", "refined"):
        assert info[key]["absolute_panel_residual_over_span"] < 0.01
        assert info[key]["ig_sum"] == pytest.approx(0.4, rel=0.01)
    rule.verify_pass(row, "iptm", LIMIT, MIN_SPAN, ATOL, RTOL)
    info["refined"]["panels"][0]["residual"] = 1
    with pytest.raises(ValueError, match="Invalid adaptive pass"):
        rule.verify_pass(row, "iptm", LIMIT, MIN_SPAN, ATOL, RTOL)


def test_equal_totals_can_hide_unstable_signed_attributions(seam):
    def score(s, z):
        x, y = z[0, 1, 0], z[1, 0, 0]
        # The two derivatives of the narrow term cancel everywhere on the path.
        bump = (-(((x - 1.7) / 0.025) ** 2)).exp()
        return x + 20 * (x - y) * bump

    row = check_score(score, "gpde", seam, 2, adaptive=True)
    info = row["adaptive"]
    assert row["status"] == "FAIL" and "attribution" in row["reason"]
    assert info["primary"]["relative_error"] < 1e-5
    assert info["refined"]["relative_error"] < 1e-5
    assert info["stability"]["z"]["relative_l1"] > 0.05


def test_budget_exhaustion_cannot_pass_on_cancelling_panel_residuals(seam):
    def score(s, z):
        x = z[0, 1, 0] - 1
        return x + (x * (1 - x)).detach()

    row = check_score(score, "complex_pde", seam, 1, adaptive=True)
    info = row["adaptive"]
    assert row["status"] == "FAIL" and "panel" in row["reason"]
    assert "refined" not in info
    assert info["primary"]["relative_error"] < 1e-6
    assert info["primary"]["absolute_panel_residual_over_span"] > 0.4
    assert len(info["discarded"]) == rule.MAX_SPLITS
    assert info["quadrature_nodes"] == 424


def test_shared_endpoint_contract(seam):
    for native, expected in [(None, "INCONCLUSIVE"), (3, "FAIL"), (4, "INCONCLUSIVE")]:
        row = check_score(lambda s, z: z.sum(), "iptm", seam, native, adaptive=True)
        assert row["status"] == expected and "adaptive" not in row
