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


def test_frame_split_preserves_signed_map_and_verifies_trace(seam):
    # Both rows vary linearly along the path, but the credit for the two
    # entries reverses sharply. Integrating each row separately is exact.
    import torch

    def rows(s, z):
        x, y = z[0, 1, 0] - 1, z[1, 0, 0] - 1
        return torch.stack([x, -10 * x + 12 * y - 0.303])

    def score(s, z):
        return rows(s, z).max(dim=0).values

    row = check_score(
        score,
        "iptm",
        seam,
        float(score(seam.s, seam.z)),
        adaptive=True,
        winner=lambda s, z: int(rows(s, z).argmax()),
    )
    assert row["status"] == "PASS"
    info = row["adaptive"]
    (change,) = info["frame_search"]["changes"]
    assert change["left"] <= 0.303 <= change["right"]
    assert change["right"] - change["left"] <= 1 / 32768
    assert info["quadrature_nodes"] == 144
    assert info["stability"]["z"]["relative_l1"] < 1e-6
    assert info["stability"]["z"]["reference_l1"] == pytest.approx(22 * 0.697 - 0.303, abs=0.001)
    assert any(p["b"] == change["split"] for p in info["primary"]["panels"])
    args = (row, "iptm", LIMIT, MIN_SPAN, ATOL, RTOL)
    rule.verify_pass(*args, frame_tokens=2)
    with pytest.raises(ValueError):
        rule.verify_pass(*args)
    change["split"] = 0.5
    with pytest.raises(ValueError):
        rule.verify_pass(*args, frame_tokens=2)


def test_frame_search_finds_third_winner_and_fails_closed():
    # Both changes lie inside one scan interval with different end winners.
    edges, info = rule.frame_grid(lambda a: 0 if a < 0.251 else 1 if a < 0.256 else 2)
    assert [(c["old"], c["new"]) for c in info["changes"]] == [(0, 1), (1, 2)]
    assert len(edges) == len(rule.EDGES) + 2
    assert info["probes"] <= rule.MAX_PROBES
    edges, info = rule.frame_grid(lambda _: 0)
    assert edges == list(rule.EDGES) and info["probes"] == 133
    with pytest.raises(FloatingPointError, match="budget"):
        rule.frame_grid(lambda a: int(128 * a) % 2)
