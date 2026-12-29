"""Closed-form controls for the scalar completeness diagnostic."""

import json

import numpy as np
import pytest

from igv.protenix_path import integrate_path


def test_switching_maximum():
    def evaluate(x, tangent):
        rows = [x, 0.6 - x]
        slope = np.array([1 if x > 0.3 else -1, 1, -1])
        return np.array([max(rows), *rows]), slope if tangent else None

    result = integrate_path(evaluate, ["iptm"], orders=(5,))
    json.dumps(result, allow_nan=False)
    assert result["observed_winner_changes"] == 1
    assert result["span"]["iptm"] == pytest.approx(0.4)
    rule = result["rules"]["5"]
    assert rule["relative_error"]["iptm"] > 0.05
    assert rule["iptm_after_integrating_rows"] == pytest.approx(0.4)
    assert result["composite"]["absolute_panel_residual_over_span"]["iptm"] < 0.01


def test_steep_smooth_curve_without_row_switches():
    def evaluate(x, tangent):
        v = np.full(2, np.exp(-500 * x))
        return v, -500 * v if tangent else None

    result = integrate_path(evaluate, ["iptm"], orders=(5,))
    assert result["observed_winner_changes"] == 0
    assert result["rules"]["5"]["relative_error"]["iptm"] > 0.99
    assert result["composite"]["relative_error"]["iptm"] < 0.01


def test_refinement_does_not_force_completeness():
    def evaluate(x, tangent):
        return np.full(2, x), np.zeros(2) if tangent else None

    result = integrate_path(evaluate, ["iptm"], orders=(5,), refinements=3)
    assert len(result["composite"]["panels"]) == len(result["initial_panels"]) + 3
    assert result["composite"]["relative_error"]["iptm"] == pytest.approx(1)
