"""The step-error estimate is exact on maxima of straight lines."""

import runpy
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_protenix_completeness.py"


@pytest.mark.parametrize("m", [5, 32, 64])
def test_switch_contribution(m):
    estimate = runpy.run_path(str(SCRIPT))["estimate_switches"]
    x = np.array([0.0, 0.25, 0.65, 1.0])
    # Slopes -2, 0, +1. Winners switch at 0.2 and 0.7.
    rows = np.stack([0.4 - 2 * x, 0 * x, x - 0.7], axis=1)
    switches = estimate(x, rows, [str(m)])
    assert [s["crossing"] for s in switches] == pytest.approx([0.2, 0.7])
    assert [s["slope_jump"] for s in switches] == pytest.approx([2.0, 1.0])
    nodes, weights = np.polynomial.legendre.leggauss(m)
    t = (nodes + 1) / 2
    integral = weights @ np.where(t < 0.2, -2, np.where(t < 0.7, 0, 1)) / 2
    residual = integral - (rows[-1].max() - rows[0].max())
    assert sum(s["estimated_signed_residual"][str(m)] for s in switches) == pytest.approx(residual)
