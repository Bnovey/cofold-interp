from pathlib import Path
import runpy

import pandas as pd
import pytest

m = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/21_cohort_audit.py"))


def test_target_and_egfr_exclusions():
    rows = []
    for t in m["TARGETS"]:
        for index in [0, 1]:
            name = t + str(index)
            rows.append([t + " Watson et al", t, name, t, index, name, "A", '["B"]', 0.91])
    frame = pd.DataFrame(rows, columns=m["FIELDS"])
    result = m["audit"](frame, ["TrkA0"])
    assert result["removed_egfr_overlap"] == 1
    assert result["upper_bound"] == result["colabfold_pairs"] == 4
    assert result["primary"]["upper_bound"] == 3
    assert result["primary"]["measured"] == 7
    assert result["native_protenix_pairs"] is None
    with pytest.raises(ValueError, match="duplicates"):
        m["audit"](pd.concat([frame, frame]), [])
