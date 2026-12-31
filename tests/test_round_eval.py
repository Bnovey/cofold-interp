import numpy as np
import pandas as pd
import pytest

from igv.round_eval import compare_rounds


@pytest.fixture
def pools():
    return pd.DataFrame(
        {
            "target": "A",
            "round": 1,
            "candidate": [0, 1, 2] * 2,
            "pool": ["control"] * 3 + ["feedback"] * 3,
            "baseline_score": [3, 2, 1] * 2,
            "feature_score": [1, 2, 3] * 2,
            "label": [0, 0, 1, 0, 0, 1],
        }
    )


def test_better_selection_can_hide_zero_generation_gain(pools):
    result = compare_rounds(pools, k=1).iloc[0]
    assert result.selection_gain == result.combined_gain == 1
    assert result.pool_yield_gain == result.generation_gain == result.interaction == 0


def test_generation_and_interaction_by_target(pools):
    other = pools.assign(target="B", label=[0, 0, 1, 1, 0, 1])
    result = compare_rounds(pd.concat([pools, other]), k=1).set_index("target")
    assert result.loc["B", "generation_gain"] == 1
    assert result.loc["B", "interaction"] == -1
    assert result.loc["B", "pool_yield_gain"] == pytest.approx(1 / 3)
    assert result.loc["A", "generation_gain"] == 0


def test_ties_are_order_independent(pools):
    pools["baseline_score"] = [2, 1, 1] * 2
    a = compare_rounds(pools, k=2)
    assert a.control_baseline.item() == 0.25
    pd.testing.assert_frame_equal(a, compare_rounds(pools.iloc[::-1], k=2))


def test_reject_incomplete_or_unmatched_pools(pools):
    for bad in (
        pools.iloc[1:],
        pools.iloc[:3],
        pools.assign(label=np.nan),
        pools.assign(candidate=1),
        pools.assign(feature_score=np.inf),
    ):
        with pytest.raises(ValueError):
            compare_rounds(bad, k=1)
    with pytest.raises(ValueError):
        compare_rounds(pools, k=4)
