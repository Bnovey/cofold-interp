"""Regression tests for the Step 5 sample-size audit."""

import pandas as pd
import pytest

from igv.binder_matching import match, summarize


def rows(*data):
    return pd.DataFrame(data, columns=["target", "name", "username", "label", "iptm"])


def test_maximize_pairs_before_minimizing_gap():
    # Greedily taking the closest negative for a leaves b unmatched.
    data = rows(
        ("T", "a", "x", 1, 0.82),
        ("T", "b", "y", 1, 0.84),
        ("T", "c", "y", 0, 0.83),
        ("T", "d", "x", 0, 0.80),
    )
    paired = match(data)
    assert list(zip(paired.positive, paired.negative)) == [("a", "d"), ("b", "c")]
    assert summarize(paired)["mean_gap"] == pytest.approx(0.015)
    assert len(match(data, max_gap=0.01)) == 1
    assert summarize(match(data, max_gap=0))["max_gap"] is None


def test_ties_are_reproducible_and_confidence_takes_priority():
    data = rows(
        ("T", "a", "x", 1, 0.9),
        ("T", "b", "x", 0, 0.91),
        ("T", "c", "y", 0, 0.9),
        ("T", "d", "z", 0, 0.9),
    )
    paired = match(data)
    assert paired.gap.item() == 0
    pd.testing.assert_frame_equal(paired, match(data.iloc[::-1]))
    assert match(data, same_submitter=True).negative.item() == "b"


def test_no_cross_target_reuse_or_low_confidence():
    data = rows(
        ("T", "a", "x", 1, 0.8),
        ("T", "b", "y", 1, 0.8),
        ("T", "c", "x", 0, 0.8),
        ("T", "d", "x", 0, 0.799),
        ("U", "e", "x", 0, 0.8),
    )
    paired = match(data)
    assert paired.negative.tolist() == ["c"]
    assert paired.target.tolist() == ["T"]
    with pytest.raises(ValueError):
        match(pd.concat([data, data]))


@pytest.mark.parametrize(
    "column,value", [("label", 2), ("iptm", float("nan")), ("iptm", 1.1), ("name", None)]
)
def test_invalid_designs_are_rejected(column, value):
    data = rows(("T", "a", "x", 1, 0.81))
    data[column] = value
    with pytest.raises(ValueError):
        match(data)
