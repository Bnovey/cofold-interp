"""CPU regression checks for the Adaptyv retrospective benchmark."""

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from igv import binders


def _tables(root):
    summary = pd.DataFrame(
        {
            "name": ["Human_EGF", "a", "b", "c"],
            "username": [None, "one", "two", "three"],
            "sequence": ["AAA", "AG", "GG", "CC"],
            "binding": ["true", "true", "false", "unknown"],
            "expression": ["high", "medium", "high", "none"],
            "similarity_check": [None, None, 0.8, 0.3],
            "iptm": [None, 0.8, 0.9, 0.7],
            "pae_interaction": [None, 6.0, 12.0, 20.0],
            "plddt": [None, 80.0, 90.0, 70.0],
        }
    )
    summary.to_csv(root / "result_summary.csv", index=False)
    reps = pd.concat([summary[["name", "binding"]].assign(replicate=i) for i in (1, 2)])
    reps.to_csv(root / "replicate_summary.csv", index=False)
    pd.DataFrame(
        {
            "full_sequence": ["GG", "AG", "CC"],
            "ss_prop_alpha_helix": [0.0, 0.5, 0.2],
            "ss_prop_beta_strand": [1.0, 0.0, 0.0],
        }
    ).to_csv(root / "destress_binder_only.csv", index=False)
    pd.DataFrame(
        {
            "round": [1, 2, 2],
            "selected": ["Top 100", "Adaptyv selection", "No"],
            "binding": ["No", "Yes", "No"],
            "sequence": ["AG", "AG", "GG"],
            "de_novo": ["Existing binder", "De novo", "De novo"],
        }
    ).to_csv(root / "all_submissions.csv", index=False)


def test_measured_labels_and_sequence_join(tmp_path):
    _tables(tmp_path)
    rows = binders.load_labels(tmp_path)
    assert rows.name.tolist() == ["a", "b"]
    assert rows.label.tolist() == [1, 0]
    assert rows.no_match.tolist() == [True, False]
    assert rows.alpha_fraction.tolist() == [0.5, 0.0]
    assert rows.negative_pae.tolist() == [-6.0, -12.0]
    assert rows.de_novo.iloc[0] == "De novo"
    assert pd.isna(rows.de_novo.iloc[1])


def test_conflicting_followup_call(tmp_path):
    _tables(tmp_path)
    path = tmp_path / "all_submissions.csv"
    path.write_text(path.read_text().replace("Yes", "No"))
    with pytest.raises(ValueError, match="assay disagree"):
        binders.load_labels(tmp_path)


@pytest.mark.parametrize("error", ["duplicate", "missing", "conflict"])
def test_replicate_guard(tmp_path, error):
    _tables(tmp_path)
    path = tmp_path / "replicate_summary.csv"
    frame = pd.read_csv(path)
    if error == "missing":
        frame = frame.drop(1)
    elif error == "duplicate":
        frame.loc[1, "replicate"] = 2
    else:
        frame.loc[1, "binding"] = "false"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="replicates"):
        binders.load_labels(tmp_path)


def test_offline_checksums(tmp_path, monkeypatch):
    monkeypatch.setattr(binders, "SOURCES", {"fake": "unused"})
    monkeypatch.setattr(binders, "SHA256", {"fake": hashlib.sha256(b"ok").hexdigest()})
    with pytest.raises(FileNotFoundError):
        binders.fetch(tmp_path, offline=True)
    (tmp_path / "fake").write_bytes(b"ok")
    binders.fetch(tmp_path, offline=True)
    (tmp_path / "fake").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        binders.fetch(tmp_path, offline=True)


def test_largest_connected_patch():
    points = np.array([[0.0, 0, 0], [8.0, 0, 0], [25.0, 0, 0], [1.0, 0, 0]])
    assert binders._patch_fraction("AAAQ", np.ones(4, dtype=bool), points) == 0.5
    assert binders._patch_fraction("AAAQ", np.zeros(4, dtype=bool), points) == 0


def test_structure_numbers_by_sequence_position(tmp_path):
    pytest.importorskip("Bio")
    # Two close atom pairs belong to the same residue pair. Receptor PDB numbering starts at 9.
    pdb = """ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C
ATOM      2  CB  ALA A   1       0.000   1.000   0.000  1.00 80.00           C
ATOM      3  CA  GLY B   9       3.000   0.000   0.000  1.00 80.00           C
ATOM      4  CA  GLY B  10      23.000   0.000   0.000  1.00 80.00           C
"""
    path = tmp_path / "fake.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("structure_predictions/test.pdb", pdb)
    features = binders._structure((path, "test", "A", {1, 2}, {1: "G", 2: "G"}))
    assert features["contact_count"] == 1
    assert features["egf_overlap"] == 0.5
    assert features["buried_area"] > 0
    assert 0 < features["mean_delta_rsa"] <= 1
    with pytest.raises(ValueError, match="Binder sequence"):
        binders._structure((path, "test", "G", {1}, {1: "G"}))


def test_tied_curves_agree_with_sklearn_and_resample_submitters():
    metrics = pytest.importorskip("sklearn.metrics")
    from igv.binder_metrics import _curves, _weights

    scores = np.array([0.9, 0.9, 0.8, 0.8, 0.3, 0.3])
    y = np.array([1, 0, 1, 1, 0, 0])
    weights = _weights(y, np.repeat(np.arange(3), 2), 20)
    assert np.array_equal(weights[:, ::2], weights[:, 1::2])
    assert (weights[0] == 1).all()
    for w, (auc, ap) in zip(weights, _curves(scores, y, weights)):
        assert auc == pytest.approx(metrics.roc_auc_score(y, scores, sample_weight=w))
        assert ap == pytest.approx(metrics.average_precision_score(y, scores, sample_weight=w))
    assert _curves(np.ones(len(y)), y, weights)[0].tolist() == [0.5, 0.5]


def test_submitters_are_disjoint_and_estimates_repeat():
    pytest.importorskip("sklearn")
    from igv.binder_metrics import _splits, _oof

    groups = np.repeat(np.arange(25), 2)
    y = np.tile([0, 1], 25)
    x = np.arange(100).reshape(50, 2)
    folds = _splits(y, groups)
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(50))
    for train, test in folds:
        assert not set(groups[train]).intersection(groups[test])
    scores = _oof(x, y, folds)
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores, _oof(x, y, _splits(y, groups)))


@pytest.mark.skipif(
    not all((Path("data/raw/adaptyv_egfr_r2") / f).exists() for f in binders.SOURCES),
    reason="competition release is not cached",
)
def test_release_counts():
    root = Path("data/raw/adaptyv_egfr_r2")
    rows = binders.load_labels(root)
    assert (len(rows), rows.label.sum()) == (378, 53)
    high = rows[rows.iptm >= binders.HIGH_IPTM]
    assert (len(high), high.label.sum()) == (213, 35)
    assert rows.de_novo.isna().sum() == 1
    new = high[high.de_novo.eq("De novo")]
    assert (len(new), new.label.sum()) == (92, 10)


def test_pairwise_auc_includes_same_submitter_and_ties():
    pytest.importorskip("sklearn")
    from igv.binder_metrics import _leave_pair_out

    rows = pd.DataFrame({k: np.ones(8) for k in binders.STRUCTURE + binders.CONFIDENCE})
    rows["username"] = np.repeat(["a", "b", "c", "d"], 2)
    rows["label"] = [1, 0] * 4
    result = _leave_pair_out(rows)
    assert result["pairs"] == 16
    assert result["fits_per_panel"] == 10
    assert set(result["auroc"].values()) == {0.5}
