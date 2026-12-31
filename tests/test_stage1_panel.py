"""The replication set is fixed independently of model scores."""

import json
from pathlib import Path
import runpy

import pytest


@pytest.fixture
def panel(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root / "scripts"))
    script = runpy.run_path(str(root / "scripts/30_prepare_panel.py"))
    return script, json.loads(script["MANIFEST"].read_text())


def test_split_preserves_size_strata_and_metadata(panel):
    script, table = panel
    script["validate"](table)
    entries = table["entries"]
    for i in range(0, 24, 6):
        roles = [row["split"] for row in entries[i : i + 6]]
        assert roles.count("fit") == 4
        assert roles.count("test") == roles.count("validation") == 1
    assert all(46 <= r["length"] <= 105 and len(r["sha256"]) == 64 for r in entries)


@pytest.mark.parametrize("key", ["code", "pfam", "uniprot", "cluster30"])
def test_prevent_overlap_with_pilot(panel, key):
    script, table = panel
    table["entries"][-1][key] = table["previous"][0][key]
    with pytest.raises(ValueError, match="repeated"):
        script["validate"](table)


def test_missing_record_is_not_a_valid_split(panel):
    script, table = panel
    table["entries"].pop()
    with pytest.raises(ValueError, match="split counts"):
        script["validate"](table)


def test_resume_accepts_only_matching_completed_prefix(panel, tmp_path):
    pytest.importorskip("torch")
    script = runpy.run_path("scripts/31_panel_validation.py")
    path = tmp_path / "validation.json"
    inputs = {"checkpoint": "frozen", "31_panel_validation.py": "original"}
    script["provenance"].write(
        path, "stage1_validation", inputs=inputs, arm=dict(**script["ARM"], seed=0)
    )
    records = [{"name": "4DJG"}, {"name": "1UDV"}]
    completed = {"4DJG": {"4": {"rows": 4332}}}
    path.write_text(json.dumps({"results": completed}))
    current = {**inputs, "31_panel_validation.py": "with-resume"}
    assert script["recover"](path, current, records) == completed
    with pytest.raises(ValueError, match="Changed recovery input"):
        script["recover"](path, dict(current, checkpoint="different"), records)
    with pytest.raises(ValueError, match="order"):
        script["recover"](path, current, records[::-1])


def test_frozen_panel_reports():
    root = Path(__file__).resolve().parents[1]
    folder = root / "results/stage1"
    manifest = json.loads((root / "notes/stage1_panel.json").read_text())
    splits = json.loads((folder / "panel.json").read_text())
    for split, row in splits.items():
        assert row["cases"] == [e["code"] for e in manifest["entries"] if e["split"] == split]
    report = json.loads((folder / "validation.json").read_text())
    assert report["complete"]
    assert list(report["results"]) == splits["validation"]["cases"]
    sweep = json.loads((folder / "auxk.json").read_text())["results"]
    for group in report["results"].values():
        assert set(group) == {"4", "5", "6", "7"}
        for index, row in group.items():
            assert row["settings"] == sweep[int(index)]["settings"]
            assert row["pca_r2"] == group["4"]["pca_r2"]
            assert row["rows"] == group["4"]["rows"] > 0
            assert row["mean_active"] <= 32
            assert set(row["sae_r2"]["by_stream"]) == {"s_i", "s_j", "z"}
