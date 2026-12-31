"""Guard the predeclared validation decision and sparse pair storage."""

from pathlib import Path
import runpy

import pytest

from igv import validation_ig as check


def measurements():
    return {
        name: dict(
            grids={
                g: dict(
                    residual_l1=2.0 if name in check.CONTROLS else 1.0,
                    signed_residual_fraction=0.1,
                )
                for g in check.GRIDS
            },
            relative_l1_drift=dict(features=0.0, residual=0.0),
        )
        for name in check.PRIMARY + check.SENSITIVITY + check.CONTROLS
    }


def test_all_controls_both_grids_and_both_seeds_are_required():
    m = measurements()
    result = check.compare(m)
    assert result["ordinary"] == result["auxk"] == "SUPPORTED"
    assert result["reductions"]["6"]["refined"]["pca32"] == 0.5
    m["6"]["grids"]["primary"]["signed_residual_fraction"] = 0.25
    assert check.compare(m)["ordinary"] == "MIXED_OR_NEGATIVE"
    assert check.compare(m)["auxk"] == "SUPPORTED"
    m = measurements()
    m["untrained1"]["grids"]["refined"]["residual_l1"] = 1.0
    assert check.compare(m)["ordinary"] == "MIXED_OR_NEGATIVE"
    m["untrained1"]["grids"]["refined"]["residual_l1"] = 0.0
    assert check.compare(m)["ordinary"] == "INCONCLUSIVE"
    del m["untrained1"]
    with pytest.raises(ValueError, match="controls"):
        check.compare(m)


def test_unstable_and_missing_results():
    m = measurements()
    m["5"]["relative_l1_drift"]["features"] = 0.05
    result = check.compare(m)
    assert result["ordinary"] == "SUPPORTED"
    assert result["auxk"] == "INCONCLUSIVE"
    assert check.verdict({"a": result}, ["a", "b"]) == "INCONCLUSIVE"
    m["pca32"]["relative_l1_drift"]["residual"] = None
    assert check.verdict({"a": result, "b": check.compare(m)}, ["a", "b"]) == "INCONCLUSIVE"


def test_pair_storage_reproduces_directed_signed_features():
    torch = pytest.importorskip("torch")
    from igv import sae, sae_ig

    rng = torch.Generator().manual_seed(59)
    s = torch.randn(5, 2, generator=rng, dtype=torch.double)
    z = torch.randn(5, 5, 3, generator=rng, dtype=torch.double)
    m = (
        sae.TopKSAE(torch.zeros(7), torch.arange(1, 8).float(), 15, 3, seed=8)
        .double()
        .eval()
        .requires_grad_(False)
    )
    grads = {g: torch.randn(z.shape, generator=rng, dtype=torch.double) for g in check.GRIDS}
    s0, z0 = s.mean(0), z.mean((0, 1))
    sums = {g: float(((z - z0) * v).sum()) for g, v in grads.items()}
    metrics, signed = sae_ig.attribute(m, s, z, grads, sums, chunk_size=7)
    sparse, diff = check.pair_maps(m, s, z, grads, signed, metrics, chunk=7)
    assert sparse["indices"].shape == (25, 6)
    assert max(diff.values()) < 1e-10
    x = torch.cat((s[:, None, :].expand(5, 5, 2), s[None, :, :].expand(5, 5, 2), z), dim=-1)
    change = m.encode(x) - m.encode(torch.cat((s0, s0, z0)))
    for g, v in grads.items():
        expected = change * (v @ (m.decoder[:, 4:] * m.scale[4:]).T)
        actual = torch.zeros(25, 15, dtype=torch.double).scatter_(
            1, sparse["indices"].long(), sparse[g]
        )
        torch.testing.assert_close(actual, expected.flatten(0, 1))


def test_reject_held_out_capture_and_corrupt_cache(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    native = runpy.run_path(str(scripts / "33_validation_iptm.py"))
    with pytest.raises(ValueError, match="Outside validation"):
        native["capture"]({"name": "1ZUY"})
    monkeypatch.setitem(native["read"].__globals__, "OUT", tmp_path)
    path = tmp_path / "4DJG.json"
    path.write_text('{"status":"INCONCLUSIVE"}')
    native["provenance"].write(
        path, "validation_iptm", arm=dict(**native["ARM"], code="4DJG"), inputs=dict(capture="a")
    )
    with pytest.raises(ValueError, match="Changed replay"):
        native["read"]("4DJG", None, dict(capture="b"))


def test_validation_report_matches_replay_and_frozen_dictionaries():
    import json
    from igv import protenix_adaptive as adaptive, protenix_gate as gate

    folder = Path(__file__).resolve().parents[1] / "results/stage1"
    report = json.loads((folder / "validation_ig.json").read_text())
    ref = json.loads((folder / "validation.json").read_text())["results"]
    cases = json.loads((folder / "panel.json").read_text())["validation"]["cases"]
    assert report["complete"]
    assert list(report["results"]) == cases
    assert report["decision"] == check.verdict(report["results"], cases)
    for code, case in report["results"].items():
        native = case["native"]
        if native["status"] != "PASS":
            assert case["ordinary"] == case["auxk"] == "INCONCLUSIVE"
            assert "metrics" not in case
            continue
        adaptive.verify_pass(
            native,
            "iptm",
            gate.LIMIT,
            gate.MIN_SPAN,
            gate.ATOL,
            gate.RTOL,
            frame_tokens=case["tokens"],
        )
        metrics = case["metrics"]
        for k, v in check.compare(metrics).items():
            assert case[k] == v
        for key, m in metrics.items():
            assert m["pairs"] == case["tokens"] ** 2
            if key in check.PRIMARY + check.SENSITIVITY:
                assert m["reconstruction_r2"] == ref[code][key]["sae_r2"]
                assert report["settings"][key] == ref[code][key]["settings"]
                assert max(m["decoder_max_error"].values()) <= 1e-6
            assert set(m["grids"]) == set(check.GRIDS)
            for grid, t in m["grids"].items():
                assert t["max_pair_error"] <= 1e-10
                assert t["native_sum"] == pytest.approx(
                    native["adaptive"][grid]["ig_sum"], abs=1e-10
                )
                assert t["feature_sum"] + t["residual_sum"] == pytest.approx(
                    t["native_sum"], abs=1e-10
                )
                for field, numerator, other in (
                    ("signed_residual_fraction", abs(t["residual_sum"]), t["pooled_feature_l1"]),
                    ("local_l1_residual_fraction", t["residual_l1"], t["feature_l1"]),
                ):
                    assert t[field] == (
                        numerator / (numerator + other) if numerator + other else None
                    )
