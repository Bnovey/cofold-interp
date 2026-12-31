"""Gate A tests with closed-form integrals and deliberately broken replays."""

import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from igv.protenix_gate import check_score
from igv.protenix_score import _native_scores

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "protenix_gate_a.py"


def test_dry_run(capsys):
    main = runpy.run_path(str(SCRIPT))["main"]
    assert main(["--dry-run"]) == 0
    assert "m=64 is diagnostic" in capsys.readouterr().out
    assert main(["--adaptive", "--dry-run"]) == 0
    dry = capsys.readouterr().out
    assert "adaptive-gl-v1" in dry and "888" in dry and "m=64" not in dry
    with pytest.raises(SystemExit):
        main(["--synthetic", "--features", "test.pt"])


@pytest.fixture
def seam():
    torch = pytest.importorskip("torch")
    return SimpleNamespace(
        s=torch.tensor([[1.0], [5.0]]), z=torch.tensor([[[0.0], [2.0]], [[2.0], [0.0]]])
    )


@pytest.mark.parametrize("pair", [True, False])
def test_linear_replay(seam, pair):
    def score(s, z):
        return -z[0, 1, 0] if pair else s[0, 0] - z[0, 1, 0]

    result = check_score(score, "iptm" if pair else "plddt_interface", seam, -2 if pair else -1)
    assert result["status"] == "PASS"
    assert result["gradient_l2"] == {"s": None if pair else 1, "z": 1}
    assert result["span"] == (-1 if pair else -3)
    assert set(result["quadrature"]) == {"5", "32", "64"}
    for row in result["quadrature"].values():
        assert row["ig_sum"] == pytest.approx(result["span"])
        assert row["peak_allocated_bytes"] is None


def test_higher_order_cannot_rescue_failed_five_step_rule(seam):
    result = check_score(lambda s, z: (z[0, 1, 0] - 1) ** 32, "complex_pde", seam, 1)
    assert result["status"] == "FAIL"
    assert not result["quadrature"]["5"]["passes"]
    assert result["quadrature"]["32"]["passes"]
    assert result["quadrature"]["64"]["passes"]


@pytest.mark.parametrize(
    "name, score, native, reason",
    [
        ("gpde", lambda s, z: z.sum(), 7, "disagree"),
        ("gpde", lambda s, z: z.detach().sum(), 4, "detached"),
        ("gpde", lambda s, z: s.sum() + z.sum(), 10, "unexpectedly"),
        ("gpde", lambda s, z: z.sum() * 0, 0, "Zero z"),
        ("gpde", lambda s, z: z.sqrt().sum(), 2 * 2**0.5, "Invalid z"),
        ("gpde", lambda s, z: z.double().sum(), 4, "finite FP32"),
        ("gpde", lambda s, z: z.sum(), float("nan"), "Non-finite"),
        ("plddt_interface", lambda s, z: z.sum(), 4, "Missing s"),
        ("plddt_interface", lambda s, z: s.sum(), 6, "Missing z"),
    ],
)
def test_bad_forward_or_gradients_stop_before_integration(seam, name, score, native, reason):
    result = check_score(score, name, seam, native)
    assert result["status"] == "FAIL" and reason in result["reason"]
    assert "quadrature" not in result


def test_missing_interface_and_constant_span(seam):
    empty = check_score(
        lambda *args: pytest.fail("empty mask replayed"), "pae_interface", seam, None
    )
    constant = check_score(lambda s, z: z.sum(), "iptm", seam, 4)
    assert empty["status"] == constant["status"] == "INCONCLUSIVE"


def test_native_reductions_select_sample_and_respect_interface(seam):
    import torch

    seam.meta = {"distogram_rep_atom_mask": torch.tensor([True, False, True, True])}
    data = dict(
        token_pair_pde=torch.arange(9.0).reshape(3, 3),
        token_pair_pae=torch.arange(9.0).reshape(3, 3),
        atom_coordinate=torch.zeros(4, 3),
        atom_plddt=torch.tensor([0.1, 0.2, 0.3, 1.0]),
        atom_to_token_idx=torch.tensor([0, 0, 1, 2]),
        token_asym_id=torch.tensor([0, 1, 1]),
        token_has_frame=torch.tensor([1, 1, 1]),
    )
    data["token_pair_pde"].fill_diagonal_(100)
    data["atom_coordinate"][3, 0] = 8.0
    pred = {"summary_confidence": [None, {"iptm": 0.7, "gpde": 3.0}], "full_data": [None, data]}
    assert _native_scores(pred, 1, seam) == pytest.approx(
        dict(iptm=0.7, gpde=3, complex_pde=4, pae_interface=2, plddt_interface=20)
    )
    data["atom_coordinate"][2, 0] = 9.0
    scores = _native_scores(pred, 1, seam)
    assert scores["pae_interface"] is scores["plddt_interface"] is None


@pytest.mark.skipif(os.environ.get("IGV_TEST_PROTENIX") != "1", reason="requires upstream source")
def test_upstream_inference_capture(monkeypatch):
    monkeypatch.setenv("LAYERNORM_TYPE", "torch")
    from protenix.model.protenix import Protenix
    from igv.protenix_score import forward_trunk

    cli = runpy.run_path(str(SCRIPT))
    real = cli["_config"](False)
    assert real.model.N_cycle == 10 and real.sample_diffusion.N_step == 200
    assert real.model.template_embedder.n_blocks == 2
    cfg = cli["_config"](True)
    assert cfg.model.N_cycle == 1 and cfg.sample_diffusion.N_step == 4
    cfg.model.diffusion_module.transformer.n_blocks = 1
    cfg.model.pairformer.n_blocks = 1
    cfg.model.template_embedder.n_blocks = 0
    cfg.model.msa_module.n_blocks = 0
    seam = forward_trunk(Protenix(cfg), **cli["_synthetic"](), checkpoint_id="random")
    assert seam.meta["native"]["complex_pde"] == pytest.approx(16.0)
    assert seam.meta["native"]["gpde"] == pytest.approx(16.0)


def test_checkpoint_identity_checked_before_loading(tmp_path, capsys):
    main = runpy.run_path(str(SCRIPT))["main"]
    path = tmp_path / "wrong.pt"
    path.write_bytes(b"wrong weights")
    with pytest.raises(SystemExit):
        main(["--synthetic", "--checkpoint", str(path)])
    assert "SHA256" in capsys.readouterr().err


def test_case_status_prioritizes_failures_and_marks_missing_scores(seam, monkeypatch):
    from igv import protenix_gate as gate
    from igv.protenix_score import Seam, SCORES

    def replay(model, inputs, s, z, coords, meta, name):
        return s[0, 0] - z[0, 1, 0] if name == "plddt_interface" else -z[0, 1, 0]

    monkeypatch.setattr(gate, "confidence_from_seam", replay)
    refs = dict.fromkeys(SCORES, -2)
    refs["plddt_interface"] = -1
    capture = Seam(None, seam.s, seam.z, None, {"native": refs})
    assert gate.run_gate(None, capture)["status"] == "PASS"
    refs["pae_interface"] = None
    assert gate.run_gate(None, capture)["status"] == "INCONCLUSIVE"
    refs["gpde"] = 1
    assert gate.run_gate(None, capture)["status"] == "FAIL"


@pytest.mark.skipif(
    os.environ.get("IGV_TEST_PROTENIX") != "1" or not os.environ.get("IGV_PROTENIX_CHECKPOINT"),
    reason="requires upstream source and the published base checkpoint",
)
def test_trained_interface_control(monkeypatch):
    """Exercise both interface reductions independently of the predicted geometry."""
    monkeypatch.setenv("LAYERNORM_TYPE", "torch")
    import torch
    from igv.protenix_score import confidence_from_seam, forward_trunk

    cli = runpy.run_path(str(SCRIPT))
    path = Path(os.environ["IGV_PROTENIX_CHECKPOINT"])
    digest = cli["_sha256"](path)
    assert digest == cli["CHECKPOINT_SHA256"]
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = cli["_load_model"](path, "cpu", True)
        bundle = cli["_synthetic"]()
        coords = bundle["input_feature_dict"]["ref_pos"].unsqueeze(0)
        monkeypatch.setattr(model, "sample_diffusion", lambda **kwargs: coords)
        seam = forward_trunk(model, **bundle, checkpoint_id=digest)
        for name in ("pae_interface", "plddt_interface"):

            def replay(s, z):
                return confidence_from_seam(model, *seam._replace(s=s, z=z), name)

            for adaptive in (False, True):
                row = check_score(replay, name, seam, seam.meta["native"][name], adaptive=adaptive)
                assert row["status"] == "PASS", row
    finally:
        torch.set_num_threads(previous)


def test_cuda_check_requires_computation():
    torch = pytest.importorskip("torch")
    check = runpy.run_path(str(SCRIPT))["_check_cuda"]
    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "fixture")
    synced = []
    cuda.synchronize = lambda: synced.append(True)
    stub = SimpleNamespace(cuda=cuda, float32=torch.float32)

    def provide(value):
        return lambda shape, dtype: SimpleNamespace(
            to=lambda device: torch.full(shape, value, dtype=dtype)
        )

    stub.ones = provide(0.0)
    with pytest.raises(RuntimeError, match="incorrect"):
        check(stub)
    stub.ones = provide(1.0)
    check(stub)
    assert synced == [True]
