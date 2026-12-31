"""AuxK training must never supply extra features at evaluation."""

from pathlib import Path
import runpy

import pytest

torch = pytest.importorskip("torch")
from igv import sae  # noqa: E402


def test_auxiliary_loss_updates_only_selected_idle_features():
    scores = torch.tensor([[100.0, 1.0, 2.0, -1.0]], requires_grad=True)
    decoder = torch.eye(4, requires_grad=True)
    residual = torch.tensor([[0.0, 1.0, 1.0, 0.0]], requires_grad=True)
    eligible = torch.tensor([False, True, True, True])
    loss = sae.auxiliary_loss(scores, decoder, residual, eligible, 1)
    assert loss.item() == pytest.approx(1.0)
    loss.backward()
    assert residual.grad is None
    assert scores.grad.tolist() == [[0.0, 0.0, 1.0, 0.0]]
    assert decoder.grad.abs().sum(1).nonzero().flatten().tolist() == [2]
    # Fewer eligible units than slots. Masked and negative scores must contribute zero.
    assert sae.auxiliary_loss(scores, decoder, residual, eligible, 4).item() == pytest.approx(0.5)
    assert sae.auxiliary_loss(scores, decoder, residual, ~eligible & eligible, 4).item() == 0


def test_auxiliary_wait_and_main_sparsity():
    x = torch.randn(64, 8, generator=torch.Generator().manual_seed(7))
    params = dict(features=32, k=2, seed=0, epochs=2, batch_size=8, lr=0.005)
    baseline = sae.fit(x, [8], **params)
    waiting = sae.fit(x, [8], **params, aux_k=5, inactive_batches=17)
    torch.testing.assert_close(baseline.state_dict(), waiting.state_dict(), rtol=0, atol=0)
    enabled = sae.fit(x, [8], **params, aux_k=5, inactive_batches=2)
    assert not torch.equal(baseline.decoder, enabled.decoder)
    assert (enabled.encode(x).count_nonzero(1) <= 2).all()
    assert baseline.state_dict().keys() == enabled.state_dict().keys()
    with pytest.raises(ValueError, match="AuxK"):
        sae.fit(x, [8], **params, aux_k=33)


def test_sweep_uses_disjoint_balanced_inputs_and_matched_pairs(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    sweep = runpy.run_path(str(scripts / "26_sae_auxk.py"))
    rows = {c: torch.arange(20) + i * 100 for i, c in enumerate(sweep["TRAIN"])}
    sample = sweep["balanced"](rows, 6, 73)
    assert len(sample.unique()) == 18
    assert (sample // 100).bincount().tolist() == [6, 6, 6]
    assert torch.equal(sweep["balanced"](dict(reversed(rows.items())), 6, 73), sample)
    with pytest.raises(ValueError, match="training"):
        sweep["balanced"]({**rows, sweep["VALID"]: torch.arange(20)}, 6, 73)
    arms = list(sweep["grid"]())
    assert len(arms) == 24
    for left, right in zip(arms[::2], arms[1::2], strict=True):
        assert left["aux_k"] == 0 and dict(left, aux_k=32) == right
