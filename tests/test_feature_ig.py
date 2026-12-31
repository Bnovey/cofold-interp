"""Analytic controls for a model-independent feature IG calculation."""

import pytest

from igv.feature_ig import decompose, explain

torch = pytest.importorskip("torch")


def test_same_score_different_feature_credit():
    def score(x):
        return 0.2 + x.sum().square()

    def encode(x):
        return x[:2].relu()

    d = torch.eye(3, dtype=torch.float64)[:2]
    for values, expected in [([0.6, 0.1, 0.1], [0.48, 0.08]), ([0.1, 0.6, 0.1], [0.08, 0.48])]:
        x = d.new_tensor(values)
        a = explain(score, encode, d, torch.zeros_like(x), x)
        assert float(score(x)) == pytest.approx(0.84)
        assert a.features.tolist() == pytest.approx(expected)
        stats = a.summary(0.64)
        assert stats["residual_sum"] == pytest.approx(0.08)
        assert stats["residual_l1_fraction"] == pytest.approx(0.125)
        assert stats["completeness_error"] < 1e-12


@pytest.mark.parametrize("shape", [(4, 3), (2, 2, 3)])
def test_coupled_readout_nonorthogonal_decoder_and_nonzero_baseline(shape):
    # A token or directed-pair tensor, with a readout coupling all sites.
    h0 = torch.arange(12, dtype=torch.float64).reshape(shape) / 10
    h1 = 1.5 - h0
    d = h0.new_tensor([[1.0, 0.5, 0.0], [0.25, 1.0, 1.0]])

    def enc(x):
        return (x[..., :2] - 0.4).relu()

    def score(x):
        return x.sum().square() + x.pow(3).sum()

    a = explain(score, enc, d, h0, h1, edges=(0, 0.3, 0.5, 1))
    # Independent autograd through a decoded path with residual and bias.
    bias = h0.new_tensor([0.3, -0.1, 0.7])
    f0, f1 = enc(h0), enc(h1)
    e0, e1 = h0 - f0 @ d - bias, h1 - f1 @ d - bias
    gf, ge = 0, 0
    for t, w in [(0.0, 1 / 6), (0.5, 4 / 6), (1.0, 1 / 6)]:
        f = torch.lerp(f0, f1, t).requires_grad_()
        e = torch.lerp(e0, e1, t).requires_grad_()
        u, v = torch.autograd.grad(score(f @ d + bias + e), (f, e))
        gf, ge = gf + w * u, ge + w * v
    torch.testing.assert_close(a.features, (f1 - f0) * gf)
    torch.testing.assert_close(a.residual, (e1 - e0) * ge)
    torch.testing.assert_close(a.features.sum(-1) + a.residual.sum(-1), a.native.sum(-1))
    assert a.summary(float(score(h1) - score(h0)))["completeness_error"] < 1e-12


def test_cancellation_does_not_hide_residual_or_lose_feature_credit():
    d = torch.tensor([[1.0, 1.0]])
    a = decompose(torch.tensor([0.0, 2.0]), torch.tensor([1.0]), d, torch.ones(2))
    assert a.native[0] == 0 and a.features.item() == 2
    assert a.summary(2)["residual_sum"] == 0
    assert a.summary(2)["residual_l1_fraction"] == 0.5
    zero = decompose(torch.zeros(2), torch.zeros(1), d, torch.ones(2))
    assert zero.summary(0)["residual_l1_fraction"] is None


def test_accounting_does_not_guarantee_complete_integration():
    x = torch.ones(1, dtype=torch.float64)
    a = explain(lambda h: h.sum() ** 3, lambda h: h, x[:, None], 0 * x, x, order=1)
    stats = a.summary(1)
    assert stats["accounting_error"] == 0 and stats["completeness_error"] == pytest.approx(0.25)


def test_reject_broadcast_and_nonfinite_gradients():
    x = torch.ones(2)
    with pytest.raises(ValueError, match="shape"):
        decompose(x, x, torch.eye(2), x[None])
    with pytest.raises(FloatingPointError):
        decompose(x, x, torch.eye(2), x * float("nan"))
    with pytest.raises(ValueError, match="edges"):
        explain(lambda h: h.sum(), lambda h: h, torch.eye(2), 0 * x, x, edges=(0, 0.5, 0.5, 1))
