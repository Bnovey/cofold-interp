"""Stage 1 pilot checks with small synthetic activations."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from igv import sae  # noqa: E402
from igv.subspace_ig import pca_basis  # noqa: E402


def test_ordered_pair_sampling_excludes_self_and_respects_strict_cutoff():
    seam = SimpleNamespace(
        s=torch.arange(3).float()[:, None],
        z=torch.arange(9).float().reshape(3, 3, 1),
        x_pred=torch.tensor([[[0.0, 0, 0], [1.0, 0, 0], [15.0, 0, 0]]]),
        meta=dict(atom_to_token_idx=torch.arange(3), distogram_rep_atom_mask=torch.ones(3)),
    )
    near = sae.pair_rows(seam, seed=7, background=0)
    assert near.tolist() == [[0, 1, 1], [1, 0, 3], [1, 2, 5], [2, 1, 7]]
    assert sae.pair_rows(seam, seed=7, background=1)[:, 2].tolist() == [1, 2, 3, 5, 6, 7]
    torch.testing.assert_close(sae.pair_rows(seam, seed=7), sae.pair_rows(seam, seed=7))
    seam.meta["atom_to_token_idx"] = torch.tensor([1, 0, 2])
    with pytest.raises(ValueError, match="pair inputs"):
        sae.pair_rows(seam, seed=7)


def test_stream_normalization_balances_energy_and_rejects_invalid_rows():
    rows = torch.tensor([[10.0, 1.0, 2.0], [-10.0, 2.0, 3.0], [20.0, 3.0, 1.0]])
    center, scale = sae.normalization(rows, [1, 2])
    normalized = (rows - center) / scale
    for stream in normalized.split([1, 2], 1):
        assert stream.square().sum(1).mean().item() == pytest.approx(1.5)
    with pytest.raises(ValueError, match="constant"):
        sae.normalization(rows[:1], [1, 2])
    with pytest.raises(ValueError, match="widths"):
        sae.normalization(rows, [1, 1])
    rows[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        sae.normalization(rows, [1, 2])


def test_topk_affine_decoder_in_native_units():
    center, scale = torch.tensor([5.0, 1.0]), torch.tensor([0.1, 4.0])
    model = sae.TopKSAE(center, scale, features=5, k=2, seed=1)
    x = torch.tensor([[6.0, 2.0], [5.0, 1.0], [4.0, 3.0]])
    codes = model.encode(x)
    assert (codes >= 0).all() and (codes.count_nonzero(1) <= 2).all()
    assert codes[1].count_nonzero() == 0
    torch.testing.assert_close(model(x) - model(x[0]), (codes - codes[0]) @ (model.decoder * scale))
    with pytest.raises(ValueError, match="features"):
        sae.TopKSAE(center, scale, 1, 2, seed=1)


def test_reproducible_fit_and_frozen_evaluation():
    rows = torch.randn(40, 4, generator=torch.Generator().manual_seed(17))
    params = dict(features=10, k=2, seed=0, epochs=10, batch_size=8, lr=0.01)
    model = sae.fit(rows, [2, 2], **params)
    repeat = sae.fit(rows, [2, 2], **params)
    torch.testing.assert_close(model.state_dict(), repeat.state_dict())
    torch.testing.assert_close(model.decoder.norm(dim=1), torch.ones(10))
    initial = sae.TopKSAE(model.center, model.scale, 10, 2, seed=0)
    assert (model(rows) - rows).square().sum() < (initial(rows) - rows).square().sum()
    assert not any(p.requires_grad for p in model.parameters())
    pcs = pca_basis((rows - model.center) / model.scale, 2)
    held = rows[:10] + 10
    report = sae.evaluate(model, held, dict(a=2, b=2), pcs)
    assert report["mean_active"] <= 2
    assert 0 <= report["unused_fraction"] <= 1
    assert report["sae_r2"]["by_stream"]["a"] == pytest.approx(
        1
        - float(
            (model(held)[:, :2] - held[:, :2]).square().sum()
            / (held[:, :2] - held[:, :2].mean(0)).square().sum()
        )
    )
    assert sae.evaluate(model, held[:1], dict(a=2, b=2), pcs)["sae_r2"]["overall"] is None
    torch.testing.assert_close(model.state_dict(), repeat.state_dict())


def test_pilot_never_fits_normalizer_or_dictionary_on_test_rows(tmp_path, monkeypatch):
    import runpy
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    pilot = runpy.run_path(str(scripts / "23_sae_pilot.py"))["pilot"]
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "results/stage1"
    out.mkdir(parents=True)
    rng = torch.Generator().manual_seed(33)
    train = {
        "1G6U": {"tiny": torch.randn(10, 4, generator=rng)},
        "1UTG": {"tiny": torch.randn(12, 4, generator=rng)},
    }
    test = {c: {"tiny": torch.randn(6, 4, generator=rng)} for c in ("2ZTA", "1AFO", "1ROP")}
    settings = dict(features=8, k=2, seed=0, epochs=2, batch_size=6, lr=0.01)

    def run():
        report = pilot({**train, **test}, "tiny", dict(s=4), settings, {}, {})
        checkpoint = torch.load(out / "tiny.pt", weights_only=True)
        return report, checkpoint

    first, original = run()
    test["1AFO"]["tiny"] += 1000
    second, changed = run()
    torch.testing.assert_close(original, changed, rtol=0, atol=0)
    assert first["training"]["rows"] == 22
    assert first["training"] == second["training"]
    assert first["held_out"]["1AFO"] != second["held_out"]["1AFO"]
    assert first["held_out"]["2ZTA"] == second["held_out"]["2ZTA"]


def test_firing_concentration_counts_events_not_amplitudes():
    equal = sae.usage(torch.full((10,), 12))
    assert equal["effective_features"] == pytest.approx(10)
    assert equal["fired_at_least_ten"] == 10
    assert equal["top_decile_share"] == pytest.approx(0.1)
    skewed = sae.usage(torch.tensor([30, 10] + [0] * 8))
    assert skewed["top_decile_share"] == 0.75
    assert 1 < skewed["effective_features"] < 2
    empty = sae.usage(torch.zeros(10, dtype=torch.long))
    assert empty["effective_features"] == 0 and empty["top_decile_share"] is None


@pytest.mark.parametrize("mode", ["original", "unit_norm", "standardized"])
def test_observing_training_does_not_change_the_fit(mode):
    rows = torch.randn(60, 4, generator=torch.Generator().manual_seed(1))
    settings = dict(features=15, k=3, seed=1, epochs=3, batch_size=16, lr=0.01, score_mode=mode)
    snapshots = []

    def inspect(epoch, model):
        assert not model.training
        assert sae.evaluate(model, rows, {"s": 4})["mean_active"] <= 3
        snapshots.append(epoch)

    model = sae.fit(rows, [4], **settings, observe=inspect, milestones=(0, 1, 3))
    plain = sae.fit(rows, [4], **settings)
    torch.testing.assert_close(model.state_dict(), plain.state_dict(), rtol=0, atol=0)
    assert snapshots == [0, 1, 3]
    if mode == "unit_norm":
        torch.testing.assert_close(model.encoder.norm(dim=1), torch.ones(15))
    if mode == "standardized":
        assert model.bias is None
        raw = model._scores(rows)
        torch.testing.assert_close(model.score_mean, raw.mean(0))
        torch.testing.assert_close(model.score_var, raw.var(0, unbiased=False))
        # A new input's codes must not depend on the rest of an evaluation batch.
        other = torch.cat([rows[:1], rows[1:] * 1000])
        torch.testing.assert_close(model.encode(rows[:1]), model.encode(other)[:1])
        clone = sae.TopKSAE(model.center, model.scale, 15, 3, seed=5, score_mode=mode)
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(clone.eval()(other), model(other))


def test_standardized_training_rejects_singletons_and_unknown_modes():
    x = torch.arange(18).reshape(9, 2).float()
    settings = dict(features=4, k=2, seed=1, epochs=1, batch_size=4, lr=0.01)
    with pytest.raises(ValueError, match="minibatch"):
        sae.fit(x, [2], **settings, score_mode="standardized")
    with pytest.raises(ValueError, match="mode"):
        sae.fit(x, [2], **settings, score_mode="unexpected")


def test_usage_transfer_uses_only_fit_rows(monkeypatch):
    import runpy
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    experiment = runpy.run_path(str(scripts / "24_sae_usage.py"))["experiment"]
    rng = torch.Generator().manual_seed(9)
    rows = {c: torch.randn(24, 4, generator=rng) for c in ("1G6U", "1UTG")}
    settings = dict(features=8, k=2, seed=0, epochs=2, batch_size=6, lr=0.01)

    def run():
        return experiment(rows, ("1G6U",), 0, "standardized", {"x": 4}, settings)

    first = run()
    rows["1UTG"] += 1000
    second = run()
    assert first["training"] == second["training"]
    assert set(first["transfer"]) == {"1UTG"}
    assert first["transfer"] != second["transfer"]


def test_samples_match_counts_and_use_nested_rows(monkeypatch):
    import runpy
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    samples = runpy.run_path(str(scripts / "25_sae_mix.py"))["samples"]
    rows = {"1G6U": torch.arange(10), "1UTG": torch.arange(10, 25)}
    draws = list(samples(rows, [4, 8], 73))
    assert [name for name, _ in draws] == ["1G6U", "1UTG", "balanced"] * 2
    for small, big in zip(draws[:3], draws[3:], strict=True):
        assert set(small[1].tolist()) < set(big[1].tolist())
    for n, start in [(4, 0), (8, 3)]:
        a, b, both = [x for _, x in draws[start : start + 3]]
        assert len(a.unique()) == len(b.unique()) == len(both.unique()) == n
        assert torch.equal(both, torch.cat((a[: n // 2], b[: n // 2])))
    for invalid in [3, 12]:
        with pytest.raises(ValueError, match="even number"):
            list(samples(rows, [invalid], 73))
