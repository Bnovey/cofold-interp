"""CPU TopK dictionary pilot for frozen, row-aligned streams."""

import torch
from torch import nn
from torch.nn import functional as F


def pair_rows(seam, *, seed, cutoff=15.0, background=0.05):
    """Sample ordered pairs using the first coordinate sample, preserving z direction."""
    s, z = seam.s, seam.z
    n = len(s)
    mask = seam.meta["distogram_rep_atom_mask"].bool()
    tokens = seam.meta["atom_to_token_idx"][mask]
    xyz = seam.x_pred[0, mask].double()
    if (
        s.ndim != 2
        or z.ndim != 3
        or z.shape[:2] != (n, n)
        or not torch.equal(tokens, torch.arange(n))
        or not xyz.isfinite().all()
        or not 0 <= background <= 1
        or not cutoff > 0
    ):
        raise ValueError("Invalid pair inputs or sampling settings")
    near = torch.cdist(xyz, xyz) < cutoff
    draw = torch.rand((n, n), generator=torch.Generator().manual_seed(seed))
    keep = near | (draw < background)
    keep.fill_diagonal_(False)
    i, j = torch.where(keep)
    return torch.cat((s[i], s[j], z[i, j]), dim=1)


def normalization(rows, widths):
    """Return channel means and broadcast scales fitted on training rows only."""
    if (
        rows.ndim != 2
        or not rows.numel()
        or not rows.is_floating_point()
        or not widths
        or min(widths) < 1
        or sum(widths) != rows.size(1)
        or not torch.isfinite(rows).all()
    ):
        raise ValueError("Expected finite training rows matching stream widths")
    center = rows.mean(0)
    target = rows.size(1) / len(widths)
    scales = []
    for block in (rows - center).split(widths, dim=1):
        scale = (block.square().sum(1).mean() / target).sqrt()
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError("Nonfinite or constant training stream")
        scales.append(scale.expand(block.size(1)))
    return center, torch.cat(scales)


class TopKSAE(nn.Module):
    """Untied encoder and decoder. Inputs and reconstructions are in native units."""

    def __init__(self, center, scale, features, k, *, seed, score_mode="original"):
        super().__init__()
        if not 0 < k <= features:
            raise ValueError("Expected 0 < k <= features")
        if score_mode not in ("original", "unit_norm", "standardized"):
            raise ValueError("Unknown score mode")
        self.score_mode = score_mode
        self.k = k
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        rng = torch.Generator().manual_seed(seed)
        initial = torch.randn(features, len(center), generator=rng, dtype=center.dtype)
        self.decoder = nn.Parameter(F.normalize(initial, dim=1))
        self.encoder = nn.Parameter(self.decoder.detach().clone())
        if score_mode == "standardized":
            self.register_parameter("bias", None)
            self.register_buffer("score_mean", center.new_zeros(features))
            self.register_buffer("score_var", center.new_ones(features))
        else:
            self.bias = nn.Parameter(center.new_zeros(features))
        self.offset = nn.Parameter(torch.zeros_like(center))

    def _scores(self, rows):
        return F.linear((rows - self.center) / self.scale, self.encoder, self.bias)

    @torch.no_grad()
    def calibrate(self, train):
        """Freeze per-feature moments on fit rows only, without storing all scores."""
        if self.score_mode != "standardized":
            return
        total = torch.zeros_like(self.score_mean, dtype=torch.double)
        squares = torch.zeros_like(total)
        for batch in train.split(256):
            scores = self._scores(batch).double()
            total += scores.sum(0)
            squares += scores.square().sum(0)
        mean = total / len(train)
        self.score_mean.copy_(mean)
        self.score_var.copy_((squares / len(train) - mean.square()).clamp_min(0))

    def scores(self, rows):
        scores = self._scores(rows)
        if self.score_mode == "standardized":
            if self.training:
                scores = F.batch_norm(scores, None, None, training=True)
            else:
                scores = (scores - self.score_mean) * torch.rsqrt(self.score_var + 1e-5)
        return scores

    def encode(self, rows):
        return _topk(self.scores(rows), self.k)

    def decode(self, codes):
        return (codes @ self.decoder + self.offset) * self.scale + self.center

    def forward(self, rows):
        return self.decode(self.encode(rows))


def _topk(scores, k):
    values, indices = scores.topk(k, dim=-1, sorted=False)
    return torch.zeros_like(scores).scatter_(-1, indices, values.relu())


def auxiliary_loss(scores, decoder, residual, eligible, k):
    """Use dormant features only. Never backpropagate through the residual target."""
    if not eligible.any():
        return scores.new_zeros(())
    selected = scores.masked_fill(~eligible, -torch.inf)
    aux = _topk(selected, k)
    target = residual.detach()
    error = aux @ decoder - target
    return error.square().mean() / target.square().mean().clamp_min(1e-8)


def fit(
    rows,
    widths,
    *,
    features,
    k,
    seed,
    epochs,
    batch_size,
    lr,
    score_mode="original",
    observe=None,
    milestones=(),
    aux_k=0,
    aux_weight=1 / 32,
    inactive_batches=8,
):
    """Optionally observe calibrated, evaluation-mode snapshots, including epoch zero."""
    if min(epochs, batch_size) < 1 or not lr > 0:
        raise ValueError("Expected positive epochs, batch size and learning rate")
    if score_mode == "standardized" and (batch_size < 2 or len(rows) % batch_size == 1):
        raise ValueError("Standardized training needs at least two rows per minibatch")
    if not 0 <= aux_k <= features or inactive_batches < 1 or aux_weight < 0:
        raise ValueError("Invalid AuxK settings")
    rows = rows.detach()
    idle = torch.zeros(features, dtype=torch.long, device=rows.device)
    model = TopKSAE(*normalization(rows, widths), features, k, seed=seed, score_mode=score_mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed)

    def snapshot(epoch):
        if epoch == epochs or (observe is not None and epoch in milestones):
            model.eval()
            model.calibrate(rows)
            if observe is not None:
                with torch.no_grad():
                    observe(epoch, model)

    snapshot(0)
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(rows), generator=rng).split(batch_size):
            batch = rows[ids]
            scores = model.scores(batch)
            codes = _topk(scores, model.k)
            residual = (batch - model.decode(codes)) / model.scale
            loss = residual.square().mean()
            if aux_k:
                idle.add_(1).masked_fill_((codes > 0).any(0), 0)
                loss = loss + aux_weight * auxiliary_loss(
                    scores, model.decoder, residual, idle >= inactive_batches, aux_k
                )
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite reconstruction loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.decoder.copy_(F.normalize(model.decoder, dim=1))
                if score_mode == "unit_norm":
                    model.encoder.copy_(F.normalize(model.encoder, dim=1))
        snapshot(epoch)
    return model.requires_grad_(False)


def _r2(x, prediction):
    total = (x - x.mean(0)).square().sum()
    return 1 - float((x - prediction).square().sum() / total) if total else None


@torch.no_grad()
def evaluate(model, rows, streams, pcs=None):
    """Compare a frozen dictionary to PCA. Keep zero-variance scores undefined."""
    if not len(rows) or not torch.isfinite(rows).all():
        raise ValueError("Expected finite nonempty evaluation rows")
    counts = torch.zeros(len(model.decoder), dtype=torch.long)
    decoded = []
    for batch in rows.split(256):
        codes = model.encode(batch)
        counts += (codes > 0).sum(0)
        decoded.append(model.decode(codes))
    x = ((rows - model.center) / model.scale).double()
    estimate = ((torch.cat(decoded) - model.center) / model.scale).double()

    def metrics(prediction):
        widths = list(streams.values())
        return dict(
            overall=_r2(x, prediction),
            by_stream={
                name: _r2(actual, recon)
                for name, actual, recon in zip(
                    streams, x.split(widths, 1), prediction.split(widths, 1), strict=True
                )
            },
        )

    result = dict(
        rows=len(rows),
        mean_active=float(counts.sum()) / len(rows),
        unused_fraction=float((counts == 0).sum()) / len(counts),
        sae_r2=metrics(estimate),
    )
    if pcs is not None:
        result["pca_r2"] = metrics((x @ pcs.T) @ pcs)
    else:
        result.update(usage(counts))
    return result


def usage(counts):
    """Describe concentration of positive activations, independent of magnitude."""
    total = int(counts.sum())
    top = (len(counts) + 9) // 10
    p = counts[counts > 0].double() / total if total else None
    return dict(
        fired_at_least_ten=int((counts >= 10).sum()),
        top_decile_share=float(counts.topk(top).values.sum()) / total if total else None,
        effective_features=float(torch.exp(-(p * p.log()).sum())) if total else 0.0,
    )
