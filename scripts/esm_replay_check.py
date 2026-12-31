#!/usr/bin/env python3
"""Check cached ESM-2 logit replay and gradient connectivity on random masked inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance

CHECKPOINT = "esm2_t6_8M_UR50D.pt"
DIGEST = "46f002a9870c9bdecd0ea887acb1f9a38a6b561e8f8bf8a6990b679b9d31b928"
N_EXTRA, N_TEST = 64, 128


@torch.no_grad()
def capture(path):
    import esm

    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Expected the pinned ESM-2 8M checkpoint")
    with torch.serialization.safe_globals([argparse.Namespace]):
        data = torch.load(path, map_location="cpu", weights_only=True)
    model, alphabet, state = esm.pretrained._load_model_and_alphabet_core_v2(data)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) != {
        "contact_head.regression.weight",
        "contact_head.regression.bias",
    }:
        raise ValueError("Unexpected ESM state dictionary")
    model.eval().requires_grad_(False)
    n = N_EXTRA + N_TEST
    rng = torch.Generator().manual_seed(73)
    # Random contexts and labels are independent. No sequences are selected or saved.
    vocab = torch.tensor([alphabet.get_idx(a) for a in "ACDEFGHIKLMNPQRSTVWY"])
    tokens = vocab[torch.randint(len(vocab), (n, 34), generator=rng)]
    tokens[:, 0] = alphabet.cls_idx
    tokens[:, -1] = alphabet.eos_idx
    positions = torch.randint(1, 33, (n,), generator=rng)
    targets = tokens[torch.arange(n), positions].clone()
    tokens[torch.arange(n), positions] = alphabet.mask_idx
    h, logits = [], []
    for batch, pos in zip(tokens.split(64), positions.split(64)):
        out = model(batch, repr_layers=[6])
        idx = torch.arange(len(batch))
        h.append(out["representations"][6][idx, pos])
        logits.append(out["logits"][idx, pos])
    hidden = torch.cat(h).double()
    head = model.lm_head.double()
    delta = (head(hidden) - torch.cat(logits)).abs().max().item()
    if delta > 1e-4:
        raise ValueError(f"LM head replay differs from native logits by {delta}")
    labels = targets[-N_TEST:]

    def score(x):
        lp = head(x).log_softmax(-1)
        idx = labels.reshape(len(labels), *([1] * (x.ndim - 1))).expand(*x.shape[:-1], 1)
        return lp.gather(-1, idx).squeeze(-1)

    return (
        hidden,
        score,
        dict(
            max_logit_replay_error=delta,
            checkpoint_sha256=DIGEST,
            fair_esm=esm.__version__,
            layer=6,
            context_length=32,
        ),
    )


def main():
    torch.set_num_threads(2)
    path = Path.home() / ".cache/torch/hub/checkpoints" / CHECKPOINT
    hidden, score, report = capture(path)
    x = hidden[-N_TEST:].requires_grad_()
    (g,) = torch.autograd.grad(score(x).sum(), x)
    norm = g.norm(dim=-1)
    if not norm.isfinite().all() or not (norm > 0).all():
        raise ValueError("Invalid gradient norm")
    report.update(min_gradient_norm=norm.min().item(), n=N_TEST)
    output = Path("results/esm_replay_check.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    provenance.write(
        output,
        "esm_replay_check",
        inputs={"checkpoint": CHECKPOINT, "sha256": DIGEST},
        params={"seed": 73, "n_contexts": N_EXTRA + N_TEST},
        arm={"score": "masked_log_prob", "model": CHECKPOINT},
    )
    print(report)


if __name__ == "__main__":
    main()
