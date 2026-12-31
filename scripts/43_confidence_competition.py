"""Separate raw feature scores from top-k selection on the frozen development maps."""

import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE / "41_confidence_patterns.py"))
NATIVE, OUT = P["NATIVE"], P["OUT"]
PROTOCOL = HERE.parent / "notes/CONFIDENCE_COMPETITION_PROTOCOL.md"


def cutoffs(scores, ids, k):
    """A selected unit faces the (k+1)th value, an excluded unit faces the kth."""
    top = scores.topk(k + 1, dim=1).values
    return torch.where(
        scores[:, ids] >= top[:, k - 1, None], top[:, k, None], top[:, k - 1, None]
    ).relu()


def describe(labels, activation, raw, threshold):
    first, second = labels["first_aa"], labels["second_aa"]
    use = labels["offset"] != "0"
    left, right = first == "K", second == "K"

    def stats(mask):
        idx = mask & use
        if not idx.any():
            return None
        return dict(
            pairs=int(idx.sum()),
            active=float((activation[idx] > 0).mean()),
            mean=float(activation[idx].mean()),
            raw=float(raw[idx].mean()),
            threshold=float(threshold[idx].mean()),
        )

    present = stats(left | right)
    absent = stats(~(left | right))
    means = {}
    for aa in np.unique(first):
        idx = use & ((first == aa) | (second == aa))
        means[str(aa)] = float(activation[idx].mean())
    drop = None
    if present and absent:
        own = absent["raw"] - present["raw"]
        competition = present["threshold"] - absent["threshold"]
        drop = dict(own=own, competition=competition, margin=own + competition)
    return dict(
        with_K=present,
        without_K=absent,
        first_only=stats(left & ~right),
        second_only=stats(right & ~left),
        mean_by_type=means,
        rank=1 + sum(v < means["K"] for v in means.values()) if present else None,
        drop=drop,
    )


@torch.no_grad()
def run():
    records, sources, _, _, models = P["MATCH"]["inputs"]()
    path = OUT / "confidence_patterns.json"
    prior = provenance.assert_provenance(path, **P["MATCH"]["ARM"], subset="unexplained_local")[
        "inputs"
    ]
    for p in (
        OUT / "confidence_matches.json",
        OUT / "confidence_matching.json",
        P["PROTOCOL"],
        HERE / "41_confidence_patterns.py",
    ):
        sources[p.name] = _sha256(p)
    if any(prior[k] != v for k, v in sources.items()):
        raise ValueError("Changed pattern inputs")
    cases = json.loads(path.read_text())
    names = sorted(
        {
            name
            for case in cases.values()
            for p in case["pairs"]
            if p["shared"] and "identity" in case["profiles"][p["source"]]["highlight"]
            for name in (p["source"], p["target"])
        }
    )
    if names != ["0/178", "0/761", "1/351", "1/59"]:
        raise ValueError("Changed focus features")
    results = {}
    for record in records:
        c = record["name"]
        seam, digest = NATIVE["capture"](record)
        if prior[c] != digest:
            raise ValueError("Changed validation capture")
        sources[c] = digest
        seq = record["sequences"][0]["proteinChain"]["sequence"]
        labels = P["cm"].annotations(seq, seam.meta["asym_id"])
        s, z = seam.s, seam.z
        n = len(s)
        results[c] = {}
        for seed, model in enumerate(models):
            ids = [int(k.split("/")[1]) for k in names if k.startswith(f"{seed}/")]
            blocks = []
            for rows in torch.arange(n * n).split(512):
                i, j = rows // n, rows % n
                x = torch.cat((s[i], s[j], z[i, j]), 1)
                scores = model.scores(x)
                raw = scores[:, ids]
                t = cutoffs(scores, ids, model.k)
                active = model.encode(x)[:, ids]
                if (((raw > t) != (active > 0)) & (raw != t)).any():
                    raise ValueError("Incorrect competitor threshold")
                blocks.append(torch.stack((active, raw, t), dim=2))
            data = torch.cat(blocks).double().numpy()
            for i, k in enumerate(ids):
                results[c][f"{seed}/{k}"] = describe(labels, *data[:, i].T)
    for p in (path, Path(__file__), PROTOCOL):
        sources[p.name] = _sha256(p)
    P["save"]("confidence_competition", results, sources)


if __name__ == "__main__":
    run()
