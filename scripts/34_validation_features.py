"""Score verified validation ipTM integrals and retain pair-level feature maps locally."""

import argparse
import json
from pathlib import Path
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import feature_ig, provenance, sae, sae_ig, subspace_ig, validation_ig as check
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
NATIVE = runpy.run_path(str(HERE / "33_validation_iptm.py"))
PANEL = NATIVE["PANEL"]
OUT = NATIVE["OUT"]
ARM = dict(**NATIVE["ARM"], features=896, k=32)


class PCA(torch.nn.Module):
    def __init__(self, center, scale, basis):
        super().__init__()
        self.center, self.scale, self.decoder = center, scale, basis

    def encode(self, x):
        return ((x - self.center) / self.scale).double() @ self.decoder.T


def dictionaries():
    torch.set_num_threads(2)
    frozen, streams, pcs = PANEL["dictionaries"]()
    for keys, aux_k in ((check.PRIMARY, 0), (check.SENSITIVITY, 32)):
        for seed, name in enumerate(keys):
            if frozen[int(name)][0] != dict(features=896, k=32, seed=seed, aux_k=aux_k):
                raise ValueError(f"Unexpected settings for checkpoint {name}")
    models = {str(i): m for i, (_, m) in frozen.items()}
    center, scale = models["4"].center, models["4"].scale
    models["pca32"] = PCA(center, scale, pcs).eval()
    for seed in (0, 1):
        m = sae.TopKSAE(center, scale, 896, 32, seed=seed)
        models[f"untrained{seed}"] = m.eval().requires_grad_(False)
    return frozen, streams, models


def check_rows(code, seam, frozen, streams, pcs, original):
    torch.set_num_threads(2)
    rows = sae.pair_rows(seam, seed=int(code, 36))
    for i, (cfg, model) in frozen.items():
        current = dict(settings=cfg, **sae.evaluate(model, rows, streams, pcs))
        if current != original[str(i)]:
            raise ValueError(f"Frozen reconstruction changed for {code}/{i}")


@torch.no_grad()
def evaluate(seam, native, gradients, models):
    # Use the original integration thread count for all baseline reductions.
    torch.set_num_threads(3)
    if set(gradients) != set(check.GRIDS) or any(
        g.shape != seam.z.shape or g.dtype != torch.double for g in gradients.values()
    ):
        raise ValueError("Expected both full FP64 gradient grids")
    sums = {k: native["adaptive"][k]["ig_sum"] for k in check.GRIDS}
    metrics, maps = {}, {}
    for name, model in models.items():
        row, signed = sae_ig.attribute(model, seam.s, seam.z, gradients, sums)
        if name in check.PRIMARY + check.SENSITIVITY:
            maps[name], row["decoder_max_error"] = check.pair_maps(
                model, seam.s, seam.z, gradients, signed, row
            )
        metrics[name] = row
    return dict(metrics=metrics, **check.compare(metrics)), maps


def run(partial=False):
    records, common = NATIVE["inputs"]()
    source = dict(common)
    report = json.loads((PANEL["OUT"] / "validation.json").read_text())["results"]
    frozen, streams, models = dictionaries()
    settings = {str(i): cfg for i, (cfg, _) in frozen.items()}
    paths = [
        Path(__file__),
        PANEL["OUT"] / "auxk.json",
        *(Path(m.__file__) for m in (feature_ig, sae, sae_ig, subspace_ig, check)),
    ]
    source.update({p.name: _sha256(p) for p in paths})
    cases = NATIVE["CASES"]
    results = {}
    for record in records:
        code = record["name"]
        path = OUT / f"{code}.json"
        if partial and not path.exists():
            continue
        seam, digest = NATIVE["capture"](record)
        # Pass only the inputs that produced the native integral.
        native = NATIVE["read"](code, seam, dict(common, capture=digest))
        source[code] = dict(capture=digest, replay=_sha256(path))
        check_rows(code, seam, frozen, streams, models["pca32"].decoder, report[code])
        if native["status"] != "PASS":
            row = dict(ordinary="INCONCLUSIVE", auxk="INCONCLUSIVE")
        else:
            cache = OUT / f"{code}.pt"
            source[code]["gradients"] = _sha256(cache)
            gradients = torch.load(cache, map_location="cpu", weights_only=True)
            row, maps = evaluate(seam, native, gradients, models)
            for name in settings:
                row["metrics"][name]["reconstruction_r2"] = report[code][name]["sae_r2"]
            row["metrics"]["pca32"]["reconstruction_r2"] = report[code]["4"]["pca_r2"]
            dest = OUT / f"{code}_pairs.pt"
            tmp = dest.with_suffix(".tmp")
            torch.save(maps, tmp)
            tmp.replace(dest)
            source[code]["maps"] = _sha256(dest)
            del gradients, maps
        results[code] = dict(tokens=len(seam.s), native=native, **row)
        print(code, row["ordinary"], row["auxk"], flush=True)
    if not results:
        raise ValueError("No verified validation results")
    output = OUT / "partial.json" if partial else PANEL["OUT"] / "validation_ig.json"
    decision = check.verdict(results, cases)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                complete=tuple(results) == cases,
                decision=decision,
                settings=settings,
                results=results,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    tmp.replace(output)
    provenance.write(output, "stage1_validation_ig", arm=ARM, inputs=source)
    print(output, decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Check available cases without publishing a final result",
    )
    run(parser.parse_args().partial)
