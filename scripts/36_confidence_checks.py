"""Validation-only feature resets and PCA diagnostics for fixed-coordinate ipTM."""

import json
import math
from pathlib import Path
import random
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, protenix_score, sae, subspace_ig
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
PILOT = runpy.run_path(str(HERE / "34_validation_features.py"))
NATIVE = PILOT["NATIVE"]
OUT = NATIVE["OUT"]
KEYS = ("4", "6")
ARM = dict(**PILOT["ARM"], method="baseline_reset", top=3, seed_control=73)


class AdaptivePCA(PILOT["PCA"]):
    """Project on a fixed full basis, keeping the largest signed coefficients."""

    def encode(self, x):
        scores = super().encode(x)
        indices = scores.abs().topk(32, sorted=False).indices
        return torch.zeros_like(scores).scatter_(1, indices, scores.gather(1, indices))


def full_basis(reference):
    sweep = runpy.run_path(str(HERE / "26_sae_auxk.py"))
    load, hashes = sweep["inputs"](False)
    x = sweep["balanced"](
        {c: load(c, hashes[c])["joint"] for c in sweep["TRAIN"]}, sweep["ROWS"], sweep["DRAW_SEED"]
    )
    z = (x - reference.center) / reference.scale
    # The fitted span need not fill all channels. Keep the orthogonal
    # completion as a sensitivity check, and distinguish it from learned PCs.
    centered = z.double() - z.double().mean(0)
    eig, vec = torch.linalg.eigh(centered.T @ centered)
    rank = int((eig > eig[-1] * torch.finfo(eig.dtype).eps * len(eig)).sum())
    if rank < 32:
        raise ValueError("Not enough supported PCA directions")
    basis = vec.flip(1).T.contiguous()
    torch.testing.assert_close(basis[:32].abs(), reference.decoder.abs(), atol=1e-10, rtol=1e-8)
    print("Fit rank", rank, "of", len(eig), flush=True)
    return (
        AdaptivePCA(reference.center, reference.scale, basis[:rank]).eval(),
        AdaptivePCA(reference.center, reference.scale, basis).eval(),
    )


def diagnose(model, seam, gradients, previous=None):
    s, z = seam.s, seam.z
    n = len(s)
    d = model.decoder[:, -z.size(-1) :].double() * model.scale[-z.size(-1) :].double()
    s0, z0 = s.mean(0), z.mean((0, 1))
    c0 = model.encode(torch.cat((s0, s0, z0))[None]).double()
    chain = seam.meta["asym_id"]
    sums = {key: dict(within=0.0, cross=0.0) for key in gradients}
    signed = d.new_zeros(len(d))
    activity = d.new_zeros(len(d))
    energy = d.new_zeros(len(d))
    for idx in torch.arange(n * n).split(512):
        i, j = idx // n, idx % n
        x = torch.cat((s[i], s[j], z[i, j]), 1)
        codes = model.encode(x).double()
        dc = codes - c0
        activity += codes.square().sum(0)
        energy += dc.square().sum(0)
        error = (z[i, j] - z0).double() - dc @ d
        cross = chain[i] != chain[j]
        for key, g in gradients.items():
            grad = g[i, j]
            residual = (grad * error).abs().sum(1)
            sums[key]["cross"] += float(residual[cross].sum())
            sums[key]["within"] += float(residual[~cross].sum())
            if key == "refined":
                signed += (dc * (grad @ d.T)).sum(0)
    for key, row in sums.items():
        row["total"] = row["within"] + row["cross"]
        if previous:
            t = previous["grids"][key]
            if not math.isclose(t["residual_l1"], row["total"], rel_tol=1e-9):
                raise ValueError("Did not reproduce original error sum")
    return sums, signed, activity.sqrt(), energy.sqrt() * d.norm(dim=1)


def select(signed, activity, norms, seed):
    rng = random.Random(seed)

    def top(x):
        return x.argsort(descending=True, stable=True)[:3].tolist()

    ig, act = top(signed.abs()), top(activity)
    pool = [i for i in range(len(norms)) if i not in ig and norms[i] > 0 and activity[i] > 0]
    controls = []
    for target in ig:
        if norms[target] <= 0 or not pool:
            raise ValueError("Insufficient active alternatives")
        near = sorted(pool, key=lambda i: abs(float(norms[i] - norms[target])))[:5]
        pick = rng.choice(near)
        pool.remove(pick)
        controls.append(pick)
    return dict(ig=ig, activity=act, control=controls)


def shifts(model, seam, score, base, signed, activity, norms, seed):
    ranks = select(signed, activity, norms, seed)
    keys = sorted(set(sum(ranks.values(), [])))
    s, z = seam.s, seam.z
    n = len(s)
    c0 = model.encode(torch.cat((s.mean(0), s.mean(0), z.mean((0, 1))))[None]).double()[:, keys]
    delta = []
    for idx in torch.arange(n * n).split(512):
        x = torch.cat((s[idx // n], s[idx % n], z.flatten(0, 1)[idx]), 1)
        delta.append(model.encode(x)[:, keys].double() - c0)
    dc = torch.cat(delta).reshape(n, n, -1)
    directions = model.decoder[:, -z.size(-1) :].double() * model.scale[-z.size(-1) :].double()
    results = {}
    for kind, ids in ranks.items():
        rows = []
        for top, k in zip(ranks["ig"], ids, strict=True):
            scale = float(norms[top] / norms[k]) if kind == "control" else 1.0
            removal = dc[:, :, keys.index(k), None] * directions[k] * scale
            norm = float(removal.norm())
            if not math.isclose(norm, float(norms[k]) * scale, rel_tol=1e-8):
                raise ValueError("Unexpected perturbation norm")
            actual = score(z - removal.float()) - base
            predicted = -float(signed[k]) * scale
            if not math.isfinite(actual):
                raise ValueError("Nonfinite score change")
            agree = actual * predicted > 0 if min(abs(actual), abs(predicted)) > 1e-5 else None
            rows.append(
                dict(
                    feature=k,
                    norm=norm,
                    scale=scale,
                    predicted=predicted,
                    actual=actual,
                    agree=agree,
                )
            )
        results[kind] = rows
    return results


@torch.no_grad()
def run():
    records, common = NATIVE["inputs"]()
    path = PILOT["PANEL"]["OUT"] / "validation_ig.json"
    old = provenance.assert_provenance(path, **PILOT["ARM"])["inputs"]
    previous = json.loads(path.read_text())
    if not previous["complete"] or any(old[k] != v for k, v in common.items()):
        raise ValueError("Changed validation inputs")
    sources = dict(common)
    for p in (
        HERE / "34_validation_features.py",
        HERE / "26_sae_auxk.py",
        Path(__file__),
        path,
        path.with_name("auxk.json"),
        Path(sae.__file__),
        Path(subspace_ig.__file__),
    ):
        sources[p.name] = _sha256(p)
        if p.name in old and old[p.name] != sources[p.name]:
            raise ValueError(f"Changed input {p.name}")
    _, _, models = PILOT["dictionaries"]()
    models["adaptive_pca"], models["completed_pca"] = full_basis(models["pca32"])
    torch.set_num_threads(3)
    heads = runpy.run_path(str(HERE / "20_dimer_ig.py"))["heads"]()
    results = {}
    for record in records:
        code = record["name"]
        seam, digest = NATIVE["capture"](record)
        native = NATIVE["read"](code, seam, dict(common, capture=digest))
        cache = OUT / f"{code}.pt"
        ref = previous["results"][code]
        if (
            native != ref["native"]
            or digest != old[code]["capture"]
            or _sha256(cache) != old[code]["gradients"]
        ):
            raise ValueError("Changed gradients or capture")
        gradients = torch.load(cache, map_location="cpu", weights_only=True)
        sources[code] = dict(capture=digest, gradients=_sha256(cache))

        def score(z):
            return float(protenix_score.confidence_from_seam(heads, *seam._replace(z=z), "iptm"))

        base = score(seam.z)
        if not math.isclose(base, native["native"], abs_tol=1e-5):
            raise ValueError("Native replay mismatch")
        rows = {}
        for name in (*KEYS, "pca32", "adaptive_pca", "completed_pca"):
            errors, signed, activity, norms = diagnose(
                models[name], seam, gradients, ref["metrics"].get(name)
            )
            rows[name] = dict(directions=len(norms), errors=errors)
            if name in KEYS:
                seed = previous["settings"][name]["seed"]
                saved = ref["metrics"][name]["grids"]["refined"]
                if not math.isclose(
                    float(signed.abs().sum()), saved["pooled_feature_l1"], abs_tol=1e-9
                ):
                    raise ValueError("Changed feature attribution")
                rows[name]["resets"] = shifts(
                    models[name],
                    seam,
                    score,
                    base,
                    signed,
                    activity,
                    norms,
                    73 + int(code, 36) + seed,
                )
            print(code, name, errors["refined"], flush=True)
        results[code] = dict(native=base, models=rows)
    output = path.with_name("confidence_checks.json")
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(results=results), indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    provenance.write(output, "stage1_confidence_checks", arm=ARM, inputs=sources)


if __name__ == "__main__":
    run()
