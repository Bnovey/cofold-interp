"""Trace the existing validation feature resets at three sizes, with frame diagnostics."""

from pathlib import Path
import json
import math
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import protenix_score as score, provenance, sae
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
CHECKS = runpy.run_path(str(HERE / "36_confidence_checks.py"))
NATIVE = CHECKS["NATIVE"]
OUT = CHECKS["PILOT"]["PANEL"]["OUT"]
STEPS = (0.1, 0.5, 1.0)
LIMIT = 1e-5


def agrees(pred, actual):
    if not math.isfinite(pred) or not math.isfinite(actual):
        raise ValueError("Nonfinite score change")
    return None if min(abs(pred), abs(actual)) <= LIMIT else pred * actual > 0


def frames(heads, seam, z):
    pae = score._confidence_outputs(heads, *seam._replace(z=z))[1]
    centers = torch.arange(64, dtype=torch.float32) * 0.5 + 0.25
    rows = score._iptm_rows(pae[0], seam.meta, centers)
    if not rows.isfinite().all():
        raise ValueError("Nonfinite alignment scores")
    return rows


@torch.no_grad()
def trace(read, z, change, base, frame, prior, local):
    points = []
    for fraction in STEPS:
        rows = read(z + (fraction * change).float())
        value, winner = rows.max(dim=0)
        actual = float(value) - base
        fixed = float(rows[frame]) - base
        points.append(
            dict(
                fraction=fraction,
                actual=actual,
                original_frame_shift=fixed,
                winner=int(winner),
                ig_agrees=agrees(fraction * prior["predicted"], actual),
                local_agrees=agrees(fraction * local, actual),
            )
        )
    if not math.isclose(points[-1]["actual"], prior["actual"], rel_tol=0, abs_tol=1e-7):
        raise ValueError("Full reset did not reproduce")
    return points


@torch.no_grad()
def measure(model, seam, read, base, frame, gradient, prior):
    ids = sorted({row["feature"] for group in prior.values() for row in group})
    s, z = seam.s, seam.z
    n = len(s)
    origin = torch.cat((s.mean(0), s.mean(0), z.mean((0, 1))))[None]
    c0 = model.encode(origin)[:, ids].double()
    changes = []
    for idx in torch.arange(n * n).split(512):
        x = torch.cat((s[idx // n], s[idx % n], z.flatten(0, 1)[idx]), dim=1)
        changes.append(c0 - model.encode(x)[:, ids].double())
    dc = torch.cat(changes).reshape(n, n, -1)
    directions = model.decoder[:, -z.size(-1) :].double() * model.scale[-z.size(-1) :].double()
    groups = {}
    for kind, rows in prior.items():
        results = []
        for row in rows:
            k = row["feature"]
            change = dc[:, :, ids.index(k), None] * directions[k] * row["scale"]
            if not math.isclose(float(change.norm()), row["norm"], rel_tol=1e-8):
                raise ValueError("Changed feature perturbation")
            local = float((gradient * change).sum())
            result = dict(
                feature=k,
                local=local,
                full_actual=row["actual"],
                ig=row["predicted"],
                ig_agrees=agrees(row["predicted"], row["actual"]),
                local_agrees=agrees(local, row["actual"]),
            )
            if kind == "ig":
                result["steps"] = trace(read, z, change, base, frame, row, local)
            results.append(result)
        groups[kind] = results
    return groups


def run():
    records, common = NATIVE["inputs"]()
    path = OUT / "confidence_checks.json"
    previous = provenance.assert_provenance(path, **CHECKS["ARM"])["inputs"]
    for p in (
        HERE / "36_confidence_checks.py",
        HERE / "34_validation_features.py",
        OUT / "auxk.json",
        Path(sae.__file__),
    ):
        common[p.name] = _sha256(p)
    if any(previous[k] != v for k, v in common.items()):
        raise ValueError("Changed confidence inputs")
    old = json.loads(path.read_text())["results"]
    if tuple(old) != NATIVE["CASES"]:
        raise ValueError("Unexpected validation split")
    common.update({p.name: _sha256(p) for p in (path, Path(__file__))})
    _, _, models = CHECKS["PILOT"]["dictionaries"]()
    torch.set_num_threads(3)
    heads = runpy.run_path(str(HERE / "20_dimer_ig.py"))["heads"]()
    results = {}
    for record in records:
        code = record["name"]
        seam, digest = NATIVE["capture"](record)
        if previous[code]["capture"] != digest:
            raise ValueError("Changed capture")
        common[code] = digest

        def read(z):
            return frames(heads, seam, z)

        z = seam.z.detach().requires_grad_()
        rows = read(z)
        value, winner = rows.max(dim=0)
        base, frame = float(value.detach()), int(winner)
        if base != old[code]["native"] or abs(base - seam.meta["native"]["iptm"]) > LIMIT:
            raise ValueError("Original score did not reproduce")
        (gradient,) = torch.autograd.grad(value, z)
        del rows, value, z
        result = dict(base=base, frame=frame, models={})
        for key in CHECKS["KEYS"]:
            prior = old[code]["models"][key]["resets"]
            result["models"][key] = measure(models[key], seam, read, base, frame, gradient, prior)
            print(code, key, "verified", flush=True)
        results[code] = result
    output = OUT / "confidence_direction.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(results=results), indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    provenance.write(
        output,
        "stage1_confidence_direction",
        arm=CHECKS["ARM"],
        inputs=common,
        params=dict(fractions=STEPS, threshold=LIMIT),
    )


if __name__ == "__main__":
    run()
