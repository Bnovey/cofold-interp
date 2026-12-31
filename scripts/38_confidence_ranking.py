"""Freeze validation rankings, then compare independent fixed-coordinate ipTM resets."""

from itertools import combinations
import json
import math
from pathlib import Path
import runpy
from statistics import mean
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, sae
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
DIRECTION = runpy.run_path(str(HERE / "37_confidence_direction.py"))
CHECKS, NATIVE, OUT = (DIRECTION[k] for k in ("CHECKS", "NATIVE", "OUT"))
ARM = dict(CHECKS["ARM"], ranking="local", seed_control=137)
PROTOCOL = HERE.parent / "notes/CONFIDENCE_RANKING_PROTOCOL.md"
METHODS = ("local", "ig", "activity", "control")


@torch.no_grad()
def select(model, seam, gradient, prior, seed):
    # The same projection as for IG, with the endpoint derivative in place
    # of the path average. diagnose returns the contribution FROM baseline.
    _, signed, activity, norms = CHECKS["diagnose"](model, seam, {"refined": gradient.double()})
    if not all(x.isfinite().all() for x in (signed, activity, norms)):
        raise ValueError("Nonfinite feature statistics")
    picks = CHECKS["select"](signed, activity, norms, seed)
    local = picks["ig"]  # The helper names its top absolute projection "ig".
    ig = [row["feature"] for row in prior["ig"]]
    if picks["activity"] != [row["feature"] for row in prior["activity"]]:
        raise ValueError("Activation ranking changed")
    for kind in ("ig", "activity"):
        for row in prior[kind]:
            if not math.isclose(-float(signed[row["feature"]]), row["local"], abs_tol=1e-9):
                raise ValueError("Endpoint projection changed")
    groups = {}
    for kind, ids in dict(
        local=local, ig=ig, activity=picks["activity"], control=picks["control"]
    ).items():
        rows = []
        for target, k in zip(local, ids, strict=True):
            scale = float(norms[target] / norms[k]) if kind == "control" else 1.0
            rows.append(
                dict(
                    feature=k,
                    scale=scale,
                    norm=float(norms[k]) * scale,
                    local_prediction=-float(signed[k]) * scale,
                )
            )
        groups[kind] = rows
    return groups


@torch.no_grad()
def replay(model, seam, read, base, groups, prior):
    s, z = seam.s, seam.z
    ids = sorted({r["feature"] for group in groups.values() for r in group})
    n = len(s)
    origin = torch.cat((s.mean(0), s.mean(0), z.mean((0, 1))))[None]
    c0 = model.encode(origin)[:, ids].double()
    changes = []
    for idx in torch.arange(n * n).split(512):
        x = torch.cat((s[idx // n], s[idx % n], z.flatten(0, 1)[idx]), dim=1)
        changes.append(c0 - model.encode(x)[:, ids].double())
    dc = torch.cat(changes).reshape(n, n, -1)
    d = model.decoder[:, -z.size(-1) :].double() * model.scale[-z.size(-1) :].double()
    measured, results = {}, {}
    for kind, picks in groups.items():
        rows = []
        for i, pick in enumerate(picks):
            k, scale = pick["feature"], pick["scale"]
            if (k, scale) not in measured:
                delta = dc[:, :, ids.index(k), None] * d[k] * scale
                if not math.isclose(float(delta.norm()), pick["norm"], rel_tol=1e-8):
                    raise ValueError("Intervention norm changed")
                measured[k, scale] = read(z + delta.float()) - base
            actual = measured[k, scale]
            if kind in ("ig", "activity"):
                old = prior[kind][i]
                if k != old["feature"] or abs(actual - old["full_actual"]) > 1e-7:
                    raise ValueError("Original intervention did not reproduce")
            rows.append(
                dict(
                    **pick,
                    actual=actual,
                    local_agrees=DIRECTION["agrees"](pick["local_prediction"], actual),
                )
            )
        results[kind] = rows
    return results


def describe(groups):
    ids = {name: {r["feature"] for r in group} for name, group in groups.items()}
    return dict(
        mean_abs={name: mean(abs(r["actual"]) for r in group) for name, group in groups.items()},
        overlap={f"{a}_{b}": len(ids[a] & ids[b]) for a, b in combinations(METHODS, 2)},
        resets=groups,
    )


def summarize(results):
    by_case, fits, signs = {}, [], []
    for code, models in results.items():
        pairs = [m["mean_abs"] for m in models.values()]
        fits.extend(pairs)
        by_case[code] = {k: mean(row[k] for row in pairs) for k in METHODS}
        signs.extend(r["local_agrees"] for m in models.values() for r in m["resets"]["local"])

    def compare(rows):
        return {
            k: dict(
                wins=sum(r["local"] > r[k] for r in rows),
                ties=sum(r["local"] == r[k] for r in rows),
                losses=sum(r["local"] < r[k] for r in rows),
            )
            for k in METHODS[1:]
        }

    return dict(
        mean_abs={k: mean(row[k] for row in by_case.values()) for k in METHODS},
        by_case=by_case,
        local_by_fit=compare(fits),
        local_by_case=compare(by_case.values()),
        local_sign=dict(
            correct=signs.count(True), wrong=signs.count(False), unresolved=signs.count(None)
        ),
        overlap={
            key: sum(m["overlap"][key] for models in results.values() for m in models.values())
            for key in next(iter(next(iter(results.values())).values()))["overlap"]
        },
    )


def save(path, stage, data, sources):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    provenance.write(
        path, stage, arm=ARM, inputs=sources, params=dict(threshold=DIRECTION["LIMIT"])
    )


def run():
    records, sources = NATIVE["inputs"]()
    path = OUT / "confidence_direction.json"
    previous = provenance.assert_provenance(path, **CHECKS["ARM"])["inputs"]
    for p in (
        HERE / "34_validation_features.py",
        HERE / "36_confidence_checks.py",
        HERE / "37_confidence_direction.py",
        OUT / "auxk.json",
        OUT / "confidence_checks.json",
        Path(sae.__file__),
    ):
        sources[p.name] = _sha256(p)
    old = json.loads(path.read_text())["results"]
    if tuple(old) != NATIVE["CASES"] or any(previous[k] != v for k, v in sources.items()):
        raise ValueError("Changed direction inputs")
    sources.update({p.name: _sha256(p) for p in (path, Path(__file__), PROTOCOL)})
    frozen, _, models = CHECKS["PILOT"]["dictionaries"]()
    torch.set_num_threads(3)
    heads = runpy.run_path(str(HERE / "20_dimer_ig.py"))["heads"]()
    plan = {}
    for record in records:
        code = record["name"]
        seam, digest = NATIVE["capture"](record)
        if previous[code] != digest:
            raise ValueError("Changed validation capture")
        sources[code] = digest
        z = seam.z.detach().requires_grad_()
        value, frame = DIRECTION["frames"](heads, seam, z).max(dim=0)
        if float(value.detach()) != old[code]["base"] or int(frame) != old[code]["frame"]:
            raise ValueError("Changed baseline")
        (gradient,) = torch.autograd.grad(value, z)
        del value, z
        plan[code] = {}
        for key in CHECKS["KEYS"]:
            seed = frozen[int(key)][0]["seed"]
            groups = select(
                models[key],
                seam,
                gradient,
                old[code]["models"][key],
                ARM["seed_control"] + int(code, 36) + seed,
            )
            plan[code][key] = dict(seed=seed, groups=groups)
            print(code, seed, "selected", flush=True)
        del gradient, seam

    picks = OUT / "confidence_picks.json"
    save(picks, "stage1_confidence_picks", plan, sources)
    sources[picks.name] = _sha256(picks)
    results = {}
    for record in records:
        code = record["name"]
        seam, digest = NATIVE["capture"](record)
        if sources[code] != digest:
            raise ValueError("Capture changed after selection")

        def read(z):
            return float(DIRECTION["frames"](heads, seam, z).max())

        results[code] = {}
        for key, entry in plan[code].items():
            groups = replay(
                models[key],
                seam,
                read,
                old[code]["base"],
                entry["groups"],
                old[code]["models"][key],
            )
            row = describe(groups)
            results[code][key] = dict(seed=entry["seed"], **row)
            print(code, entry["seed"], row["mean_abs"], flush=True)
    summary = summarize(results)
    save(
        OUT / "confidence_ranking.json",
        "stage1_confidence_ranking",
        dict(summary=summary, results=results),
        sources,
    )
    print(summary)


if __name__ == "__main__":
    run()
