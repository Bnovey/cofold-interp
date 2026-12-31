"""Leave one validation complex out to match SAE activations, then compare ipTM resets."""

from collections import Counter
import json
from pathlib import Path
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import confidence_matching as cm, provenance, sae
from protenix_gate_a import _sha256

HERE = Path(__file__).resolve().parent
RANK = runpy.run_path(str(HERE / "38_confidence_ranking.py"))
NATIVE, CHECKS, OUT = (RANK[k] for k in ("NATIVE", "CHECKS", "OUT"))
KEYS = CHECKS["KEYS"]
PROTOCOL = HERE.parent / "notes/CONFIDENCE_MATCHING_PROTOCOL.md"
ARM = dict(RANK["ARM"], matching="leave_one_complex_out")
METHODS = ("local", "activity")


def save(name, data, sources):
    path = OUT / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    provenance.write(path, "stage1_" + name, arm=ARM, inputs=sources)
    sources[path.name] = _sha256(path)


def inputs():
    records, sources = NATIVE["inputs"]()
    picks = OUT / "confidence_picks.json"
    ranking = OUT / "confidence_ranking.json"
    previous = provenance.assert_provenance(ranking, **RANK["ARM"])["inputs"]
    for path in (
        picks,
        RANK["PROTOCOL"],
        Path(sae.__file__),
        OUT / "auxk.json",
        *(
            HERE / f
            for f in (
                "34_validation_features.py",
                "36_confidence_checks.py",
                "37_confidence_direction.py",
                "38_confidence_ranking.py",
            )
        ),
    ):
        sources[path.name] = _sha256(path)
    if any(previous[k] != v for k, v in sources.items()):
        raise ValueError("Changed ranking inputs")
    plan = json.loads(picks.read_text())
    if tuple(plan) != NATIVE["CASES"]:
        raise ValueError("Expected only the four development cases")
    for path in (Path(__file__), Path(cm.__file__), PROTOCOL, ranking):
        sources[path.name] = _sha256(path)
    _, _, models = CHECKS["PILOT"]["dictionaries"]()
    torch.set_num_threads(3)
    return records, sources, previous, plan, [models[k] for k in KEYS]


@torch.no_grad()
def encode(seam, model):
    s, z = seam.s, seam.z
    n = len(s)
    blocks = []
    for idx in torch.arange(n * n).split(512):
        i, j = idx // n, idx % n
        blocks.append(model.encode(torch.cat((s[i], s[j], z[i, j]), 1)))
    return torch.cat(blocks)


def assignments(picks, stats):
    result = {}
    for code, models in picks.items():
        training = [s for c, s in stats.items() if c != code]
        rows = []
        for seed, key in enumerate(KEYS):
            if models[key]["seed"] != seed:
                raise ValueError("Changed dictionary order")
            queries = {}
            for kind in METHODS:
                for pick in models[key]["groups"][kind]:
                    queries.setdefault(pick["feature"], []).append(kind)
            for k, methods in queries.items():
                rows.append(
                    dict(seed=seed, query=k, methods=methods, **cm.search(training, seed, k))
                )
        result[code] = rows
    return result


def analyze(plan, stats, maps, labels):
    result = {}
    for code, rows in plan.items():
        profiles = {}

        def profile(seed, k):
            key = f"{seed}/{k}"
            if key not in profiles:
                examples = {c: (m[seed][:, k].double().numpy(), labels[c]) for c, m in maps.items()}
                held = examples.pop(code)
                profiles[key] = cm.describe(list(examples.values()), held)
            return key

        pairs = []
        for row in rows:
            seed, q = row["seed"], row["query"]
            pair = dict(**row, **cm.evaluate(row, stats[code], seed, q))
            if stats[code]["valid"][seed, q] and "missing" not in row:
                pair["source"] = profile(seed, q)
            if "held_r" in pair:
                k = row["match"]
                pair["target"] = profile(1 - seed, k)
                pair["adjusted"] = cm.adjust(
                    maps[code][seed][:, q].double().numpy(),
                    maps[code][1 - seed][:, k].double().numpy(),
                    labels[code],
                )
            pairs.append(pair)
        result[code] = dict(pairs=pairs, profiles=profiles)
    return result


@torch.no_grad()
def measure(record, case, models, maps, digest, heads, prior):
    seam, current = NATIVE["capture"](record)
    if current != digest:
        raise ValueError("Changed capture after matching")
    s, z = seam.s, seam.z

    def read(x):
        return float(RANK["DIRECTION"]["frames"](heads, seam, x).max())

    base = read(z)
    if abs(base - seam.meta["native"]["iptm"]) > 1e-6:
        raise ValueError("Changed baseline")
    origin = torch.cat((s.mean(0), s.mean(0), z.mean((0, 1))))[None]
    effects = {}
    for seed, key in enumerate(KEYS):
        groups = prior[key]["resets"]
        known = {
            r["feature"]: r["actual"]
            for name in (*METHODS, "ig")
            for r in groups[name]
            if r["scale"] == 1
        }
        model = models[seed]
        c0 = model.encode(origin)[0].double()
        direction = model.decoder[:, -z.size(-1) :].double() * model.scale[-z.size(-1) :].double()

        def reset(k):
            change = (c0[k] - maps[seed][:, k].double()).reshape(len(s), len(s), 1) * direction[k]
            return read(z + change.float()) - base

        check = groups["local"][0]["feature"]
        if abs(reset(check) - known[check]) > 1e-7:
            raise ValueError("Failed to reproduce previous reset")
        for name in case["profiles"]:
            fit, k = map(int, name.split("/"))
            if fit == seed:
                effects[name] = dict(
                    actual=known[k] if k in known else reset(k), experiment=38 if k in known else 39
                )
    for pair in case["pairs"]:
        if "target" not in pair:
            pair["direction"] = "unknown"
            continue
        a, b = [effects[pair[side]]["actual"] for side in ("source", "target")]
        agree = RANK["DIRECTION"]["agrees"](a, b)
        pair["direction"] = {True: "same", False: "opposite", None: "unresolved"}[agree]
    case.update(effects=effects, base=base)


def summarize(results):
    summary = {}
    for method in METHODS:
        cases = {}
        for code, case in results.items():
            rows = [p for p in case["pairs"] if method in p["methods"]]
            counts = Counter(p["status"] for p in rows)
            cases[code] = dict(
                total=len(rows),
                repeated=counts["repeated"] + counts["clear"],
                clear=counts["clear"],
                weak=counts["weak"],
                unsupported=counts["unsupported"],
                described=sum(
                    case["profiles"][p["source"]]["useful"] for p in rows if "source" in p
                ),
            )
        summary[method] = dict(
            cases=cases,
            total={k: sum(row[k] for row in cases.values()) for k in next(iter(cases.values()))},
        )
    directions = {}
    for code, case in results.items():
        for p in case["pairs"]:
            if "target" not in p:
                continue
            key = (code, *sorted((p["source"], p["target"])))
            group = "repeated" if p["status"] in ("clear", "repeated") else p["status"]
            directions[key] = (group, p["direction"])
    summary["directions"] = {
        g: dict(Counter(d for group, d in directions.values() if group == g))
        for g in ("repeated", "weak", "unsupported")
    }
    return summary


def run():
    records, sources, previous, picks, models = inputs()
    maps, stats, labels = {}, {}, {}
    for record in records:
        code = record["name"]
        seam, digest = NATIVE["capture"](record)
        if previous[code] != digest:
            raise ValueError("Changed capture")
        sources[code] = digest
        seq = record["sequences"][0]["proteinChain"]["sequence"]
        labels[code] = cm.annotations(seq, seam.meta["asym_id"])
        maps[code] = [encode(seam, m) for m in models]
        stats[code] = cm.map_stats(*maps[code])
        print(code, "encoded", flush=True)
        del seam
    plan = assignments(picks, stats)
    save("confidence_matches", plan, sources)
    results = analyze(plan, stats, maps, cm.labels_for_cases(labels))
    prior = json.loads((OUT / "confidence_ranking.json").read_text())["results"]
    heads = runpy.run_path(str(HERE / "20_dimer_ig.py"))["heads"]()
    for record in records:
        code = record["name"]
        measure(record, results[code], models, maps[code], sources[code], heads, prior[code])
        print(code, "measured", flush=True)
    summary = summarize(results)
    save("confidence_matching", dict(summary=summary, results=results), sources)
    print(summary)


if __name__ == "__main__":
    run()
