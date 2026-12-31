"""Compare encoder interventions using only the two Stage 1 development captures."""

import json
from pathlib import Path
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, sae
from protenix_gate_a import MODEL, _sha256

PILOT = Path(__file__).with_name("23_sae_pilot.py")
SOURCE = Path("results/stage1/pilot.json")
OUTPUT = SOURCE.with_name("usage.json")
MODES = ("original", "unit_norm", "standardized")
TRAIN = ("1G6U", "1UTG")
MILESTONES = (0, 1, 4, 16)


def experiment(rows, fit, seed, mode, streams, settings):
    train = torch.cat([rows[c] for c in fit])
    history = {}

    def observe(epoch, model):
        history[str(epoch)] = sae.evaluate(model, train, streams)

    model = sae.fit(
        train,
        list(streams.values()),
        **dict(settings, seed=seed),
        score_mode=mode,
        observe=observe,
        milestones=MILESTONES,
    )
    return dict(
        fit=fit,
        seed=seed,
        mode=mode,
        training=history,
        transfer={c: sae.evaluate(model, rows[c], streams) for c in TRAIN if c not in fit},
    )


def main():
    torch.set_num_threads(2)
    pilot = runpy.run_path(str(PILOT))
    source = provenance.assert_provenance(
        SOURCE, fit=list(TRAIN), model=MODEL, seed=0, msa_mode="single"
    )
    streams, settings = pilot["CONFIG"]["joint"]
    reference = json.loads(SOURCE.read_text())["results"]["joint"]
    if (
        set(TRAIN) & set(source["arm"]["test"])
        or source["inputs"][PILOT.name] != _sha256(PILOT)
        or source["params"] != pilot["SAMPLING"]
        or reference["settings"] != settings
        or reference["streams"] != streams
    ):
        raise ValueError("Pilot split, settings or loader changed")
    inputs = {c: source["inputs"][c] for c in TRAIN}
    rows = {c: pilot["load_rows"](c, inputs[c])["joint"] for c in TRAIN}
    for path in (SOURCE, PILOT, Path(__file__), Path(sae.__file__)):
        inputs[path.name] = _sha256(path)
    results = []
    for fit, seed in [(TRAIN, 0), (TRAIN, 1), ((TRAIN[0],), 0), ((TRAIN[1],), 0)]:
        for mode in MODES:
            print(f"Fitting {fit} seed {seed} {mode}", flush=True)
            run = experiment(rows, fit, seed, mode, streams, settings)
            final = run["training"][str(settings["epochs"])]
            if not results:
                check = reference["training"]
                if any(
                    final[key] != check[key]
                    for key in ("rows", "unused_fraction", "mean_active", "sae_r2")
                ):
                    raise ValueError("Original run failed to reproduce pilot training results")
            print(final, run["transfer"], flush=True)
            results.append(run)
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(results=results), indent=2, allow_nan=False) + "\n")
    tmp.replace(OUTPUT)
    provenance.write(
        OUTPUT,
        "stage1_feature_usage",
        inputs=inputs,
        arm=dict(development=TRAIN, model=MODEL, msa_mode="single", modes=MODES),
        params=dict(settings=settings, sampling=pilot["SAMPLING"], epochs=MILESTONES),
    )


if __name__ == "__main__":
    main()
