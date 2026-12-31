"""Control row count, dimer mix and update count for the original crosscoder."""

import json
from pathlib import Path
import runpy
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, sae
from protenix_gate_a import MODEL, _sha256

TRAIN = ("1G6U", "1UTG")
SIZES = (1024, 3072)
UPDATES = 192
DRAW_SEED = 73
OUTPUT = Path("results/stage1/mix.json")


def samples(rows, sizes, seed):
    """Match example counts, using subsets of the same permutation per complex."""
    rng = torch.Generator().manual_seed(seed)
    a, b = [rows[c][torch.randperm(len(rows[c]), generator=rng)] for c in TRAIN]
    for n in sizes:
        if not 0 < n <= min(len(a), len(b)) or n % 2:
            raise ValueError("Need an even number of rows available in both sources")
        yield TRAIN[0], a[:n]
        yield TRAIN[1], b[:n]
        yield "balanced", torch.cat([a[: n // 2], b[: n // 2]])


def main():
    torch.set_num_threads(2)
    path = Path(__file__).with_name("23_sae_pilot.py")
    pilot = runpy.run_path(str(path))
    source = provenance.assert_provenance(
        OUTPUT.with_name("pilot.json"), fit=list(TRAIN), model=MODEL, seed=0, msa_mode="single"
    )
    if source["inputs"][path.name] != _sha256(path) or set(source["arm"]["test"]) & set(TRAIN):
        raise ValueError("Unexpected pilot loader or split")
    inputs = {c: source["inputs"][c] for c in TRAIN}
    rows = {c: pilot["load_rows"](c, inputs[c])["joint"] for c in TRAIN}
    for file in (path, Path(__file__), Path(sae.__file__)):
        inputs[file.name] = _sha256(file)
    streams, settings = pilot["CONFIG"]["joint"]
    results = []
    for mix, train in samples(rows, SIZES, DRAW_SEED):
        epochs, remainder = divmod(UPDATES * settings["batch_size"], len(train))
        if remainder or len(train) % settings["batch_size"]:
            raise ValueError("Expected whole passes and full batches")
        for seed in (0, 1):
            print(mix, len(train), seed, flush=True)
            history = []

            def observe(epoch, model):
                history.append(dict(epoch=epoch, **sae.evaluate(model, train, streams)))

            sae.fit(
                train,
                list(streams.values()),
                **dict(settings, seed=seed, epochs=epochs),
                observe=observe,
                milestones=(0, epochs),
            )
            results.append(dict(mix=mix, seed=seed, initial=history[0], final=history[1]))
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(results=results), indent=2, allow_nan=False) + "\n")
    tmp.replace(OUTPUT)
    provenance.write(
        OUTPUT,
        "stage1_matched_sample",
        inputs=inputs,
        arm=dict(development=TRAIN, model=MODEL, msa_mode="single", mode="original"),
        params=dict(
            updates=UPDATES,
            draw_seed=DRAW_SEED,
            sizes=SIZES,
            sampling=pilot["SAMPLING"],
            **{k: v for k, v in settings.items() if k not in ("seed", "epochs")},
        ),
    )


if __name__ == "__main__":
    main()
