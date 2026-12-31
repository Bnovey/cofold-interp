"""Frozen Stage 0 dimer split. Keep failed cases in the denominator."""

import json
import argparse
import os
import sys
from pathlib import Path
import resource
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import geometry_probes as probes, provenance
from igv.protenix_score import Seam, confidence_from_seam
from igv.protenix_gate import check_score, frame_reader
from igv.subspace_ig import PairSubspaces, projection_status
import protenix_gate_a as gate

FIT = ("1G6U", "1UTG")
TEST = ("2ZTA", "1AFO", "1ROP")
DATA = Path("data/protenix/step5")
WEIGHTS = DATA.parent / f"{gate.MODEL}.pt"
OUTPUT = Path("results/step5/dimers.json")


def read(code):
    import torch

    path = DATA / f"{code}-0.pt"
    prov = provenance.assert_provenance(
        path, code=code, seed=0, msa_mode="single", model=gate.MODEL
    )
    if (
        prov["inputs"]["sha256"] != gate._sha256(path)
        or prov["inputs"]["checkpoint_sha256"] != gate.CHECKPOINT_SHA256
        or prov["params"] != {"cycles": 10, "steps": 200}
    ):
        raise ValueError(f"Invalid capture {code}")
    row = torch.load(path, map_location="cpu", weights_only=True)
    seam = Seam(*row["seam"])
    return seam, probes.observations(seam, row["sequence"], row["elements"])


def heads():
    import torch
    from protenix import __version__
    from protenix.model.modules.confidence import ConfidenceHead
    from protenix.model.modules.head import DistogramHead

    if __version__ != gate.VERSION or gate._sha256(WEIGHTS) != gate.CHECKPOINT_SHA256:
        raise ValueError("Check Protenix version and weights")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)["model"]
    cfg = gate._config(False)
    model = torch.nn.Module()
    for key, cls in [("confidence_head", ConfidenceHead), ("distogram_head", DistogramHead)]:
        head = cls(**cfg.model[key])
        prefix = f"module.{key}."
        head.load_state_dict(
            {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)},
            strict=True,
        )
        setattr(model, key, head)
    return model.eval().requires_grad_(False)


def measure(model, seam, score, bases):
    def replay(s, z):
        return confidence_from_seam(model, *seam._replace(s=s, z=z), score)

    start = time.monotonic()
    native = check_score(
        replay,
        score,
        seam,
        seam.meta["native"][score],
        adaptive=True,
        winner=frame_reader(model, seam) if score == "iptm" else None,
        project=PairSubspaces(bases),
    )
    return dict(
        native=native,
        split_status=projection_status(native),
        seconds=time.monotonic() - start,
        process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", action="store_true", help="Resume complete score records from the same captures"
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    if set(FIT) & set(TEST):
        raise ValueError("Split overlap")
    fit = probes.fit([read(code)[1] for code in FIT])
    rows = {code: dict(probes=fit.evaluate(*read(code)[1])) for code in TEST}
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    arm = dict(model=gate.MODEL, fit=FIT, test=TEST, seed=0, msa_mode="single", random_seed=73)
    inputs = {code: gate._sha256(DATA / f"{code}-0.pt") for code in FIT + TEST}
    inputs["checkpoint"] = gate.CHECKPOINT_SHA256
    for source in [
        Path(__file__),
        Path(probes.__file__),
        *(
            Path("src/igv") / f"{name}.py"
            for name in (
                "subspace_ig",
                "feature_ig",
                "protenix_gate",
                "protenix_score",
                "protenix_adaptive",
            )
        ),
    ]:
        inputs[source.name] = gate._sha256(source)

    if args.resume:
        prov = provenance.assert_provenance(OUTPUT, **json.loads(json.dumps(arm)))
        saved = json.loads(OUTPUT.read_text())["results"]
        if (
            prov["inputs"] != inputs
            or set(saved) != set(TEST)
            or any(saved[code]["probes"] != rows[code]["probes"] for code in TEST)
        ):
            raise ValueError("Cannot resume with different captures or probes")
        rows = saved

    def save():
        report = dict(results=rows, residual_branch=probes.residual_decision(rows, TEST))
        tmp = OUTPUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(OUTPUT)
        provenance.write(OUTPUT, "stage0_dimer_ig", inputs=inputs, arm=arm)
        print(report["residual_branch"], flush=True)

    save()
    print({k: v["probes"] for k, v in rows.items()}, flush=True)
    model = heads()
    for score in ("iptm", "gpde"):
        for code in TEST:
            if score in rows[code]:
                continue
            print("start", code, score, flush=True)
            result = measure(model, read(code)[0], score, fit.bases)
            rows[code][score] = result
            save()
            print(code, score, result["split_status"], round(result["seconds"], 2), flush=True)


if __name__ == "__main__":
    os.environ["LAYERNORM_TYPE"] = "torch"
    main()
