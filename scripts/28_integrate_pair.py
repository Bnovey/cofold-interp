"""Save accepted primary and refined gradient integrals for the 1MHO ipTM replay."""

import json
from pathlib import Path
import runpy
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, protenix_gate as gate, protenix_adaptive, protenix_score
from protenix_gate_a import MODEL, CHECKPOINT_SHA256, _sha256

OUT = Path("results/stage1")
CODE = "1MHO"
ARM = dict(code=CODE, seed=0, model=MODEL, msa_mode="single", score="iptm")
CAPTURE = Path(f"data/protenix/step5/{CODE}-0.pt")
CACHE = OUT / "iptm_gradients.pt"
REPORT = OUT / "iptm_replay.json"


class Gradients:
    """Feed the existing adaptive integrator unweighted channel maps."""

    def __init__(self):
        self.grids = []

    def __call__(self, delta, gradients):
        if set(delta) != {"z"} or set(gradients) != {"z"}:
            raise ValueError("Expected a pair-only score")
        # The integrator multiplies the original buffer by delta in place.
        return {"z": gradients["z"].clone()}

    def summarize(self, maps):
        self.grids.append(maps["z"])
        return {"gradient_l1": float(maps["z"].abs().sum())}


def inputs():
    capture = provenance.assert_provenance(
        CAPTURE, **{k: v for k, v in ARM.items() if k != "score"}
    )
    sweep = provenance.assert_provenance(OUT / "auxk.json", validation=CODE, model=MODEL)
    digest = _sha256(CAPTURE)
    if (
        digest != capture["inputs"]["sha256"]
        or digest != sweep["inputs"][CODE]
        or capture["inputs"]["checkpoint_sha256"] != CHECKPOINT_SHA256
    ):
        raise ValueError("Capture differs from validation input")
    files = [
        Path(__file__),
        Path(__file__).with_name("20_dimer_ig.py"),
        Path(__file__).with_name("protenix_gate_a.py"),
        *(Path(m.__file__) for m in (gate, protenix_adaptive, protenix_score)),
    ]
    return dict(capture=digest, checkpoint=CHECKPOINT_SHA256, **{p.name: _sha256(p) for p in files})


def main():
    torch.set_num_threads(3)
    source = inputs()
    dimers = runpy.run_path(str(Path(__file__).with_name("20_dimer_ig.py")))
    model = dimers["heads"]()
    seam = protenix_score.Seam(*torch.load(CAPTURE, map_location="cpu", weights_only=True)["seam"])
    project = Gradients()
    started = time.monotonic()
    calls = 0

    def replay(s, z):
        nonlocal calls
        calls += 1
        if calls % 20 == 0:
            print(calls, "replays", round(time.monotonic() - started), "seconds", flush=True)
        return protenix_score.confidence_from_seam(model, *seam._replace(s=s, z=z), "iptm")

    result = gate.check_score(
        replay,
        "iptm",
        seam,
        seam.meta["native"]["iptm"],
        adaptive=True,
        winner=gate.frame_reader(model, seam),
        project=project,
    )
    if result["status"] == "PASS":
        protenix_adaptive.verify_pass(
            result,
            "iptm",
            gate.LIMIT,
            gate.MIN_SPAN,
            gate.ATOL,
            gate.RTOL,
            frame_tokens=len(seam.s),
        )
        tensors = dict(zip(("primary", "refined"), project.grids, strict=True))
        tmp = CACHE.with_suffix(".tmp")
        torch.save(tensors, tmp)
        tmp.replace(CACHE)
        provenance.write(CACHE, "stage1_integrated_gradients", arm=ARM, inputs=source)
        source["gradients"] = _sha256(CACHE)
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    provenance.write(REPORT, "stage1_iptm_replay", arm=ARM, inputs=source)
    print(result["status"], result.get("reason", ""), flush=True)


if __name__ == "__main__":
    main()
