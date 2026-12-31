"""Replay the four validation ipTM scores and save native gradient integrals per case."""

import json
from pathlib import Path
import runpy
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import provenance, protenix_score as score, protenix_adaptive as adaptive
from igv import protenix_gate as gate
from protenix_gate_a import _sha256, CHECKPOINT_SHA256

HERE = Path(__file__).resolve().parent
PANEL = runpy.run_path(str(HERE / "31_panel_validation.py"))
OUT = PANEL["OUT"] / "validation_ig"
CASES = ("4DJG", "1UDV", "4RZK", "5Z28")
ARM = dict(**PANEL["ARM"], score="iptm", seed=0)
GRIDS = ("primary", "refined")


def inputs():
    records = PANEL["validation_inputs"]()
    report = PANEL["OUT"] / "validation.json"
    result = json.loads(report.read_text())
    if (
        not result["complete"]
        or tuple(result["results"]) != CASES
        or tuple(row["name"] for row in records) != CASES
    ):
        raise ValueError("Expected the complete validation split in panel order")
    previous = provenance.assert_provenance(report, **PANEL["ARM"], seed=0)["inputs"]
    if previous["checkpoint"] != CHECKPOINT_SHA256:
        raise ValueError("Wrong validation model")
    for p in (
        PANEL["INPUT"],
        PANEL["MANIFEST"],
        HERE / "31_panel_validation.py",
        Path(score.__file__),
    ):
        if _sha256(p) != previous[p.name]:
            raise ValueError(f"Changed validation input {p}")
    paths = [
        Path(__file__),
        HERE / "20_dimer_ig.py",
        HERE / "28_integrate_pair.py",
        HERE / "31_panel_validation.py",
        HERE / "protenix_gate_a.py",
        Path(score.__file__),
        Path(adaptive.__file__),
        Path(gate.__file__),
        PANEL["MANIFEST"],
        report,
    ]
    return records, dict(checkpoint=CHECKPOINT_SHA256, **{p.name: _sha256(p) for p in paths})


def capture(record):
    code = record["name"]
    if code not in CASES:
        raise ValueError("Outside validation split")
    seq = record["sequences"][0]["proteinChain"]["sequence"]
    expected = dict(
        dataset=code,
        chains=score._digest([("A", seq), ("B", seq)]),
        checkpoint=CHECKPOINT_SHA256,
        seed=0,
        sample=0,
        msa_mode="single",
        torch=str(torch.__version__),
        device="cpu",
    )
    for path in sorted((PANEL["DATA"] / "cache").glob("*.pt")):
        identity = provenance.assert_provenance(path, cache_key=path.stem)["inputs"]
        if not all(identity.get(k) == v for k, v in expected.items()):
            continue
        original = torch.load(path, map_location="cpu", weights_only=True)
        if score._digest(identity) != path.stem or original["key"] != path.stem:
            raise ValueError(f"Corrupt cache for {code}")
        return score.Seam(*original["seam"]), _sha256(path)
    raise ValueError(f"Missing validation capture for {code}")


def verify(row, seam):
    if row["status"] != "PASS" or row["native"] != seam.meta["native"]["iptm"]:
        raise ValueError("Missing native ipTM match")
    adaptive.verify_pass(
        row, "iptm", gate.LIMIT, gate.MIN_SPAN, gate.ATOL, gate.RTOL, frame_tokens=len(seam.s)
    )


def read(code, seam, source):
    path = OUT / f"{code}.json"
    prov = provenance.assert_provenance(path, **ARM, code=code)["inputs"]
    row = json.loads(path.read_text())
    expected = dict(source)
    if row["status"] == "PASS":
        verify(row, seam)
        expected["gradients"] = _sha256(OUT / f"{code}.pt")
    if expected != prov:
        raise ValueError(f"Changed replay inputs for {code}")
    return row


def integrate(model, code, seam, source):
    project = runpy.run_path(str(HERE / "28_integrate_pair.py"))["Gradients"]()
    winner = gate.frame_reader(model, seam)
    start = time.monotonic()
    calls = 0

    def progress():
        nonlocal calls
        calls += 1
        if calls % 25 == 0:
            print(code, calls, "head calls", round(time.monotonic() - start), "seconds", flush=True)

    def replay(s, z):
        progress()
        return score.confidence_from_seam(model, *seam._replace(s=s, z=z), "iptm")

    def frame(s, z):
        progress()
        return winner(s, z)

    row = gate.check_score(
        replay,
        "iptm",
        seam,
        seam.meta["native"]["iptm"],
        adaptive=True,
        winner=frame,
        project=project,
    )
    if row["status"] == "PASS":
        verify(row, seam)
        cache = OUT / f"{code}.pt"
        tmp = cache.with_suffix(".tmp")
        torch.save(dict(zip(GRIDS, project.grids, strict=True)), tmp)
        tmp.replace(cache)
        source = dict(source, gradients=_sha256(cache))
    path = OUT / f"{code}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    provenance.write(path, "validation_iptm", arm=dict(**ARM, code=code), inputs=source)
    tmp.replace(path)
    print(code, row["status"], row.get("reason", ""), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    records, common = inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    model = None
    for record in records:
        code = record["name"]
        seam, digest = capture(record)
        source = dict(common, capture=digest)
        if (OUT / f"{code}.json").exists():
            read(code, seam, source)
            print("Verified", code, flush=True)
            continue
        print("Starting", code, len(seam.s), seam.meta["native"]["iptm"], flush=True)
        if model is None:
            model = runpy.run_path(str(HERE / "20_dimer_ig.py"))["heads"]()
        integrate(model, code, seam, source)
