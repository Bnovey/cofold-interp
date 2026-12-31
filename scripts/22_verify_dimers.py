"""Recheck saved Stage 0 results and report separate cross-chain probe diagnostics."""

import argparse
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import geometry_probes as probes, provenance, protenix_adaptive, protenix_gate as gate
from igv.protenix_score import Seam
from igv.subspace_ig import projection_status
from protenix_gate_a import MODEL, CHECKPOINT_SHA256, _sha256

TRAIN = ("1G6U", "1UTG")
TEST = ("2ZTA", "1AFO", "1ROP")
REPORT = Path("results/step5/dimers.json")


def verify(report, inputs, *, iptm_only=False):
    import torch

    def read(code):
        path = Path(f"data/protenix/step5/{code}-0.pt")
        prov = provenance.assert_provenance(path, code=code, seed=0, model=MODEL, msa_mode="single")
        if (
            inputs[code] != _sha256(path)
            or prov["inputs"]["checkpoint_sha256"] != CHECKPOINT_SHA256
            or prov["inputs"]["sha256"] != inputs[code]
        ):
            raise ValueError(f"Capture changed for {code}")
        data = torch.load(path, map_location="cpu", weights_only=True)
        seam = Seam(*data["seam"])
        return seam, probes.observations(seam, data["sequence"], data["elements"])

    fit = probes.fit([read(code)[1] for code in TRAIN])
    results = report["results"]
    if probes.residual_decision(results, TEST) != report["residual_branch"] or set(results) != set(
        TEST
    ):
        raise ValueError("Invalid residual decision or target set")
    diagnostic = {}
    for code in TEST:
        seam, (x, y) = read(code)
        case = results[code]
        chain = seam.meta["asym_id"]
        i, j = torch.where(~torch.eye(len(chain), dtype=torch.bool))
        mask = chain[i] != chain[j]
        if fit.evaluate(x, y) != case["probes"]:
            raise ValueError("Probe results do not reproduce")
        diagnostic[code] = dict(
            cross_chain=fit.evaluate(x[mask], y[mask]), same_chain=fit.evaluate(x[~mask], y[~mask])
        )
        for score in (("iptm",) if iptm_only else ("iptm", "gpde")):
            if score not in case:
                raise ValueError(f"Incomplete report for {code} {score}")
            native = case[score]["native"]
            if native["status"] == "PASS":
                if native["native"] != seam.meta["native"][score]:
                    raise ValueError("Native score differs from capture")
                protenix_adaptive.verify_pass(
                    native,
                    score,
                    gate.LIMIT,
                    gate.MIN_SPAN,
                    gate.ATOL,
                    gate.RTOL,
                    frame_tokens=len(chain) if score == "iptm" else None,
                )
                split = native["adaptive"]["projection"]
                if any(set(split[g]) != set(fit.bases) for g in ("primary", "refined")) or set(
                    split["stability"]
                ) != {f"{k}/{part}" for k in fit.bases for part in ("projected", "residual")}:
                    raise ValueError("Missing split map")
                for key, item in split["stability"].items():
                    norm = item["reference_l1"]
                    if item["relative_l1"] != (item["difference_l1"] / norm if norm else None):
                        raise ValueError(f"Invalid split drift for {key}")
                for grid in ("primary", "refined"):
                    for row in split[grid].values():
                        a, b = row["projected_pair_l1"], row["residual_pair_l1"]
                        if row["residual_pair_fraction"] != (b / (a + b) if a + b else None):
                            raise ValueError("Invalid split fraction")
            if projection_status(native) != case[score]["split_status"]:
                raise ValueError("Invalid split status")
    return diagnostic


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iptm-only", action="store_true", help="Verify only the saved primary checkpoint"
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    prov = provenance.assert_provenance(
        REPORT,
        fit=list(TRAIN),
        test=list(TEST),
        model=MODEL,
        seed=0,
        msa_mode="single",
        random_seed=73,
    )
    extra = verify(json.loads(REPORT.read_text()), prov["inputs"], iptm_only=args.iptm_only)
    output = REPORT.with_name("cross_chain.json")
    output.write_text(json.dumps(extra, indent=2, allow_nan=False) + "\n")
    provenance.write(
        output,
        "dimer_probe_sensitivity",
        inputs=dict(report=_sha256(REPORT)),
        arm=prov["arm"],
        params={"iptm_only": args.iptm_only},
    )
    print(extra)
