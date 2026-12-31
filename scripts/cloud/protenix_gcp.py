#!/usr/bin/env python3
"""Prepare a private Gate A transfer locally. Only --run starts the stopped GCP VM."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protenix_gate_a import (
    ATOL,
    CHECKPOINT_SHA256,
    LIMIT,
    MIN_SPAN,
    MODEL,
    RTOL,
    SCORES,
    _sha256,
    gate_settings,
    protenix_adaptive,
)

ROOT = Path(__file__).resolve().parents[2]
VM = "igv-gpu"
FLAGS = ["--project=agrosbio", "--zone=us-central1-c", "--quiet"]
DATA = Path("data/protenix")
ARCHIVE = DATA / "gate_a.tar.gz"
ADAPTIVE_ARCHIVE = DATA / "gate_a_adaptive.tar.gz"
DIAGNOSTIC_ARCHIVE = DATA / "iptm_diagnostic.tar.gz"
FRAME_ARCHIVE = DATA / "gate_a_frames.tar.gz"
PRIOR = Path("results/igv-gate-83b109ceef52/reports")
WEIGHTS = DATA / f"{MODEL}.pt"
CASES = {
    "1vfb": ("1VFB", 352),
    "egfr": ("adaptyv_egfr_r2/begonia.sp.13.EGFR_l88_s11832_mpnn1_model2", 709),
}
ADAPTIVE_CASES = {**CASES, "3hfm": ("3HFM", 558)}
HOLDOUT = "4fqi_hl"
FRAME_CASES = {**ADAPTIVE_CASES, HOLDOUT: ("4FQI_HL", 230)}
DIAGNOSTIC_CASES = {k: ADAPTIVE_CASES[k] for k in ("egfr", "3hfm")}
TENSORS = {
    HOLDOUT: "f3f3c8e19369e916e9eec54985100b4038f1a00f5acae99e74c6a2fb8b651134",
    "1vfb": "4a6ef4cde93ffdcefaffe528d4d3646369fcec58dc66972c0c24356a9a0581f7",
    "egfr": "60742ecc9611f3dcf4e4bab565becc79b73ad1c709f18cdde60988e760d69f3f",
    "3hfm": "fa384c0b48defdb7e0432994a7b081305d81971bb6766780ea4962d0e731f69f",
}
FILES = [
    ".dockerignore",
    "docker/Dockerfile.protenix",
    "scripts/protenix_gate_a.py",
    "scripts/cloud/protenix_remote.sh",
    "src/igv/__init__.py",
    "src/igv/provenance.py",
    "src/igv/protenix_adaptive.py",
    "src/igv/protenix_gate.py",
    "src/igv/protenix_path.py",
    "src/igv/protenix_score.py",
    "src/igv/protenix_switches.py",
    "tests/test_protenix_switches.py",
    "tests/test_protenix_gate.py",
    "tests/test_protenix_adaptive.py",
    "tests/test_protenix_head.py",
    "tests/test_protenix_path.py",
    "tests/test_protenix_score.py",
]


def _selection(adaptive, diagnostic, frame_aware):
    if sum((adaptive, diagnostic, frame_aware)) > 1:
        raise ValueError("Choose one protocol")
    if frame_aware:
        return FRAME_CASES, FRAME_ARCHIVE
    if diagnostic:
        return DIAGNOSTIC_CASES, DIAGNOSTIC_ARCHIVE
    if adaptive:
        return ADAPTIVE_CASES, ADAPTIVE_ARCHIVE
    return CASES, ARCHIVE


def verify_controls(hashes):
    """Require the unchanged v1 controls on the identical feature bundles."""
    historical = {
        name: digest
        for digest, name in (
            line.split() for line in (PRIOR / "SHA256SUMS").read_text().splitlines()
        )
    }
    for case, (dataset, tokens) in ADAPTIVE_CASES.items():
        report = json.loads((PRIOR / f"{case}.json").read_text())
        path = str(DATA / "gate_a" / f"{case}.pt")
        expected = gate_settings(True, "cuda", 0, False)
        if (
            historical[path] != hashes[path]
            or historical[str(WEIGHTS)] != CHECKPOINT_SHA256
            or report["tokens"] != tokens
            or report["arm"]["dataset"] != dataset
            or report["settings"] != dict(expected, cycles=10, diffusion_steps=200)
        ):
            raise ValueError(f"Control input mismatch for {case}")
        for name in SCORES:
            if name == "iptm":
                continue
            row = report["scores"][name]
            if row["status"] != "PASS":
                raise ValueError(f"Missing prior control for {case} {name}")
            protenix_adaptive.verify_pass(row, name, LIMIT, MIN_SPAN, ATOL, RTOL)


def package(*, adaptive=False, diagnostic=False, frame_aware=False):
    """Copy an allowlist from the worktree, including uncommitted code. Send weights separately."""
    if WEIGHTS.is_symlink() or not WEIGHTS.is_file() or _sha256(WEIGHTS) != CHECKPOINT_SHA256:
        raise ValueError(f"Missing or incorrect checkpoint at {WEIGHTS}")
    hashes = {str(WEIGHTS): CHECKPOINT_SHA256}
    for name in FILES:
        hashes[name] = _sha256(Path(name))
    cases, destination = _selection(adaptive, diagnostic, frame_aware)
    if diagnostic:
        historical = {
            name: digest
            for digest, name in (
                line.split() for line in (PRIOR / "SHA256SUMS").read_text().splitlines()
            )
        }
    for case, (dataset, tokens) in cases.items():
        path = DATA / "gate_a" / f"{case}.pt"
        sidecar = Path(str(path) + ".prov.json")
        meta = json.loads(sidecar.read_text())
        digest = _sha256(path)
        if (
            meta["stage"] != "protenix_features"
            or meta["arm"] != {"dataset": dataset, "msa_mode": "single"}
            or meta["inputs"]["features_sha256"] != digest
            or meta["inputs"]["checkpoint_sha256"] != CHECKPOINT_SHA256
            or (diagnostic and historical[str(path)] != digest)
            or (
                (adaptive or diagnostic or frame_aware)
                and meta["inputs"].get("tensor_digest") != TENSORS[case]
            )
            or meta["params"]["tokens"] != tokens
            or meta["params"]["templates"] is not False
        ):
            raise ValueError(f"Wrong feature bundle or provenance for {case}")
        if diagnostic:
            hashes[str(PRIOR / f"{case}.json")] = _sha256(PRIOR / f"{case}.json")
        hashes[str(path)] = digest
        hashes[str(sidecar)] = _sha256(sidecar)
    manifest = "".join(f"{digest}  {name}\n" for name, digest in hashes.items()).encode()
    if frame_aware:
        verify_controls(hashes)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        archive = Path(tmp) / destination.name
        with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
            for name in hashes:
                if name == str(WEIGHTS):
                    continue
                if not Path(name).is_file() or Path(name).is_symlink():
                    raise ValueError(f"Expected a regular file at {name}")
                tar.add(name, recursive=False)
            info = tarfile.TarInfo("SHA256SUMS")
            info.size = len(manifest)
            tar.addfile(info, io.BytesIO(manifest))
        archive.replace(destination)
    print(
        f"Local archive {destination} ({destination.stat().st_size:,} bytes) plus verified {WEIGHTS}"
    )
    return hashes


def verify_reports(directory, hashes, *, adaptive=False, diagnostic=False, frame_aware=False):
    expected_manifest = "".join(f"{digest}  {name}\n" for name, digest in hashes.items())
    if (directory / "SHA256SUMS").read_text() != expected_manifest:
        raise ValueError("Remote inputs differ from this job")
    states = set()
    cases, _ = _selection(adaptive, diagnostic, frame_aware)
    if frame_aware:
        verify_controls(hashes)
    stage = "protenix_gate_a_adaptive" if adaptive else "protenix_gate_a"
    protocol = {"steps": [5, 32, 64]}
    if adaptive:
        protocol = gate_settings(True, "cuda", 0, False)
    if diagnostic:
        stage = "protenix_iptm_diagnostic"
        protocol = {"diagnostic": "frozen-grid-switch-v1", "scores": ["iptm"], "order": 8}
    for case, (dataset, tokens) in cases.items():
        iptm_only = frame_aware and case != HOLDOUT
        if frame_aware:
            stage = "protenix_gate_a_frames_iptm" if iptm_only else "protenix_gate_a_frames"
            protocol = gate_settings(True, "cuda", 0, False, frame_aware=True, iptm_only=iptm_only)
        path = directory / f"{case}.json"
        report = json.loads(path.read_text())
        prov = json.loads(Path(str(path) + ".prov.json").read_text())
        expected = {"dataset": dataset, "msa_mode": "single", "model": MODEL, "synthetic": False}
        if (
            report["arm"] != expected
            or prov["arm"] != expected
            or report["tokens"] != tokens
            or report["settings"]["device"] != "cuda"
            or report["settings"]["seed"] != 0
            or report["settings"]["synthetic"] is not False
            or any(report["settings"].get(k) != v for k, v in protocol.items())
            or report["settings"]["cycles"] != 10
            or report["settings"]["diffusion_steps"] != 200
            or prov["stage"] != stage
            or prov["params"] != report["settings"]
            or prov["inputs"]["features_sha256"] != hashes[str(DATA / "gate_a" / f"{case}.pt")]
            or prov["inputs"]["checkpoint_sha256"] != CHECKPOINT_SHA256
            or (
                not diagnostic and set(report["scores"]) != ({"iptm"} if iptm_only else set(SCORES))
            )
        ):
            raise ValueError(f"Unexpected report or provenance for {case}")
        if diagnostic:
            old = PRIOR / f"{case}.json"
            if prov["inputs"]["report_sha256"] != hashes[str(old)]:
                raise ValueError("Wrong original report")
            verify_diagnostic(report["diagnostic"], json.loads(old.read_text())["scores"]["iptm"])
            print(case, "diagnostic retrieved")
            continue
        statuses = {row["status"] for row in report["scores"].values()}
        if not statuses <= {"PASS", "FAIL", "INCONCLUSIVE"}:
            raise ValueError(f"Invalid result for {case}")
        if adaptive or frame_aware:
            for name, row in report["scores"].items():
                if row["status"] == "PASS":
                    protenix_adaptive.verify_pass(
                        row,
                        name,
                        LIMIT,
                        MIN_SPAN,
                        ATOL,
                        RTOL,
                        frame_tokens=tokens if frame_aware and name == "iptm" else None,
                    )
        outcome = next(s for s in ("FAIL", "INCONCLUSIVE", "PASS") if s in statuses)
        if outcome != report["status"]:
            raise ValueError(f"Inconsistent status for {case}")
        print(case, outcome)
        states.add(outcome)
    return 1 if "FAIL" in states else 2 if "INCONCLUSIVE" in states else 0


def verify_diagnostic(result, prior):
    import math

    info = prior["adaptive"]
    panels = result["panels"]
    checks = [(result[k], prior[k]) for k in ("native", "replay", "baseline")]
    for name in ("primary", "refined"):
        grid = (
            [p["primary"] for p in panels]
            if name == "primary"
            else [c for p in panels for c in p["refined"]]
        )
        for p, q in zip(grid, info[name]["panels"], strict=True):
            if (p["a"], p["b"]) != (q["a"], q["b"]):
                raise ValueError("Changed grid")
            checks.append((p["residual"], q["residual"]))
        checks.append((result[name]["ig_sum"], info[name]["ig_sum"]))
    for k in ("reference_l1", "difference_l1"):
        checks.append((result[k], info["stability"]["z"][k]))
    if any(not math.isclose(x, y, rel_tol=RTOL, abs_tol=ATOL) for x, y in checks):
        raise ValueError("Diagnostic did not reproduce the previous result")


def compute(*args, **kwargs):
    return subprocess.run(["gcloud", "compute", *args, *FLAGS], text=True, **kwargs)


def launch(hashes, *, adaptive=False, diagnostic=False, frame_aware=False):
    key = Path.home() / ".ssh/google_compute_engine.pub"
    if subprocess.run(["ssh-add", "-T", str(key)]).returncode:
        raise RuntimeError("GCP SSH key unavailable in ssh-agent. VM not started.")
    state = compute(
        "instances",
        "describe",
        VM,
        "--format=value(status,machineType.basename())",
        capture_output=True,
        check=True,
    ).stdout.split()
    if state != ["TERMINATED", "a2-ultragpu-1g"]:
        raise RuntimeError(f"Expected the stopped A100 instance, found {state}")
    job = ("igv-switch-" if diagnostic else "igv-gate-") + os.urandom(6).hex()
    local = Path("results") / job
    local.mkdir(parents=True)
    _, archive = _selection(adaptive, diagnostic, frame_aware)
    digest = _sha256(archive)
    print(f"Remote job ~/{job}, local output {local}", flush=True)
    compute("instances", "start", VM, check=True)
    try:
        for _ in range(60):
            if (
                compute(
                    "ssh",
                    VM,
                    "--ssh-flag=-oBatchMode=yes",
                    "--ssh-flag=-oConnectTimeout=10",
                    "--command=true",
                ).returncode
                == 0
            ):
                break
            time.sleep(10)
        else:
            raise RuntimeError("Timed out waiting for SSH")
        compute("ssh", VM, "--command", f"umask 077 && mkdir -p {job}/data/protenix", check=True)
        compute("scp", str(archive), str(WEIGHTS), f"{VM}:{job}/data/protenix/", check=True)
        timeout = "120m" if adaptive else "60m"
        option = " --adaptive" if adaptive else ""
        if diagnostic:
            timeout, option = "35m", " --iptm-diagnostic"
        if frame_aware:
            timeout, option = "90m", " --frame-aware"
        command = (
            f"cd {job} && echo '{digest}  {archive}' | sha256sum -c - "
            f"&& tar -xzf {archive} && timeout {timeout} bash scripts/cloud/protenix_remote.sh{option}"
        )
        run = compute("ssh", VM, "--command", command)
        compute("scp", "--recurse", f"{VM}:{job}/reports", str(local), check=True)
        if run.returncode not in (0, 1, 2):
            raise RuntimeError(
                f"Remote command exited {run.returncode} before completing the reports. "
                f"See {local / 'reports/run.log'}"
            )
        result = verify_reports(
            local / "reports",
            hashes,
            adaptive=adaptive,
            diagnostic=diagnostic,
            frame_aware=frame_aware,
        )
        if result != run.returncode:
            raise RuntimeError(f"Remote exit {run.returncode} disagrees with reports")
        return result
    finally:
        compute("instances", "stop", VM, "--discard-local-ssd=true", check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--iptm-diagnostic", action="store_true", help="Replay EGFR and 3HFM ipTM (35m command cap)"
    )
    mode.add_argument(
        "--frame-aware",
        action="store_true",
        help="Four-case ipTM validation plus new holdout controls (90m command cap)",
    )
    mode.add_argument(
        "--adaptive", action="store_true", help="Three-case adaptive protocol (120m command cap)"
    )
    parser.add_argument(
        "--run", action="store_true", help="Start paid VM, upload, run, fetch and stop"
    )
    parser.add_argument(
        "--discard-local-ssd", action="store_true", help="Acknowledge ephemeral SSD loss on VM stop"
    )
    args = parser.parse_args()
    if args.run != args.discard_local_ssd:
        parser.error("Paid run requires both --run and --discard-local-ssd")
    os.chdir(ROOT)
    opts = dict(
        adaptive=args.adaptive, diagnostic=args.iptm_diagnostic, frame_aware=args.frame_aware
    )
    hashes = package(**opts)
    if args.run:
        return launch(hashes, **opts)
    print("Local preparation only. No cloud commands executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
