"""Local tests for the two-case handoff. Never call the cloud or require credentials."""

import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("cloud", ROOT / "scripts/cloud/protenix_gcp.py")
    cloud = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cloud)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cloud, "ROOT", tmp_path)
    monkeypatch.setattr(cloud, "compute", lambda *a, **kw: pytest.fail("cloud call"))
    (cloud.DATA / "gate_a").mkdir(parents=True)
    cloud.WEIGHTS.write_bytes(b"mock")
    monkeypatch.setattr(cloud, "CHECKPOINT_SHA256", cloud._sha256(cloud.WEIGHTS))
    for name in cloud.FILES:
        f = Path(name)
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_text("stub")
    for case, (dataset, n) in cloud.FRAME_CASES.items():
        f = cloud.DATA / "gate_a" / f"{case}.pt"
        f.write_bytes(case.encode())
        meta = {
            "stage": "protenix_features",
            "arm": {"dataset": dataset, "msa_mode": "single"},
            "inputs": {
                "features_sha256": cloud._sha256(f),
                "tensor_digest": cloud.TENSORS[case],
                "checkpoint_sha256": cloud.CHECKPOINT_SHA256,
            },
            "params": {"tokens": n, "templates": False},
        }
        Path(str(f) + ".prov.json").write_text(json.dumps(meta))
    return cloud


def test_default_is_local_and_allowlisted(cloud, monkeypatch):
    Path(".env").write_text("private")
    monkeypatch.setattr(sys, "argv", ["protenix_gcp.py"])
    assert cloud.main() == 0
    with tarfile.open(cloud.ARCHIVE) as tar:
        names = tar.getnames()
        assert ".env" not in names and str(cloud.WEIGHTS) not in names
        manifest = tar.extractfile("SHA256SUMS").read().decode()
        assert str(cloud.WEIGHTS) in manifest
        assert set(names) == set(cloud.FILES) | {"SHA256SUMS"} | {
            str(cloud.DATA / "gate_a" / f"{case}.pt{ext}")
            for case in cloud.CASES
            for ext in ("", ".prov.json")
        }
    (cloud.DATA / "gate_a/egfr.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="egfr"):
        cloud.package()
    cloud.WEIGHTS.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checkpoint"):
        cloud.package()


def test_launch_requires_both_flags_and_key(cloud, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["protenix_gcp.py", "--run"])
    with pytest.raises(SystemExit):
        cloud.main()
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    with pytest.raises(RuntimeError, match="key"):
        cloud.launch({})


def test_adaptive_protocol_requires_all_three_cases(cloud, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["protenix_gcp.py", "--adaptive"])
    assert cloud.main() == 0
    hashes = cloud.package(adaptive=True)
    assert not cloud.ARCHIVE.exists()
    with tarfile.open(cloud.ADAPTIVE_ARCHIVE) as tar:
        Path("SHA256SUMS").write_bytes(tar.extractfile("SHA256SUMS").read())
    for case, (dataset, n) in cloud.ADAPTIVE_CASES.items():
        if case == "3hfm":
            with pytest.raises(FileNotFoundError):
                cloud.verify_reports(Path("."), hashes, adaptive=True)
        arm = dict(dataset=dataset, model=cloud.MODEL, msa_mode="single", synthetic=False)
        settings = cloud.gate_settings(True, "cuda", 0, False)
        settings.update(cycles=10, diffusion_steps=200)
        report = dict(
            status="INCONCLUSIVE",
            settings=settings,
            arm=arm,
            tokens=n,
            scores={k: {"status": "INCONCLUSIVE"} for k in cloud.SCORES},
        )
        meta = dict(
            arm=arm,
            stage="protenix_gate_a_adaptive",
            params=settings,
            inputs=dict(
                checkpoint_sha256=cloud.CHECKPOINT_SHA256,
                features_sha256=hashes[str(cloud.DATA / "gate_a" / f"{case}.pt")],
            ),
        )
        Path(case + ".json").write_text(json.dumps(report))
        Path(case + ".json.prov.json").write_text(json.dumps(meta))
    assert cloud.verify_reports(Path("."), hashes, adaptive=True) == 2
    settings["max_splits"] += 1
    Path("3hfm.json").write_text(json.dumps(report))
    Path("3hfm.json.prov.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="3hfm"):
        cloud.verify_reports(Path("."), hashes, adaptive=True)


@pytest.mark.parametrize("state", ["RUNNING", "TERMINATED"])
def test_never_stop_someone_elses_vm_and_stop_on_upload_error(cloud, monkeypatch, state):
    calls = []

    def fake(*args, **kw):
        calls.append(args[:2])
        if args[0] == "scp":
            raise RuntimeError("upload failed")
        return SimpleNamespace(stdout=f"{state} a2-ultragpu-1g", returncode=0)

    monkeypatch.setattr(cloud, "compute", fake)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    with pytest.raises(RuntimeError, match="upload failed|Expected the stopped"):
        cloud.launch(cloud.package())
    if state == "RUNNING":
        assert calls == [("instances", "describe")]
    else:
        assert ("instances", "start") in calls and calls[-1] == ("instances", "stop")


def test_reports_require_both_matching_real_cases(cloud):
    hashes = cloud.package()
    with tarfile.open(cloud.ARCHIVE) as tar:
        Path("SHA256SUMS").write_bytes(tar.extractfile("SHA256SUMS").read())
    for case, (dataset, n) in cloud.CASES.items():
        arm = dict(dataset=dataset, model=cloud.MODEL, msa_mode="single", synthetic=False)
        settings = dict(
            device="cuda",
            seed=0,
            steps=[5, 32, 64],
            cycles=10,
            diffusion_steps=200,
            synthetic=False,
        )
        status = "FAIL" if case == "egfr" else "INCONCLUSIVE"
        report = dict(
            status=status,
            settings=settings,
            arm=arm,
            tokens=n,
            scores={k: {"status": status} for k in cloud.SCORES},
        )
        meta = dict(
            arm=arm,
            stage="protenix_gate_a",
            params=settings,
            inputs=dict(
                checkpoint_sha256=cloud.CHECKPOINT_SHA256,
                features_sha256=hashes[str(cloud.DATA / "gate_a" / f"{case}.pt")],
            ),
        )
        Path(case + ".json").write_text(json.dumps(report))
        Path(case + ".json.prov.json").write_text(json.dumps(meta))
    assert cloud.verify_reports(Path("."), hashes) == 1
    report["arm"]["synthetic"] = True
    Path("egfr.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="egfr"):
        cloud.verify_reports(Path("."), hashes)


@pytest.mark.parametrize("first,second,expected", [(1, 2, 1), (2, 0, 2), (0, 0, 0), (0, 3, 3)])
@pytest.mark.parametrize("adaptive", [False, True, "frames"])
def test_host_script_preserves_numerical_failures(tmp_path, first, second, expected, adaptive):
    # Exercise the actual Bash control flow without a Docker daemon or GPU.
    import os

    (tmp_path / "SHA256SUMS").write_text("stub")
    commands = {
        "sha256sum": "echo abc",
        "nvidia-smi": "exit 0",
        "docker": """
case "${!#}" in
    /reports/*.json)
        f=${!#}
        if [[ $ADAPTIVE == 1 && " $* " != *" --adaptive "* ]]; then exit 3; fi
        if [[ $ADAPTIVE == 2 ]]; then
            [[ " $* " == *" --frame-aware "* ]] || exit 3
            if [[ $f == /reports/4fqi_hl.json ]]; then
                [[ " $* " != *" --iptm-only "* ]] || exit 3
            else
                [[ " $* " == *" --iptm-only "* ]] || exit 3
            fi
        fi
        echo "$f" >> calls
        code=$FIRST
        if [[ $f == /reports/egfr.json ]]; then code=$SECOND; fi
        if (( code < 3 )); then
            echo '{}' > ".$f"
            echo '{}' > ".$f.prov.json"
        fi
        exit "$code"
        ;;
esac
exit 0
""",
    }
    for name, body in commands.items():
        exe = tmp_path / name
        exe.write_text("#!/bin/bash\n" + body + "\n")
        exe.chmod(0o700)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        FIRST=str(first),
        SECOND=str(second),
        ADAPTIVE="2" if adaptive == "frames" else str(int(adaptive)),
    )
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/cloud/protenix_remote.sh")]
        + (["--frame-aware"] if adaptive == "frames" else ["--adaptive"] if adaptive else []),
        cwd=tmp_path,
        env=env,
    )
    assert result.returncode == expected
    assert (tmp_path / "calls").read_text().splitlines() == [
        "/reports/1vfb.json",
        "/reports/egfr.json",
    ] + (["/reports/3hfm.json"] if adaptive and second < 3 else []) + (
        ["/reports/4fqi_hl.json"] if adaptive == "frames" and second < 3 else []
    )


def test_diagnostic_uses_only_failed_inputs_and_original_grids(cloud):
    cloud.PRIOR.mkdir(parents=True)
    manifest = []
    for case in cloud.DIAGNOSTIC_CASES:
        path = cloud.DATA / f"gate_a/{case}.pt"
        manifest.append(f"{cloud._sha256(path)}  {path}\n")
        (cloud.PRIOR / f"{case}.json").write_text("{}")
    (cloud.PRIOR / "SHA256SUMS").write_text("".join(manifest))
    cloud.package(diagnostic=True)
    with tarfile.open(cloud.DIAGNOSTIC_ARCHIVE) as tar:
        assert not any("1vfb" in name for name in tar.getnames())
        for case in ("egfr", "3hfm"):
            assert str(cloud.PRIOR / f"{case}.json") in tar.getnames()
    (cloud.PRIOR / "SHA256SUMS").write_text("00  data/protenix/gate_a/egfr.pt\n")
    with pytest.raises(ValueError, match="egfr"):
        cloud.package(diagnostic=True)


def test_diagnostic_verification_rejects_changed_grid_and_drift(cloud):
    def panel(a, b):
        return dict(a=a, b=b, residual=0.0)

    p = panel(0, 1)
    children = [panel(0, 0.5), panel(0.5, 1)]
    stats = dict(native=0.8, baseline=0.2, replay=0.8)
    norm = dict(difference_l1=0.1, reference_l1=3.0)
    prior = dict(
        **stats,
        adaptive=dict(
            primary=dict(ig_sum=0.6, panels=[p]),
            refined=dict(ig_sum=0.6, panels=children),
            stability=dict(z=norm),
        ),
    )
    result = dict(
        **stats,
        **norm,
        panels=[dict(primary=p.copy(), refined=children)],
        primary=dict(ig_sum=0.6),
        refined=dict(ig_sum=0.6),
    )
    cloud.verify_diagnostic(result, prior)
    with pytest.raises(ValueError, match="reproduce"):
        cloud.verify_diagnostic(dict(result, difference_l1=0), prior)
    result["panels"][0]["primary"]["b"] = 0.9
    with pytest.raises(ValueError, match="grid"):
        cloud.verify_diagnostic(result, prior)


def test_frame_run_requires_all_inputs_and_prior_controls(cloud):
    cloud.PRIOR.mkdir(parents=True)
    manifest = [f"{cloud.CHECKPOINT_SHA256}  {cloud.WEIGHTS}\n"]
    for case in cloud.ADAPTIVE_CASES:
        path = cloud.DATA / f"gate_a/{case}.pt"
        manifest.append(f"{cloud._sha256(path)}  {path}\n")
        original = ROOT / cloud.PRIOR / f"{case}.json"
        (cloud.PRIOR / original.name).write_bytes(original.read_bytes())
    (cloud.PRIOR / "SHA256SUMS").write_text("".join(manifest))
    hashes = cloud.package(frame_aware=True)
    with tarfile.open(cloud.FRAME_ARCHIVE) as tar:
        paths = set(tar.getnames())
        assert {p for p in paths if p.endswith(".pt")} == {
            f"data/protenix/gate_a/{c}.pt" for c in cloud.FRAME_CASES
        }
        assert not any(p.endswith(".json") and not p.endswith(".prov.json") for p in paths)
        Path("SHA256SUMS").write_bytes(tar.extractfile("SHA256SUMS").read())
    for case, (dataset, tokens) in cloud.FRAME_CASES.items():
        reduced = case != cloud.HOLDOUT
        arm = dict(dataset=dataset, model=cloud.MODEL, msa_mode="single", synthetic=False)
        settings = cloud.gate_settings(True, "cuda", 0, False, frame_aware=True, iptm_only=reduced)
        assert settings["scores"] == (["iptm"] if reduced else list(cloud.SCORES))
        settings.update(cycles=10, diffusion_steps=200)
        report = dict(
            settings=settings,
            arm=arm,
            status="INCONCLUSIVE",
            tokens=tokens,
            scores={s: {"status": "INCONCLUSIVE"} for s in settings["scores"]},
        )
        meta = dict(
            stage="protenix_gate_a_frames_iptm" if reduced else "protenix_gate_a_frames",
            arm=arm,
            params=settings,
            inputs=dict(
                checkpoint_sha256=cloud.CHECKPOINT_SHA256,
                features_sha256=hashes[str(cloud.DATA / f"gate_a/{case}.pt")],
            ),
        )
        Path(case + ".json").write_text(json.dumps(report))
        Path(case + ".json.prov.json").write_text(json.dumps(meta))
    assert cloud.verify_reports(Path("."), hashes, frame_aware=True) == 2
    del report["scores"]["gpde"]
    Path(case + ".json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match=cloud.HOLDOUT):
        cloud.verify_reports(Path("."), hashes, frame_aware=True)
    path = cloud.PRIOR / "3hfm.json"
    original = json.loads(path.read_text())
    original["scores"]["gpde"]["status"] = "FAIL"
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="prior control"):
        cloud.package(frame_aware=True)


@pytest.mark.parametrize(
    "mode,count,expected", [("transient", 5, 0), ("permanent", 3, 3), ("partial", 1, 3)]
)
def test_preflight_retries_only_before_validation(tmp_path, mode, count, expected):
    import os

    (tmp_path / "SHA256SUMS").write_text("stub")
    for name, body in {
        "sleep": "exit 0",
        "sha256sum": "echo abc",
        "nvidia-smi": "exit 0",
        "docker": """
case "${!#}" in
    /reports/*.json)
        f=.${!#}
        echo "$f" >> calls
        if [[ $MODE == partial ]]; then touch "$f.partial.jsonl"; exit 75; fi
        if [[ $MODE == permanent || $(wc -l < calls) -eq 1 ]]; then exit 75; fi
        echo '{}' > "$f"
        echo '{}' > "$f.prov.json"
        ;;
esac
exit 0
""",
    }.items():
        exe = tmp_path / name
        exe.write_text("#!/bin/bash\n" + body + "\n")
        exe.chmod(0o700)
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/cloud/protenix_remote.sh"), "--frame-aware"],
        cwd=tmp_path,
        env=dict(os.environ, MODE=mode, PATH=f"{tmp_path}:{os.environ['PATH']}"),
    )
    assert result.returncode == expected
    assert len((tmp_path / "calls").read_text().splitlines()) == count
