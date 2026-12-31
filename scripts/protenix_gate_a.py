#!/usr/bin/env python3
"""Run a single Protenix base-v1 Gate A case on prepared tensors, or a synthetic smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from igv import protenix_adaptive, provenance
from igv.protenix_gate import ATOL, LIMIT, MIN_SPAN, RTOL, STEPS, run_gate
from igv.protenix_score import SCORES, forward_trunk

MODEL = "protenix_base_default_v1.0.0"
VERSION = "1.1.0"
CHECKPOINT_SHA256 = "2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04"


def _config(synthetic):
    from configs.configs_base import configs
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from protenix.config.config import parse_configs

    cfg = parse_configs(
        {**configs, "data": data_configs, **inference_configs}, fill_required_with_null=True
    )
    cfg.update(model_configs[MODEL])
    cfg.model_name = MODEL
    cfg.dtype = "fp32"
    cfg.enable_tf32 = False
    cfg.triangle_attention = cfg.triangle_multiplicative = "torch"
    cfg.mc_dropout_apply_rate = 0.0
    cfg.skip_amp.confidence_head = True
    cfg.sample_diffusion.N_sample = 1
    if synthetic:
        cfg.model.N_cycle = 1
        cfg.sample_diffusion.N_step = 4
    return cfg


def _load_model(path, device, synthetic):
    import torch
    from protenix import __version__
    from protenix.model.protenix import Protenix

    if __version__ != VERSION:
        raise RuntimeError(f"Expected Protenix {VERSION}, got {__version__}")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")
    model = Protenix(_config(synthetic))
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def _synthetic():
    """Shape fixture for testing the complete model call. No molecular data."""
    import torch

    n = 8
    tokens = torch.arange(n)
    atoms = torch.arange(n * 4)
    rng = torch.Generator().manual_seed(0)
    features = {
        "asym_id": tokens // 4,
        "entity_id": tokens // 4,
        "sym_id": torch.zeros_like(tokens),
        "residue_index": tokens % 4,
        "token_index": tokens,
        "token_bonds": torch.zeros(n, n),
        "atom_to_token_idx": atoms // 4,
        "atom_to_tokatom_idx": atoms % 4,
        "distogram_rep_atom_mask": atoms % 4 == 0,
        "has_frame": torch.ones(n, dtype=torch.bool),
        "is_ligand": torch.zeros_like(atoms),
        "restype": torch.zeros(n, 32),
        "profile": torch.zeros(n, 32),
        "deletion_mean": torch.zeros(n),
        "ref_space_uid": atoms // 4,
        "ref_pos": torch.randn(len(atoms), 3, generator=rng),
        "ref_mask": torch.ones_like(atoms),
        "ref_charge": torch.zeros(len(atoms)),
        "ref_element": torch.zeros(len(atoms), 128),
        "ref_atom_name_chars": torch.zeros(len(atoms), 4, 64),
    }
    return {
        "dataset": "synthetic",
        "chains": {"left": "XXXX", "right": "XXXX"},
        "msa_mode": "none",
        "input_feature_dict": features,
    }


def _sha256(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def gate_settings(adaptive, device, seed, synthetic, *, frame_aware=False, iptm_only=False):
    settings = {
        "model": MODEL,
        "protenix": VERSION,
        "device": device,
        "seed": seed,
        "scores": list(SCORES),
        "relative_error_limit": LIMIT,
        "minimum_span": MIN_SPAN,
        "atol": ATOL,
        "rtol": RTOL,
        "baseline": "per-channel spatial mean",
        "synthetic": synthetic,
    }
    if iptm_only and not frame_aware:
        raise ValueError("ipTM-only runs require frame search")
    if adaptive or frame_aware:
        settings.update(protenix_adaptive.protocol())
        if frame_aware:
            settings.update(
                quadrature="adaptive-gl-frames-v2", iptm_search=protenix_adaptive.frame_protocol()
            )
            if iptm_only:
                settings["scores"] = ["iptm"]
    else:
        settings.update(quadrature="Gauss-Legendre", steps=list(STEPS))
    return settings


def _check_cuda(torch):
    """Exercise CPU transfer, device allocation, kernels and synchronization in this process."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    matrix = torch.ones((256, 256), dtype=torch.float32).to("cuda")
    if not bool(((matrix @ matrix) == 256).all().item()):
        raise RuntimeError("CUDA matrix check returned incorrect values")
    torch.cuda.synchronize()
    print("CUDA computation passed on", torch.cuda.get_device_name(), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true", help="Eight-token numerical smoke test")
    mode.add_argument("--features", type=Path, help="Prepared, unbatched input bundle (.pt)")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument(
        "--iptm-diagnostic", type=Path, help="Replay grids from an adaptive report"
    )
    protocol.add_argument(
        "--adaptive", action="store_true", help="Use the prospective adaptive rule"
    )
    protocol.add_argument(
        "--frame-aware", action="store_true", help="Split adaptive ipTM panels at alignment changes"
    )
    parser.add_argument(
        "--iptm-only", action="store_true", help="Only re-evaluate ipTM with --frame-aware"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.iptm_only and not args.frame_aware:
        parser.error("--iptm-only requires --frame-aware")
    adaptive = args.adaptive or args.frame_aware
    settings = gate_settings(
        adaptive,
        args.device,
        args.seed,
        args.synthetic,
        frame_aware=args.frame_aware,
        iptm_only=args.iptm_only,
    )
    if args.iptm_diagnostic:
        from igv import protenix_switches as switches

        if not args.features or not args.output or args.synthetic:
            parser.error("Use --features and a new --output for the diagnostic")
        original = json.loads(args.iptm_diagnostic.read_text())
        settings = gate_settings(True, args.device, args.seed, False)
        if any(original["settings"].get(k) != v for k, v in settings.items()):
            parser.error("Expected a matching adaptive Gate A report")
        settings = dict(
            model=MODEL,
            protenix=VERSION,
            device=args.device,
            seed=args.seed,
            synthetic=False,
            scores=["iptm"],
            diagnostic="frozen-grid-switch-v1",
            order=switches.ORDER,
            depth=switches.DEPTH,
            max_probes=switches.MAX_PROBES,
            max_switches=switches.MAX_SWITCHES,
        )
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        if args.iptm_diagnostic:
            return 0
        print("Require matching forward scores and expected FP32 gradients.")
        if adaptive:
            print(
                "Both grids need <5% global and <1% summed local error, with <5% L1 drift per stream."
            )
        else:
            print("Require <5% error at m=5 and 32. m=64 is diagnostic.")
        print("A synthetic result never counts toward Gate A.")
        return 0
    if not args.synthetic and not args.features:
        parser.error("Select --features or --synthetic")
    if not args.checkpoint or not args.checkpoint.is_file():
        parser.error(f"Supply --checkpoint for {MODEL}")
    if args.features and not args.features.is_file():
        parser.error("Missing --features file")
    label = "smoke" if args.synthetic else f"gate_a_{args.features.stem}"
    suffix = "_adaptive" if args.adaptive else ""
    if args.frame_aware:
        suffix = "_frames_iptm" if args.iptm_only else "_frames"
    output = args.output or Path("results") / f"protenix_{label}{suffix}.json"
    progress = Path(str(output) + ".partial.jsonl")
    if {output.resolve(), provenance.sidecar_path(output).resolve(), progress.resolve()} & {
        p.resolve() for p in (args.checkpoint, args.features) if p
    }:
        parser.error("Output must be distinct from input files")

    inputs = {"checkpoint_sha256": _sha256(args.checkpoint)}
    if args.iptm_diagnostic:
        if any(
            p.exists() or p.is_symlink()
            for p in (output, progress, provenance.sidecar_path(output))
        ):
            parser.error("Choose a fresh diagnostic output")
        inputs["report_sha256"] = _sha256(args.iptm_diagnostic)
    if inputs["checkpoint_sha256"] != CHECKPOINT_SHA256:
        parser.error(f"Expected {MODEL} checkpoint with SHA256 {CHECKPOINT_SHA256}")
    os.environ["LAYERNORM_TYPE"] = "torch"
    try:
        import torch
        from protenix.utils.torch_utils import to_device
    except ImportError as exc:
        parser.error(f"{exc}. Use the isolated Protenix image or scripts/check_protenix_head.sh")

    if args.device == "cuda":
        try:
            _check_cuda(torch)
        except RuntimeError as exc:
            # Only this exit code permits a fresh container before any model work.
            print(f"CUDA preflight failed before model load: {exc}", file=sys.stderr, flush=True)
            return os.EX_TEMPFAIL
    if args.device == "cpu":
        torch.set_num_threads(1)
    bundle = (
        _synthetic()
        if args.synthetic
        else torch.load(args.features, map_location="cpu", weights_only=True)
    )
    if args.features:
        if not isinstance(bundle, dict) or not {
            "input_feature_dict",
            "dataset",
            "chains",
            "msa_mode",
        }.issubset(bundle):
            parser.error("Expected input_feature_dict, dataset, chains and msa_mode in --features")
        if bundle["dataset"] == "synthetic":
            parser.error("Use --synthetic for the smoke fixture")
        inputs["features_sha256"] = _sha256(args.features)
    model = _load_model(args.checkpoint, args.device, args.synthetic)
    cfg = model.configs
    settings.update(cycles=cfg.model.N_cycle, diffusion_steps=cfg.sample_diffusion.N_step)
    seam = forward_trunk(
        model,
        to_device(bundle["input_feature_dict"], torch.device(args.device)),
        dataset=bundle["dataset"],
        chains=bundle["chains"],
        msa_mode=bundle["msa_mode"],
        checkpoint_id=inputs["checkpoint_sha256"],
        seed=args.seed,
    )
    arm = {
        "dataset": bundle["dataset"],
        "msa_mode": bundle["msa_mode"],
        "model": MODEL,
        "synthetic": args.synthetic,
    }
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.iptm_diagnostic:
        if original["arm"] != arm or original["tokens"] != len(seam.s):
            parser.error("Diagnostic input does not match original arm")
        with progress.open("x") as journal:

            def save(item):
                print(json.dumps(item, allow_nan=False), file=journal, flush=True)
                print(args.features.stem, item["primary"]["b"], len(item["switches"]), flush=True)

            result = switches.diagnose(model, seam, original["scores"]["iptm"], save)
        report = dict(settings=settings, arm=arm, tokens=len(seam.s), diagnostic=result)
        output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        provenance.write(
            output, "protenix_iptm_diagnostic", inputs=inputs, params=settings, arm=arm
        )
        progress.unlink()
        return 0

    def record(name, row):
        with progress.open("a") as f:
            f.write(json.dumps({name: row}, allow_nan=False) + "\n")
        print(name, row["status"], row.get("reason", ""), flush=True)

    if adaptive:
        progress.write_text(json.dumps(dict(settings=settings, inputs=inputs, arm=arm)) + "\n")
    report = run_gate(
        model,
        seam,
        adaptive=adaptive,
        record=record if adaptive else None,
        frame_aware=args.frame_aware,
        iptm_only=args.iptm_only,
    )
    report.update(settings=settings, arm=arm, tokens=len(seam.s), atoms=seam.x_pred.shape[1])
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    provenance.write(output, "protenix_gate_a" + suffix, inputs=inputs, params=settings, arm=arm)
    if adaptive:
        progress.unlink()
    label = "Synthetic smoke" if args.synthetic else "Single case"
    print(f"{label} {report['status']}  {output}")
    if not adaptive:
        for name, row in report["scores"].items():
            print(name, row["status"], row.get("reason", ""))
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
