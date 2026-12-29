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


def gate_settings(adaptive, device, seed, synthetic):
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
    if adaptive:
        settings.update(protenix_adaptive.protocol())
    else:
        settings.update(quadrature="Gauss-Legendre", steps=list(STEPS))
    return settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true", help="Eight-token numerical smoke test")
    mode.add_argument("--features", type=Path, help="Prepared, unbatched input bundle (.pt)")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adaptive", action="store_true", help="Use the prospective adaptive rule")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    settings = gate_settings(args.adaptive, args.device, args.seed, args.synthetic)
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        print("Require matching forward scores and expected FP32 gradients.")
        if args.adaptive:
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
    output = args.output or Path("results") / f"protenix_{label}{suffix}.json"
    progress = Path(str(output) + ".partial.jsonl")
    if {output.resolve(), provenance.sidecar_path(output).resolve(), progress.resolve()} & {
        p.resolve() for p in (args.checkpoint, args.features) if p
    }:
        parser.error("Output must be distinct from input files")

    inputs = {"checkpoint_sha256": _sha256(args.checkpoint)}
    if inputs["checkpoint_sha256"] != CHECKPOINT_SHA256:
        parser.error(f"Expected {MODEL} checkpoint with SHA256 {CHECKPOINT_SHA256}")
    os.environ["LAYERNORM_TYPE"] = "torch"
    try:
        import torch
        from protenix.utils.torch_utils import to_device
    except ImportError as exc:
        parser.error(f"{exc}. Use the isolated Protenix image or scripts/check_protenix_head.sh")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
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

    def record(name, row):
        with progress.open("a") as f:
            f.write(json.dumps({name: row}, allow_nan=False) + "\n")
        print(name, row["status"], row.get("reason", ""), flush=True)

    if args.adaptive:
        progress.write_text(json.dumps(dict(settings=settings, inputs=inputs, arm=arm)) + "\n")
    report = run_gate(model, seam, adaptive=args.adaptive, record=record if args.adaptive else None)
    report.update(settings=settings, arm=arm, tokens=len(seam.s), atoms=seam.x_pred.shape[1])
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    provenance.write(output, "protenix_gate_a" + suffix, inputs=inputs, params=settings, arm=arm)
    if args.adaptive:
        progress.unlink()
    label = "Synthetic smoke" if args.synthetic else "Single case"
    print(f"{label} {report['status']}  {output}")
    if not args.adaptive:
        for name, row in report["scores"].items():
            print(name, row["status"], row.get("reason", ""))
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
