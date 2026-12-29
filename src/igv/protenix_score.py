"""Frozen Protenix v1.1.0 inference and FP32 confidence replay.

Pass a dedicated, loaded FP32 model and one unbatched feature dictionary on
the model device. The caller owns featurization and checkpoint identity.
The module imports neither torch nor Protenix at import time.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from igv import provenance

if TYPE_CHECKING:
    from torch import Tensor

SCORES = ("iptm", "gpde", "complex_pde", "pae_interface", "plddt_interface")
_FEATURES = (
    "asym_id",
    "has_frame",
    "distogram_rep_atom_mask",
    "atom_to_token_idx",
    "atom_to_tokatom_idx",
)


class Seam(NamedTuple):
    s_inputs: Tensor
    s: Tensor
    z: Tensor
    x_pred: Tensor
    meta: dict


def _native_scores(prediction, sample_index, seam):
    """Read the original inference outputs before replay, retaining only five scalars."""
    import torch

    summary = prediction["summary_confidence"][sample_index]
    data = prediction["full_data"][sample_index]
    pde = data["token_pair_pde"]
    chain = data["token_asym_id"]
    reps = data["atom_coordinate"][seam.meta["distogram_rep_atom_mask"].bool()]
    interface = (chain[:, None] != chain[None, :]) & (torch.cdist(reps, reps) < 8)
    off_diag = ~torch.eye(len(chain), dtype=torch.bool, device=pde.device)
    scores = {
        "iptm": (
            float(summary["iptm"])
            if data["token_has_frame"].any() and chain.unique().numel() > 1
            else None
        ),
        "gpde": float(summary["gpde"]),
        "complex_pde": float(pde[off_diag].mean()) if len(chain) > 1 else None,
        "pae_interface": None,
        "plddt_interface": None,
    }
    if interface.any():
        atoms = interface.any(-1)[data["atom_to_token_idx"].long()]
        scores["pae_interface"] = float(data["token_pair_pae"][interface].mean())
        scores["plddt_interface"] = float(data["atom_plddt"][atoms].mean() * 100)
    return scores


def _digest(value):
    """Hash nested feature/config dictionaries including tensor shape, dtype and bytes."""
    import torch

    def encode(obj):
        if isinstance(obj, torch.Tensor):
            raw = obj.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
            return [str(obj.dtype), list(obj.shape), hashlib.sha256(raw).hexdigest()]
        raise TypeError(f"Unsupported cache input {type(obj).__name__}")

    payload = json.dumps(value, default=encode, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@contextmanager
def _seeded(seed, device):
    """Scope the RNGs used by upstream recycling, sampling and diffusion."""
    import numpy as np
    import torch

    py_state, np_state = random.getstate(), np.random.get_state()
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def forward_trunk(
    model,
    input_feature_dict,
    *,
    dataset: str,
    chains: dict[str, str],
    msa_mode: str,
    checkpoint_id: str,
    seed: int = 0,
    sample_index: int = 0,
    cache_dir: Path | None = None,
) -> Seam:
    """Capture the exact inputs of one native confidence call, including diffusion coordinates.

    chains preserves the input chain order. checkpoint_id must identify the
    actual weights (e.g. a file digest). The supplied model stays frozen
    and configured for native Torch triangle kernels, matching replay.
    """
    import torch
    import torch.utils.checkpoint  # upstream accesses this via torch.utils

    if not all((dataset, chains, msa_mode, checkpoint_id)) or sample_index < 0:
        raise ValueError("Specify dataset, ordered chains, MSA mode, checkpoint and valid sample")
    if model.N_model_seed != 1:
        raise ValueError("Use one model seed per capture")
    if torch.is_inference_mode_enabled():
        raise ValueError("Capture outside inference_mode so replay can use autograd")
    model.eval().requires_grad_(False)
    model.configs.triangle_attention = "torch"
    model.configs.triangle_multiplicative = "torch"
    device = input_feature_dict["asym_id"].device
    if cache_dir is not None:
        identity = {
            "schema": 2,
            "source_target": "Protenix v1.1.0",
            "model": type(model).__module__ + "." + type(model).__qualname__,
            "checkpoint": checkpoint_id,
            "dataset": dataset,
            "chains": _digest(list(chains.items())),
            "msa_mode": msa_mode,
            "features": _digest(input_feature_dict),
            "config": _digest(model.configs.to_dict()),
            "seed": seed,
            "sample": sample_index,
            "torch": str(torch.__version__),
            "device": str(device),
            "tf32": torch.backends.cuda.matmul.allow_tf32,
        }
        key = _digest(identity)
        path = Path(cache_dir) / f"{key}.pt"
        if path.exists() and provenance.sidecar_path(path).exists():
            provenance.assert_provenance(path, cache_key=key)
            cached = torch.load(path, weights_only=True, map_location=device)
            if cached["key"] != key:
                raise ValueError("Protenix cache key mismatch")
            return Seam(*cached["seam"])

    captured = []

    def capture(module, args, kwargs):
        coords = kwargs["x_pred_coords"]
        if sample_index >= coords.shape[0]:
            raise IndexError("Requested diffusion sample is unavailable")
        meta = {k: kwargs["input_feature_dict"][k].detach().clone() for k in _FEATURES}
        meta["chunk_size"] = kwargs.get("chunk_size")
        captured.append(
            Seam(
                kwargs["s_inputs"].detach().float(),
                kwargs["s_trunk"].detach().float(),
                kwargs["z_trunk"].detach().float(),
                coords[sample_index : sample_index + 1].detach().float().clone(),
                meta,
            )
        )

    handle = model.confidence_head.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with _seeded(seed, device), torch.no_grad(), torch.autocast(device.type, enabled=False):
            # Upstream deletes MSA and template keys after recycling.
            prediction, *_ = model(
                input_feature_dict=dict(input_feature_dict),
                label_full_dict=None,
                label_dict=None,
                mode="inference",
                disable_inplace=True,
                mc_dropout_apply_rate=0.0,
            )
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"Expected one confidence call, saw {len(captured)}")
    seam = captured[0]
    if isinstance(prediction, dict) and "summary_confidence" in prediction:
        seam.meta["native"] = _native_scores(prediction, sample_index, seam)
    if cache_dir is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            try:
                torch.save({"key": key, "seam": tuple(seam)}, tmp)
                tmp.flush()
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        provenance.write(path, stage="protenix_trunk", inputs=identity, arm={"cache_key": key})
    return seam


def _iptm_rows(pae, meta, centers):
    """Per-alignment scores before the ipTM maximum, with invalid rows excluded."""
    chain = meta["asym_id"]
    cross = chain[:, None] != chain[None, :]
    valid = meta["has_frame"].bool() & cross.any(dim=-1)
    if not valid.any():
        raise ValueError("ipTM needs at least two chains and one valid frame")
    d0 = 1.24 * (max(len(chain), 19) - 15) ** (1 / 3) - 1.8
    tm = (pae.softmax(-1) * (1 / (1 + (centers / d0) ** 2))).sum(-1)
    rows = (tm * cross).sum(-1) / (cross.sum(-1) + 1e-8)
    return rows[valid]


def _contacts(model, z):
    import torch

    # Native distogram bins span [2.3125, 21.6875]. Sum centers below 8 Å.
    bins = 2.3125 + (torch.arange(64, device=z.device) + 0.5) * (21.6875 - 2.3125) / 64
    return model.distogram_head(z).softmax(-1)[..., bins < 8].sum(-1)


def _reduce_score(model, z, coords, meta, outputs, name):
    """Use v1 default bins. Errors are in Å, pLDDT in points, ipTM in [0, 1]."""
    import torch

    plddt, pae, pde, _ = outputs
    chain = meta["asym_id"]
    cross = chain[:, None] != chain[None, :]
    centers = torch.arange(64, device=z.device, dtype=torch.float32) * 0.5 + 0.25
    if name == "iptm":
        return _iptm_rows(pae[0].to(z.device), meta, centers).max(dim=-1).values

    if name in ("gpde", "complex_pde"):
        errors = pde[0].to(z.device).softmax(-1) @ centers
        if name == "complex_pde":
            if len(chain) < 2:
                raise ValueError("complex_pde requires at least two tokens")
            return errors[~torch.eye(len(chain), device=z.device, dtype=torch.bool)].mean()
        contacts = _contacts(model, z)
        mass = contacts.sum()
        if not mass.isfinite() or mass <= 0:
            raise ValueError("gPDE has no finite contact mass")
        return (errors * contacts).sum() / mass

    # Both orientations, including atoms on either side of an interface.
    reps = coords[0, meta["distogram_rep_atom_mask"].bool()]
    interface = cross & (torch.cdist(reps, reps) < 8.0)
    if not interface.any():
        raise ValueError("No inter-chain representative atoms within 8 Å")
    if name == "pae_interface":
        return (pae[0].to(z.device).softmax(-1) @ centers)[interface].mean()
    atoms = interface.any(dim=-1)[meta["atom_to_token_idx"].long()]
    points = torch.arange(50, device=z.device, dtype=torch.float32) * 2 + 1
    return (plddt[0].softmax(-1) @ points)[atoms].mean()


def confidence_from_seam(model, s_inputs, s, z, x_pred, meta, score_name: str):
    """Replay one scalar from a Seam, optionally replacing its s and z leaves.

    Call confidence_from_seam(model, *seam, "iptm"). Use seam._replace(s=s, z=z)
    for interpolated FP32 leaves. Geometry and the earlier input embedding stay fixed.
    """
    import torch
    import torch.utils.checkpoint

    if score_name not in SCORES:
        raise ValueError(f"Unknown score {score_name!r}, expected one of {SCORES}")
    with torch.autocast(device_type=z.device.type, enabled=False):
        outputs = _confidence_outputs(model, s_inputs, s, z, x_pred, meta)
        return _reduce_score(model, z, x_pred.detach().float(), meta, outputs, score_name)


def _confidence_outputs(model, s_inputs, s, z, x_pred, meta):
    """Run one frozen, differentiable head pass shared by the path diagnostics."""
    import torch
    import torch.utils.checkpoint

    if s.dtype != torch.float32 or z.dtype != torch.float32:
        raise TypeError("Supply FP32 s and z for gradient replay")
    n = meta["asym_id"].numel()
    if s.shape != (n, 384) or z.shape != (n, n, 128) or s_inputs.shape != (n, 449):
        raise ValueError("Expected unbatched Protenix v1 single and pair representations")
    if x_pred.shape != (1, meta["atom_to_token_idx"].numel(), 3):
        raise ValueError("Expected one coordinate sample [1, A, 3]")

    head = model.confidence_head
    if head.training or model.distogram_head.training:
        raise ValueError("Replay requires an evaluation-mode model")
    coords = x_pred.detach().float()
    previous = head.stop_gradient
    try:
        head.stop_gradient = False
        with torch.autocast(device_type=z.device.type, enabled=False):
            return head(
                input_feature_dict={k: meta[k] for k in _FEATURES},
                s_inputs=s_inputs.detach().float(),
                s_trunk=s,
                z_trunk=z,
                x_pred_coords=coords,
                pair_mask=None,
                inplace_safe=False,
                triangle_multiplicative="torch",
                triangle_attention="torch",
                chunk_size=meta.get("chunk_size"),
            )
    finally:
        head.stop_gradient = previous
