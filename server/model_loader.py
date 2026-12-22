"""
PulseCam model loader.

Public ID: PulseCam-HR-v1
Weights:   weights/PulseCam-HR-v1.weights.h5 (project-local)

Runtime still uses the open-rppg FacePhys network class to load the .h5
(see NOTICE.md). Other open-rppg preset IDs remain available as fallback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import rppg

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ID = "PulseCam-HR-v1"
DEFAULT_WEIGHTS = ROOT / "weights" / "PulseCam-HR-v1.weights.h5"

# Aliases that should load the project-local PulseCam-HR checkpoint
PULSECAM_ALIASES = {
    "PulseCam-HR-v1",
    "pulsecam-hr-v1",
    "PulseCam-HR",
    "pulsecam-hr",
}


def resolve_weights_path(model_name: str) -> Path | None:
    """Return local .h5 path for PulseCam-HR IDs, else None (use open-rppg preset)."""
    name = (model_name or "").strip()
    if name in PULSECAM_ALIASES:
        return DEFAULT_WEIGHTS
    p = Path(name)
    if p.suffix == ".h5":
        return p if p.is_file() else ROOT / "weights" / p.name
    if name.endswith(".weights.h5"):
        cand = ROOT / "weights" / Path(name).name
        return cand
    return None


def create_model(model_name: str = DEFAULT_ID) -> rppg.Model:
    """
    Build an open-rppg Model instance.
    PulseCam-HR-v1 → load project weights via FacePhys architecture.
    Anything else → rppg.Model(preset_id) as usual.
    """
    weights = resolve_weights_path(model_name)
    if weights is not None:
        if not weights.is_file():
            raise FileNotFoundError(
                f"PulseCam weights not found: {weights}. "
                f"Place PulseCam-HR-v1.weights.h5 under {ROOT / 'weights'}"
            )
        return _load_facephys_weights(weights)

    # Legacy / other open-rppg presets (e.g. PhysMamba.pure)
    return rppg.Model(model_name)


def _load_facephys_weights(weights_path: Path) -> rppg.Model:
    """Construct Model shell with FacePhys step fn + given h5 weights."""
    import jax
    from rppg.models import load_FacePhys

    net, state = load_FacePhys(str(weights_path))

    @jax.jit
    def call(x, state, dt=1 / 30):
        y, state = net.step(x[None] / 255.0, state, dt=dt)
        return {"bvp": y[0]}, state

    # Warm-up (same as open-rppg loaders)
    zeros = np.zeros((1, 36, 36, 3), dtype="uint8")
    _, state = call(zeros, state)
    _, state = call(zeros, state)
    meta = {"fps": 30.0, "input": (1, 36, 36, 3)}

    model = rppg.Model.__new__(rppg.Model)
    model._Model__load(call, state, meta)
    with model:
        pass
    return model


def display_model_name(model_name: str) -> str:
    """Name shown in HUD / API (always PulseCam-HR-v1 for our aliases)."""
    if resolve_weights_path(model_name) is not None:
        return DEFAULT_ID
    return model_name
