from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from av1seq.model import ByteFormerConfig, ByteSequencePredictor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cpu":
        return torch.device("cpu")

    if device_name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS device requested but not available")
        return torch.device("mps")

    raise ValueError(f"unsupported device: {device_name}")


def save_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[ByteSequencePredictor, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config_dict = checkpoint["model_config"]
    config = ByteFormerConfig.from_dict(config_dict)

    model = ByteSequencePredictor(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, checkpoint
