from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .model import HRMTranslationModel


def load_model_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[HRMTranslationModel, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_config" not in checkpoint or "model" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_config/model")
    cfg = ModelConfig(**checkpoint["model_config"])
    with torch.device(device):
        model = HRMTranslationModel(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, checkpoint
