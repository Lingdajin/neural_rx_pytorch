"""Checkpoint IO."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import load_config
from .receivers import build_receiver

EXPECTED_ARCHITECTURE = "joint_dmrs_cgnn_v1"


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_model_checkpoint(
    path: str | Path, model: nn.Module, device: torch.device
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    restore_weights(checkpoint, model)
    return checkpoint


def restore_weights(checkpoint: dict[str, Any], model: nn.Module) -> None:
    architecture = checkpoint.get("architecture")
    if architecture != model.architecture:
        raise ValueError(
            f"Checkpoint architecture is {architecture!r}; expected "
            f"{model.architecture!r}. Use the configuration from the same run."
        )
    try:
        model.load_state_dict(checkpoint["model_state"])
    except RuntimeError as error:
        raise ValueError(
            "Checkpoint parameters do not match the configured joint receiver. "
            "Use the config.json saved beside the checkpoint."
        ) from error


def receiver_from_checkpoint(
    path: str | Path, device: torch.device, config_path: str | Path | None = None,
) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    # Keep optimizer state on CPU for evaluation. load_state_dict transfers
    # weights to the model's device, and the optimizer handles device on resume.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if config_path is not None:
        config = load_config(config_path)
    elif "config" in checkpoint:
        config = checkpoint["config"]
    else:
        config = load_config(Path(path).with_name("config.json"))
    model = build_receiver(config["model"]).to(device)
    restore_weights(checkpoint, model)
    return model, config, checkpoint

