"""模型检查点读写与架构兼容性校验。

本模块支持保存和加载多种受支持的神经接收机架构（包括默认混合 RB-BiLSTM 架构
``rb_bilstm_hybrid_v1`` 与历史卷积接收机 ``joint_dmrs_cgnn_v1``），并在加载时
严格核对检查点与目标模型的架构一致性。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .receivers import (
    DEFAULT_ARCHITECTURE,
    LEGACY_CNN_ARCHITECTURE,
    SUPPORTED_ARCHITECTURES,
    get_model_architecture,
)

EXPECTED_ARCHITECTURE = DEFAULT_ARCHITECTURE


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    """以原子替换方式保存训练检查点，避免中途中断损坏旧文件。

    Args:
        state: 待持久化的检查点字典。
        path: 目标检查点文件路径。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_model_checkpoint(
    path: str | Path, model: nn.Module, device: torch.device
) -> dict[str, Any]:
    """加载检查点权重到指定接收机模型并校验架构一致性。

    Args:
        path: 检查点文件路径。
        model: 已按配置初始化的接收机模型。
        device: 映射权重的目标设备。

    Returns:
        反序列化后的完整检查点字典。

    Raises:
        ValueError: 检查点架构不受支持、与目标模型不匹配，或权重维度不一致时抛出。
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    architecture = checkpoint.get("architecture")
    expected_architecture = get_model_architecture(model)
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Checkpoint architecture is {architecture!r}; supported architectures are "
            f"{SUPPORTED_ARCHITECTURES}. Legacy LMMSE-assisted checkpoints cannot be "
            "loaded and must be retrained."
        )
    if architecture != expected_architecture:
        raise ValueError(
            f"Checkpoint architecture is {architecture!r}, but configured model uses "
            f"{expected_architecture!r}. Pass the config.json saved beside the checkpoint."
        )
    try:
        model.load_state_dict(checkpoint["model_state"])
    except RuntimeError as error:
        raise ValueError(
            "Checkpoint parameters do not match the configured receiver. "
            "Use the config.json saved beside the checkpoint."
        ) from error
    return checkpoint


__all__ = [
    "EXPECTED_ARCHITECTURE",
    "LEGACY_CNN_ARCHITECTURE",
    "SUPPORTED_ARCHITECTURES",
    "load_model_checkpoint",
    "save_checkpoint",
]
