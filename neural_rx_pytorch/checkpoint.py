"""模型检查点原子写入与多架构兼容性校验工具。

提供 ``save_checkpoint`` 与 ``load_model_checkpoint``，支持保存和加载受支持的
神经接收机架构（包括默认路线 B 双轴纯 BiLSTM 架构 ``rb_axial_bilstm_v1`` 与
历史卷积接收机 ``joint_dmrs_cgnn_v1``），在写入时确保文件完整，并在加载时严格
校验检查点架构及参数结构是否与目标模型一致。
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
    """以原子替换方式将训练或模型状态字典保存到磁盘，避免中断写入损坏旧文件。

    Args:
        state: 待序列化的检查点字典，通常包含 ``architecture``、``model_state``、
            优化器状态及训练历史等字段。
        path: 目标检查点路径，父目录不存在时会自动创建。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 先写入同目录临时文件再原子替换，避免中断保存时损坏已有 best.pt / last.pt。
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint_file(path: str | Path, device: torch.device) -> dict[str, Any]:
    """从磁盘反序列化完整检查点字典。

    Args:
        path: 检查点文件路径。
        device: 张量反序列化目标设备，用于通过 ``map_location`` 映射到指定设备。

    Returns:
        反序列化后的完整检查点字典。
    """
    # 检查点包含 Python 元数据列表与配置字典，因此使用 weights_only=False 读取完整字典。
    return torch.load(path, map_location=device, weights_only=False)


def apply_model_checkpoint(
    checkpoint: dict[str, Any], model: nn.Module
) -> dict[str, Any]:
    """将已加载的检查点字典校验并恢复到目标接收机模型。

    Args:
        checkpoint: 由 ``load_checkpoint_file`` 读取的检查点字典。
        model: 已按对应配置实例化完成的接收机模型。

    Returns:
        传入的完整检查点字典，便于调用方继续读取 ``epoch``、``config`` 等元数据。

    Raises:
        ValueError: 当检查点架构不受支持、与目标模型架构不一致，或权重键与形状
            无法匹配 ``model`` 时抛出。
    """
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
            f"{expected_architecture!r}. Pass the matching --model or the config.json saved beside the checkpoint."
        )
    try:
        model.load_state_dict(checkpoint["model_state"])
    except RuntimeError as error:
        raise ValueError(
            "Checkpoint parameters do not match the configured receiver. "
            "Use the config.json saved beside the checkpoint."
        ) from error
    return checkpoint


def load_model_checkpoint(
    path: str | Path, model: nn.Module, device: torch.device
) -> dict[str, Any]:
    """加载检查点权重到接收机模型，并校验架构标识及参数形状是否与目标模型一致。

    Args:
        path: 检查点文件路径。
        model: 已按对应配置实例化完成的接收机模型。
        device: 张量反序列化目标设备，用于通过 ``map_location`` 映射到指定设备。

    Returns:
        反序列化后的完整检查点字典，便于调用方继续读取 ``epoch``、``config`` 等元数据。

    Raises:
        ValueError: 当检查点架构不受支持、与目标模型架构不一致，或权重键与形状
            无法匹配 ``model`` 时抛出。
    """
    checkpoint = load_checkpoint_file(path, device)
    return apply_model_checkpoint(checkpoint, model)


__all__ = [
    "EXPECTED_ARCHITECTURE",
    "LEGACY_CNN_ARCHITECTURE",
    "SUPPORTED_ARCHITECTURES",
    "apply_model_checkpoint",
    "load_checkpoint_file",
    "load_model_checkpoint",
    "save_checkpoint",
]
