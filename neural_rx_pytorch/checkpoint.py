"""模型检查点原子写入与架构兼容性加载工具。

提供 ``save_checkpoint`` 与 ``load_model_checkpoint``，用于在训练保存和评估/推理
恢复权重时确保文件写入完整，并拦截架构或参数结构不匹配的历史检查点。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

EXPECTED_ARCHITECTURE = "joint_dmrs_cgnn_v1"


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    """将训练或模型状态字典原子性地保存到磁盘。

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


def load_model_checkpoint(
    path: str | Path, model: nn.Module, device: torch.device
) -> dict[str, Any]:
    """加载检查点并校验其架构标识及参数形状是否与当前模型一致。

    Args:
        path: 检查点文件路径。
        model: 已按对应配置实例化完成的接收机模型。
        device: 张量反序列化目标设备，用于通过 ``map_location`` 映射到指定设备。

    Returns:
        反序列化后的完整检查点字典，便于调用方继续读取 ``epoch``、``config`` 等元数据。

    Raises:
        ValueError: 当检查点缺少或使用不兼容的 ``architecture`` 标识，或者权重键与
            形状无法匹配 ``model`` 时抛出。
    """
    # 检查点包含 Python 元数据列表与配置字典，因此使用 weights_only=False 读取完整字典。
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    architecture = checkpoint.get("architecture")
    if architecture != EXPECTED_ARCHITECTURE:
        raise ValueError(
            f"Checkpoint architecture is {architecture!r}; expected "
            f"{EXPECTED_ARCHITECTURE!r}. Legacy LMMSE-assisted checkpoints cannot be "
            "loaded into the joint DMRS receiver and must be retrained."
        )
    try:
        model.load_state_dict(checkpoint["model_state"])
    except RuntimeError as error:
        raise ValueError(
            "Checkpoint parameters do not match the configured joint receiver. "
            "Use the config.json saved beside the checkpoint."
        ) from error
    return checkpoint

