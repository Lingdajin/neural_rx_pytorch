"""神经接收机架构解析与工厂构建工具。

本模块统一管理仓库支持的所有 2x2 MIMO PDSCH 接收机架构，供训练、验证、推理、
星座导出及参数统计脚本按配置动态实例化对应模型，同时保持对历史卷积接收机配置与
检查点的向后兼容。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from .lstm_receiver import HYBRID_RBLSTM_ARCHITECTURE, HybridRBLSTMReceiver
from .model import NeuralPDSCHReceiver

LEGACY_CNN_ARCHITECTURE = "joint_dmrs_cgnn_v1"
DEFAULT_ARCHITECTURE = HYBRID_RBLSTM_ARCHITECTURE
SUPPORTED_ARCHITECTURES = (
    HYBRID_RBLSTM_ARCHITECTURE,
    LEGACY_CNN_ARCHITECTURE,
)


def resolve_architecture(model_config: Mapping[str, Any]) -> str:
    """从模型配置字典解析并校验架构名称。

    若配置字典中未显式提供 ``architecture`` 字段，则默认视为历史卷积接收机
    ``joint_dmrs_cgnn_v1``，以保证旧版 ``config.json`` 无需修改即可加载。

    Args:
        model_config: 配置文件中的 ``model`` 字段映射。

    Returns:
        受支持的规范架构名称字符串。

    Raises:
        ValueError: ``architecture`` 不在受支持架构集合内时抛出。
    """
    architecture = str(model_config.get("architecture", LEGACY_CNN_ARCHITECTURE))
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported model architecture {architecture!r}. "
            f"Expected one of {SUPPORTED_ARCHITECTURES}."
        )
    return architecture


def get_model_architecture(model: nn.Module) -> str:
    """读取已实例化接收机模型的规范架构标识。

    Args:
        model: 已构建的 PyTorch 接收机模型实例。

    Returns:
        模型对应的架构标识字符串。
    """
    return str(getattr(model, "architecture", LEGACY_CNN_ARCHITECTURE))


def build_receiver(model_config: Mapping[str, Any]) -> nn.Module:
    """按模型配置实例化对应的神经接收机。

    Args:
        model_config: 配置文件中的 ``model`` 字段映射。

    Returns:
        对应的接收机模型实例（``HybridRBLSTMReceiver`` 或 ``NeuralPDSCHReceiver``）。

    Raises:
        ValueError: 配置中指定的架构不受支持或超参数非法时抛出。
    """
    architecture = resolve_architecture(model_config)
    params = {key: value for key, value in model_config.items() if key != "architecture"}
    if architecture == HYBRID_RBLSTM_ARCHITECTURE:
        return HybridRBLSTMReceiver.from_config(params)
    return NeuralPDSCHReceiver.from_config(params)
