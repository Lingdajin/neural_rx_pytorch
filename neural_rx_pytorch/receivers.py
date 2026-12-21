"""神经接收机架构解析、配置适配与工厂构建工具。

本模块统一管理仓库支持的所有 2x2 MIMO PDSCH 接收机架构（包括默认三轴 BiLSTM +
V5 精准局部混合卷积架构 ``rb_axial_bilstm_v1`` 与卷积图网络 ``joint_dmrs_cgnn_v1``），
提供短别名归一化、跨架构模型配置适配及动态实例化能力，供训练、验证、推理、星座导出与
参数统计脚本使用，同时保持对历史卷积与纯 BiLSTM 检查点的向后兼容。
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Mapping
from typing import Any

from torch import nn

from .lstm_receiver import AXIAL_RBLSTM_ARCHITECTURE, AxialRBLSTMReceiver
from .model import NeuralPDSCHReceiver

LEGACY_CNN_ARCHITECTURE = "joint_dmrs_cgnn_v1"
DEFAULT_ARCHITECTURE = AXIAL_RBLSTM_ARCHITECTURE
SUPPORTED_ARCHITECTURES = (
    AXIAL_RBLSTM_ARCHITECTURE,
    LEGACY_CNN_ARCHITECTURE,
)
MODEL_ALIASES: dict[str, str] = {
    AXIAL_RBLSTM_ARCHITECTURE: AXIAL_RBLSTM_ARCHITECTURE,
    "bilstm": AXIAL_RBLSTM_ARCHITECTURE,
    "lstm": AXIAL_RBLSTM_ARCHITECTURE,
    LEGACY_CNN_ARCHITECTURE: LEGACY_CNN_ARCHITECTURE,
    "cgnn": LEGACY_CNN_ARCHITECTURE,
    "cnn": LEGACY_CNN_ARCHITECTURE,
}
MODEL_CLI_CHOICES = (
    AXIAL_RBLSTM_ARCHITECTURE,
    LEGACY_CNN_ARCHITECTURE,
    "bilstm",
    "lstm",
    "cgnn",
    "cnn",
)
_RECEIVER_CLASSES: dict[str, type[nn.Module]] = {
    AXIAL_RBLSTM_ARCHITECTURE: AxialRBLSTMReceiver,
    LEGACY_CNN_ARCHITECTURE: NeuralPDSCHReceiver,
}
_DEFAULT_MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    AXIAL_RBLSTM_ARCHITECTURE: {
        "architecture": AXIAL_RBLSTM_ARCHITECTURE,
        "num_rx_antennas": 2,
        "num_layers": 2,
        "max_bits_per_symbol": 10,
        "hidden_channels": 64,
        "condition_channels": 16,
        "pilot_channels": 32,
        "pilot_rb_subcarrier_dim": 8,
        "pilot_rb_lstm_hidden": 64,
        "pilot_time_lstm_hidden": 32,
        "num_blocks": 3,
        "time_lstm_hidden": 64,
        "rb_subcarrier_dim": 16,
        "rb_lstm_hidden": 96,
        "rb_lstm_layers": 1,
        "layer_lstm_hidden": 64,
        "layer_lstm_layers": 1,
        "max_num_rbs": 275,
        "supported_qm": [2, 4, 6, 8, 10],
        "use_num_rbs_condition": False,
        "gradient_checkpointing": False,
        "validate_masks": False,
        "deep_supervision": True,
        "use_local_conv": True,
        "use_symbol_head": True,
        "use_symbol_sth": True,
        "symbol_sth_residual_weight": 0.5,
        "symbol_sth_init_sigma2": None,
        "symbol_sth_snr_adaptive": True,
        "symbol_sth_max_sigma2_ratio": 1.0,
        "symbol_sth_noise_scale": 2.0,
    },
    LEGACY_CNN_ARCHITECTURE: {
        "architecture": LEGACY_CNN_ARCHITECTURE,
        "num_rx_antennas": 2,
        "num_layers": 2,
        "max_bits_per_symbol": 10,
        "hidden_channels": 64,
        "condition_channels": 16,
        "pilot_channels": 32,
        "num_iterations": 6,
        "max_num_rbs": 275,
        "supported_qm": [2, 4, 6, 8, 10],
        "deep_supervision": True,
        "use_symbol_sth": True,
        "symbol_sth_residual_weight": 0.5,
        "symbol_sth_init_sigma2": None,
        "symbol_sth_snr_adaptive": True,
        "symbol_sth_max_sigma2_ratio": 1.0,
        "symbol_sth_noise_scale": 2.0,
    },
}


def normalize_architecture(architecture: str) -> str:
    """将命令行或配置中的模型名称/别名归一化为规范架构标识。

    支持规范标识（``rb_axial_bilstm_v1``、``joint_dmrs_cgnn_v1``）及大小写不敏感的
    常用短别名（``bilstm``/``lstm``、``cgnn``/``cnn``）。

    Args:
        architecture: 原始模型架构名称或短别名字符串。

    Returns:
        受支持的规范架构名称字符串。

    Raises:
        ValueError: 当输入不在受支持架构或别名映射内时抛出。
    """
    normalized = str(architecture).strip().lower()
    if normalized not in MODEL_ALIASES:
        raise ValueError(
            f"Unsupported model architecture {architecture!r}. "
            f"Expected one of {SUPPORTED_ARCHITECTURES} or aliases {sorted(MODEL_ALIASES)}."
        )
    return MODEL_ALIASES[normalized]


def resolve_architecture(model_config: Mapping[str, Any]) -> str:
    """从模型配置字典解析并校验规范架构名称。

    若配置字典中未显式提供 ``architecture`` 字段，则默认视为历史卷积接收机
    ``joint_dmrs_cgnn_v1``，以保证旧版 ``config.json`` 无需修改即可兼容加载。

    Args:
        model_config: 配置文件中的 ``model`` 字段映射。

    Returns:
        受支持的规范架构名称字符串。

    Raises:
        ValueError: ``architecture`` 不在受支持架构集合或别名内时抛出。
    """
    raw_architecture = model_config.get("architecture", LEGACY_CNN_ARCHITECTURE)
    return normalize_architecture(str(raw_architecture))


def get_supported_model_keys(architecture: str) -> frozenset[str]:
    """返回指定接收机架构构造方法接受的参数名集合。

    Args:
        architecture: 模型架构标识或别名。

    Returns:
        对应模型类 ``__init__`` 可接受的关键字参数名只读集合（不含 ``self``）。
    """
    canonical = normalize_architecture(architecture)
    cls = _RECEIVER_CLASSES[canonical]
    signature = inspect.signature(cls.__init__)
    return frozenset(name for name in signature.parameters if name != "self")


def default_model_config(architecture: str) -> dict[str, Any]:
    """返回指定接收机架构的默认 ``model`` 配置字典深拷贝。

    Args:
        architecture: 模型架构标识或别名。

    Returns:
        包含规范 ``architecture`` 字段与该架构默认超参数的独立字典。
    """
    canonical = normalize_architecture(architecture)
    return copy.deepcopy(_DEFAULT_MODEL_CONFIGS[canonical])


def adapt_model_config(
    model_config: Mapping[str, Any], target_architecture: str
) -> dict[str, Any]:
    """将已有 ``model`` 配置字典切换并适配至目标接收机架构。

    若原配置已指向目标架构，则保留其全部自定义字段并规范化 ``architecture``；
    若跨架构切换（例如从 ``rb_axial_bilstm_v1`` 切至 ``joint_dmrs_cgnn_v1``），
    则以目标架构默认配置为基础，继承原配置中受目标架构支持的公共超参数
    （如 ``max_bits_per_symbol``、``supported_qm``、``hidden_channels`` 等），
    并剔除不兼容的旧架构专属字段。

    Args:
        model_config: 原始配置文件中的 ``model`` 字段映射。
        target_architecture: 目标模型架构标识或别名。

    Returns:
        可直接传入 ``build_receiver`` 的适配后 ``model`` 配置字典。
    """
    target = normalize_architecture(target_architecture)
    current = resolve_architecture(model_config)
    if current == target:
        adapted = copy.deepcopy(dict(model_config))
        adapted["architecture"] = target
        return adapted

    # 跨架构切换时保留公共字段并补齐目标架构默认超参，避免旧架构专有键引发参数错误。
    adapted = default_model_config(target)
    valid_keys = get_supported_model_keys(target)
    for key, value in model_config.items():
        if key in valid_keys:
            adapted[key] = copy.deepcopy(value)
    adapted["architecture"] = target
    return adapted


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
        对应的接收机模型实例（``AxialRBLSTMReceiver`` 或 ``NeuralPDSCHReceiver``）。

    Raises:
        ValueError: 配置中指定的架构不受支持或超参数非法时抛出。
    """
    architecture = resolve_architecture(model_config)
    params = {key: value for key, value in model_config.items() if key != "architecture"}
    if architecture == AXIAL_RBLSTM_ARCHITECTURE:
        return AxialRBLSTMReceiver.from_config(params)
    return NeuralPDSCHReceiver.from_config(params)
