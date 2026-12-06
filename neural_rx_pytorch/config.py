"""JSON 实验配置文件读写、预设模型配置选择与运行时配置解析工具。

供训练、验证、推理、星座导出与参数统计脚本读取或持久化模型、训练、数据集划分及
损失函数权重配置，并统一处理 ``--config``、``--model`` 与检查点内嵌配置之间的优先级。
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .receivers import (
    DEFAULT_ARCHITECTURE,
    LEGACY_CNN_ARCHITECTURE,
    MODEL_ALIASES,
    adapt_model_config,
    normalize_architecture,
)

REQUIRED_CONFIG_SECTIONS = frozenset({"model", "training", "split", "loss"})
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
PRESET_CONFIG_FILES: dict[str, Path] = {
    DEFAULT_ARCHITECTURE: CONFIG_DIR / "default_2x2.json",
    LEGACY_CNN_ARCHITECTURE: CONFIG_DIR / "joint_dmrs_cgnn_2x2.json",
}


def get_preset_config_path(model_name: str | None = None) -> Path:
    """返回指定模型架构对应的仓库内置预设配置文件路径。

    Args:
        model_name: 可选模型架构名称或短别名（如 ``bilstm``、``cgnn``）；为 ``None`` 时
            返回默认架构 ``rb_axial_bilstm_v1`` 对应的 ``config/default_2x2.json``。

    Returns:
        对应预设 JSON 配置文件的绝对路径。

    Raises:
        ValueError: 当 ``model_name`` 不受支持时抛出。
    """
    architecture = (
        DEFAULT_ARCHITECTURE
        if model_name is None
        else normalize_architecture(model_name)
    )
    return PRESET_CONFIG_FILES[architecture]


def _has_required_sections(config: Any) -> bool:
    """判断给定对象是否为包含全部必需顶层配置节的映射。"""
    return isinstance(config, Mapping) and REQUIRED_CONFIG_SECTIONS.issubset(config)


def load_config(path: str | Path) -> dict[str, Any]:
    """加载 JSON 配置文件并校验必需顶层配置节是否存在。

    Args:
        path: 配置文件路径，必须指向 UTF-8 编码的 JSON 文件。

    Returns:
        解析后的配置字典，至少包含 ``model``、``training``、``split`` 和 ``loss`` 四个键。

    Raises:
        ValueError: 当配置中缺少任一必需顶层节时抛出。
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    missing = REQUIRED_CONFIG_SECTIONS.difference(config)
    if missing:
        raise ValueError(f"Configuration is missing sections: {sorted(missing)}")
    return config


def resolve_runtime_config(
    config_path: str | Path | None = None,
    model_name: str | None = None,
    checkpoint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """综合命令行配置文件、模型选择开关与检查点元数据解析最终运行配置。

    解析规则按以下优先级执行：
    1. 显式传入 ``config_path``：加载该 JSON；若同时传入 ``model_name``，则通过
       ``adapt_model_config`` 将 ``model`` 节切换并适配至目标架构。
    2. 未传入 ``config_path`` 但提供 ``checkpoint``（如评估、推理或续训）：若同时
       传入 ``model_name``，先校验检查点架构与所选模型一致，随后优先沿用检查点内嵌
       ``config``（保留该次训练的实际超参数），否则退回对应架构的内置预设配置。
    3. 二者均未提供（常规新训练或参数统计）：根据 ``model_name`` 加载对应架构的内置
       预设配置文件（未指定 ``model_name`` 时使用默认 ``config/default_2x2.json``）。

    Args:
        config_path: 可选外部 JSON 配置文件路径。
        model_name: 可选命令行模型选择开关值（规范架构标识或短别名）。
        checkpoint: 可选已加载的检查点字典，用于自动读取内嵌配置与校验架构一致性。

    Returns:
        可直接用于实例化模型与运行流程的完整配置字典。

    Raises:
        ValueError: 当 ``model_name`` 非法、配置文件缺少必需节或 ``model_name`` 与
            检查点保存的架构冲突时抛出。
    """
    if config_path is not None:
        config = load_config(config_path)
        if model_name is not None:
            config["model"] = adapt_model_config(config["model"], model_name)
        return config

    if checkpoint is not None:
        raw_ckpt_arch = checkpoint.get("architecture")
        ckpt_arch = (
            normalize_architecture(str(raw_ckpt_arch))
            if raw_ckpt_arch is not None
            and str(raw_ckpt_arch).strip().lower() in MODEL_ALIASES
            else None
        )
        ckpt_config = checkpoint.get("config")
        if model_name is not None:
            requested_arch = normalize_architecture(model_name)
            # 评估或续训显式指定 --model 时，若与检查点实际架构不一致则立即拦截，防止误评。
            if ckpt_arch is not None and ckpt_arch != requested_arch:
                raise ValueError(
                    f"Requested model {model_name!r} ({requested_arch!r}) does not match "
                    f"checkpoint architecture {ckpt_arch!r}."
                )
            if _has_required_sections(ckpt_config):
                config = copy.deepcopy(dict(ckpt_config))
                config["model"] = adapt_model_config(config["model"], requested_arch)
                return config
            return load_config(get_preset_config_path(requested_arch))

        if _has_required_sections(ckpt_config):
            return copy.deepcopy(dict(ckpt_config))
        return load_config(get_preset_config_path(ckpt_arch))

    return load_config(get_preset_config_path(model_name))


def save_config(config: dict[str, Any], path: str | Path) -> None:
    """将配置字典以格式化 JSON 写入目标路径，并在需要时自动创建父目录。

    Args:
        config: 待保存的配置字典。
        path: 输出 JSON 文件路径。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)


