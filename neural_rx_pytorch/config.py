"""JSON 实验配置文件读写与基础结构校验工具。

供训练、验证与推理入口脚本读取或持久化模型、训练、数据集划分及损失函数权重配置。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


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
    required = {"model", "training", "split", "loss"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Configuration is missing sections: {sorted(missing)}")
    return config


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

