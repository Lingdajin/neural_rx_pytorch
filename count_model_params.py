#!/usr/bin/env python3
"""Count the parameter budget of :class:`NeuralPDSCHReceiver`.

Usage examples::

    python count_model_params.py
    python count_model_params.py --config config/default_2x2.json
    python count_model_params.py --breakdown --json out/params.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from torch import nn

from neural_rx_pytorch.config import get_preset_config_path, loads_json5
from neural_rx_pytorch.receivers import (
    MODEL_CLI_CHOICES,
    adapt_model_config,
    build_receiver,
    get_model_architecture,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "default_2x2.json"


def load_model_config(path: Path) -> dict[str, Any]:
    """从 JSON/JSON5 配置文件读取并返回 ``model`` 配置节。

    Args:
        path: 指向包含 ``model`` 字段的 JSON/JSON5 配置文件路径。

    Returns:
        解析后的 ``model`` 配置字典。

    Raises:
        KeyError: 配置文件缺少 ``model`` 字段时抛出。
        ValueError: 配置文件 JSON5 语法非法或根节点非对象时抛出。
    """
    data = loads_json5(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "model" not in data:
        raise KeyError(f"{path} does not contain a 'model' section.")
    return data["model"]


def count_parameters(module: nn.Module) -> tuple[int, int]:
    """Return ``(total, trainable)`` parameter counts."""
    total = sum(parameter.numel() for parameter in module.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )
    return total, trainable


def parameter_breakdown(model: nn.Module) -> dict[str, int]:
    """Count parameters of every direct child module (sorted, large first)."""
    entries = {
        name: sum(parameter.numel() for parameter in child.parameters())
        for name, child in model.named_children()
    }
    return dict(sorted(entries.items(), key=lambda item: item[1], reverse=True))


def human_readable(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.3f} M"
    if count >= 1_000:
        return f"{count / 1_000:.3f} K"
    return str(count)


def main() -> None:
    """解析命令行参数并统计目标接收机模型的参数量及子模块占比。"""
    parser = argparse.ArgumentParser(description="Count neural receiver parameters.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON file holding the 'model' section; defaults to the preset for --model.",
    )
    parser.add_argument(
        "--model",
        "--architecture",
        dest="model",
        default=None,
        choices=MODEL_CLI_CHOICES,
        help="Model architecture switch: bilstm/lstm (rb_axial_bilstm_v1) or "
        "cgnn/cnn (joint_dmrs_cgnn_v1).",
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Print a per-submodule parameter breakdown.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optionally dump the statistics to a JSON file.",
    )
    args = parser.parse_args()

    config_path = (
        args.config if args.config is not None else get_preset_config_path(args.model)
    )
    model_config = load_model_config(config_path)
    if args.model is not None:
        model_config = adapt_model_config(model_config, args.model)
    model = build_receiver(model_config)
    total, trainable = count_parameters(model)

    print(f"Model        : {type(model).__name__} ({get_model_architecture(model)})")
    print(f"Config       : {config_path}")
    print("Configuration:")
    for key, value in model_config.items():
        print(f"  {key:<20}: {value}")
    print(f"Total params : {total:,} ({human_readable(total)})")
    print(f"Trainable    : {trainable:,} ({human_readable(trainable)})")
    print(f"Frozen       : {total - trainable:,}")

    breakdown = parameter_breakdown(model)
    if args.breakdown:
        print("\nPer-submodule parameters:")
        width = max(len(name) for name in breakdown)
        for name, count in breakdown.items():
            share = 100.0 * count / total if total else 0.0
            print(
                f"  {name:<{width}}  {count:>12,}  {human_readable(count):>10}  "
                f"{share:5.1f}%"
            )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": type(model).__name__,
            "architecture": get_model_architecture(model),
            "config_path": str(config_path),
            "model_config": model_config,
            "total_parameters": total,
            "trainable_parameters": trainable,
            "breakdown": breakdown,
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote statistics to {args.json}")


if __name__ == "__main__":
    main()
