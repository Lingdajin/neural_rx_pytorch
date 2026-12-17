#!/usr/bin/env python3
"""在已保存的验证集或测试集划分上评估神经接收机检查点。

按全局及 ``(mcs_index, qm, num_rbs, snr_db)`` 场景分组统计损失、编码比特 BER
（含 95% 零误码置信上界）和神经/传统均衡 EVM，并输出 ``metrics_by_scenario.csv``
与 ``summary.json`` 到目标输出目录。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from neural_rx_pytorch.checkpoint import apply_model_checkpoint, load_checkpoint_file
from neural_rx_pytorch.config import resolve_runtime_config
from neural_rx_pytorch.data import MatlabH5Dataset, ResourceGridBatchSampler, padded_collate
from neural_rx_pytorch.engine import MODEL_INPUTS, move_to_device
from neural_rx_pytorch.losses import ReceiverLoss
from neural_rx_pytorch.metrics import ReceiverMetricAccumulator
from neural_rx_pytorch.model import lmmse_equalize
from neural_rx_pytorch.receivers import (
    MODEL_CLI_CHOICES,
    build_receiver,
    get_model_architecture,
)
from neural_rx_pytorch.splits import load_splits


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    """解析验证与测试评估命令行参数。

    Returns:
        包含数据路径、检查点、划分文件、配置、模型选择开关、目标划分名、输出目录及
        加载器参数的命名空间。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config path; defaults to the config stored in --checkpoint "
        "or the preset config for --model",
    )
    parser.add_argument(
        "--model",
        "--architecture",
        dest="model",
        default=None,
        choices=MODEL_CLI_CHOICES,
        help="Model architecture switch/verification: bilstm/lstm (rb_axial_bilstm_v1) or "
        "cgnn/cnn (joint_dmrs_cgnn_v1)",
    )
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "validation"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=None,
        help="推理阶段截断迭代深度（1..max_iterations）；默认执行全部迭代轮次",
    )
    return parser.parse_args()


def main() -> None:
    """加载模型与指定划分样本并生成全局及分场景评估报告。

    Raises:
        RuntimeError: 请求使用 CUDA 但当前环境不可用时抛出。
        ValueError: 检查点架构/参数不匹配或 ``splits.npz`` 与当前数据集不一致时抛出。
    """
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu.")
    device = torch.device(args.device)
    checkpoint = load_checkpoint_file(args.checkpoint, device)
    config = resolve_runtime_config(
        args.config, model_name=args.model, checkpoint=checkpoint
    )
    dataset = MatlabH5Dataset(
        args.data, max_bits_per_symbol=int(config["model"]["max_bits_per_symbol"])
    )
    indices = load_splits(args.splits, dataset)[args.split]
    loader = DataLoader(
        dataset,
        batch_sampler=ResourceGridBatchSampler(
            dataset, indices, args.batch_size, shuffle=False
        ),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=padded_collate,
    )
    model = build_receiver(config["model"]).to(device)
    apply_model_checkpoint(checkpoint, model)
    max_iterations = int(getattr(model, "max_iterations", 1))
    used_iterations = (
        max_iterations if args.num_iterations is None else int(args.num_iterations)
    )
    if used_iterations < 1 or used_iterations > max_iterations:
        dataset.close()
        raise ValueError(
            f"--num-iterations must be in [1, {max_iterations}], got {used_iterations}."
        )
    criterion = ReceiverLoss(**config["loss"])

    overall = ReceiverMetricAccumulator()
    grouped: dict[tuple[int, int, int, float | None], ReceiverMetricAccumulator] = {}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            outputs = model(
                *(batch[name] for name in MODEL_INPUTS),
                num_iterations=used_iterations,
            )
            losses = criterion(outputs, batch)
            # 按批完成前向后逐样本拆包统计，从而按 (mcs_index, qm, num_rbs, snr_db) 精确分组。
            for sample in range(batch["rx_grid"].shape[0]):
                selection = slice(sample, sample + 1)
                sample_batch = {name: value[selection] for name, value in batch.items()}
                sample_output = {name: value[selection] for name, value in outputs.items()}
                # 优先使用数据集中记录的传统接收机均衡输出，缺失时按 channel_est 现算 LMMSE 基线。
                baseline = sample_batch.get("traditional_eq")
                if baseline is None and "channel_est" in sample_batch:
                    baseline = lmmse_equalize(
                        sample_batch["rx_grid"],
                        sample_batch["channel_est"],
                        sample_batch["noise_var"],
                        sample_batch["data_mask"].any(dim=-1),
                    )
                sample_losses = criterion(sample_output, sample_batch)
                snr_db = (
                    float(sample_batch["snr_db"][0]) if "snr_db" in sample_batch else None
                )
                key = (
                    int(sample_batch["mcs_index"][0]),
                    int(sample_batch["qm"][0]),
                    int(sample_batch["num_rbs"][0]),
                    snr_db,
                )
                grouped.setdefault(key, ReceiverMetricAccumulator()).update(
                    sample_losses, sample_output, sample_batch, baseline
                )
                overall.update(sample_losses, sample_output, sample_batch, baseline)

    rows = []
    for (mcs, qm, num_rbs, snr_db), accumulator in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3] or 0.0),
    ):
        row = {
            "mcs_index": mcs,
            "qm": qm,
            "num_rbs": num_rbs,
            "snr_db": "" if snr_db is None else snr_db,
            "samples": accumulator.count,
        }
        row.update(accumulator.compute())
        rows.append(row)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics_by_scenario.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "split": args.split,
        "architecture": get_model_architecture(model),
        "use_symbol_head": bool(getattr(model, "use_symbol_head", True)),
        "use_symbol_sth": bool(getattr(model, "use_symbol_sth", False)),
        "num_iterations": used_iterations,
        "max_iterations": max_iterations,
        "samples": len(indices),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "metrics": overall.compute(),
        "receiver_inputs": "rx_grid, dmrs_grid/mask, noise_var, masks, Qm/rate/RB; no channel_est or LMMSE",
        "evm_baseline": "traditional_eq from dataset, otherwise diagnostic LMMSE(channel_est, noise_var)",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    dataset.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
