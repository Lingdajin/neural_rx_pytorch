#!/usr/bin/env python3
"""Run a trained receiver on a MATLAB-compatible HDF5 input file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from torch.utils.data import DataLoader

from neural_rx_pytorch.checkpoint import apply_model_checkpoint, load_checkpoint_file
from neural_rx_pytorch.config import resolve_runtime_config
from neural_rx_pytorch.data import MatlabH5Dataset, padded_collate
from neural_rx_pytorch.engine import MODEL_INPUTS, move_to_device
from neural_rx_pytorch.receivers import MODEL_CLI_CHOICES, build_receiver


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    """解析推理脚本的命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Inference HDF5 file")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="MAT v5 result file")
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
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=None,
        help="Truncated inference iteration depth (1..max_iterations); defaults to all iterations",
    )
    return parser.parse_args()


def as_complex(value: torch.Tensor) -> np.ndarray:
    value = value.detach().cpu().numpy()
    return value[..., 0] + 1j * value[..., 1]


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu.")
    device = torch.device(args.device)
    checkpoint = load_checkpoint_file(args.checkpoint, device)
    config = resolve_runtime_config(
        args.config, model_name=args.model, checkpoint=checkpoint
    )
    dataset = MatlabH5Dataset(
        args.input,
        max_bits_per_symbol=int(config["model"]["max_bits_per_symbol"]),
        require_targets=False,
    )
    # MATLAB calls normally contain one RB/MCS shape. Padded output is still
    # accompanied by data_mask for callers that place several samples in a file.
    loader = DataLoader(dataset, batch_size=len(dataset), collate_fn=padded_collate)
    batch = move_to_device(next(iter(loader)), device)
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
    model.eval()
    with torch.no_grad():
        outputs = model(
            *(batch[name] for name in MODEL_INPUTS),
            num_iterations=used_iterations,
        )
    result = {
        "refined_channel": as_complex(outputs["refined_channel"]),
        "bit_llr_positive_one": outputs["bit_logits"].cpu().numpy(),
        "data_mask": batch["data_mask"].cpu().numpy(),
        "dmrs_mask": batch["dmrs_mask"].cpu().numpy(),
        "mcs_index": batch["mcs_index"].cpu().numpy(),
        "qm": batch["qm"].cpu().numpy(),
        "num_rbs": batch["num_rbs"].cpu().numpy(),
        "num_iterations": np.asarray([used_iterations], dtype=np.int32),
        "use_symbol_head": np.asarray(
            [int("equalized_symbols" in outputs)], dtype=np.int32
        ),
    }
    # 仅在启用均衡符号输出头时导出均衡星座与符号对数方差字段。
    if "equalized_symbols" in outputs:
        result["equalized_symbols"] = as_complex(outputs["equalized_symbols"])
    if "log_symbol_var" in outputs:
        result["log_symbol_variance"] = outputs["log_symbol_var"].cpu().numpy()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    savemat(output, result, do_compression=True)
    dataset.close()
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

