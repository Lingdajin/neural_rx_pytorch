#!/usr/bin/env python3
"""Export neural/traditional/reference constellation points and EVM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from torch.utils.data import DataLoader, Subset

from neural_rx_pytorch.checkpoint import apply_model_checkpoint, load_checkpoint_file
from neural_rx_pytorch.config import resolve_runtime_config
from neural_rx_pytorch.data import MatlabH5Dataset, padded_collate
from neural_rx_pytorch.engine import MODEL_INPUTS, move_to_device
from neural_rx_pytorch.model import lmmse_equalize
from neural_rx_pytorch.receivers import (
    MODEL_CLI_CHOICES,
    build_receiver,
    get_model_architecture,
)
from neural_rx_pytorch.splits import load_splits


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    """解析星座点导出脚本的命令行参数。"""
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
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output", default=str(ROOT / "results" / "constellation.mat"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=None,
        help="Truncated inference iteration depth (1..max_iterations); defaults to all iterations",
    )
    return parser.parse_args()


def to_complex(value: torch.Tensor) -> np.ndarray:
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
        args.data, max_bits_per_symbol=int(config["model"]["max_bits_per_symbol"])
    )
    indices = load_splits(args.splits, dataset)[args.split][: args.max_samples]
    loader = DataLoader(
        Subset(dataset, indices.tolist()), batch_size=1, shuffle=False, collate_fn=padded_collate
    )
    model = build_receiver(config["model"]).to(device)
    apply_model_checkpoint(checkpoint, model)
    if not bool(getattr(model, "use_symbol_head", True)):
        dataset.close()
        raise ValueError(
            "Cannot export neural constellation points because this checkpoint was built with "
            "use_symbol_head=False (equalized_symbols output head is disabled)."
        )
    max_iterations = int(getattr(model, "max_iterations", 1))
    used_iterations = (
        max_iterations if args.num_iterations is None else int(args.num_iterations)
    )
    if used_iterations < 1 or used_iterations > max_iterations:
        dataset.close()
        raise ValueError(
            f"--num-iterations must be in [1, {max_iterations}], got {used_iterations}."
        )
    fields: dict[str, list[np.ndarray]] = {
        "reference": [], "neural": [], "traditional": [], "mcs_index": [],
        "num_rbs": [], "layer": [], "sample_index": [],
    }
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            outputs = model(
                *(batch[name] for name in MODEL_INPUTS),
                num_iterations=used_iterations,
            )
            traditional = batch.get("traditional_eq")
            if traditional is None:
                if "channel_est" not in batch:
                    raise ValueError(
                        "Constellation comparison needs traditional_eq or channel_est."
                    )
                traditional = lmmse_equalize(
                    batch["rx_grid"],
                    batch["channel_est"],
                    batch["noise_var"],
                    batch["data_mask"].any(dim=-1),
                )
            mask = batch["data_mask"][0].cpu().numpy()
            reference = to_complex(batch["tx_symbols"])[0]
            neural = to_complex(outputs["equalized_symbols"])[0]
            traditional_np = to_complex(traditional)[0]
            for layer in range(2):
                selected = mask[..., layer]
                count = int(selected.sum())
                fields["reference"].append(reference[..., layer][selected])
                fields["neural"].append(neural[..., layer][selected])
                fields["traditional"].append(traditional_np[..., layer][selected])
                fields["mcs_index"].append(np.full(count, int(batch["mcs_index"][0]), np.int32))
                fields["num_rbs"].append(np.full(count, int(batch["num_rbs"][0]), np.int32))
                fields["layer"].append(np.full(count, layer + 1, np.int32))
                fields["sample_index"].append(
                    np.full(count, int(batch["sample_index"][0]), np.int64)
                )
    exported = {name: np.concatenate(values) for name, values in fields.items()}
    ref_power = np.sum(np.abs(exported["reference"]) ** 2)
    exported["neural_evm_percent"] = np.asarray(
        [100 * np.sqrt(np.sum(np.abs(exported["neural"] - exported["reference"]) ** 2) / ref_power)]
    )
    exported["traditional_evm_percent"] = np.asarray(
        [100 * np.sqrt(np.sum(np.abs(exported["traditional"] - exported["reference"]) ** 2) / ref_power)]
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    savemat(output, exported, do_compression=True)
    np.savez_compressed(output.with_suffix(".npz"), **exported)
    dataset.close()
    print(json.dumps({
        "output": str(output), "points": len(exported["reference"]),
        "architecture": get_model_architecture(model),
        "num_iterations": used_iterations,
        "neural_evm_percent": float(exported["neural_evm_percent"][0]),
        "traditional_evm_percent": float(exported["traditional_evm_percent"][0]),
    }, indent=2))


if __name__ == "__main__":
    main()
