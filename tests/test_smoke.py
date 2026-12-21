"""Small end-to-end tests that do not depend on MATLAB or RF data."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from neural_rx_pytorch.config import get_preset_config_path, load_config, loads_json5
from neural_rx_pytorch.data import (
    MatlabH5Dataset,
    ResourceGridBatchSampler,
    padded_collate,
)
from neural_rx_pytorch.engine import (
    calibrate_max_rbs_per_batch,
    run_epoch,
    verify_amp_fp32_consistency,
)
from neural_rx_pytorch.losses import ReceiverLoss
from neural_rx_pytorch.lstm_receiver import (
    AXIAL_RBLSTM_ARCHITECTURE,
    AxialRBLSTMReceiver,
    FrequencyRBBiLSTM,
    LayerAxisBiLSTM,
    LocalConvHead,
    LocalConvPilotInProj,
    MaskedDepthwiseSeparableConv2d,
    PointwiseHead,
)
from neural_rx_pytorch.metrics import masked_ber
from neural_rx_pytorch.model import NeuralPDSCHReceiver
from neural_rx_pytorch.receivers import (
    LEGACY_CNN_ARCHITECTURE,
    adapt_model_config,
    build_receiver,
    get_model_architecture,
    normalize_architecture,
)
from neural_rx_pytorch.splits import load_splits, make_stratified_splits, save_splits
from neural_rx_pytorch.sth import (
    ResidualSoftThresholding,
    STHSymbolHead,
    default_sth_max_sigma2,
    default_sth_sigma2,
    qam_pam_levels,
)


def create_dataset(
    path: Path, axis_order: str = "python", include_channel_est: bool = True
) -> None:
    rng = np.random.default_rng(7)
    count, symbols, subcarriers = 12, 4, 24
    rx = rng.normal(size=(count, symbols, subcarriers, 2, 2)).astype(np.float32)
    channel = np.zeros((count, symbols, subcarriers, 2, 2, 2), np.float32)
    channel[..., 0, 0, 0] = 1.0
    channel[..., 1, 1, 0] = 1.0
    tx = rng.choice((-1.0, 1.0), size=(count, symbols, subcarriers, 2, 2)).astype(np.float32)
    tx /= np.sqrt(2.0)
    bits = rng.integers(0, 2, size=(count, symbols, subcarriers, 2, 4)).astype(np.float32)
    mask = np.ones((count, symbols, subcarriers, 2), np.uint8)
    dmrs = np.zeros((count, symbols, subcarriers, 2, 2), np.float32)
    dmrs_mask = np.zeros((count, symbols, subcarriers, 2), np.uint8)
    dmrs_mask[:, 1, 0::2, 0] = 1
    dmrs_mask[:, 1, 1::2, 1] = 1
    dmrs[..., 0][dmrs_mask.astype(bool)] = 1.0
    mask[dmrs_mask.astype(bool)] = 0
    num_rbs = np.tile(np.asarray([1, 2], np.int64), count // 2)
    for index, rbs in enumerate(num_rbs):
        mask[index, :, 12 * rbs :] = 0
    qm = np.tile(np.asarray([2, 4], np.int64), count // 2)

    def stored(value: np.ndarray) -> np.ndarray:
        if axis_order == "matlab":
            return value.transpose(tuple(reversed(range(value.ndim))))
        return value

    with h5py.File(path, "w") as handle:
        handle.attrs["axis_order"] = axis_order
        handle.create_dataset("rx_grid", data=stored(rx))
        handle.create_dataset("dmrs_grid", data=stored(dmrs))
        handle.create_dataset("dmrs_mask", data=stored(dmrs_mask))
        if include_channel_est:
            handle.create_dataset("channel_est", data=stored(channel))
        handle.create_dataset("ideal_channel", data=stored(channel))
        handle.create_dataset("data_mask", data=stored(mask))
        handle.create_dataset("tx_symbols", data=stored(tx))
        handle.create_dataset("coded_bits", data=stored(bits))
        handle.create_dataset("mcs_index", data=stored(qm))
        handle.create_dataset("qm", data=stored(qm))
        handle.create_dataset("code_rate", data=stored(np.full(count, 0.5, np.float32)))
        handle.create_dataset("num_rbs", data=stored(num_rbs))
        handle.create_dataset("noise_var", data=stored(np.full(count, 0.1, np.float32)))
        handle.create_dataset(
            "snr_db",
            data=stored(np.tile(np.asarray([0.0, 5.0], np.float32), count // 2)),
        )


class ReceiverSmokeTest(unittest.TestCase):
    def test_ber_counter_does_not_overflow_float16(self) -> None:
        bit_count = 100_000
        bits = torch.zeros((1, 1, bit_count, 1, 1), dtype=torch.float32)
        logits = torch.ones_like(bits, dtype=torch.float16)
        mask = torch.ones((1, 1, bit_count, 1), dtype=torch.bool)
        qm = torch.ones(1, dtype=torch.long)
        self.assertEqual(float(masked_ber(logits, bits, mask, qm)), 1.0)

    def test_data_model_loss_and_splits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_path = root / "synthetic.h5"
            split_path = root / "splits.npz"
            create_dataset(data_path)
            dataset = MatlabH5Dataset(data_path, max_bits_per_symbol=4)
            try:
                loader = DataLoader(dataset, batch_size=4, collate_fn=padded_collate)
                batch = next(iter(loader))
                self.assertEqual(batch["rx_grid"].shape, (4, 4, 24, 2, 2))
                model = NeuralPDSCHReceiver(
                    max_bits_per_symbol=4,
                    hidden_channels=8,
                    condition_channels=4,
                    num_iterations=2,
                    max_num_rbs=2,
                    supported_qm=[2, 4],
                )
                outputs = model(
                    batch["rx_grid"], batch["dmrs_grid"], batch["dmrs_mask"],
                    batch["noise_var"], batch["data_mask"], batch["qm"],
                    batch["code_rate"], batch["num_rbs"],
                )
                self.assertEqual(outputs["bit_logits"].shape, (4, 4, 24, 2, 4))
                self.assertEqual(outputs["equalized_symbols"].shape, (4, 4, 24, 2, 2))
                loss = ReceiverLoss()(outputs, batch)["loss"]
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
                no_teacher_batch = {
                    name: value for name, value in batch.items() if name != "ideal_channel"
                }
                no_teacher_losses = ReceiverLoss()(outputs, no_teacher_batch)
                self.assertTrue(torch.isfinite(no_teacher_losses["loss"]))
                self.assertEqual(float(no_teacher_losses["channel_loss"]), 0.0)

                splits = make_stratified_splits(dataset, 0.5, 0.25, 0.25, seed=42)
                self.assertEqual(sum(len(value) for value in splits.values()), len(dataset))
                for split_indices in splits.values():
                    self.assertEqual(
                        set(dataset.metadata["snr_db"][split_indices]), {0.0, 5.0}
                    )
                save_splits(splits, dataset, split_path)
                restored = load_splits(split_path, dataset)
                for name in splits:
                    np.testing.assert_array_equal(splits[name], restored[name])
            finally:
                dataset.close()

    def test_matlab_storage_axis_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python_path = root / "python.h5"
            matlab_path = root / "matlab.h5"
            create_dataset(python_path, "python")
            create_dataset(matlab_path, "matlab")
            python_data = MatlabH5Dataset(python_path, max_bits_per_symbol=4)
            matlab_data = MatlabH5Dataset(matlab_path, max_bits_per_symbol=4)
            try:
                for index in (0, 1, len(python_data) - 1):
                    left = python_data[index]
                    right = matlab_data[index]
                    for name in (
                        "rx_grid", "dmrs_grid", "dmrs_mask", "channel_est", "ideal_channel",
                        "data_mask", "tx_symbols", "coded_bits",
                    ):
                        torch.testing.assert_close(left[name], right[name])
            finally:
                python_data.close()
                matlab_data.close()

    def test_train_validate_export_and_infer_entrypoints(self) -> None:
        import export_constellation
        import infer
        import train
        import validate

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_path = root / "synthetic.h5"
            inference_data_path = root / "synthetic_inference.h5"
            config_path = root / "config.json"
            run_dir = root / "run"
            create_dataset(data_path)
            create_dataset(inference_data_path, include_channel_est=False)
            config = {
                "model": {
                    "num_rx_antennas": 2,
                    "num_layers": 2,
                    "max_bits_per_symbol": 4,
                    "hidden_channels": 8,
                    "condition_channels": 4,
                    "pilot_channels": 4,
                    "num_iterations": 1,
                    "max_num_rbs": 2,
                    "supported_qm": [2, 4],
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 4,
                    "num_workers": 0,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                    "gradient_clip_norm": 1.0,
                    "early_stop_patience": 2,
                    "amp": False,
                    "seed": 42,
                },
                "split": {"train": 0.5, "validation": 0.25, "test": 0.25},
                "loss": {
                    "bit_weight": 1.0, "symbol_weight": 0.2,
                    "channel_weight": 0.05, "pilot_weight": 0.05,
                },
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            train_args = [
                "train.py", "--data", str(data_path), "--config", str(config_path),
                "--output-dir", str(run_dir), "--device", "cpu",
                "--max-rbs-per-batch", "4", "--max-batch-size", "4",
                "--prefetch-factor", "2",
            ]
            with patch.object(sys, "argv", train_args):
                train.main()
            self.assertTrue((run_dir / "best.pt").is_file())
            self.assertTrue((run_dir / "loss.png").is_file())
            self.assertTrue((run_dir / "split_report.json").is_file())

            validation_dir = root / "validation"
            validation_args = [
                "validate.py", "--data", str(data_path), "--checkpoint",
                str(run_dir / "best.pt"), "--splits", str(run_dir / "splits.npz"),
                "--config", str(run_dir / "config.json"), "--output-dir",
                str(validation_dir), "--device", "cpu", "--num-workers", "0",
            ]
            with patch.object(sys, "argv", validation_args):
                validate.main()
            self.assertTrue((validation_dir / "summary.json").is_file())
            self.assertTrue((validation_dir / "metrics_by_scenario.csv").is_file())

            constellation_path = root / "constellation.mat"
            export_args = [
                "export_constellation.py", "--data", str(data_path), "--checkpoint",
                str(run_dir / "best.pt"), "--splits", str(run_dir / "splits.npz"),
                "--config", str(run_dir / "config.json"), "--output",
                str(constellation_path), "--device", "cpu", "--max-samples", "2",
            ]
            with patch.object(sys, "argv", export_args):
                export_constellation.main()
            self.assertTrue(constellation_path.is_file())

            inference_path = root / "inference.mat"
            infer_args = [
                "infer.py", "--input", str(inference_data_path), "--checkpoint",
                str(run_dir / "best.pt"), "--config", str(run_dir / "config.json"),
                "--output", str(inference_path), "--device", "cpu",
            ]
            with patch.object(sys, "argv", infer_args):
                infer.main()
            self.assertTrue(inference_path.is_file())

    def test_axial_rblstm_mixed_lengths_modulation_and_padding(self) -> None:
        """验证路线 B 纯 BiLSTM 在变 RB/变符号/全调制下的无卷积约束、零补零污染与梯度隔离。"""
        torch.manual_seed(123)
        model = build_receiver(
            {
                "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                "max_bits_per_symbol": 10,
                "hidden_channels": 16,
                "condition_channels": 8,
                "pilot_channels": 8,
                "pilot_rb_subcarrier_dim": 4,
                "pilot_rb_lstm_hidden": 8,
                "pilot_time_lstm_hidden": 4,
                "num_blocks": 2,
                "time_lstm_hidden": 8,
                "rb_subcarrier_dim": 4,
                "rb_lstm_hidden": 16,
                "rb_lstm_layers": 1,
                "max_num_rbs": 275,
                "supported_qm": [2, 4, 6, 8, 10],
                "use_num_rbs_condition": False,
                "gradient_checkpointing": False,
            }
        )
        self.assertIsInstance(model, AxialRBLSTMReceiver)
        # 确认路线 B 包含稀疏导频传播与按调制路由的 state_inits/symbol_heads/bit_heads，且无任何 Conv2d。
        self.assertTrue(hasattr(model, "pilot_encoder"))
        self.assertTrue(hasattr(model, "state_inits"))
        self.assertTrue(hasattr(model, "symbol_heads"))
        self.assertTrue(hasattr(model, "bit_heads"))
        self.assertFalse(hasattr(model, "state_init"))
        self.assertFalse(hasattr(model, "symbol_head"))
        self.assertFalse(hasattr(model, "input_encoder"))
        self.assertFalse(
            any(isinstance(module, torch.nn.Conv2d) for module in model.modules())
        )
        self.assertTrue(
            all(isinstance(block.layer_bilstm, LayerAxisBiLSTM) for block in model.blocks)
        )
        model.eval()

        # 构造 5 个样本，同时覆盖全部 5 种调制阶数与不同 (符号数, RB数) 组合。
        specs = [(4, 1, 2), (6, 2, 4), (4, 3, 6), (6, 2, 8), (6, 4, 10)]
        max_s = max(s for s, _, _ in specs)
        max_rbs = max(r for _, r, _ in specs)
        max_k = max_rbs * 12
        batch_size = len(specs)

        rx = torch.zeros(batch_size, max_s, max_k, 2, 2)
        dmrs = torch.zeros(batch_size, max_s, max_k, 2, 2)
        dmrs_mask = torch.zeros(batch_size, max_s, max_k, 2, dtype=torch.bool)
        data_mask = torch.zeros(batch_size, max_s, max_k, 2, dtype=torch.bool)
        tx = torch.zeros(batch_size, max_s, max_k, 2, 2)
        ideal_h = torch.zeros(batch_size, max_s, max_k, 2, 2, 2)
        coded_bits = torch.zeros(batch_size, max_s, max_k, 2, 10)
        qm = torch.tensor([q for _, _, q in specs], dtype=torch.long)
        code_rate = torch.full((batch_size,), 0.5)
        num_rbs = torch.tensor([r for _, r, _ in specs], dtype=torch.long)
        noise_var = torch.full((batch_size,), 0.1)

        for idx, (sym, rbs, order) in enumerate(specs):
            k_len = rbs * 12
            rx[idx, :sym, :k_len] = torch.randn(sym, k_len, 2, 2)
            dmrs_mask[idx, 1, 0:k_len:2, 0] = True
            dmrs_mask[idx, 1, 1:k_len:2, 1] = True
            dmrs[idx, :sym, :k_len, :, 0][dmrs_mask[idx, :sym, :k_len]] = 1.0
            data_mask[idx, :sym, :k_len] = ~dmrs_mask[idx, :sym, :k_len]
            tx[idx, :sym, :k_len] = torch.randn(sym, k_len, 2, 2)
            ideal_h[idx, :sym, :k_len, 0, 0, 0] = 1.0
            ideal_h[idx, :sym, :k_len, 1, 1, 0] = 1.0
            coded_bits[idx, :sym, :k_len, :, :order] = torch.randint(
                0, 2, (sym, k_len, 2, order), dtype=torch.float32
            )

        with torch.no_grad():
            padded_out = model(
                rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
            )
            s0, r0, _ = specs[0]
            k0 = r0 * 12
            single_out = model(
                rx[0:1, :s0, :k0],
                dmrs[0:1, :s0, :k0],
                dmrs_mask[0:1, :s0, :k0],
                noise_var[0:1],
                data_mask[0:1, :s0, :k0],
                qm[0:1],
                code_rate[0:1],
                num_rbs[0:1],
            )

        for key in ("equalized_symbols", "bit_logits", "log_symbol_var", "refined_channel"):
            torch.testing.assert_close(
                padded_out[key][0:1, :s0, :k0],
                single_out[key],
                atol=1e-5,
                rtol=1e-5,
            )
            self.assertEqual(float(padded_out[key][0, :, k0:].abs().max()), 0.0)
            self.assertEqual(float(padded_out[key][0, s0:, :].abs().max()), 0.0)

        model.train()
        model.gradient_checkpointing = True
        rx_grad = rx.clone()
        rx_grad[0, :, k0:] = 1e4
        rx_grad[0, s0:, :] = -1e4
        rx_grad.requires_grad_(True)
        outputs = model(
            rx_grad, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
        )
        batch = {
            "rx_grid": rx_grad,
            "dmrs_grid": dmrs,
            "dmrs_mask": dmrs_mask,
            "data_mask": data_mask,
            "tx_symbols": tx,
            "coded_bits": coded_bits,
            "ideal_channel": ideal_h,
            "qm": qm,
            "code_rate": code_rate,
            "num_rbs": num_rbs,
            "noise_var": noise_var,
        }
        losses = ReceiverLoss()(outputs, batch)
        self.assertTrue(torch.isfinite(losses["loss"]))
        self.assertGreater(float(losses["channel_loss"].detach()), 0.0)
        losses["loss"].backward()
        self.assertEqual(float(rx_grad.grad[0, :, k0:].abs().max()), 0.0)
        self.assertEqual(float(rx_grad.grad[0, s0:, :].abs().max()), 0.0)
        self.assertTrue(
            all(
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            )
        )

    def test_axial_rblstm_train_resume_validate_export_infer(self) -> None:
        """验证路线 B 在 train(--resume)/validate/export/infer 全链路上的端到端运行。"""
        import export_constellation
        import infer
        import train
        import validate

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_path = root / "synthetic.h5"
            inference_data_path = root / "synthetic_inference.h5"
            config_path = root / "config.json"
            run_dir = root / "run"
            create_dataset(data_path)
            create_dataset(inference_data_path, include_channel_est=False)
            config = {
                "model": {
                    "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                    "num_rx_antennas": 2,
                    "num_layers": 2,
                    "max_bits_per_symbol": 4,
                    "hidden_channels": 8,
                    "condition_channels": 4,
                    "pilot_channels": 4,
                    "pilot_rb_subcarrier_dim": 2,
                    "pilot_rb_lstm_hidden": 4,
                    "pilot_time_lstm_hidden": 4,
                    "num_blocks": 1,
                    "time_lstm_hidden": 4,
                    "rb_subcarrier_dim": 4,
                    "rb_lstm_hidden": 8,
                    "rb_lstm_layers": 1,
                    "max_num_rbs": 275,
                    "supported_qm": [2, 4],
                    "use_num_rbs_condition": False,
                    "gradient_checkpointing": False,
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 4,
                    "num_workers": 0,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                    "gradient_clip_norm": 1.0,
                    "early_stop_patience": 2,
                    "amp": False,
                    "seed": 42,
                },
                "split": {"train": 0.5, "validation": 0.25, "test": 0.25},
                "loss": {
                    "bit_weight": 1.0, "symbol_weight": 0.2,
                    "channel_weight": 0.05, "pilot_weight": 0.05,
                },
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            train_args = [
                "train.py", "--data", str(data_path), "--config", str(config_path),
                "--output-dir", str(run_dir), "--device", "cpu",
                "--max-rbs-per-batch", "4", "--max-batch-size", "4",
                "--prefetch-factor", "2",
            ]
            with patch.object(sys, "argv", train_args):
                train.main()
            self.assertTrue((run_dir / "best.pt").is_file())

            resume_args = [
                "train.py", "--data", str(data_path), "--config", str(run_dir / "config.json"),
                "--output-dir", str(run_dir), "--resume", str(run_dir / "last.pt"),
                "--epochs", "2", "--device", "cpu",
            ]
            with patch.object(sys, "argv", resume_args):
                train.main()

            validation_dir = root / "validation"
            validation_args = [
                "validate.py", "--data", str(data_path), "--checkpoint",
                str(run_dir / "best.pt"), "--splits", str(run_dir / "splits.npz"),
                "--config", str(run_dir / "config.json"), "--output-dir",
                str(validation_dir), "--device", "cpu", "--num-workers", "0",
            ]
            with patch.object(sys, "argv", validation_args):
                validate.main()
            summary = json.loads((validation_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["architecture"], AXIAL_RBLSTM_ARCHITECTURE)

            constellation_path = root / "constellation.mat"
            export_args = [
                "export_constellation.py", "--data", str(data_path), "--checkpoint",
                str(run_dir / "best.pt"), "--splits", str(run_dir / "splits.npz"),
                "--config", str(run_dir / "config.json"), "--output",
                str(constellation_path), "--device", "cpu", "--max-samples", "2",
            ]
            with patch.object(sys, "argv", export_args):
                export_constellation.main()
            self.assertTrue(constellation_path.is_file())

            inference_path = root / "inference.mat"
            infer_args = [
                "infer.py", "--input", str(inference_data_path), "--checkpoint",
                str(run_dir / "best.pt"), "--config", str(run_dir / "config.json"),
                "--output", str(inference_path), "--device", "cpu",
            ]
            with patch.object(sys, "argv", infer_args):
                infer.main()
            self.assertTrue(inference_path.is_file())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable for AMP test")
    def test_axial_rblstm_cuda_amp_forward_backward(self) -> None:
        """验证路线 B 在 CUDA FP16 AMP 混合精度下的前向与反向传播数值稳定性。"""
        device = torch.device("cuda")
        model = build_receiver(
            {
                "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                "max_bits_per_symbol": 10,
                "hidden_channels": 16,
                "condition_channels": 8,
                "pilot_channels": 8,
                "pilot_rb_subcarrier_dim": 4,
                "pilot_rb_lstm_hidden": 8,
                "pilot_time_lstm_hidden": 4,
                "num_blocks": 2,
                "time_lstm_hidden": 8,
                "rb_subcarrier_dim": 4,
                "rb_lstm_hidden": 16,
                "rb_lstm_layers": 1,
                "max_num_rbs": 275,
                "supported_qm": [2, 4, 6, 8, 10],
                "use_num_rbs_condition": False,
                "gradient_checkpointing": True,
            }
        ).to(device)
        batch_size, symbols, rbs = 2, 14, 10
        subcarriers = rbs * 12
        rx = torch.randn(batch_size, symbols, subcarriers, 2, 2, device=device)
        dmrs = torch.zeros(batch_size, symbols, subcarriers, 2, 2, device=device)
        dmrs_mask = torch.zeros(batch_size, symbols, subcarriers, 2, dtype=torch.bool, device=device)
        dmrs_mask[:, [2, 11], 0::2, 0] = True
        dmrs_mask[:, [2, 11], 1::2, 1] = True
        dmrs[..., 0][dmrs_mask] = 1.0
        data_mask = ~dmrs_mask
        tx = torch.randn(batch_size, symbols, subcarriers, 2, 2, device=device)
        bits = torch.randint(0, 2, (batch_size, symbols, subcarriers, 2, 10), device=device).float()
        ideal_h = torch.randn(batch_size, symbols, subcarriers, 2, 2, 2, device=device)
        qm = torch.tensor([4, 10], dtype=torch.long, device=device)
        code_rate = torch.full((batch_size,), 0.6, device=device)
        num_rbs = torch.tensor([6, 10], dtype=torch.long, device=device)
        noise_var = torch.full((batch_size,), 0.05, device=device)
        batch = {
            "rx_grid": rx,
            "dmrs_grid": dmrs,
            "dmrs_mask": dmrs_mask,
            "data_mask": data_mask,
            "tx_symbols": tx,
            "coded_bits": bits,
            "ideal_channel": ideal_h,
            "qm": qm,
            "code_rate": code_rate,
            "num_rbs": num_rbs,
            "noise_var": noise_var,
        }
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = model(rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs)
            loss = ReceiverLoss()(outputs, batch)["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        unrouted_params: set[int] = set()
        for group_name in ("state_inits", "symbol_heads", "bit_heads"):
            module_dict = getattr(model, group_name)
            for routed_key in ("4", "10"):
                self.assertTrue(
                    all(
                        param.grad is not None and torch.isfinite(param.grad).all()
                        for param in module_dict[routed_key].parameters()
                    )
                )
            for skipped_key in ("2", "6", "8"):
                for param in module_dict[skipped_key].parameters():
                    unrouted_params.add(id(param))
                    self.assertIsNone(param.grad)
        self.assertTrue(
            all(
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
                if id(parameter) not in unrouted_params
            )
        )

    def test_axial_rblstm_modulation_routing_sparse_activation_and_separate_training(self) -> None:
        """验证路线 B 的 state_inits、symbol_heads 与 bit_heads 稀疏路由、单独激活及分开训练隔离性。"""
        torch.manual_seed(456)
        supported_qm = (2, 4, 6, 8, 10)
        model = AxialRBLSTMReceiver(
            max_bits_per_symbol=10,
            hidden_channels=8,
            condition_channels=4,
            pilot_channels=4,
            pilot_rb_subcarrier_dim=2,
            pilot_rb_lstm_hidden=4,
            pilot_time_lstm_hidden=4,
            num_blocks=1,
            time_lstm_hidden=4,
            rb_subcarrier_dim=2,
            rb_lstm_hidden=8,
            rb_lstm_layers=1,
            max_num_rbs=2,
            supported_qm=supported_qm,
        )

        def make_batch(qm_list: list[int]) -> dict[str, torch.Tensor]:
            """构造指定调制阶数列表的最小合法前向批张量。"""
            batch_size = len(qm_list)
            symbols, subcarriers = 4, 12
            rx_grid = torch.randn(batch_size, symbols, subcarriers, 2, 2)
            dmrs_mask = torch.zeros(batch_size, symbols, subcarriers, 2, dtype=torch.bool)
            dmrs_mask[:, 1, 0::2, 0] = True
            dmrs_mask[:, 1, 1::2, 1] = True
            dmrs_grid = torch.zeros(batch_size, symbols, subcarriers, 2, 2)
            dmrs_grid[..., 0][dmrs_mask] = 1.0
            data_mask = ~dmrs_mask
            return {
                "rx_grid": rx_grid,
                "dmrs_grid": dmrs_grid,
                "dmrs_mask": dmrs_mask,
                "noise_var": torch.full((batch_size,), 0.1),
                "data_mask": data_mask,
                "qm": torch.tensor(qm_list, dtype=torch.long),
                "code_rate": torch.full((batch_size,), 0.5),
                "num_rbs": torch.full((batch_size,), 1, dtype=torch.long),
            }

        def run_with_hooks(
            batch: dict[str, torch.Tensor]
        ) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, int]]]:
            """记录本次前向中各调制分支的实际调用次数与前向输出。"""
            counts: dict[str, dict[str, int]] = {
                "state_inits": {str(order): 0 for order in supported_qm},
                "symbol_heads": {str(order): 0 for order in supported_qm},
                "bit_heads": {str(order): 0 for order in supported_qm},
            }
            handles = []
            for group_name in ("state_inits", "symbol_heads", "bit_heads"):
                module_dict = getattr(model, group_name)
                for key, submodule in module_dict.items():
                    handles.append(
                        submodule.register_forward_hook(
                            lambda _mod, _inp, _out, g=group_name, k=key: counts[g].__setitem__(
                                k, counts[g][k] + 1
                            )
                        )
                    )
            try:
                outputs = model(
                    batch["rx_grid"],
                    batch["dmrs_grid"],
                    batch["dmrs_mask"],
                    batch["noise_var"],
                    batch["data_mask"],
                    batch["qm"],
                    batch["code_rate"],
                    batch["num_rbs"],
                )
            finally:
                for handle in handles:
                    handle.remove()
            return outputs, counts

        # 1. 推理阶段单调制批次：只激活对应调制分支，其余分支调用次数必须为 0。
        model.eval()
        single_batch = make_batch([4, 4])
        with torch.no_grad():
            _, single_counts = run_with_hooks(single_batch)
        for group_name in ("state_inits", "symbol_heads", "bit_heads"):
            self.assertEqual(single_counts[group_name]["4"], 1)
            for other in ("2", "6", "8", "10"):
                self.assertEqual(single_counts[group_name][other], 0)

        # 2. 推理阶段异构调制批次：只激活批次内出现的分支，且输出与逐样本推理严格一致。
        mixed_batch = make_batch([6, 2, 6])
        with torch.no_grad():
            mixed_outputs, mixed_counts = run_with_hooks(mixed_batch)
            for group_name in ("state_inits", "symbol_heads", "bit_heads"):
                self.assertEqual(mixed_counts[group_name]["2"], 1)
                self.assertEqual(mixed_counts[group_name]["6"], 1)
                for other in ("4", "8", "10"):
                    self.assertEqual(mixed_counts[group_name][other], 0)

            for sample_idx in range(3):
                single_sample = {
                    name: value[sample_idx : sample_idx + 1]
                    for name, value in mixed_batch.items()
                }
                single_out = model(
                    single_sample["rx_grid"],
                    single_sample["dmrs_grid"],
                    single_sample["dmrs_mask"],
                    single_sample["noise_var"],
                    single_sample["data_mask"],
                    single_sample["qm"],
                    single_sample["code_rate"],
                    single_sample["num_rbs"],
                )
                for key in mixed_outputs:
                    torch.testing.assert_close(
                        mixed_outputs[key][sample_idx : sample_idx + 1],
                        single_out[key],
                        atol=1e-5,
                        rtol=1e-5,
                    )

        # 3. 训练阶段单调制批次：未命中的分支参数梯度必须为 None，避免跨调制污染或无效衰减。
        model.train()
        model.zero_grad(set_to_none=True)
        train_single = make_batch([2, 2])
        out_single = model(
            train_single["rx_grid"],
            train_single["dmrs_grid"],
            train_single["dmrs_mask"],
            train_single["noise_var"],
            train_single["data_mask"],
            train_single["qm"],
            train_single["code_rate"],
            train_single["num_rbs"],
        )
        loss_single = (
            out_single["equalized_symbols"].square().mean()
            + out_single["bit_logits"].square().mean()
            + out_single["log_symbol_var"].square().mean()
        )
        loss_single.backward()
        for group_name in ("state_inits", "symbol_heads", "bit_heads"):
            module_dict = getattr(model, group_name)
            self.assertTrue(
                all(param.grad is not None for param in module_dict["2"].parameters())
            )
            for other in ("4", "6", "8", "10"):
                self.assertTrue(
                    all(param.grad is None for param in module_dict[other].parameters())
                )

        # 4. 训练阶段异构调制批次：仅对 qm=2 样本反传时，qm=6 分支的梯度必须严格为零。
        model.zero_grad(set_to_none=True)
        train_mixed = make_batch([2, 6])
        out_mixed = model(
            train_mixed["rx_grid"],
            train_mixed["dmrs_grid"],
            train_mixed["dmrs_mask"],
            train_mixed["noise_var"],
            train_mixed["data_mask"],
            train_mixed["qm"],
            train_mixed["code_rate"],
            train_mixed["num_rbs"],
        )
        loss_only_qm2 = (
            out_mixed["equalized_symbols"][0].square().mean()
            + out_mixed["bit_logits"][0].square().mean()
            + out_mixed["log_symbol_var"][0].square().mean()
        )
        loss_only_qm2.backward()
        for group_name in ("state_inits", "symbol_heads", "bit_heads"):
            module_dict = getattr(model, group_name)
            self.assertTrue(
                any(
                    param.grad is not None and param.grad.abs().sum().item() > 0.0
                    for param in module_dict["2"].parameters()
                )
            )
            self.assertTrue(
                all(
                    param.grad is None or param.grad.abs().sum().item() == 0.0
                    for param in module_dict["6"].parameters()
                )
            )
            for other in ("4", "8", "10"):
                self.assertTrue(
                    all(param.grad is None for param in module_dict[other].parameters())
                )
    def test_modulation_routing_sparse_activation_and_separate_training(self) -> None:
        """验证 state_inits、symbol_heads 与 bit_heads 的稀疏路由、单独激活及分开训练隔离性。"""
        torch.manual_seed(123)
        supported_qm = (2, 4, 6, 8, 10)
        model = NeuralPDSCHReceiver(
            max_bits_per_symbol=10,
            hidden_channels=8,
            condition_channels=4,
            pilot_channels=4,
            num_iterations=2,
            max_num_rbs=2,
            supported_qm=supported_qm,
        )

        def make_batch(qm_list: list[int]) -> dict[str, torch.Tensor]:
            """构造指定调制阶数列表的最小合法前向批张量。"""
            batch_size = len(qm_list)
            symbols, subcarriers = 4, 12
            rx_grid = torch.randn(batch_size, symbols, subcarriers, 2, 2)
            dmrs_mask = torch.zeros(batch_size, symbols, subcarriers, 2, dtype=torch.bool)
            dmrs_mask[:, 1, 0::2, 0] = True
            dmrs_mask[:, 1, 1::2, 1] = True
            dmrs_grid = torch.zeros(batch_size, symbols, subcarriers, 2, 2)
            dmrs_grid[..., 0][dmrs_mask] = 1.0
            data_mask = ~dmrs_mask
            return {
                "rx_grid": rx_grid,
                "dmrs_grid": dmrs_grid,
                "dmrs_mask": dmrs_mask,
                "noise_var": torch.full((batch_size,), 0.1),
                "data_mask": data_mask,
                "qm": torch.tensor(qm_list, dtype=torch.long),
                "code_rate": torch.full((batch_size,), 0.5),
                "num_rbs": torch.full((batch_size,), 1, dtype=torch.long),
            }

        def run_with_hooks(batch: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, int]]]:
            """记录本次前向中各调制分支的实际调用次数与前向输出。"""
            counts: dict[str, dict[str, int]] = {
                "state_inits": {str(order): 0 for order in supported_qm},
                "symbol_heads": {str(order): 0 for order in supported_qm},
                "bit_heads": {str(order): 0 for order in supported_qm},
            }
            handles = []
            for group_name in ("state_inits", "symbol_heads", "bit_heads"):
                module_dict = getattr(model, group_name)
                for key, submodule in module_dict.items():
                    handles.append(
                        submodule.register_forward_hook(
                            lambda _mod, _inp, _out, g=group_name, k=key: counts[g].__setitem__(
                                k, counts[g][k] + 1
                            )
                        )
                    )
            try:
                outputs = model(
                    batch["rx_grid"], batch["dmrs_grid"], batch["dmrs_mask"],
                    batch["noise_var"], batch["data_mask"], batch["qm"],
                    batch["code_rate"], batch["num_rbs"],
                )
            finally:
                for handle in handles:
                    handle.remove()
            return outputs, counts

        # 1. 推理阶段单调制批次：只激活对应调制分支，其余分支调用次数必须为 0。
        model.eval()
        single_batch = make_batch([4, 4])
        with torch.no_grad():
            _, single_counts = run_with_hooks(single_batch)
        for group_name in ("state_inits", "symbol_heads", "bit_heads"):
            self.assertEqual(single_counts[group_name]["4"], 1)
            for other in ("2", "6", "8", "10"):
                self.assertEqual(single_counts[group_name][other], 0)

        # 2. 推理阶段异构调制批次：只激活批次内出现的分支，且输出与逐样本推理严格一致。
        mixed_batch = make_batch([6, 2, 6])
        with torch.no_grad():
            mixed_outputs, mixed_counts = run_with_hooks(mixed_batch)
            for group_name in ("state_inits", "symbol_heads", "bit_heads"):
                self.assertEqual(mixed_counts[group_name]["2"], 1)
                self.assertEqual(mixed_counts[group_name]["6"], 1)
                for other in ("4", "8", "10"):
                    self.assertEqual(mixed_counts[group_name][other], 0)

            for sample_idx in range(3):
                single_sample = {
                    name: value[sample_idx : sample_idx + 1]
                    for name, value in mixed_batch.items()
                }
                single_out = model(
                    single_sample["rx_grid"], single_sample["dmrs_grid"],
                    single_sample["dmrs_mask"], single_sample["noise_var"],
                    single_sample["data_mask"], single_sample["qm"],
                    single_sample["code_rate"], single_sample["num_rbs"],
                )
                for key in mixed_outputs:
                    torch.testing.assert_close(
                        mixed_outputs[key][sample_idx : sample_idx + 1],
                        single_out[key],
                    )

        # 3. 训练阶段单调制批次：未命中的分支参数梯度必须为 None，避免跨调制污染或无效衰减。
        model.train()
        model.zero_grad(set_to_none=True)
        train_single = make_batch([2, 2])
        out_single = model(
            train_single["rx_grid"], train_single["dmrs_grid"], train_single["dmrs_mask"],
            train_single["noise_var"], train_single["data_mask"], train_single["qm"],
            train_single["code_rate"], train_single["num_rbs"],
        )
        loss_single = (
            out_single["equalized_symbols"].square().mean()
            + out_single["bit_logits"].square().mean()
            + out_single["log_symbol_var"].square().mean()
        )
        loss_single.backward()
        for group_name in ("state_inits", "symbol_heads", "bit_heads"):
            module_dict = getattr(model, group_name)
            self.assertTrue(
                all(param.grad is not None for param in module_dict["2"].parameters())
            )
            for other in ("4", "6", "8", "10"):
                self.assertTrue(
                    all(param.grad is None for param in module_dict[other].parameters())
                )

        # 4. 训练阶段异构调制批次：仅对 qm=2 样本反传时，qm=6 分支的梯度必须严格为零。
        model.zero_grad(set_to_none=True)
        train_mixed = make_batch([2, 6])
        out_mixed = model(
            train_mixed["rx_grid"], train_mixed["dmrs_grid"], train_mixed["dmrs_mask"],
            train_mixed["noise_var"], train_mixed["data_mask"], train_mixed["qm"],
            train_mixed["code_rate"], train_mixed["num_rbs"],
        )
        loss_only_qm2 = (
            out_mixed["equalized_symbols"][0].square().mean()
            + out_mixed["bit_logits"][0].square().mean()
            + out_mixed["log_symbol_var"][0].square().mean()
        )
        loss_only_qm2.backward()
        for group_name in ("state_inits", "symbol_heads", "bit_heads"):
            module_dict = getattr(model, group_name)
            self.assertTrue(
                any(
                    param.grad is not None and param.grad.abs().sum().item() > 0.0
                    for param in module_dict["2"].parameters()
                )
            )
            self.assertTrue(
                all(
                    param.grad is None or param.grad.abs().sum().item() == 0.0
                    for param in module_dict["6"].parameters()
                )
            )
            for other in ("4", "8", "10"):
                self.assertTrue(
                    all(param.grad is None for param in module_dict[other].parameters())
                )

    def test_dynamic_rb_batch_sampler_and_dataset_clone(self) -> None:
        """验证按总 RB 预算动态分桶采样、跳过基线字段克隆及句柄 LRU 缓存上限。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard_a = root / "shard_a.h5"
            shard_b = root / "shard_b.h5"
            create_dataset(shard_a, axis_order="matlab")
            create_dataset(shard_b, axis_order="python")
            dataset = MatlabH5Dataset([shard_a, shard_b], max_bits_per_symbol=4)
            train_view = dataset.clone(include_baselines=False, max_open_files=1)
            try:
                # 1. clone(include_baselines=False) 跳过 channel_est，但保留监督字段且数值一致。
                sample_full = dataset[0]
                sample_train = train_view[0]
                self.assertIn("channel_est", sample_full)
                self.assertNotIn("channel_est", sample_train)
                self.assertIn("ideal_channel", sample_train)
                for key in ("rx_grid", "dmrs_grid", "dmrs_mask", "data_mask", "ideal_channel", "tx_symbols", "coded_bits"):
                    torch.testing.assert_close(sample_full[key], sample_train[key])

                # 2. 跨分片读取时，max_open_files=1 保持句柄缓存不超过上限。
                _ = train_view[len(dataset) - 1]
                self.assertLessEqual(len(train_view._handles), 1)

                # 3. 动态 RB 预算采样：覆盖全部样本、桶内 RB 一致、__len__ 与实际批数一致。
                indices = np.arange(len(dataset), dtype=np.int64)
                sampler = ResourceGridBatchSampler(
                    dataset,
                    indices,
                    batch_size=16,
                    shuffle=True,
                    seed=7,
                    max_rbs_per_batch=4,
                    max_batch_size=3,
                )
                self.assertEqual(sampler.describe_buckets(), {1: 3, 2: 2})
                batches = list(sampler)
                self.assertEqual(len(batches), len(sampler))
                flattened = [idx for batch in batches for idx in batch]
                self.assertEqual(sorted(flattened), indices.tolist())
                for batch in batches:
                    rbs_in_batch = set(dataset.metadata["num_rbs"][batch].tolist())
                    self.assertEqual(len(rbs_in_batch), 1)
                    num_rbs = next(iter(rbs_in_batch))
                    self.assertLessEqual(len(batch), sampler.bucket_batch_size(num_rbs))

                # 4. 校验 RTX 5090 默认预算 (2730, cap 128) 在五档 RB 上的映射。
                budget_sampler = ResourceGridBatchSampler(
                    dataset,
                    indices,
                    batch_size=16,
                    shuffle=False,
                    max_rbs_per_batch=2730,
                    max_batch_size=128,
                )
                expected_schedule = {10: 128, 52: 52, 106: 25, 132: 20, 273: 10}
                for num_rbs, expected_bs in expected_schedule.items():
                    self.assertEqual(budget_sampler.bucket_batch_size(num_rbs), expected_bs)
            finally:
                train_view.close()
                dataset.close()

    def test_axial_rblstm_homogeneous_fast_path_and_mask_validation(self) -> None:
        """验证频域 RB BiLSTM 等长直通路径与 packed 路径数学等价，以及掩码校验开关行为。"""
        torch.manual_seed(99)
        rb_block = FrequencyRBBiLSTM(
            hidden_channels=8,
            rb_subcarrier_dim=4,
            rb_lstm_hidden=8,
            rb_lstm_layers=1,
        )
        batch_size, layers, symbols, num_rbs = 2, 2, 4, 3
        subcarriers = num_rbs * 12
        x_fast = torch.randn(batch_size, layers, symbols, subcarriers, 8, requires_grad=True)
        x_packed = x_fast.detach().clone().requires_grad_(True)
        active_mask = torch.ones(batch_size, 1, symbols, subcarriers, 1)
        valid_rb_mask = torch.ones(batch_size, num_rbs, dtype=torch.bool)
        rb_lengths = torch.full((batch_size,), num_rbs, dtype=torch.long)

        out_fast = rb_block(
            x_fast, active_mask, rb_lengths_cpu=None, valid_rb_mask=valid_rb_mask
        )
        out_packed = rb_block(
            x_packed, active_mask, rb_lengths_cpu=rb_lengths, valid_rb_mask=valid_rb_mask
        )
        torch.testing.assert_close(out_fast, out_packed, atol=1e-5, rtol=1e-5)

        out_fast.square().mean().backward()
        grad_fast = x_fast.grad.detach().clone()
        rb_block.zero_grad(set_to_none=True)
        out_packed.square().mean().backward()
        torch.testing.assert_close(grad_fast, x_packed.grad, atol=1e-5, rtol=1e-5)

        # 验证 validate_masks=False 仅在训练模式跳过掩码同步校验，评估模式仍严格拦截非法重叠掩码。
        model = AxialRBLSTMReceiver(
            max_bits_per_symbol=4,
            hidden_channels=8,
            condition_channels=4,
            pilot_channels=4,
            pilot_rb_subcarrier_dim=2,
            pilot_rb_lstm_hidden=4,
            pilot_time_lstm_hidden=4,
            num_blocks=1,
            time_lstm_hidden=4,
            rb_subcarrier_dim=2,
            rb_lstm_hidden=4,
            rb_lstm_layers=1,
            max_num_rbs=2,
            supported_qm=(2, 4),
            validate_masks=False,
        )
        rx = torch.randn(1, 4, 12, 2, 2)
        dmrs_mask = torch.zeros(1, 4, 12, 2, dtype=torch.bool)
        dmrs_mask[:, 1, 0::2, 0] = True
        dmrs_mask[:, 1, 1::2, 1] = True
        dmrs = torch.zeros(1, 4, 12, 2, 2)
        dmrs[..., 0][dmrs_mask] = 1.0
        overlapping_data_mask = torch.ones(1, 4, 12, 2, dtype=torch.bool)
        noise_var = torch.tensor([0.1])
        qm = torch.tensor([4], dtype=torch.long)
        code_rate = torch.tensor([0.5])
        num_rbs_tensor = torch.tensor([1], dtype=torch.long)

        model.train()
        _ = model(rx, dmrs, dmrs_mask, noise_var, overlapping_data_mask, qm, code_rate, num_rbs_tensor)

        model.eval()
        with self.assertRaises(ValueError):
            _ = model(rx, dmrs, dmrs_mask, noise_var, overlapping_data_mask, qm, code_rate, num_rbs_tensor)

    def test_deep_supervision_loss_accumulation_and_inference_truncation(self) -> None:
        """验证两种模型逐轮读出、全轮损失精确累加、早轮梯度反传与推理期自由截断深度。"""
        torch.manual_seed(2026)
        batch_size, symbols, num_rbs_val = 2, 4, 2
        subcarriers = num_rbs_val * 12
        rx = torch.randn(batch_size, symbols, subcarriers, 2, 2)
        dmrs_mask = torch.zeros(batch_size, symbols, subcarriers, 2, dtype=torch.bool)
        dmrs_mask[:, 1, 0::2, 0] = True
        dmrs_mask[:, 1, 1::2, 1] = True
        dmrs = torch.zeros(batch_size, symbols, subcarriers, 2, 2)
        dmrs[..., 0][dmrs_mask] = 1.0
        data_mask = ~dmrs_mask
        tx = torch.randn(batch_size, symbols, subcarriers, 2, 2)
        coded_bits = torch.randint(0, 2, (batch_size, symbols, subcarriers, 2, 4)).float()
        ideal_h = torch.randn(batch_size, symbols, subcarriers, 2, 2, 2)
        noise_var = torch.full((batch_size,), 0.1)
        qm = torch.tensor([2, 4], dtype=torch.long)
        code_rate = torch.full((batch_size,), 0.5)
        num_rbs = torch.full((batch_size,), num_rbs_val, dtype=torch.long)
        batch = {
            "rx_grid": rx,
            "dmrs_grid": dmrs,
            "dmrs_mask": dmrs_mask,
            "data_mask": data_mask,
            "tx_symbols": tx,
            "coded_bits": coded_bits,
            "ideal_channel": ideal_h,
            "noise_var": noise_var,
            "qm": qm,
            "code_rate": code_rate,
            "num_rbs": num_rbs,
        }

        models_and_iter_lists = [
            (
                AxialRBLSTMReceiver(
                    max_bits_per_symbol=4,
                    hidden_channels=8,
                    condition_channels=4,
                    pilot_channels=4,
                    pilot_rb_subcarrier_dim=2,
                    pilot_rb_lstm_hidden=4,
                    pilot_time_lstm_hidden=4,
                    num_blocks=3,
                    time_lstm_hidden=4,
                    rb_subcarrier_dim=2,
                    rb_lstm_hidden=6,
                    rb_lstm_layers=1,
                    max_num_rbs=4,
                    supported_qm=(2, 4),
                    deep_supervision=True,
                ),
                "blocks",
            ),
            (
                NeuralPDSCHReceiver(
                    max_bits_per_symbol=4,
                    hidden_channels=8,
                    condition_channels=4,
                    pilot_channels=4,
                    num_iterations=3,
                    max_num_rbs=4,
                    supported_qm=(2, 4),
                    deep_supervision=True,
                ),
                "iterations",
            ),
        ]

        criterion_sum = ReceiverLoss(
            bit_weight=1.0,
            symbol_weight=0.2,
            channel_weight=0.05,
            pilot_weight=0.05,
            iteration_loss_reduction="sum",
        )
        criterion_mean = ReceiverLoss(
            bit_weight=1.0,
            symbol_weight=0.2,
            channel_weight=0.05,
            pilot_weight=0.05,
            iteration_loss_weights=(0.2, 0.3, 0.5),
            iteration_loss_reduction="mean",
        )

        for model, iter_attr in models_and_iter_lists:
            with self.subTest(model=type(model).__name__):
                self.assertEqual(model.max_iterations, 3)

                # 1. 训练模式：自动输出 3 轮读出，总损失严格等于逐轮单步损失之和。
                model.train()
                train_out = model(
                    rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
                )
                self.assertIn("iteration_outputs", train_out)
                self.assertEqual(len(train_out["iteration_outputs"]), 3)
                for key in ("equalized_symbols", "bit_logits", "log_symbol_var", "refined_channel"):
                    torch.testing.assert_close(
                        train_out[key], train_out["iteration_outputs"][-1][key]
                    )

                losses_sum = criterion_sum(train_out, batch)
                manual_totals: dict[str, torch.Tensor] = {}
                for step_idx, step_out in enumerate(train_out["iteration_outputs"], start=1):
                    step_loss = criterion_sum(step_out, batch)
                    torch.testing.assert_close(
                        losses_sum[f"iter_{step_idx}_loss"], step_loss["loss"]
                    )
                    for key in ("loss", "bit_loss", "symbol_loss", "channel_loss", "pilot_loss"):
                        manual_totals[key] = (
                            step_loss[key]
                            if key not in manual_totals
                            else manual_totals[key] + step_loss[key]
                        )
                for key, expected in manual_totals.items():
                    torch.testing.assert_close(losses_sum[key], expected)

                # 验证加权平均模式。
                losses_mean = criterion_mean(train_out, batch)
                expected_weighted = (
                    0.2 * losses_sum["iter_1_loss"]
                    + 0.3 * losses_sum["iter_2_loss"]
                    + 0.5 * losses_sum["iter_3_loss"]
                )
                torch.testing.assert_close(losses_mean["loss"], expected_weighted)

                # 2. 验证仅对第 1 轮加权时，梯度可直达第 1 轮迭代模块与共享读出头，后两轮模块无梯度。
                criterion_only_first = ReceiverLoss(
                    iteration_loss_weights=(1.0, 0.0, 0.0),
                    iteration_loss_reduction="sum",
                )
                model.zero_grad(set_to_none=True)
                first_only_loss = criterion_only_first(train_out, batch)["loss"]
                first_only_loss.backward()
                iter_modules = getattr(model, iter_attr)
                self.assertTrue(
                    any(
                        p.grad is not None and p.grad.abs().sum().item() > 0.0
                        for p in iter_modules[0].parameters()
                    )
                )
                for later_idx in (1, 2):
                    self.assertTrue(
                        all(
                            p.grad is None or p.grad.abs().sum().item() == 0.0
                            for p in iter_modules[later_idx].parameters()
                        )
                    )

                # 3. 推理模式：自由截断为 1/2/3 轮，跳过后续块且结果与全轮对应中间读出一致。
                model.eval()
                with torch.no_grad():
                    all_eval = model(
                        rx,
                        dmrs,
                        dmrs_mask,
                        noise_var,
                        data_mask,
                        qm,
                        code_rate,
                        num_rbs,
                        return_all_iterations=True,
                    )
                    for depth in (1, 2, 3):
                        iter_calls = [0, 0, 0]
                        channel_head_calls = [0]
                        handles = [
                            iter_modules[idx].register_forward_hook(
                                lambda _m, _i, _o, idx=idx: iter_calls.__setitem__(
                                    idx, iter_calls[idx] + 1
                                )
                            )
                            for idx in range(3)
                        ]
                        handles.append(
                            model.channel_head.register_forward_hook(
                                lambda _m, _i, _o: channel_head_calls.__setitem__(
                                    0, channel_head_calls[0] + 1
                                )
                            )
                        )
                        try:
                            trunc_out = model(
                                rx,
                                dmrs,
                                dmrs_mask,
                                noise_var,
                                data_mask,
                                qm,
                                code_rate,
                                num_rbs,
                                num_iterations=depth,
                            )
                        finally:
                            for handle in handles:
                                handle.remove()

                        self.assertNotIn("iteration_outputs", trunc_out)
                        self.assertEqual(
                            iter_calls, [1 if idx < depth else 0 for idx in range(3)]
                        )
                        self.assertEqual(channel_head_calls[0], 1)
                        for key in (
                            "equalized_symbols",
                            "bit_logits",
                            "log_symbol_var",
                            "refined_channel",
                        ):
                            torch.testing.assert_close(
                                trunc_out[key],
                                all_eval["iteration_outputs"][depth - 1][key],
                                atol=1e-6,
                                rtol=1e-6,
                            )

                    # 4. 非法截断深度必须抛出 ValueError。
                    for bad_depth in (0, -1, 4, True):
                        with self.assertRaises(ValueError):
                            _ = model(
                                rx,
                                dmrs,
                                dmrs_mask,
                                noise_var,
                                data_mask,
                                qm,
                                code_rate,
                                num_rbs,
                                num_iterations=bad_depth,  # type: ignore[arg-type]
                            )

                # 5. 关闭 deep_supervision 时，训练模式不输出 iteration_outputs。
                model.deep_supervision = False
                model.train()
                no_ds_out = model(
                    rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
                )
                self.assertNotIn("iteration_outputs", no_ds_out)
                model.deep_supervision = True

    def test_cli_inference_truncation_entrypoints(self) -> None:
        """验证 validate/export/infer 命令行入口支持 --num-iterations 截断深度推理。"""
        from scipy.io import loadmat

        import export_constellation
        import infer
        import train
        import validate

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_path = root / "synthetic.h5"
            inference_data_path = root / "synthetic_inference.h5"
            config_path = root / "config.json"
            run_dir = root / "run"
            create_dataset(data_path)
            create_dataset(inference_data_path, include_channel_est=False)
            config = {
                "model": {
                    "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                    "num_rx_antennas": 2,
                    "num_layers": 2,
                    "max_bits_per_symbol": 4,
                    "hidden_channels": 8,
                    "condition_channels": 4,
                    "pilot_channels": 4,
                    "pilot_rb_subcarrier_dim": 2,
                    "pilot_rb_lstm_hidden": 4,
                    "pilot_time_lstm_hidden": 4,
                    "num_blocks": 2,
                    "time_lstm_hidden": 4,
                    "rb_subcarrier_dim": 4,
                    "rb_lstm_hidden": 8,
                    "rb_lstm_layers": 1,
                    "max_num_rbs": 275,
                    "supported_qm": [2, 4],
                    "use_num_rbs_condition": False,
                    "gradient_checkpointing": False,
                    "deep_supervision": True,
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 4,
                    "num_workers": 0,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                    "gradient_clip_norm": 1.0,
                    "early_stop_patience": 2,
                    "amp": False,
                    "seed": 42,
                },
                "split": {"train": 0.5, "validation": 0.25, "test": 0.25},
                "loss": {
                    "bit_weight": 1.0,
                    "symbol_weight": 0.2,
                    "channel_weight": 0.05,
                    "pilot_weight": 0.05,
                    "iteration_loss_reduction": "sum",
                },
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--config",
                    str(config_path),
                    "--output-dir",
                    str(run_dir),
                    "--device",
                    "cpu",
                ],
            ):
                train.main()

            history_text = (run_dir / "history.csv").read_text(encoding="utf-8")
            self.assertIn("train_iter_1_loss", history_text)
            self.assertIn("train_iter_2_loss", history_text)
            self.assertIn("validation_iter_1_loss", history_text)
            self.assertIn("validation_iter_2_loss", history_text)

            validation_dir = root / "validation_depth1"
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(run_dir / "best.pt"),
                    "--splits",
                    str(run_dir / "splits.npz"),
                    "--config",
                    str(run_dir / "config.json"),
                    "--output-dir",
                    str(validation_dir),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                    "--num-iterations",
                    "1",
                ],
            ):
                validate.main()
            summary = json.loads((validation_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["num_iterations"], 1)
            self.assertEqual(summary["max_iterations"], 2)

            constellation_path = root / "constellation_depth1.mat"
            with patch.object(
                sys,
                "argv",
                [
                    "export_constellation.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(run_dir / "best.pt"),
                    "--splits",
                    str(run_dir / "splits.npz"),
                    "--config",
                    str(run_dir / "config.json"),
                    "--output",
                    str(constellation_path),
                    "--device",
                    "cpu",
                    "--max-samples",
                    "2",
                    "--num-iterations",
                    "1",
                ],
            ):
                export_constellation.main()
            self.assertTrue(constellation_path.is_file())

            inference_path = root / "inference_depth1.mat"
            with patch.object(
                sys,
                "argv",
                [
                    "infer.py",
                    "--input",
                    str(inference_data_path),
                    "--checkpoint",
                    str(run_dir / "best.pt"),
                    "--config",
                    str(run_dir / "config.json"),
                    "--output",
                    str(inference_path),
                    "--device",
                    "cpu",
                    "--num-iterations",
                    "1",
                ],
            ):
                infer.main()
            mat = loadmat(inference_path)
            self.assertEqual(int(mat["num_iterations"].ravel()[0]), 1)

    def test_model_selection_aliases_presets_and_config_adaptation(self) -> None:
        """验证模型别名归一化、双模型内置预设配置与跨架构配置适配。"""
        for alias in ("rb_axial_bilstm_v1", "bilstm", "lstm", "BiLSTM", " LSTM "):
            self.assertEqual(normalize_architecture(alias), AXIAL_RBLSTM_ARCHITECTURE)
        for alias in ("joint_dmrs_cgnn_v1", "cgnn", "cnn", "CGNN", " CNN "):
            self.assertEqual(normalize_architecture(alias), LEGACY_CNN_ARCHITECTURE)
        with self.assertRaises(ValueError):
            normalize_architecture("unknown_model")

        bilstm_preset_path = get_preset_config_path("bilstm")
        cgnn_preset_path = get_preset_config_path("cgnn")
        self.assertTrue(bilstm_preset_path.is_file())
        self.assertTrue(cgnn_preset_path.is_file())

        bilstm_cfg = load_config(bilstm_preset_path)
        cgnn_cfg = load_config(cgnn_preset_path)
        bilstm_model = build_receiver(bilstm_cfg["model"])
        cgnn_model = build_receiver(cgnn_cfg["model"])
        self.assertIsInstance(bilstm_model, AxialRBLSTMReceiver)
        self.assertIsInstance(cgnn_model, NeuralPDSCHReceiver)
        self.assertEqual(get_model_architecture(bilstm_model), AXIAL_RBLSTM_ARCHITECTURE)
        self.assertEqual(get_model_architecture(cgnn_model), LEGACY_CNN_ARCHITECTURE)

        # 从 BiLSTM 配置切到 CGNN 时应保留公共超参并剔除 LSTM 专有键。
        custom_bilstm = {
            **bilstm_cfg["model"],
            "max_bits_per_symbol": 4,
            "supported_qm": [2, 4],
            "hidden_channels": 8,
            "condition_channels": 4,
            "pilot_channels": 4,
            "deep_supervision": False,
        }
        adapted_to_cgnn = adapt_model_config(custom_bilstm, "cgnn")
        self.assertEqual(adapted_to_cgnn["architecture"], LEGACY_CNN_ARCHITECTURE)
        self.assertEqual(adapted_to_cgnn["max_bits_per_symbol"], 4)
        self.assertEqual(adapted_to_cgnn["supported_qm"], [2, 4])
        self.assertEqual(adapted_to_cgnn["hidden_channels"], 8)
        self.assertFalse(adapted_to_cgnn["deep_supervision"])
        self.assertNotIn("num_blocks", adapted_to_cgnn)
        self.assertNotIn("layer_lstm_hidden", adapted_to_cgnn)
        self.assertNotIn("layer_lstm_layers", adapted_to_cgnn)
        self.assertIsInstance(build_receiver(adapted_to_cgnn), NeuralPDSCHReceiver)

        # 反向从 CGNN 配置切回 BiLSTM 时应剔除 num_iterations 并补齐 BiLSTM 专有键。
        adapted_to_bilstm = adapt_model_config(adapted_to_cgnn, "bilstm")
        self.assertEqual(adapted_to_bilstm["architecture"], AXIAL_RBLSTM_ARCHITECTURE)
        self.assertEqual(adapted_to_bilstm["max_bits_per_symbol"], 4)
        self.assertEqual(adapted_to_bilstm["supported_qm"], [2, 4])
        self.assertEqual(adapted_to_bilstm["hidden_channels"], 8)
        self.assertEqual(adapted_to_bilstm["layer_lstm_hidden"], 64)
        self.assertEqual(adapted_to_bilstm["layer_lstm_layers"], 1)
        self.assertTrue(adapted_to_bilstm["use_local_conv"])
        self.assertFalse(adapted_to_bilstm["deep_supervision"])
        self.assertNotIn("num_iterations", adapted_to_bilstm)
        self.assertIsInstance(build_receiver(adapted_to_bilstm), AxialRBLSTMReceiver)

    def test_layer_axis_bilstm_bidirectional_coupling_chunking_and_re_isolation(self) -> None:
        """验证层轴 BiLSTM 的双向跨层耦合、跨 RE 严格无串扰以及大批次分块数学等价性。"""
        import neural_rx_pytorch.lstm_receiver as lstm_mod

        torch.manual_seed(314)
        block = LayerAxisBiLSTM(
            hidden_channels=8,
            evidence_channels=10,
            lstm_hidden=6,
            lstm_layers=1,
        )
        block.eval()

        batch_size, layers, symbols, subcarriers = 2, 2, 3, 4
        state = torch.randn(batch_size, layers, symbols, subcarriers, 8)
        evidence = torch.randn(batch_size, layers, symbols, subcarriers, 10)
        active_mask = torch.ones(batch_size, 1, symbols, subcarriers, 1)
        active_mask[0, :, 2:, :] = 0.0
        active_mask[1, :, :, 3:] = 0.0
        state_masked = state * active_mask
        evidence_masked = evidence * active_mask

        with torch.no_grad():
            base_out = block(state_masked, evidence_masked, active_mask)

            # 1. 验证同一 RE 上的双向跨层耦合：扰动层 1 必须影响层 0（反向分支），扰动层 0 必须影响层 1（前向分支），
            #    且扰动仅局限于当前 RE (b=0, s=1, k=2)，绝不串扰其他 RE（需使用非均匀扰动向量，避免被 LayerNorm 消去常数均值偏移）。
            direction_vec = torch.linspace(-3.0, 3.0, 8)
            perturbed_l1 = state_masked.clone()
            perturbed_l1[0, 1, 1, 2] += direction_vec
            out_l1 = block(perturbed_l1, evidence_masked, active_mask)
            self.assertGreater(
                float((out_l1[0, 0, 1, 2] - base_out[0, 0, 1, 2]).abs().max()), 1e-4
            )
            diff_other_re = (out_l1 - base_out).abs().clone()
            diff_other_re[0, :, 1, 2] = 0.0
            self.assertEqual(float(diff_other_re.max()), 0.0)

            perturbed_l0 = state_masked.clone()
            perturbed_l0[0, 0, 1, 2] -= direction_vec
            out_l0 = block(perturbed_l0, evidence_masked, active_mask)
            self.assertGreater(
                float((out_l0[0, 1, 1, 2] - base_out[0, 1, 1, 2]).abs().max()), 1e-4
            )

            # 2. 验证补零 RE 输出严格为零。
            self.assertEqual(float(base_out[0, :, 2:, :].abs().max()), 0.0)
            self.assertEqual(float(base_out[1, :, :, 3:].abs().max()), 0.0)

        # 3. 验证 MAX_CUDNN_LSTM_BATCH 分块执行与单次整批执行在前向与反传上数学严格等价。
        s_full = state_masked.detach().clone().requires_grad_(True)
        e_full = evidence_masked.detach().clone().requires_grad_(True)
        out_unchunked = block(s_full, e_full, active_mask)
        out_unchunked.square().mean().backward()
        grad_s_unchunked = s_full.grad.detach().clone()
        grad_e_unchunked = e_full.grad.detach().clone()
        grad_params_unchunked = [p.grad.detach().clone() for p in block.parameters()]

        block.zero_grad(set_to_none=True)
        s_chunk = state_masked.detach().clone().requires_grad_(True)
        e_chunk = evidence_masked.detach().clone().requires_grad_(True)
        with patch.object(lstm_mod, "MAX_CUDNN_LSTM_BATCH", 5):
            out_chunked = block(s_chunk, e_chunk, active_mask)
            out_chunked.square().mean().backward()

        torch.testing.assert_close(out_unchunked, out_chunked, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(grad_s_unchunked, s_chunk.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(grad_e_unchunked, e_chunk.grad, atol=1e-6, rtol=1e-6)
        for expected_g, actual_p in zip(grad_params_unchunked, block.parameters()):
            torch.testing.assert_close(expected_g, actual_p.grad, atol=1e-6, rtol=1e-6)
        self.assertEqual(float(s_chunk.grad[0, :, 2:, :].abs().max()), 0.0)
        self.assertEqual(float(e_chunk.grad[0, :, 2:, :].abs().max()), 0.0)

    def test_cli_model_selection_switch_for_train_and_eval(self) -> None:
        """验证 train/validate/export/infer/count_model_params 的 --model 开关与检查点校验。"""
        import count_model_params
        import export_constellation
        import infer
        import train
        import validate

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_path = root / "synthetic.h5"
            inference_data_path = root / "synthetic_inference.h5"
            base_config_path = root / "base_bilstm.json"
            cgnn_run_dir = root / "run_cgnn"
            bilstm_run_dir = root / "run_bilstm"
            create_dataset(data_path)
            create_dataset(inference_data_path, include_channel_est=False)

            base_config = {
                "model": {
                    "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                    "num_rx_antennas": 2,
                    "num_layers": 2,
                    "max_bits_per_symbol": 4,
                    "hidden_channels": 8,
                    "condition_channels": 4,
                    "pilot_channels": 4,
                    "pilot_rb_subcarrier_dim": 2,
                    "pilot_rb_lstm_hidden": 4,
                    "pilot_time_lstm_hidden": 4,
                    "num_blocks": 1,
                    "time_lstm_hidden": 4,
                    "rb_subcarrier_dim": 2,
                    "rb_lstm_hidden": 6,
                    "rb_lstm_layers": 1,
                    "max_num_rbs": 2,
                    "supported_qm": [2, 4],
                    "use_num_rbs_condition": False,
                    "gradient_checkpointing": False,
                    "deep_supervision": True,
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 4,
                    "num_workers": 0,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                    "gradient_clip_norm": 1.0,
                    "early_stop_patience": 2,
                    "amp": False,
                    "seed": 42,
                },
                "split": {"train": 0.5, "validation": 0.25, "test": 0.25},
                "loss": {
                    "bit_weight": 1.0,
                    "symbol_weight": 0.2,
                    "channel_weight": 0.05,
                    "pilot_weight": 0.05,
                    "iteration_loss_reduction": "sum",
                },
            }
            base_config_path.write_text(json.dumps(base_config), encoding="utf-8")

            # 1. 基于 BiLSTM 配置通过 --model cgnn 切换并训练 CGNN 模型。
            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--config",
                    str(base_config_path),
                    "--model",
                    "cgnn",
                    "--output-dir",
                    str(cgnn_run_dir),
                    "--device",
                    "cpu",
                ],
            ):
                train.main()
            saved_cgnn_cfg = json.loads(
                (cgnn_run_dir / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved_cgnn_cfg["model"]["architecture"], LEGACY_CNN_ARCHITECTURE)

            # 2. 不传 --config 直接续训 CGNN 检查点应自动继承其配置；若指定错误 --model 应拦截。
            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--output-dir",
                    str(cgnn_run_dir),
                    "--resume",
                    str(cgnn_run_dir / "last.pt"),
                    "--epochs",
                    "2",
                    "--device",
                    "cpu",
                ],
            ):
                train.main()

            with self.assertRaises(ValueError):
                with patch.object(
                    sys,
                    "argv",
                    [
                        "train.py",
                        "--data",
                        str(data_path),
                        "--output-dir",
                        str(cgnn_run_dir),
                        "--resume",
                        str(cgnn_run_dir / "last.pt"),
                        "--model",
                        "bilstm",
                        "--epochs",
                        "3",
                        "--device",
                        "cpu",
                    ],
                ):
                    train.main()

            # 3. 评估 CGNN 检查点：仅传 --model cgnn 或省去 --config 均可正常评估，误传 --model bilstm 必报错。
            val_cgnn_dir = root / "val_cgnn"
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(cgnn_run_dir / "best.pt"),
                    "--splits",
                    str(cgnn_run_dir / "splits.npz"),
                    "--model",
                    "cgnn",
                    "--output-dir",
                    str(val_cgnn_dir),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                ],
            ):
                validate.main()
            cgnn_summary = json.loads(
                (val_cgnn_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(cgnn_summary["architecture"], LEGACY_CNN_ARCHITECTURE)

            val_auto_dir = root / "val_cgnn_auto"
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(cgnn_run_dir / "best.pt"),
                    "--splits",
                    str(cgnn_run_dir / "splits.npz"),
                    "--output-dir",
                    str(val_auto_dir),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                ],
            ):
                validate.main()
            auto_summary = json.loads(
                (val_auto_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(auto_summary["architecture"], LEGACY_CNN_ARCHITECTURE)

            with self.assertRaises(ValueError):
                with patch.object(
                    sys,
                    "argv",
                    [
                        "validate.py",
                        "--data",
                        str(data_path),
                        "--checkpoint",
                        str(cgnn_run_dir / "best.pt"),
                        "--splits",
                        str(cgnn_run_dir / "splits.npz"),
                        "--model",
                        "bilstm",
                        "--output-dir",
                        str(root / "val_mismatch"),
                        "--device",
                        "cpu",
                        "--num-workers",
                        "0",
                    ],
                ):
                    validate.main()

            # 4. 星座导出与推理脚本在省去 --config 时通过 --model cgnn 正常工作。
            constellation_path = root / "cgnn_constellation.mat"
            with patch.object(
                sys,
                "argv",
                [
                    "export_constellation.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(cgnn_run_dir / "best.pt"),
                    "--splits",
                    str(cgnn_run_dir / "splits.npz"),
                    "--model",
                    "cgnn",
                    "--output",
                    str(constellation_path),
                    "--device",
                    "cpu",
                    "--max-samples",
                    "2",
                ],
            ):
                export_constellation.main()
            self.assertTrue(constellation_path.is_file())

            infer_path = root / "cgnn_infer.mat"
            with patch.object(
                sys,
                "argv",
                [
                    "infer.py",
                    "--input",
                    str(inference_data_path),
                    "--checkpoint",
                    str(cgnn_run_dir / "best.pt"),
                    "--model",
                    "cgnn",
                    "--output",
                    str(infer_path),
                    "--device",
                    "cpu",
                ],
            ):
                infer.main()
            self.assertTrue(infer_path.is_file())

            # 5. 从 CGNN 配置通过 --model bilstm 切回训练与评估 BiLSTM 模型。
            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--config",
                    str(cgnn_run_dir / "config.json"),
                    "--model",
                    "bilstm",
                    "--output-dir",
                    str(bilstm_run_dir),
                    "--device",
                    "cpu",
                ],
            ):
                train.main()
            val_bilstm_dir = root / "val_bilstm"
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(bilstm_run_dir / "best.pt"),
                    "--splits",
                    str(bilstm_run_dir / "splits.npz"),
                    "--model",
                    "bilstm",
                    "--output-dir",
                    str(val_bilstm_dir),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                ],
            ):
                validate.main()
            bilstm_summary = json.loads(
                (val_bilstm_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(bilstm_summary["architecture"], AXIAL_RBLSTM_ARCHITECTURE)

            # 6. 验证参数统计脚本通过 --model 选择两套预设模型。
            cgnn_stats = root / "cgnn_params.json"
            bilstm_stats = root / "bilstm_params.json"
            with patch.object(
                sys, "argv", ["count_model_params.py", "--model", "cgnn", "--json", str(cgnn_stats)]
            ):
                count_model_params.main()
            with patch.object(
                sys, "argv", ["count_model_params.py", "--model", "bilstm", "--json", str(bilstm_stats)]
            ):
                count_model_params.main()
            self.assertEqual(
                json.loads(cgnn_stats.read_text(encoding="utf-8"))["architecture"],
                LEGACY_CNN_ARCHITECTURE,
            )
            self.assertEqual(
                json.loads(bilstm_stats.read_text(encoding="utf-8"))["architecture"],
                AXIAL_RBLSTM_ARCHITECTURE,
            )

    def test_dynamic_batch_sampler_symbol_buckets_and_budget_updates(self) -> None:
        """验证混符号分片按 (S, RB) 精确分桶、动态预算调整及 CGNN 预设配批档位。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard_s4 = root / "s4.h5"
            shard_s8 = root / "s8.h5"
            create_dataset(shard_s4, axis_order="python")

            # 构造 S=8 的第二个分片，与 S=4 分片联合加载，验证按 (num_symbols, num_rbs) 分桶。
            with h5py.File(shard_s4, "r") as src, h5py.File(shard_s8, "w") as dst:
                dst.attrs["axis_order"] = "python"
                for name, ds in src.items():
                    data = ds[()]
                    if data.ndim >= 4:
                        data = np.concatenate([data, data], axis=1)
                    dst.create_dataset(name, data=data)

            dataset = MatlabH5Dataset([shard_s4, shard_s8], max_bits_per_symbol=4)
            try:
                indices = np.arange(len(dataset), dtype=np.int64)
                sampler = ResourceGridBatchSampler(
                    dataset,
                    indices,
                    batch_size=16,
                    shuffle=False,
                    max_rbs_per_batch=4,
                    max_batch_size=8,
                )
                # S=8 为最大符号数（参考尺度），S=4 折算后应获得 2 倍批大小。
                self.assertEqual(sampler.max_symbols, 8)
                self.assertEqual(sampler.bucket_batch_size(2, num_symbols=8), 2)
                self.assertEqual(sampler.bucket_batch_size(2, num_symbols=4), 4)
                self.assertEqual(sampler.bucket_batch_size(1, num_symbols=8), 4)
                self.assertEqual(sampler.bucket_batch_size(1, num_symbols=4), 8)

                batches = list(sampler)
                self.assertEqual(len(batches), len(sampler))
                self.assertEqual(sorted(i for b in batches for i in b), indices.tolist())
                # 同一批次内所有样本的 OFDM 符号数与 RB 数均须一致，不发生跨符号补零。
                for batch in batches:
                    shapes = {
                        (int(dataset[i]["rx_grid"].shape[0]), int(dataset.metadata["num_rbs"][i]))
                        for i in batch
                    }
                    self.assertEqual(len(shapes), 1)

                # 验证运行期动态更新与按比例退避预算。
                sampler.update_budget(max_rbs_per_batch=2)
                self.assertEqual(sampler.bucket_batch_size(2, num_symbols=8), 1)
                self.assertEqual(sampler.bucket_batch_size(2, num_symbols=4), 2)
                scaled = sampler.scale_budget(0.5)
                self.assertEqual(scaled, 1)
                self.assertEqual(sampler.max_rbs_per_batch, 1)

                # 验证 CGNN 预设配置 (max_rbs_per_batch=1200, cap=128) 在五档 RB 上安全映射。
                cgnn_cfg = load_config(get_preset_config_path("cgnn"))
                self.assertEqual(cgnn_cfg["training"]["max_rbs_per_batch"], 1200)
                cgnn_sampler = ResourceGridBatchSampler(
                    dataset,
                    indices,
                    batch_size=int(cgnn_cfg["training"]["batch_size"]),
                    shuffle=False,
                    max_rbs_per_batch=int(cgnn_cfg["training"]["max_rbs_per_batch"]),
                    max_batch_size=int(cgnn_cfg["training"]["max_batch_size"]),
                )
                expected_cgnn = {10: 120, 52: 23, 106: 11, 132: 9, 273: 4}
                for num_rbs, expected_bs in expected_cgnn.items():
                    self.assertEqual(cgnn_sampler.bucket_batch_size(num_rbs), expected_bs)
            finally:
                dataset.close()

    def test_oom_recovery_micro_batch_split_and_exact_metrics(self) -> None:
        """验证 run_epoch 在触发 OOM 时自动微批次拆分梯度累计，且不重复统计指标。"""
        torch.manual_seed(7)
        base_model = NeuralPDSCHReceiver(
            max_bits_per_symbol=4,
            hidden_channels=8,
            condition_channels=4,
            pilot_channels=4,
            num_iterations=1,
            max_num_rbs=2,
            supported_qm=[2, 4],
            deep_supervision=True,
        )

        class OOMInjectedWrapper(torch.nn.Module):
            """在批次大小大于阈值时模拟 CUDA OOM 的包装模型。"""

            def __init__(self, inner: torch.nn.Module, max_allowed_bs: int) -> None:
                super().__init__()
                self.inner = inner
                self.max_allowed_bs = max_allowed_bs
                self.seen_batch_sizes: list[int] = []

            def forward(self, rx_grid: torch.Tensor, *args, **kwargs):
                bs = int(rx_grid.shape[0])
                self.seen_batch_sizes.append(bs)
                if bs > self.max_allowed_bs:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
                return self.inner(rx_grid, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temporary:
            data_path = Path(temporary) / "synthetic.h5"
            create_dataset(data_path)
            dataset = MatlabH5Dataset(data_path, max_bits_per_symbol=4)
            try:
                # 仅取相同 num_rbs=2 的 6 个样本，构造批大小为 4 与 2 的加载器。
                rb2_indices = np.where(dataset.metadata["num_rbs"] == 2)[0]
                sampler = ResourceGridBatchSampler(
                    dataset, rb2_indices, batch_size=4, shuffle=False
                )
                loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=padded_collate)
                criterion = ReceiverLoss()

                # 先在无 OOM 模式下记录评估期精确总比特数作基线对照。
                ref_metrics = run_epoch(
                    base_model,
                    loader,
                    criterion,
                    torch.device("cpu"),
                    oom_recovery=False,
                )

                # 启用 OOM 注入：B=4 失败后自动拆分为 micro_bs=2 梯度累计并完成训练。
                wrapped = OOMInjectedWrapper(base_model, max_allowed_bs=2)
                optimizer = torch.optim.AdamW(wrapped.parameters(), lr=1e-3)
                oom_state: dict[str, int] = {}
                train_metrics = run_epoch(
                    wrapped,
                    loader,
                    criterion,
                    torch.device("cpu"),
                    optimizer=optimizer,
                    oom_recovery=True,
                    oom_state=oom_state,
                )
                self.assertEqual(oom_state["oom_events"], 1)
                self.assertEqual(oom_state["recommended_max_rbs"], 4)
                self.assertEqual(train_metrics["bit_count"], ref_metrics["bit_count"])
                self.assertIn(4, wrapped.seen_batch_sizes)
                self.assertIn(2, wrapped.seen_batch_sizes)
                self.assertTrue(np.isfinite(train_metrics["loss"]))
            finally:
                dataset.close()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable for VRAM calibration test")
    def test_cuda_vram_calibration_clamps_cgnn_budget(self) -> None:
        """验证 CUDA 显存探测可准确识别 CGNN 显存开销、自动钳位过高预算且不修改权重。"""
        device = torch.device("cuda")
        cfg = load_config(get_preset_config_path("cgnn"))
        model = build_receiver(cfg["model"]).to(device)
        criterion = ReceiverLoss(**cfg["loss"])
        before_weights = [param.detach().clone() for param in model.parameters()]

        report = calibrate_max_rbs_per_batch(
            model,
            criterion,
            device,
            max_num_rbs=273,
            num_symbols=14,
            configured_max_rbs=2730,
            amp_enabled=True,
            vram_budget_fraction=0.80,
        )
        # 探测不得修改任何模型权重，且结束后不应残留梯度。
        for before, after in zip(before_weights, model.parameters()):
            torch.testing.assert_close(before, after)
            self.assertIsNone(after.grad)
        self.assertGreater(report["mb_per_rb"], 10.0)
        self.assertGreaterEqual(report["max_rbs_per_batch"], 1)
        if report["total_gb"] <= 40.0:
            self.assertTrue(report["clamped"])
            self.assertLess(report["max_rbs_per_batch"], 2730)

        # 用校准后得到的 273-RB 批大小真实跑一步前向+反传，验证不发生 OOM。
        bs_273 = max(1, int(report["max_rbs_per_batch"]) // 273)
        subcarriers = 273 * 12
        rx = torch.randn(bs_273, 14, subcarriers, 2, 2, device=device)
        dmrs = torch.zeros(bs_273, 14, subcarriers, 2, 2, device=device)
        dmrs_mask = torch.zeros(bs_273, 14, subcarriers, 2, dtype=torch.bool, device=device)
        dmrs_mask[:, [2, 11], 0::2, 0] = True
        dmrs_mask[:, [2, 11], 1::2, 1] = True
        dmrs[..., 0][dmrs_mask] = 1.0
        data_mask = ~dmrs_mask
        batch = {
            "rx_grid": rx,
            "dmrs_grid": dmrs,
            "dmrs_mask": dmrs_mask,
            "data_mask": data_mask,
            "tx_symbols": torch.randn(bs_273, 14, subcarriers, 2, 2, device=device),
            "coded_bits": torch.randint(0, 2, (bs_273, 14, subcarriers, 2, 10), device=device).float(),
            "ideal_channel": torch.randn(bs_273, 14, subcarriers, 2, 2, 2, device=device),
            "qm": torch.tensor(
                [[2, 4, 6, 8, 10][i % 5] for i in range(bs_273)],
                dtype=torch.long,
                device=device,
            ),
            "code_rate": torch.full((bs_273,), 0.5, device=device),
            "num_rbs": torch.full((bs_273,), 273, dtype=torch.long, device=device),
            "noise_var": torch.full((bs_273,), 0.05, device=device),
        }
        model.train()
        with torch.autocast("cuda", dtype=torch.float16, enabled=True):
            outputs = model(
                batch["rx_grid"],
                batch["dmrs_grid"],
                batch["dmrs_mask"],
                batch["noise_var"],
                batch["data_mask"],
                batch["qm"],
                batch["code_rate"],
                batch["num_rbs"],
            )
            loss = criterion(outputs, batch)["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    def test_v5_hybrid_local_conv_topology_padding_isolation_and_truncation(self) -> None:
        """验证 V5 精准局部混合卷积的拓扑结构、NHWC 布局、变长 RB 零补零污染、深监督与推理截断。"""
        torch.manual_seed(2027)
        preset_cfg = load_config(get_preset_config_path("bilstm"))
        self.assertTrue(preset_cfg["model"].get("use_local_conv"))

        model = build_receiver(
            {
                "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                "max_bits_per_symbol": 10,
                "hidden_channels": 16,
                "condition_channels": 8,
                "pilot_channels": 8,
                "pilot_rb_subcarrier_dim": 4,
                "pilot_rb_lstm_hidden": 8,
                "pilot_time_lstm_hidden": 4,
                "num_blocks": 2,
                "time_lstm_hidden": 8,
                "rb_subcarrier_dim": 4,
                "rb_lstm_hidden": 16,
                "rb_lstm_layers": 1,
                "layer_lstm_hidden": 8,
                "layer_lstm_layers": 1,
                "max_num_rbs": 275,
                "supported_qm": [2, 4, 6, 8, 10],
                "use_num_rbs_condition": False,
                "gradient_checkpointing": False,
                "deep_supervision": True,
                "use_local_conv": True,
            }
        )
        self.assertIsInstance(model, AxialRBLSTMReceiver)
        self.assertTrue(model.use_local_conv)

        # 1. 核验 V5 精修版各子模块拓扑与 NHWC (channels_last) 权重布局。
        self.assertIsInstance(model.pilot_encoder.in_proj, LocalConvPilotInProj)
        self.assertIsInstance(model.pilot_encoder.in_proj.base_proj, torch.nn.Linear)
        self.assertIsInstance(model.pilot_encoder.in_proj.conv1, MaskedDepthwiseSeparableConv2d)
        self.assertIsInstance(model.pilot_encoder.in_proj.conv2, MaskedDepthwiseSeparableConv2d)
        self.assertIsNone(model.pilot_encoder.freq_rb_bilstm.local_freq_conv)
        for init_mod in model.state_inits.values():
            # P1 精修：state_inits 保持纯逐 RE MLP，杜绝 3x3 卷积混叠相邻 RE 的随机 QAM 数据符号。
            self.assertFalse(
                any(isinstance(m, torch.nn.Conv2d) for m in init_mod.modules())
            )
        for block in model.blocks:
            self.assertIsInstance(
                block.freq_rb_bilstm.local_freq_conv, MaskedDepthwiseSeparableConv2d
            )
            self.assertEqual(
                block.freq_rb_bilstm.local_freq_conv.depthwise.kernel_size, (1, 3)
            )
            self.assertFalse(
                any(isinstance(m, torch.nn.Conv2d) for m in block.time_bilstm.modules())
            )
            self.assertFalse(
                any(isinstance(m, torch.nn.Conv2d) for m in block.layer_bilstm.modules())
            )
        for head in model.symbol_heads.values():
            self.assertIsInstance(head, PointwiseHead)
        for head in model.bit_heads.values():
            self.assertIsInstance(head, PointwiseHead)
        self.assertIsInstance(model.channel_head, LocalConvHead)
        self.assertFalse(
            any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())
        )
        for mod in model.modules():
            if isinstance(mod, torch.nn.Conv2d):
                self.assertTrue(
                    mod.weight.is_contiguous(memory_format=torch.channels_last)
                )

        # 2. 混合 RB、混合符号、全 5 种调制阶数下的严格补零隔离（前向误差 < 1e-5，补零位严格为 0）。
        model.eval()
        specs = [(4, 1, 2), (6, 2, 4), (4, 3, 6), (6, 2, 8), (6, 4, 10)]
        max_s = max(s for s, _, _ in specs)
        max_rbs = max(r for _, r, _ in specs)
        max_k = max_rbs * 12
        batch_size = len(specs)

        rx = torch.zeros(batch_size, max_s, max_k, 2, 2)
        dmrs = torch.zeros(batch_size, max_s, max_k, 2, 2)
        dmrs_mask = torch.zeros(batch_size, max_s, max_k, 2, dtype=torch.bool)
        data_mask = torch.zeros(batch_size, max_s, max_k, 2, dtype=torch.bool)
        tx = torch.zeros(batch_size, max_s, max_k, 2, 2)
        ideal_h = torch.zeros(batch_size, max_s, max_k, 2, 2, 2)
        coded_bits = torch.zeros(batch_size, max_s, max_k, 2, 10)
        qm = torch.tensor([q for _, _, q in specs], dtype=torch.long)
        code_rate = torch.full((batch_size,), 0.5)
        num_rbs = torch.tensor([r for _, r, _ in specs], dtype=torch.long)
        noise_var = torch.full((batch_size,), 0.1)

        for idx, (sym, rbs, order) in enumerate(specs):
            k_len = rbs * 12
            rx[idx, :sym, :k_len] = torch.randn(sym, k_len, 2, 2)
            dmrs_mask[idx, 1, 0:k_len:2, 0] = True
            dmrs_mask[idx, 1, 1:k_len:2, 1] = True
            dmrs[idx, :sym, :k_len, :, 0][dmrs_mask[idx, :sym, :k_len]] = 1.0
            data_mask[idx, :sym, :k_len] = ~dmrs_mask[idx, :sym, :k_len]
            tx[idx, :sym, :k_len] = torch.randn(sym, k_len, 2, 2)
            ideal_h[idx, :sym, :k_len, 0, 0, 0] = 1.0
            ideal_h[idx, :sym, :k_len, 1, 1, 0] = 1.0
            coded_bits[idx, :sym, :k_len, :, :order] = torch.randint(
                0, 2, (sym, k_len, 2, order), dtype=torch.float32
            )

        with torch.no_grad():
            padded_out = model(
                rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
            )
            s0, r0, _ = specs[0]
            k0 = r0 * 12
            single_out = model(
                rx[0:1, :s0, :k0],
                dmrs[0:1, :s0, :k0],
                dmrs_mask[0:1, :s0, :k0],
                noise_var[0:1],
                data_mask[0:1, :s0, :k0],
                qm[0:1],
                code_rate[0:1],
                num_rbs[0:1],
            )
            # 同时验证推理截断（num_iterations=1）输出与全轮首轮读出一致。
            all_eval = model(
                rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs,
                return_all_iterations=True,
            )
            trunc_1 = model(
                rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs,
                num_iterations=1,
            )

        for key in ("equalized_symbols", "bit_logits", "log_symbol_var", "refined_channel"):
            torch.testing.assert_close(
                padded_out[key][0:1, :s0, :k0],
                single_out[key],
                atol=1e-5,
                rtol=1e-5,
            )
            self.assertEqual(float(padded_out[key][0, :, k0:].abs().max()), 0.0)
            self.assertEqual(float(padded_out[key][0, s0:, :].abs().max()), 0.0)
            torch.testing.assert_close(
                trunc_1[key], all_eval["iteration_outputs"][0][key], atol=1e-6, rtol=1e-6
            )

        # 3. 补零区注入极端干扰值 ±1e4，开启梯度检查点与深监督，验证反向梯度零泄漏。
        model.train()
        model.gradient_checkpointing = True
        rx_grad = rx.clone()
        rx_grad[0, :, k0:] = 1e4
        rx_grad[0, s0:, :] = -1e4
        rx_grad.requires_grad_(True)
        train_out = model(
            rx_grad, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
        )
        self.assertEqual(len(train_out["iteration_outputs"]), 2)
        batch = {
            "rx_grid": rx_grad,
            "dmrs_grid": dmrs,
            "dmrs_mask": dmrs_mask,
            "data_mask": data_mask,
            "tx_symbols": tx,
            "coded_bits": coded_bits,
            "ideal_channel": ideal_h,
            "qm": qm,
            "code_rate": code_rate,
            "num_rbs": num_rbs,
            "noise_var": noise_var,
        }
        losses = ReceiverLoss()(train_out, batch)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        self.assertEqual(float(rx_grad.grad[0, :, k0:].abs().max()), 0.0)
        self.assertEqual(float(rx_grad.grad[0, s0:, :].abs().max()), 0.0)
        self.assertTrue(
            all(
                param.grad is not None and torch.isfinite(param.grad).all()
                for param in model.parameters()
            )
        )

        # 4. 验证开启全分辨率频域局部卷积旁路的 FrequencyRBBiLSTM 快路径与 packed 路径等价。
        rb_block = FrequencyRBBiLSTM(
            hidden_channels=8,
            rb_subcarrier_dim=4,
            rb_lstm_hidden=8,
            rb_lstm_layers=1,
            use_local_freq_conv=True,
        )
        x_fast = torch.randn(2, 2, 4, 36, 8, requires_grad=True)
        x_packed = x_fast.detach().clone().requires_grad_(True)
        am = torch.ones(2, 1, 4, 36, 1)
        vrm = torch.ones(2, 3, dtype=torch.bool)
        rbl = torch.full((2,), 3, dtype=torch.long)
        out_fast = rb_block(x_fast, am, rb_lengths_cpu=None, valid_rb_mask=vrm)
        out_packed = rb_block(x_packed, am, rb_lengths_cpu=rbl, valid_rb_mask=vrm)
        torch.testing.assert_close(out_fast, out_packed, atol=1e-5, rtol=1e-5)
        out_fast.square().mean().backward()
        g_fast = x_fast.grad.detach().clone()
        rb_block.zero_grad(set_to_none=True)
        out_packed.square().mean().backward()
        torch.testing.assert_close(g_fast, x_packed.grad, atol=1e-5, rtol=1e-5)

        # 5. P1 物理隔离验证：对纯数据 RE 的 rx_grid 施加保功率 90° 旋转（保持 RMS 完全不变），
        #    pilot_encoder 输出必须严格不受任何数据符号扰动；单数据 RE 扰动不得串扰至其他 RE 的 State0。
        model.eval()
        captured_pilot: list[torch.Tensor] = []
        captured_state0: list[torch.Tensor] = []
        h_pilot = model.pilot_encoder.register_forward_hook(
            lambda _m, _i, out: captured_pilot.append(out.detach().clone())
        )
        h_state = model.state_inits["2"].register_forward_hook(
            lambda _m, _i, out: captured_state0.append(out.detach().clone())
        )
        try:
            rx_rot_all = rx.clone()
            pure_data_re = (~dmrs_mask.any(dim=-1)) & data_mask.any(dim=-1)
            re_part = rx_rot_all[..., 0].clone()
            im_part = rx_rot_all[..., 1].clone()
            rx_rot_all[..., 0] = torch.where(pure_data_re[..., None], -im_part, re_part)
            rx_rot_all[..., 1] = torch.where(pure_data_re[..., None], re_part, im_part)

            # 仅对样本 0 的单个数据 RE (s=0, k=0) 做保功率取反，检验 state_inits 无邻域串扰。
            rx_rot_one = rx.clone()
            self.assertTrue(bool(pure_data_re[0, 0, 0]))
            rx_rot_one[0, 0, 0] = -rx_rot_one[0, 0, 0]

            with torch.no_grad():
                _ = model(rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs)
                _ = model(rx_rot_all, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs)
                _ = model(rx_rot_one, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs)
        finally:
            h_pilot.remove()
            h_state.remove()

        # 全部数据 RE 符号翻转对导频分支输出的影响必须严格为零。
        torch.testing.assert_close(captured_pilot[0], captured_pilot[1], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(captured_pilot[0], captured_pilot[2], atol=1e-6, rtol=1e-6)
        # 仅翻转 (s=0, k=0) 时，样本 0 在 (s=0, k=0) 自身 State0 应变化，但所有其他 RE 的 State0 必须严格不变。
        state0_diff = (captured_state0[0] - captured_state0[2]).abs()
        self.assertGreater(float(state0_diff[0, :, 0, 0].max()), 1e-4)
        state0_diff_others = state0_diff.clone()
        state0_diff_others[0, :, 0, 0] = 0.0
        self.assertEqual(float(state0_diff_others.max()), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable for V5 AMP test")
    def test_v5_hybrid_local_conv_cuda_amp_and_sparse_routing(self) -> None:
        """验证 V5 在 CUDA FP16 AMP 与异构调制稀疏路由下的前向、反向与梯度隔离。"""
        device = torch.device("cuda")
        model = build_receiver(
            {
                "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                "max_bits_per_symbol": 10,
                "hidden_channels": 16,
                "condition_channels": 8,
                "pilot_channels": 8,
                "pilot_rb_subcarrier_dim": 4,
                "pilot_rb_lstm_hidden": 8,
                "pilot_time_lstm_hidden": 4,
                "num_blocks": 2,
                "time_lstm_hidden": 8,
                "rb_subcarrier_dim": 4,
                "rb_lstm_hidden": 16,
                "rb_lstm_layers": 1,
                "layer_lstm_hidden": 8,
                "layer_lstm_layers": 1,
                "max_num_rbs": 275,
                "supported_qm": [2, 4, 6, 8, 10],
                "use_num_rbs_condition": False,
                "gradient_checkpointing": True,
                "deep_supervision": True,
                "use_local_conv": True,
            }
        ).to(device)
        batch_size, symbols, rbs = 2, 14, 10
        subcarriers = rbs * 12
        rx = torch.randn(batch_size, symbols, subcarriers, 2, 2, device=device)
        dmrs = torch.zeros(batch_size, symbols, subcarriers, 2, 2, device=device)
        dmrs_mask = torch.zeros(
            batch_size, symbols, subcarriers, 2, dtype=torch.bool, device=device
        )
        dmrs_mask[:, [2, 11], 0::2, 0] = True
        dmrs_mask[:, [2, 11], 1::2, 1] = True
        dmrs[..., 0][dmrs_mask] = 1.0
        data_mask = ~dmrs_mask
        batch = {
            "rx_grid": rx,
            "dmrs_grid": dmrs,
            "dmrs_mask": dmrs_mask,
            "data_mask": data_mask,
            "tx_symbols": torch.randn(batch_size, symbols, subcarriers, 2, 2, device=device),
            "coded_bits": torch.randint(
                0, 2, (batch_size, symbols, subcarriers, 2, 10), device=device
            ).float(),
            "ideal_channel": torch.randn(
                batch_size, symbols, subcarriers, 2, 2, 2, device=device
            ),
            "qm": torch.tensor([4, 10], dtype=torch.long, device=device),
            "code_rate": torch.full((batch_size,), 0.6, device=device),
            "num_rbs": torch.tensor([6, 10], dtype=torch.long, device=device),
            "noise_var": torch.full((batch_size,), 0.05, device=device),
        }
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = model(
                batch["rx_grid"],
                batch["dmrs_grid"],
                batch["dmrs_mask"],
                batch["noise_var"],
                batch["data_mask"],
                batch["qm"],
                batch["code_rate"],
                batch["num_rbs"],
            )
            loss = ReceiverLoss()(outputs, batch)["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        unrouted_params: set[int] = set()
        for group_name in ("state_inits", "symbol_heads", "bit_heads"):
            module_dict = getattr(model, group_name)
            for routed_key in ("4", "10"):
                self.assertTrue(
                    all(
                        param.grad is not None and torch.isfinite(param.grad).all()
                        for param in module_dict[routed_key].parameters()
                    )
                )
            for skipped_key in ("2", "6", "8"):
                for param in module_dict[skipped_key].parameters():
                    unrouted_params.add(id(param))
                    self.assertIsNone(param.grad)
        self.assertTrue(
            all(
                param.grad is not None and torch.isfinite(param.grad).all()
                for param in model.parameters()
                if id(param) not in unrouted_params
            )
        )

    def test_json5_config_parsing_and_preset_compatibility(self) -> None:
        """验证内置 JSON5 解析器对注释、尾随逗号、扩展语法及仓库预设配置的兼容性。"""
        sample = """
        /* 顶部块注释，包含 // 与 "引号" */
        {
          // 单行注释
          unquoted_key: 'single // not a comment /* still string */',
          "quoted": "line1\\\nline2",
          numbers: [+42, -0.5, .25, 5., 0x10, 1e-3,],
          flags: [true, false, null,], // 尾随逗号 + 行尾注释
        }
        """
        parsed = loads_json5(sample)
        self.assertEqual(
            parsed,
            {
                "unquoted_key": "single // not a comment /* still string */",
                "quoted": "line1line2",
                "numbers": [42, -0.5, 0.25, 5.0, 16, 1e-3],
                "flags": [True, False, None],
            },
        )
        with self.assertRaises(ValueError):
            loads_json5("/* unterminated comment")
        with self.assertRaises(ValueError):
            loads_json5('{"a": 01}')

        # 确认两份带 JSON5 中文注释的内置预设配置均可完整加载且字段类型无误。
        bilstm_cfg = load_config(get_preset_config_path("bilstm"))
        cgnn_cfg = load_config(get_preset_config_path("cgnn"))
        self.assertEqual(bilstm_cfg["model"]["architecture"], AXIAL_RBLSTM_ARCHITECTURE)
        self.assertEqual(bilstm_cfg["training"]["max_rbs_per_batch"], 2730)
        self.assertEqual(cgnn_cfg["model"]["architecture"], LEGACY_CNN_ARCHITECTURE)
        self.assertEqual(cgnn_cfg["training"]["max_rbs_per_batch"], 1200)

    def test_default_bilstm_32_aligned_dims_and_force_fp32_toggle(self) -> None:
        """验证默认 BiLSTM 预设隐维均为 32 对齐安全尺寸，且 force_fp32_lstm 开关正确下发。"""
        preset = load_config(get_preset_config_path("bilstm"))["model"]
        for key, expected in (
            ("pilot_rb_lstm_hidden", 64),
            ("pilot_time_lstm_hidden", 32),
            ("time_lstm_hidden", 64),
            ("rb_lstm_hidden", 96),
            ("layer_lstm_hidden", 64),
        ):
            self.assertEqual(preset[key], expected)
            self.assertEqual(preset[key] % 32, 0)

        model = AxialRBLSTMReceiver(
            hidden_channels=16,
            condition_channels=8,
            pilot_channels=8,
            pilot_rb_subcarrier_dim=2,
            pilot_rb_lstm_hidden=16,
            pilot_time_lstm_hidden=16,
            num_blocks=2,
            time_lstm_hidden=16,
            rb_subcarrier_dim=4,
            rb_lstm_hidden=16,
            layer_lstm_hidden=16,
            use_local_conv=True,
        )
        self.assertFalse(model.force_fp32_lstm)
        model.set_force_fp32_lstm(True)
        self.assertTrue(model.force_fp32_lstm)
        self.assertTrue(model.pilot_encoder.freq_rb_bilstm.force_fp32_lstm)
        self.assertTrue(model.pilot_encoder.time_bilstm.force_fp32_lstm)
        for block in model.blocks:
            self.assertTrue(block.time_bilstm.force_fp32_lstm)
            self.assertTrue(block.freq_rb_bilstm.force_fp32_lstm)
            self.assertTrue(block.layer_bilstm.force_fp32_lstm)

        # CPU 模式下 AMP 一致性校验应安全跳过且不报错。
        cpu_check = verify_amp_fp32_consistency(
            model, torch.device("cpu"), amp_enabled=True, auto_fallback=False
        )
        self.assertFalse(cpu_check["checked"])
        self.assertTrue(cpu_check["passed"])

    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA unavailable for AMP vs FP32 consistency test"
    )
    def test_default_axial_rblstm_cuda_amp_fp32_consistency_and_fallback(self) -> None:
        """验证默认 32 对齐预设在 CUDA AMP FP16 与 FP32 下严格一致，且异常隐维可被自动保护。"""
        device = torch.device("cuda")
        torch.manual_seed(2026)
        preset_cfg = load_config(get_preset_config_path("bilstm"))["model"]
        default_model = build_receiver(preset_cfg).to(device).eval()

        # 1. 默认 32 对齐预设必须在不触发回退的前提下直接通过严格 AMP vs FP32 一致性自检。
        report = verify_amp_fp32_consistency(
            default_model,
            device,
            max_num_rbs=2,
            num_symbols=14,
            amp_enabled=True,
            max_lstm_tol=0.01,
            max_output_tol=0.02,
            auto_fallback=False,
        )
        self.assertTrue(report["checked"])
        self.assertTrue(report["passed"])
        self.assertFalse(report["fallback_applied"])
        self.assertLess(report["max_lstm_diff"], 0.01)
        self.assertLess(report["max_output_diff"], 0.02)

        # 2. 反向传播梯度一致性检查：验证 AMP FP16 反传梯度与 FP32 参考无显著偏离。
        default_model.train()
        batch_size, symbols, rbs = 2, 14, 2
        subcarriers = rbs * 12
        rx = torch.randn(batch_size, symbols, subcarriers, 2, 2, device=device)
        dmrs_mask = torch.zeros(
            batch_size, symbols, subcarriers, 2, dtype=torch.bool, device=device
        )
        dmrs_mask[:, [2, 11], 0::2, 0] = True
        dmrs_mask[:, [2, 11], 1::2, 1] = True
        dmrs = torch.zeros(batch_size, symbols, subcarriers, 2, 2, device=device)
        dmrs[..., 0][dmrs_mask] = 1.0
        data_mask = ~dmrs_mask
        batch = {
            "rx_grid": rx,
            "dmrs_grid": dmrs,
            "dmrs_mask": dmrs_mask,
            "data_mask": data_mask,
            "tx_symbols": torch.randn(batch_size, symbols, subcarriers, 2, 2, device=device),
            "coded_bits": torch.randint(
                0, 2, (batch_size, symbols, subcarriers, 2, 10), device=device
            ).float(),
            "ideal_channel": torch.randn(
                batch_size, symbols, subcarriers, 2, 2, 2, device=device
            ),
            "qm": torch.tensor([4, 10], dtype=torch.long, device=device),
            "code_rate": torch.full((batch_size,), 0.5, device=device),
            "num_rbs": torch.full((batch_size,), rbs, dtype=torch.long, device=device),
            "noise_var": torch.full((batch_size,), 0.05, device=device),
        }
        criterion = ReceiverLoss()

        default_model.zero_grad(set_to_none=True)
        out_fp32 = default_model(
            batch["rx_grid"],
            batch["dmrs_grid"],
            batch["dmrs_mask"],
            batch["noise_var"],
            batch["data_mask"],
            batch["qm"],
            batch["code_rate"],
            batch["num_rbs"],
        )
        loss_fp32 = criterion(out_fp32, batch)["loss"]
        loss_fp32.backward()
        grad_fp32 = default_model.blocks[0].time_bilstm.lstm.weight_hh_l0.grad.detach().clone()

        default_model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out_amp = default_model(
                batch["rx_grid"],
                batch["dmrs_grid"],
                batch["dmrs_mask"],
                batch["noise_var"],
                batch["data_mask"],
                batch["qm"],
                batch["code_rate"],
                batch["num_rbs"],
            )
            loss_amp = criterion(out_amp, batch)["loss"]
        loss_amp.backward()
        grad_amp = default_model.blocks[0].time_bilstm.lstm.weight_hh_l0.grad.detach().clone()
        rel_grad_diff = float(
            (grad_amp - grad_fp32).abs().max().item()
            / max(float(grad_fp32.abs().max().item()), 1e-6)
        )
        self.assertLess(rel_grad_diff, 0.02)

        # 3. 验证 force_fp32_lstm=True 与 auto_fallback=True 在非 32 对齐隐维 (48/80) 下均能保证一致性。
        legacy_dim_cfg = dict(preset_cfg)
        legacy_dim_cfg.update(
            {
                "pilot_rb_lstm_hidden": 48,
                "pilot_time_lstm_hidden": 24,
                "time_lstm_hidden": 48,
                "rb_lstm_hidden": 80,
                "layer_lstm_hidden": 48,
            }
        )
        legacy_model = build_receiver(legacy_dim_cfg).to(device).eval()
        # 显式开启 force_fp32_lstm 时，逐 nn.LSTM 同输入隔离偏差必须严格为 0.0。
        legacy_model.set_force_fp32_lstm(True)
        guarded_report = verify_amp_fp32_consistency(
            legacy_model,
            device,
            max_num_rbs=2,
            num_symbols=14,
            amp_enabled=True,
            max_lstm_tol=0.01,
            max_output_tol=0.02,
            auto_fallback=False,
        )
        self.assertTrue(guarded_report["passed"])
        self.assertEqual(guarded_report["max_lstm_diff"], 0.0)
        self.assertLess(guarded_report["max_output_diff"], 0.01)

        # 关闭保护并以 auto_fallback=True 校验：在存在 cuDNN 48/80 异常的卡上应自动回退并通过。
        legacy_model.set_force_fp32_lstm(False)
        auto_report = verify_amp_fp32_consistency(
            legacy_model,
            device,
            max_num_rbs=2,
            num_symbols=14,
            amp_enabled=True,
            max_lstm_tol=0.02,
            max_output_tol=0.05,
            auto_fallback=True,
        )
        self.assertTrue(auto_report["passed"])
        if auto_report["fallback_applied"]:
            self.assertTrue(legacy_model.force_fp32_lstm)
            self.assertGreater(auto_report["initial_max_lstm_diff"], 0.02)
            self.assertEqual(auto_report["max_lstm_diff"], 0.0)

        # 4. 模拟断点续训场景（已训练模型 bit_logits 幅值高达 ±90 且权重放大）：
        #    健康的 32 对齐模型不得因高幅值 LLR 的正常 FP16 ULP 精度误触发回退或报错，
        #    而非 32 对齐旧检查点在自动回退至 force_fp32_lstm=True 后也必须稳定通过。
        with torch.no_grad():
            for head in default_model.bit_heads.values():
                head.net[-1].weight.mul_(180.0)
            for head in legacy_model.bit_heads.values():
                head.net[-1].weight.mul_(180.0)
        default_model.eval()
        trained_report = verify_amp_fp32_consistency(
            default_model,
            device,
            max_num_rbs=2,
            num_symbols=14,
            amp_enabled=True,
            auto_fallback=False,
        )
        self.assertTrue(trained_report["passed"])
        self.assertFalse(trained_report["fallback_applied"])
        self.assertLess(trained_report["max_lstm_diff"], 0.01)
        self.assertLess(trained_report["max_output_diff"], 0.02)

        legacy_model.set_force_fp32_lstm(False)
        trained_legacy_report = verify_amp_fp32_consistency(
            legacy_model,
            device,
            max_num_rbs=2,
            num_symbols=14,
            amp_enabled=True,
            auto_fallback=True,
        )
        self.assertTrue(trained_legacy_report["passed"])
        if trained_legacy_report["fallback_applied"]:
            self.assertTrue(legacy_model.force_fp32_lstm)
            self.assertEqual(trained_legacy_report["max_lstm_diff"], 0.0)

    def test_axial_rblstm_use_symbol_head_ablation_switch(self) -> None:
        """验证 BiLSTM 均衡符号输出头开关（use_symbol_head）的参数消融、前向/损失/指标与配置适配。"""
        from neural_rx_pytorch.metrics import ReceiverMetricAccumulator

        # 1. 预设配置默认开启 use_symbol_head，跨架构适配时正确保留或剔除。
        preset_cfg = load_config(get_preset_config_path("bilstm"))["model"]
        self.assertTrue(preset_cfg["use_symbol_head"])
        disabled_cfg = dict(preset_cfg, use_symbol_head=False)
        self.assertFalse(
            adapt_model_config(disabled_cfg, AXIAL_RBLSTM_ARCHITECTURE)["use_symbol_head"]
        )
        self.assertNotIn(
            "use_symbol_head",
            adapt_model_config(disabled_cfg, LEGACY_CNN_ARCHITECTURE),
        )
        cgnn_cfg = load_config(get_preset_config_path("cgnn"))["model"]
        self.assertTrue(
            adapt_model_config(cgnn_cfg, AXIAL_RBLSTM_ARCHITECTURE)["use_symbol_head"]
        )

        # 校验默认配置（启用 STH 时）关闭 symbol_heads 精确减少 5 * (4483 + 1) = 22,420 个参数，
        # 关闭 STH 时精确减少 5 * 4483 = 22,415 个参数，且关闭 symbol_head 时自动停用 STH。
        default_on = build_receiver(preset_cfg)
        default_no_sth = build_receiver(dict(preset_cfg, use_symbol_sth=False))
        default_off = build_receiver(disabled_cfg)
        self.assertIsNotNone(default_on.symbol_heads)
        self.assertTrue(default_on.use_symbol_sth)
        self.assertFalse(default_no_sth.use_symbol_sth)
        self.assertIsNone(default_off.symbol_heads)
        self.assertFalse(default_off.use_symbol_sth)
        params_on = sum(p.numel() for p in default_on.parameters())
        params_no_sth = sum(p.numel() for p in default_no_sth.parameters())
        params_off = sum(p.numel() for p in default_off.parameters())
        self.assertEqual(params_on - params_no_sth, 5)
        self.assertEqual(params_no_sth - params_off, 22415)
        self.assertEqual(params_on - params_off, 22420)

        # 2. 小规模模型验证前向输出键、补零隔离、推理截断、深监督损失与稀疏梯度隔离。
        torch.manual_seed(3031)
        small_cfg = {
            "architecture": AXIAL_RBLSTM_ARCHITECTURE,
            "max_bits_per_symbol": 10,
            "hidden_channels": 16,
            "condition_channels": 8,
            "pilot_channels": 8,
            "pilot_rb_subcarrier_dim": 4,
            "pilot_rb_lstm_hidden": 8,
            "pilot_time_lstm_hidden": 4,
            "num_blocks": 2,
            "time_lstm_hidden": 8,
            "rb_subcarrier_dim": 4,
            "rb_lstm_hidden": 16,
            "rb_lstm_layers": 1,
            "layer_lstm_hidden": 8,
            "layer_lstm_layers": 1,
            "max_num_rbs": 275,
            "supported_qm": [2, 4, 6, 8, 10],
            "use_num_rbs_condition": False,
            "gradient_checkpointing": False,
            "deep_supervision": True,
            "use_local_conv": True,
            "use_symbol_head": False,
        }
        model = build_receiver(small_cfg)
        self.assertIsInstance(model, AxialRBLSTMReceiver)
        self.assertFalse(model.use_symbol_head)
        self.assertIsNone(model.symbol_heads)

        specs = [(4, 1, 2), (6, 2, 10)]
        max_s, max_rbs = 6, 2
        max_k = max_rbs * 12
        bs = len(specs)
        rx = torch.zeros(bs, max_s, max_k, 2, 2)
        dmrs = torch.zeros(bs, max_s, max_k, 2, 2)
        dmrs_mask = torch.zeros(bs, max_s, max_k, 2, dtype=torch.bool)
        data_mask = torch.zeros(bs, max_s, max_k, 2, dtype=torch.bool)
        tx = torch.zeros(bs, max_s, max_k, 2, 2)
        ideal_h = torch.zeros(bs, max_s, max_k, 2, 2, 2)
        coded_bits = torch.zeros(bs, max_s, max_k, 2, 10)
        qm = torch.tensor([q for _, _, q in specs], dtype=torch.long)
        code_rate = torch.full((bs,), 0.5)
        num_rbs = torch.tensor([r for _, r, _ in specs], dtype=torch.long)
        noise_var = torch.full((bs,), 0.1)
        for idx, (sym, rbs, order) in enumerate(specs):
            k_len = rbs * 12
            rx[idx, :sym, :k_len] = torch.randn(sym, k_len, 2, 2)
            dmrs_mask[idx, 1, 0:k_len:2, 0] = True
            dmrs_mask[idx, 1, 1:k_len:2, 1] = True
            dmrs[idx, :sym, :k_len, :, 0][dmrs_mask[idx, :sym, :k_len]] = 1.0
            data_mask[idx, :sym, :k_len] = ~dmrs_mask[idx, :sym, :k_len]
            tx[idx, :sym, :k_len] = torch.randn(sym, k_len, 2, 2)
            ideal_h[idx, :sym, :k_len, 0, 0, 0] = 1.0
            ideal_h[idx, :sym, :k_len, 1, 1, 0] = 1.0
            coded_bits[idx, :sym, :k_len, :, :order] = torch.randint(
                0, 2, (sym, k_len, 2, order), dtype=torch.float32
            )

        model.eval()
        with torch.no_grad():
            eval_out = model(
                rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
            )
            trunc_out = model(
                rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs,
                num_iterations=1,
            )
            all_out = model(
                rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs,
                return_all_iterations=True,
            )
        self.assertEqual(set(eval_out.keys()), {"bit_logits", "refined_channel"})
        self.assertEqual(set(trunc_out.keys()), {"bit_logits", "refined_channel"})
        self.assertEqual(len(all_out["iteration_outputs"]), 2)
        for step_dict in all_out["iteration_outputs"]:
            self.assertEqual(set(step_dict.keys()), {"bit_logits", "refined_channel"})
        for key in ("bit_logits", "refined_channel"):
            self.assertEqual(float(eval_out[key][0, :, 12:].abs().max()), 0.0)
            self.assertEqual(float(eval_out[key][0, 4:, :].abs().max()), 0.0)
            torch.testing.assert_close(
                trunc_out[key], all_out["iteration_outputs"][0][key], atol=1e-6, rtol=1e-6
            )

        # 训练模式深监督 + symbol_weight > 0 时，symbol_loss 必须严格为 0 且不要求 tx_symbols。
        model.train()
        train_out = model(
            rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
        )
        batch_no_tx = {
            "rx_grid": rx,
            "dmrs_grid": dmrs,
            "dmrs_mask": dmrs_mask,
            "data_mask": data_mask,
            "coded_bits": coded_bits,
            "ideal_channel": ideal_h,
            "qm": qm,
            "code_rate": code_rate,
            "num_rbs": num_rbs,
            "noise_var": noise_var,
        }
        criterion = ReceiverLoss(bit_weight=1.0, symbol_weight=0.2, channel_weight=0.05, pilot_weight=0.05)
        losses = criterion(train_out, batch_no_tx)
        self.assertEqual(float(losses["symbol_loss"]), 0.0)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()

        unrouted_ids: set[int] = set()
        for group_name in ("state_inits", "bit_heads"):
            module_dict = getattr(model, group_name)
            for routed_key in ("2", "10"):
                self.assertTrue(
                    all(
                        param.grad is not None and torch.isfinite(param.grad).all()
                        for param in module_dict[routed_key].parameters()
                    )
                )
            for skipped_key in ("4", "6", "8"):
                for param in module_dict[skipped_key].parameters():
                    unrouted_ids.add(id(param))
                    self.assertIsNone(param.grad)
        self.assertTrue(
            all(
                param.grad is not None and torch.isfinite(param.grad).all()
                for param in model.parameters()
                if id(param) not in unrouted_ids
            )
        )

        # 3. 指标累计器在关闭符号头时不输出 neural_evm，但正常统计 ber 与 traditional_evm。
        batch_with_tx = dict(batch_no_tx, tx_symbols=tx)
        acc = ReceiverMetricAccumulator()
        acc.update(losses, train_out, batch_with_tx, traditional=tx + 0.1)
        computed = acc.compute()
        self.assertNotIn("neural_evm", computed)
        self.assertIn("ber", computed)
        self.assertIn("traditional_evm", computed)

        # 4. CUDA 可用时验证关闭符号头同样通过启动期 AMP/FP32 一致性自检。
        if torch.cuda.is_available():
            cuda_model = build_receiver(disabled_cfg).to(torch.device("cuda")).eval()
            amp_report = verify_amp_fp32_consistency(
                cuda_model,
                torch.device("cuda"),
                max_num_rbs=2,
                num_symbols=14,
                amp_enabled=True,
                auto_fallback=False,
            )
            self.assertTrue(amp_report["passed"])
            self.assertNotIn("equalized_symbols", amp_report["output_diffs"])
            self.assertNotIn("log_symbol_var", amp_report["output_diffs"])
            self.assertIn("bit_logits", amp_report["output_diffs"])
            self.assertIn("refined_channel", amp_report["output_diffs"])

    def test_axial_rblstm_symbol_head_disabled_cli_entrypoints(self) -> None:
        """验证关闭均衡符号输出头时 train(--no-use-symbol-head/--resume)/validate/infer/export/count 全链路。"""
        import count_model_params
        import export_constellation
        import infer
        import train
        import validate
        from scipy.io import loadmat

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "ablation_data.h5"
            create_dataset(data_path, axis_order="matlab")
            cfg_path = root / "ablation_cfg.json"
            run_dir = root / "run_no_sym"
            val_dir = root / "val_no_sym"
            infer_out = root / "infer_no_sym.mat"
            const_out = root / "const_no_sym.mat"
            params_out = root / "params_no_sym.json"

            cfg = {
                "model": {
                    "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                    "num_rx_antennas": 2,
                    "num_layers": 2,
                    "max_bits_per_symbol": 4,
                    "hidden_channels": 8,
                    "condition_channels": 4,
                    "pilot_channels": 4,
                    "pilot_rb_subcarrier_dim": 2,
                    "pilot_rb_lstm_hidden": 4,
                    "pilot_time_lstm_hidden": 4,
                    "num_blocks": 2,
                    "time_lstm_hidden": 4,
                    "rb_subcarrier_dim": 2,
                    "rb_lstm_hidden": 4,
                    "rb_lstm_layers": 1,
                    "layer_lstm_hidden": 4,
                    "layer_lstm_layers": 1,
                    "max_num_rbs": 2,
                    "supported_qm": [2, 4],
                    "use_num_rbs_condition": False,
                    "gradient_checkpointing": False,
                    "deep_supervision": True,
                    "use_local_conv": True,
                    "use_symbol_head": True,
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 4,
                    "num_workers": 0,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                    "gradient_clip_norm": 1.0,
                    "early_stop_patience": 2,
                    "amp": False,
                    "seed": 42,
                },
                "split": {"train": 0.5, "validation": 0.25, "test": 0.25},
                "loss": {
                    "bit_weight": 1.0,
                    "symbol_weight": 0.2,
                    "channel_weight": 0.05,
                    "pilot_weight": 0.05,
                    "iteration_loss_reduction": "sum",
                },
            }
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            # 1. 对不支持该开关的 CGNN 架构传入 --no-use-symbol-head 必须报错拦截。
            with self.assertRaises(ValueError):
                with patch.object(
                    sys,
                    "argv",
                    [
                        "train.py",
                        "--data",
                        str(data_path),
                        "--config",
                        str(cfg_path),
                        "--model",
                        "cgnn",
                        "--no-use-symbol-head",
                        "--output-dir",
                        str(root / "bad_cgnn"),
                        "--device",
                        "cpu",
                    ],
                ):
                    train.main()

            # 2. 通过 --no-use-symbol-head 覆盖配置训练 1 轮并续训至第 2 轮。
            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--config",
                    str(cfg_path),
                    "--no-use-symbol-head",
                    "--output-dir",
                    str(run_dir),
                    "--device",
                    "cpu",
                ],
            ):
                train.main()
            saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            self.assertFalse(saved_cfg["model"]["use_symbol_head"])
            self.assertTrue((run_dir / "loss.png").is_file())
            history_text = (run_dir / "history.csv").read_text(encoding="utf-8")
            self.assertNotIn("validation_neural_evm", history_text)

            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--output-dir",
                    str(run_dir),
                    "--resume",
                    str(run_dir / "last.pt"),
                    "--epochs",
                    "2",
                    "--device",
                    "cpu",
                ],
            ):
                train.main()

            # 3. validate.py 应自动识别检查点内 use_symbol_head=False，跳过 neural_evm 并写入标记。
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(run_dir / "best.pt"),
                    "--splits",
                    str(run_dir / "splits.npz"),
                    "--split",
                    "validation",
                    "--output-dir",
                    str(val_dir),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                ],
            ):
                validate.main()
            summary = json.loads((val_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["use_symbol_head"])
            self.assertEqual(summary["metrics"]["symbol_loss"], 0.0)
            self.assertNotIn("neural_evm", summary["metrics"])
            self.assertIn("traditional_evm", summary["metrics"])

            # 4. infer.py 应正常导出 bit_llr_positive_one 与 refined_channel，且不含 equalized_symbols。
            with patch.object(
                sys,
                "argv",
                [
                    "infer.py",
                    "--input",
                    str(data_path),
                    "--checkpoint",
                    str(run_dir / "best.pt"),
                    "--output",
                    str(infer_out),
                    "--device",
                    "cpu",
                ],
            ):
                infer.main()
            mat = loadmat(infer_out)
            self.assertEqual(int(mat["use_symbol_head"].squeeze()), 0)
            self.assertNotIn("equalized_symbols", mat)
            self.assertNotIn("log_symbol_variance", mat)
            self.assertIn("bit_llr_positive_one", mat)
            self.assertIn("refined_channel", mat)

            # 5. export_constellation.py 遇到无符号头检查点时应清晰报错，而非 KeyError。
            with self.assertRaises(ValueError):
                with patch.object(
                    sys,
                    "argv",
                    [
                        "export_constellation.py",
                        "--data",
                        str(data_path),
                        "--checkpoint",
                        str(run_dir / "best.pt"),
                        "--splits",
                        str(run_dir / "splits.npz"),
                        "--split",
                        "test",
                        "--output",
                        str(const_out),
                        "--device",
                        "cpu",
                    ],
                ):
                    export_constellation.main()

            # 6. count_model_params.py 读取关闭符号头配置时 breakdown 不含 symbol_heads。
            with patch.object(
                sys,
                "argv",
                [
                    "count_model_params.py",
                    "--config",
                    str(run_dir / "config.json"),
                    "--breakdown",
                    "--json",
                    str(params_out),
                ],
            ):
                count_model_params.main()
            params_payload = json.loads(params_out.read_text(encoding="utf-8"))
            self.assertNotIn("symbol_heads", params_payload["breakdown"])

    def test_sth_math_equivalence_scale_preservation_and_residual_grad(self) -> None:
        """验证可分离 1D PAM STH 与二维式 (5) 严格等价、星座不动点保尺度、训练/推理分离及防梯度消失。"""
        torch.manual_seed(2026)

        # 1. 覆盖全部 5 种 5G NR 方形 M-QAM：校验单位平均功率、默认 sigma2 及二维精确等价性。
        for qm in (2, 4, 6, 8, 10):
            levels = qam_pam_levels(qm, dtype=torch.float64)
            side = 1 << (qm // 2)
            self.assertEqual(levels.shape, (side,))
            # 二维复符号单位平均功率：E[I^2 + Q^2] = 2 * E[A^2] == 1.0。
            mean_power = float(2.0 * levels.square().mean().item())
            self.assertAlmostEqual(mean_power, 1.0, places=6)

            expected_s2 = 3.0 / (2.0 * ((1 << qm) - 1))
            self.assertAlmostEqual(default_sth_sigma2(qm), expected_s2, places=10)

            sth = ResidualSoftThresholding(qm=qm, residual_weight=0.5)
            self.assertAlmostEqual(float(sth.sigma2.item()), expected_s2, places=6)

            # 对比可分离 1D PAM 实现与论文式 (5) 显式二维 2^qm 星座求和。
            sample_r = torch.randn(16, 2, dtype=torch.float32) * 0.9
            sep_y = sth.soft_threshold(sample_r)

            grid_i, grid_q = torch.meshgrid(levels.float(), levels.float(), indexing="ij")
            constellation_2d = torch.stack((grid_i.reshape(-1), grid_q.reshape(-1)), dim=-1)
            sq_dist_2d = (sample_r[:, None, :] - constellation_2d[None, :, :]).square().sum(dim=-1)
            weights_2d = torch.softmax(-sq_dist_2d / sth.sigma2, dim=-1)
            naive_2d_y = weights_2d @ constellation_2d
            torch.testing.assert_close(sep_y, naive_2d_y, atol=1e-6, rtol=1e-5)

            # 星座不动点保尺度校验：极小方差下输入理想星座点时，r_3 = alpha*x + (1-alpha)*x == x。
            sharp_sth = ResidualSoftThresholding(qm=qm, residual_weight=0.5, init_sigma2=1e-5)
            sharp_sth.train()
            ideal_pts = torch.stack((levels.float(), levels.float()), dim=-1)
            torch.testing.assert_close(sharp_sth(ideal_pts), ideal_pts, atol=1e-5, rtol=1e-5)

        # 2. 训练/评估模式分离：eval() 零改动直通，train() 仅变换 I/Q 并保持 log_symbol_var 不变。
        for channel_dim, tensor_shape in ((-1, (2, 2, 4, 12, 8)), (1, (4, 8, 4, 12))):
            base = (
                PointwiseHead(8, 3)
                if channel_dim == -1
                else torch.nn.Conv2d(8, 3, kernel_size=1)
            )
            wrapped = STHSymbolHead(base, qm=6, channel_dim=channel_dim, residual_weight=0.5)
            x_in = torch.randn(*tensor_shape)

            wrapped.eval()
            with torch.no_grad():
                eval_out = wrapped(x_in)
                raw_out = base(x_in)
            torch.testing.assert_close(eval_out, raw_out, atol=0.0, rtol=0.0)

            wrapped.train()
            train_out = wrapped(x_in)
            if channel_dim == -1:
                self.assertGreater(
                    float((train_out[..., :2] - raw_out[..., :2]).detach().abs().max()),
                    1e-4,
                )
                torch.testing.assert_close(train_out[..., 2:], raw_out[..., 2:], atol=0.0, rtol=0.0)
            else:
                self.assertGreater(
                    float((train_out[:, :2] - raw_out[:, :2]).detach().abs().max()),
                    1e-4,
                )
                torch.testing.assert_close(train_out[:, 2:], raw_out[:, 2:], atol=0.0, rtol=0.0)

        # 3. 小 sigma2 (1e-5, 1024-QAM) 梯度防消失验证：无残差梯度大面积坍缩，有残差保持健康梯度。
        levels_1024 = qam_pam_levels(10)
        targets = levels_1024[torch.randint(0, len(levels_1024), (512, 2))]
        r2_init = torch.randn(512, 2) * 0.5

        r2_no_res = r2_init.clone().requires_grad_(True)
        sth_no_res = ResidualSoftThresholding(qm=10, residual_weight=0.0, init_sigma2=1e-5).train()
        (sth_no_res(r2_no_res) - targets).square().mean().backward()
        dead_no_res = float((r2_no_res.grad.abs() < 1e-7).float().mean().item())

        r2_with_res = r2_init.clone().requires_grad_(True)
        sth_with_res = ResidualSoftThresholding(qm=10, residual_weight=0.5, init_sigma2=1e-5).train()
        (sth_with_res(r2_with_res) - targets).square().mean().backward()
        dead_with_res = float((r2_with_res.grad.abs() < 1e-7).float().mean().item())

        self.assertGreater(dead_no_res, 0.85)
        self.assertLess(dead_with_res, 0.02)
        self.assertIsNotNone(sth_with_res.log_sigma2.grad)
        self.assertTrue(torch.isfinite(sth_with_res.log_sigma2.grad).all())

        # 4. 非法超参数拦截。
        for bad_weight in (-0.1, 1.0, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                ResidualSoftThresholding(qm=4, residual_weight=bad_weight)
        for bad_sigma2 in (0.0, -0.01, float("inf")):
            with self.assertRaises(ValueError):
                ResidualSoftThresholding(qm=4, init_sigma2=bad_sigma2)
        for bad_qm in (1, 3, 5, 0):
            with self.assertRaises(ValueError):
                qam_pam_levels(bad_qm)

    def test_symbol_sth_both_architectures_sparse_routing_padding_and_cuda_amp(self) -> None:
        """验证双模型挂载 STH+残差后的推理等价、补零隔离、稀疏调制梯度隔离与 CUDA AMP 稳定性。"""
        torch.manual_seed(4041)

        configs = [
            (
                AXIAL_RBLSTM_ARCHITECTURE,
                {
                    "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                    "max_bits_per_symbol": 10,
                    "hidden_channels": 16,
                    "condition_channels": 8,
                    "pilot_channels": 8,
                    "pilot_rb_subcarrier_dim": 4,
                    "pilot_rb_lstm_hidden": 8,
                    "pilot_time_lstm_hidden": 4,
                    "num_blocks": 2,
                    "time_lstm_hidden": 8,
                    "rb_subcarrier_dim": 4,
                    "rb_lstm_hidden": 16,
                    "rb_lstm_layers": 1,
                    "layer_lstm_hidden": 8,
                    "layer_lstm_layers": 1,
                    "max_num_rbs": 275,
                    "supported_qm": [2, 4, 6, 8, 10],
                    "use_num_rbs_condition": False,
                    "gradient_checkpointing": False,
                    "deep_supervision": True,
                    "use_local_conv": True,
                    "use_symbol_head": True,
                    "use_symbol_sth": True,
                    "symbol_sth_residual_weight": 0.5,
                    "symbol_sth_init_sigma2": None,
                },
            ),
            (
                LEGACY_CNN_ARCHITECTURE,
                {
                    "architecture": LEGACY_CNN_ARCHITECTURE,
                    "max_bits_per_symbol": 10,
                    "hidden_channels": 8,
                    "condition_channels": 4,
                    "pilot_channels": 4,
                    "num_iterations": 2,
                    "max_num_rbs": 275,
                    "supported_qm": [2, 4, 6, 8, 10],
                    "deep_supervision": True,
                    "use_symbol_sth": True,
                    "symbol_sth_residual_weight": 0.5,
                    "symbol_sth_init_sigma2": None,
                },
            ),
        ]

        # 构造混调制 (Qm=2, 10) + 变长 (RB=1, 2; S=4, 6) 批次。
        specs = [(4, 1, 2), (6, 2, 10)]
        max_s, max_rbs = 6, 2
        max_k = max_rbs * 12
        bs = len(specs)
        rx = torch.zeros(bs, max_s, max_k, 2, 2)
        dmrs = torch.zeros(bs, max_s, max_k, 2, 2)
        dmrs_mask = torch.zeros(bs, max_s, max_k, 2, dtype=torch.bool)
        data_mask = torch.zeros(bs, max_s, max_k, 2, dtype=torch.bool)
        tx = torch.zeros(bs, max_s, max_k, 2, 2)
        ideal_h = torch.zeros(bs, max_s, max_k, 2, 2, 2)
        coded_bits = torch.zeros(bs, max_s, max_k, 2, 10)
        qm = torch.tensor([q for _, _, q in specs], dtype=torch.long)
        code_rate = torch.full((bs,), 0.5)
        num_rbs = torch.tensor([r for _, r, _ in specs], dtype=torch.long)
        noise_var = torch.full((bs,), 0.05)
        for idx, (sym, rbs, order) in enumerate(specs):
            k_len = rbs * 12
            rx[idx, :sym, :k_len] = torch.randn(sym, k_len, 2, 2)
            dmrs_mask[idx, 1, 0:k_len:2, 0] = True
            dmrs_mask[idx, 1, 1:k_len:2, 1] = True
            dmrs[idx, :sym, :k_len, :, 0][dmrs_mask[idx, :sym, :k_len]] = 1.0
            data_mask[idx, :sym, :k_len] = ~dmrs_mask[idx, :sym, :k_len]
            tx[idx, :sym, :k_len] = torch.randn(sym, k_len, 2, 2)
            ideal_h[idx, :sym, :k_len, 0, 0, 0] = 1.0
            ideal_h[idx, :sym, :k_len, 1, 1, 0] = 1.0
            coded_bits[idx, :sym, :k_len, :, :order] = torch.randint(
                0, 2, (sym, k_len, 2, order), dtype=torch.float32
            )

        criterion = ReceiverLoss()
        for arch_name, cfg in configs:
            plain_cfg = dict(cfg, use_symbol_sth=False)
            model_sth = build_receiver(cfg)
            model_plain = build_receiver(plain_cfg)
            self.assertEqual(
                sum(p.numel() for p in model_sth.parameters())
                - sum(p.numel() for p in model_plain.parameters()),
                5,
            )
            self.assertTrue(model_sth.use_symbol_sth)
            self.assertEqual(set(model_sth.get_symbol_sth_sigma2().keys()), {2, 4, 6, 8, 10})
            self.assertEqual(model_plain.get_symbol_sth_sigma2(), {})

            # 将 model_plain 权重拷贝至 model_sth 的主干及 symbol_heads.*.head，验证 eval 模式下逐元素等价。
            with torch.no_grad():
                plain_state = model_plain.state_dict()
                mapped_state = dict(model_sth.state_dict())
                for key, val in plain_state.items():
                    if key.startswith("symbol_heads."):
                        parts = key.split(".", 2)
                        mapped_key = f"{parts[0]}.{parts[1]}.head.{parts[2]}"
                        mapped_state[mapped_key] = val.clone()
                    else:
                        mapped_state[key] = val.clone()
                model_sth.load_state_dict(mapped_state)

            model_sth.eval()
            model_plain.eval()
            with torch.no_grad():
                eval_sth = model_sth(
                    rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
                )
                eval_plain = model_plain(
                    rx, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
                )
            for out_key in ("equalized_symbols", "bit_logits", "log_symbol_var", "refined_channel"):
                torch.testing.assert_close(
                    eval_sth[out_key], eval_plain[out_key], atol=0.0, rtol=0.0
                )

            # 训练模式：STH+残差生效使 equalized_symbols 区别于 eval 输出，补零位保持严格为零，
            # 且未路由调制分支 (4/6/8) 的 STH log_sigma2 梯度必须严格为 None。
            model_sth.train()
            model_sth.zero_grad(set_to_none=True)
            rx_grad = rx.clone()
            if arch_name == AXIAL_RBLSTM_ARCHITECTURE:
                rx_grad[0, :, 12:] = 1e4
                rx_grad[0, 4:, :] = -1e4
            rx_grad.requires_grad_(True)
            train_out = model_sth(
                rx_grad, dmrs, dmrs_mask, noise_var, data_mask, qm, code_rate, num_rbs
            )
            self.assertGreater(
                float((train_out["equalized_symbols"] - eval_sth["equalized_symbols"]).detach().abs().max()),
                1e-4,
            )
            torch.testing.assert_close(
                train_out["log_symbol_var"], eval_sth["log_symbol_var"], atol=1e-5, rtol=1e-5
            )
            self.assertEqual(float(train_out["equalized_symbols"][0, :, 12:].detach().abs().max()), 0.0)
            self.assertEqual(float(train_out["equalized_symbols"][0, 4:, :].detach().abs().max()), 0.0)

            batch = {
                "rx_grid": rx_grad,
                "dmrs_grid": dmrs,
                "dmrs_mask": dmrs_mask,
                "data_mask": data_mask,
                "tx_symbols": tx,
                "coded_bits": coded_bits,
                "ideal_channel": ideal_h,
                "qm": qm,
                "code_rate": code_rate,
                "num_rbs": num_rbs,
                "noise_var": noise_var,
            }
            losses = criterion(train_out, batch)
            self.assertTrue(torch.isfinite(losses["loss"]))
            losses["loss"].backward()

            if arch_name == AXIAL_RBLSTM_ARCHITECTURE:
                self.assertEqual(float(rx_grad.grad[0, :, 12:].abs().max()), 0.0)
                self.assertEqual(float(rx_grad.grad[0, 4:, :].abs().max()), 0.0)

            for routed_key in ("2", "10"):
                head = model_sth.symbol_heads[routed_key]
                self.assertIsInstance(head, STHSymbolHead)
                self.assertIsNotNone(head.sth.log_sigma2.grad)
                self.assertTrue(torch.isfinite(head.sth.log_sigma2.grad).all())
            for skipped_key in ("4", "6", "8"):
                head = model_sth.symbol_heads[skipped_key]
                self.assertIsInstance(head, STHSymbolHead)
                self.assertIsNone(head.sth.log_sigma2.grad)

        # CUDA AMP 极端小噪声（1e-6）及高噪声饱和（10.0）下，SNR 自适应 + 上限约束 STH 前向/反传有限性及 AMP/FP32 启动自检。
        if torch.cuda.is_available():
            device = torch.device("cuda")
            preset_bilstm = load_config(get_preset_config_path("bilstm"))["model"]
            self.assertTrue(preset_bilstm["use_symbol_sth"])
            self.assertEqual(preset_bilstm["symbol_sth_residual_weight"], 0.5)
            self.assertTrue(preset_bilstm["symbol_sth_snr_adaptive"])
            self.assertEqual(preset_bilstm["symbol_sth_max_sigma2_ratio"], 1.0)
            cuda_model = build_receiver(preset_bilstm).to(device)
            amp_report = verify_amp_fp32_consistency(
                cuda_model,
                device,
                max_num_rbs=2,
                num_symbols=14,
                amp_enabled=True,
                auto_fallback=False,
            )
            self.assertTrue(amp_report["passed"])

            cuda_model.train()
            cuda_model.zero_grad(set_to_none=True)
            # 样本 0 (Qm=2) 取中噪声（未饱和），样本 1 (Qm=10) 取极小噪声（触发 AMP 小 sigma2 压测且未饱和）。
            amp_noise_var = torch.tensor([0.05, 1e-4], dtype=torch.float32)
            cuda_batch = {
                name: value.to(device)
                for name, value in {
                    "rx_grid": rx,
                    "dmrs_grid": dmrs,
                    "dmrs_mask": dmrs_mask,
                    "data_mask": data_mask,
                    "tx_symbols": tx,
                    "coded_bits": coded_bits,
                    "ideal_channel": ideal_h,
                    "qm": qm,
                    "code_rate": code_rate,
                    "num_rbs": num_rbs,
                    "noise_var": amp_noise_var,
                }.items()
            }
            with torch.amp.autocast("cuda", dtype=torch.float16):
                amp_out = cuda_model(
                    cuda_batch["rx_grid"],
                    cuda_batch["dmrs_grid"],
                    cuda_batch["dmrs_mask"],
                    cuda_batch["noise_var"],
                    cuda_batch["data_mask"],
                    cuda_batch["qm"],
                    cuda_batch["code_rate"],
                    cuda_batch["num_rbs"],
                )
                amp_loss = criterion(amp_out, cuda_batch)["loss"]
            self.assertTrue(torch.isfinite(amp_loss))
            amp_loss.backward()
            for routed_key in ("2", "10"):
                grad = cuda_model.symbol_heads[routed_key].sth.log_noise_scale.grad
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
            for skipped_key in ("4", "6", "8"):
                self.assertIsNone(
                    cuda_model.symbol_heads[skipped_key].sth.log_noise_scale.grad
                )

    def test_sth_snr_adaptive_upper_bound_and_scale_invariance(self) -> None:
        """验证 SNR 自适应 STH 的逐样本方差缩放、按调制上限约束、低 SNR 梯度截断与接收增益尺度不变性。"""
        torch.manual_seed(6061)

        # 1. 按调制几何上限约束校验：即使 log_noise_scale 极大，有效方差严格不超 ratio * (d_min/2)^2。
        for qm in (2, 4, 6, 8, 10):
            expected_cap = default_sth_max_sigma2(qm, 1.0)
            self.assertAlmostEqual(expected_cap, default_sth_sigma2(qm), places=10)
            sth_cap = ResidualSoftThresholding(
                qm=qm,
                residual_weight=0.5,
                snr_adaptive=True,
                max_sigma2_ratio=1.0,
                init_noise_scale=2.0,
            ).train()
            self.assertIsNotNone(sth_cap.log_noise_scale)
            self.assertIsNone(sth_cap.log_sigma2)

            # 同批次包含高 SNR (n0=2e-4) 与极低 SNR (n0=2.0)：高 SNR 按 scale*n0 缩放，低 SNR 严格封顶。
            n0 = torch.tensor([2e-4, 2.0], dtype=torch.float32)
            eff = sth_cap.effective_sigma2(n0)
            self.assertAlmostEqual(
                float(eff[0].item()),
                min(max(2.0 * 2e-4, sth_cap.min_sigma2), expected_cap),
                places=6,
            )
            self.assertAlmostEqual(float(eff[1].item()), expected_cap, places=6)
            self.assertLess(float(eff[0].item()), float(eff[1].item()))

            # 即使强行把 log_noise_scale 推到极大值，所有样本方差仍严格 <= expected_cap。
            with torch.no_grad():
                sth_cap.log_noise_scale.fill_(10.0)
            eff_extreme = sth_cap.effective_sigma2(torch.tensor([0.5, 5.0]))
            self.assertLessEqual(float(eff_extreme.max().item()), expected_cap + 1e-8)

        # 2. 低 SNR 饱和梯度截断校验：所有样本均触发 max_sigma2 封顶时，log_noise_scale 梯度严格为 0，
        #    确保低 SNR 样本无法把缩放因子 s_Qm 无限推高；未饱和高/中 SNR 样本则能产生有限非零梯度。
        sth_64 = ResidualSoftThresholding(
            qm=6,
            residual_weight=0.5,
            snr_adaptive=True,
            max_sigma2_ratio=1.0,
            init_noise_scale=2.0,
        ).train()
        levels_64 = qam_pam_levels(6)
        r2_batch = torch.randn(8, 2) * 0.6
        target_batch = levels_64[torch.randint(0, len(levels_64), (8, 2))]

        sth_64.zero_grad(set_to_none=True)
        low_snr_n0 = torch.full((8,), 0.5)  # 2.0 * 0.5 = 1.0 >> 0.02381，全批饱和封顶
        (sth_64(r2_batch, noise_var=low_snr_n0) - target_batch).square().mean().backward()
        self.assertIsNotNone(sth_64.log_noise_scale.grad)
        self.assertEqual(float(sth_64.log_noise_scale.grad.abs().item()), 0.0)

        sth_64.zero_grad(set_to_none=True)
        mid_snr_n0 = torch.full((8,), 0.005)  # 2.0 * 0.005 = 0.01 < 0.02381，未饱和
        (sth_64(r2_batch, noise_var=mid_snr_n0) - target_batch).square().mean().backward()
        self.assertIsNotNone(sth_64.log_noise_scale.grad)
        self.assertTrue(torch.isfinite(sth_64.log_noise_scale.grad).all())
        self.assertGreater(float(sth_64.log_noise_scale.grad.abs().item()), 0.0)

        # 3. 全局模式（snr_adaptive=False）配合 max_sigma2_ratio 也应严格执行上限封顶。
        sth_global_cap = ResidualSoftThresholding(
            qm=6,
            residual_weight=0.5,
            snr_adaptive=False,
            max_sigma2_ratio=1.0,
            init_sigma2=0.5,
        )
        self.assertAlmostEqual(
            float(sth_global_cap.sigma2.item()), default_sth_sigma2(6), places=6
        )

        # 4. 非法超参数与 noise_var 形状拦截。
        for bad_ratio in (0.0, -1.0, float("inf"), True):
            with self.assertRaises(ValueError):
                ResidualSoftThresholding(qm=6, snr_adaptive=True, max_sigma2_ratio=bad_ratio)
        for bad_scale in (0.0, -2.0, float("nan"), False):
            with self.assertRaises(ValueError):
                ResidualSoftThresholding(qm=6, snr_adaptive=True, init_noise_scale=bad_scale)
        with self.assertRaises(ValueError):
            sth_64.soft_threshold(torch.randn(4, 2), noise_var=torch.ones(3))

        # 5. 双架构（AxialRBLSTMReceiver & NeuralPDSCHReceiver）在单调制与混调制下验证：
        #    (a) SNR 自适应 STH 随样本 noise_var 差异化输出，(b) 接收增益缩放 rx*g & noise_var*g^2
        #    下保持严格尺度不变性，(c) 参数量仍精确为 +5。
        bs, sym, rbs = 2, 4, 2
        k_len = rbs * 12
        rx = torch.randn(bs, sym, k_len, 2, 2)
        dmrs_mask = torch.zeros(bs, sym, k_len, 2, dtype=torch.bool)
        dmrs_mask[:, 1, 0:k_len:2, 0] = True
        dmrs_mask[:, 1, 1:k_len:2, 1] = True
        dmrs = torch.zeros(bs, sym, k_len, 2, 2)
        dmrs[..., 0][dmrs_mask] = 1.0
        data_mask = ~dmrs_mask
        code_rate = torch.full((bs,), 0.5)
        num_rbs = torch.full((bs,), rbs, dtype=torch.long)
        noise_var_pair = torch.tensor([1e-3, 1.0], dtype=torch.float32)

        for arch_cfg in (
            {
                "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                "max_bits_per_symbol": 10,
                "hidden_channels": 16,
                "condition_channels": 8,
                "pilot_channels": 8,
                "pilot_rb_subcarrier_dim": 4,
                "pilot_rb_lstm_hidden": 8,
                "pilot_time_lstm_hidden": 4,
                "num_blocks": 2,
                "time_lstm_hidden": 8,
                "rb_subcarrier_dim": 4,
                "rb_lstm_hidden": 16,
                "rb_lstm_layers": 1,
                "layer_lstm_hidden": 8,
                "layer_lstm_layers": 1,
                "max_num_rbs": 275,
                "supported_qm": [2, 4, 6, 8, 10],
                "use_num_rbs_condition": False,
                "gradient_checkpointing": False,
                "deep_supervision": True,
                "use_local_conv": True,
                "use_symbol_head": True,
                "use_symbol_sth": True,
                "symbol_sth_residual_weight": 0.5,
                "symbol_sth_snr_adaptive": True,
                "symbol_sth_max_sigma2_ratio": 1.0,
                "symbol_sth_noise_scale": 2.0,
            },
            {
                "architecture": LEGACY_CNN_ARCHITECTURE,
                "max_bits_per_symbol": 10,
                "hidden_channels": 8,
                "condition_channels": 4,
                "pilot_channels": 4,
                "num_iterations": 2,
                "max_num_rbs": 275,
                "supported_qm": [2, 4, 6, 8, 10],
                "deep_supervision": True,
                "use_symbol_sth": True,
                "symbol_sth_residual_weight": 0.5,
                "symbol_sth_snr_adaptive": True,
                "symbol_sth_max_sigma2_ratio": 1.0,
                "symbol_sth_noise_scale": 2.0,
            },
        ):
            model = build_receiver(arch_cfg)
            self.assertTrue(model.symbol_sth_snr_adaptive)
            self.assertEqual(model.symbol_sth_max_sigma2_ratio, 1.0)
            self.assertEqual(set(model.get_symbol_sth_noise_scale().keys()), {2, 4, 6, 8, 10})

            for qm_tensor in (
                torch.tensor([6, 6], dtype=torch.long),  # 单调制快路径
                torch.tensor([4, 6], dtype=torch.long),  # 混调制稀疏路由路径
            ):
                model.train()
                with torch.no_grad():
                    out_base = model(
                        rx, dmrs, dmrs_mask, noise_var_pair, data_mask, qm_tensor, code_rate, num_rbs
                    )
                    # 将接收网格放大 5 倍且 noise_var 放大 25 倍，normalized_n0 不变，输出应完全一致。
                    out_scaled = model(
                        rx * 5.0,
                        dmrs,
                        dmrs_mask,
                        noise_var_pair * 25.0,
                        data_mask,
                        qm_tensor,
                        code_rate,
                        num_rbs,
                    )
                torch.testing.assert_close(
                    out_base["equalized_symbols"],
                    out_scaled["equalized_symbols"],
                    atol=1e-4,
                    rtol=1e-4,
                )

                # 反向传播验证：仅命中分支的 log_noise_scale 有有限梯度，未命中分支保持 None。
                model.zero_grad(set_to_none=True)
                out_train = model(
                    rx, dmrs, dmrs_mask, noise_var_pair, data_mask, qm_tensor, code_rate, num_rbs
                )
                out_train["equalized_symbols"].square().mean().backward()
                routed_set = {str(int(v)) for v in qm_tensor.tolist()}
                for order_key, head in model.symbol_heads.items():
                    self.assertIsInstance(head, STHSymbolHead)
                    if order_key in routed_set:
                        self.assertIsNotNone(head.sth.log_noise_scale.grad)
                        self.assertTrue(torch.isfinite(head.sth.log_noise_scale.grad).all())
                    else:
                        self.assertIsNone(head.sth.log_noise_scale.grad)

        # 6. 验证两套默认预设总参数量保持精确不变（仍仅新增 +5 个可学习标量）。
        bilstm_default = build_receiver(load_config(get_preset_config_path("bilstm"))["model"])
        cgnn_default = build_receiver(load_config(get_preset_config_path("cgnn"))["model"])
        self.assertEqual(sum(p.numel() for p in bilstm_default.parameters()), 1_505_550)
        self.assertEqual(sum(p.numel() for p in cgnn_default.parameters()), 334_010)

    def test_symbol_sth_cli_ablation_logging_and_resume(self) -> None:
        """验证 STH+残差机制在 train(--use-symbol-sth/--no-use-symbol-sth/--resume)/validate/export/infer 全链路。"""
        import csv
        import export_constellation
        import infer
        import train
        import validate

        # 跨架构配置适配应保留全部 STH 超参数。
        bilstm_preset = load_config(get_preset_config_path("bilstm"))["model"]
        cgnn_preset = load_config(get_preset_config_path("cgnn"))["model"]
        self.assertTrue(bilstm_preset["use_symbol_sth"])
        self.assertTrue(cgnn_preset["use_symbol_sth"])
        self.assertTrue(bilstm_preset["symbol_sth_snr_adaptive"])
        self.assertTrue(cgnn_preset["symbol_sth_snr_adaptive"])
        self.assertEqual(bilstm_preset["symbol_sth_max_sigma2_ratio"], 1.0)
        self.assertEqual(cgnn_preset["symbol_sth_max_sigma2_ratio"], 1.0)
        custom_sth_cfg = dict(
            bilstm_preset,
            use_symbol_sth=True,
            symbol_sth_residual_weight=0.35,
            symbol_sth_init_sigma2=0.025,
            symbol_sth_snr_adaptive=True,
            symbol_sth_max_sigma2_ratio=0.75,
            symbol_sth_noise_scale=2.5,
        )
        adapted_cgnn = adapt_model_config(custom_sth_cfg, LEGACY_CNN_ARCHITECTURE)
        self.assertTrue(adapted_cgnn["use_symbol_sth"])
        self.assertEqual(adapted_cgnn["symbol_sth_residual_weight"], 0.35)
        self.assertEqual(adapted_cgnn["symbol_sth_init_sigma2"], 0.025)
        self.assertTrue(adapted_cgnn["symbol_sth_snr_adaptive"])
        self.assertEqual(adapted_cgnn["symbol_sth_max_sigma2_ratio"], 0.75)
        self.assertEqual(adapted_cgnn["symbol_sth_noise_scale"], 2.5)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "sth_data.h5"
            create_dataset(data_path, axis_order="matlab")
            cfg_path = root / "sth_cfg.json"
            run_on = root / "run_sth_on"
            run_off = root / "run_sth_off"
            val_dir = root / "val_sth_on"
            const_out = root / "const_sth.mat"
            infer_out = root / "infer_sth.mat"

            cfg = {
                "model": {
                    "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                    "num_rx_antennas": 2,
                    "num_layers": 2,
                    "max_bits_per_symbol": 4,
                    "hidden_channels": 8,
                    "condition_channels": 4,
                    "pilot_channels": 4,
                    "pilot_rb_subcarrier_dim": 2,
                    "pilot_rb_lstm_hidden": 4,
                    "pilot_time_lstm_hidden": 4,
                    "num_blocks": 2,
                    "time_lstm_hidden": 4,
                    "rb_subcarrier_dim": 2,
                    "rb_lstm_hidden": 4,
                    "rb_lstm_layers": 1,
                    "layer_lstm_hidden": 4,
                    "layer_lstm_layers": 1,
                    "max_num_rbs": 2,
                    "supported_qm": [2, 4],
                    "use_num_rbs_condition": False,
                    "gradient_checkpointing": False,
                    "deep_supervision": True,
                    "use_local_conv": True,
                    "use_symbol_head": True,
                    "use_symbol_sth": False,
                    "symbol_sth_residual_weight": 0.5,
                    "symbol_sth_init_sigma2": None,
                },
                "training": {
                    "epochs": 1,
                    "batch_size": 4,
                    "num_workers": 0,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                    "gradient_clip_norm": 1.0,
                    "early_stop_patience": 2,
                    "amp": False,
                    "seed": 42,
                },
                "split": {"train": 0.5, "validation": 0.25, "test": 0.25},
                "loss": {
                    "bit_weight": 1.0,
                    "symbol_weight": 0.2,
                    "channel_weight": 0.05,
                    "pilot_weight": 0.05,
                    "iteration_loss_reduction": "sum",
                },
            }
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            # 1. 同时显式关闭符号头并开启 STH 必须报错拦截。
            with self.assertRaises(ValueError):
                with patch.object(
                    sys,
                    "argv",
                    [
                        "train.py",
                        "--data",
                        str(data_path),
                        "--config",
                        str(cfg_path),
                        "--no-use-symbol-head",
                        "--use-symbol-sth",
                        "--output-dir",
                        str(root / "bad_conflict"),
                        "--device",
                        "cpu",
                    ],
                ):
                    train.main()

            # 2. 命令行开启 SNR 自适应 + 上限约束 STH 训练与续训。
            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--config",
                    str(cfg_path),
                    "--use-symbol-sth",
                    "--symbol-sth-snr-adaptive",
                    "--symbol-sth-max-sigma2-ratio",
                    "1.0",
                    "--symbol-sth-noise-scale",
                    "2.5",
                    "--symbol-sth-residual-weight",
                    "0.35",
                    "--output-dir",
                    str(run_on),
                    "--device",
                    "cpu",
                ],
            ):
                train.main()
            saved_on = json.loads((run_on / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(saved_on["model"]["use_symbol_sth"])
            self.assertTrue(saved_on["model"]["symbol_sth_snr_adaptive"])
            self.assertEqual(saved_on["model"]["symbol_sth_max_sigma2_ratio"], 1.0)
            self.assertEqual(saved_on["model"]["symbol_sth_noise_scale"], 2.5)
            self.assertEqual(saved_on["model"]["symbol_sth_residual_weight"], 0.35)

            with (run_on / "history.csv").open(encoding="utf-8") as handle:
                rows_on = list(csv.DictReader(handle))
            self.assertEqual(len(rows_on), 1)
            self.assertIn("sth_noise_scale_qm2", rows_on[0])
            self.assertIn("sth_noise_scale_qm4", rows_on[0])
            self.assertGreater(float(rows_on[0]["sth_noise_scale_qm2"]), 0.0)

            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--output-dir",
                    str(run_on),
                    "--resume",
                    str(run_on / "last.pt"),
                    "--epochs",
                    "2",
                    "--device",
                    "cpu",
                ],
            ):
                train.main()

            # 3. 验证 validate / export_constellation / infer 均可自动读取带 STH 检查点并剥离 STH 推理。
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(run_on / "best.pt"),
                    "--splits",
                    str(run_on / "splits.npz"),
                    "--split",
                    "validation",
                    "--output-dir",
                    str(val_dir),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                ],
            ):
                validate.main()
            summary_on = json.loads((val_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary_on["use_symbol_sth"])
            self.assertTrue(summary_on["symbol_sth_snr_adaptive"])
            self.assertEqual(summary_on["symbol_sth_max_sigma2_ratio"], 1.0)

            with patch.object(
                sys,
                "argv",
                [
                    "export_constellation.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(run_on / "best.pt"),
                    "--splits",
                    str(run_on / "splits.npz"),
                    "--split",
                    "test",
                    "--output",
                    str(const_out),
                    "--device",
                    "cpu",
                    "--max-samples",
                    "2",
                ],
            ):
                export_constellation.main()
            self.assertTrue(const_out.is_file())

            with patch.object(
                sys,
                "argv",
                [
                    "infer.py",
                    "--input",
                    str(data_path),
                    "--checkpoint",
                    str(run_on / "best.pt"),
                    "--output",
                    str(infer_out),
                    "--device",
                    "cpu",
                ],
            ):
                infer.main()
            self.assertTrue(infer_out.is_file())

            # 4. 命令行 --no-use-symbol-sth 消融对照不写入 sth_sigma2 列。
            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--config",
                    str(cfg_path),
                    "--no-use-symbol-sth",
                    "--output-dir",
                    str(run_off),
                    "--device",
                    "cpu",
                ],
            ):
                train.main()
            with (run_off / "history.csv").open(encoding="utf-8") as handle:
                rows_off = list(csv.DictReader(handle))
            self.assertNotIn("sth_sigma2_qm2", rows_off[0])
            self.assertNotIn("sth_noise_scale_qm2", rows_off[0])

            # 5. 全局非自适应 + 上限约束模式（--no-symbol-sth-snr-adaptive）应记录 sth_sigma2 列并受上限约束。
            run_global_cap = root / "run_sth_global_cap"
            with patch.object(
                sys,
                "argv",
                [
                    "train.py",
                    "--data",
                    str(data_path),
                    "--config",
                    str(cfg_path),
                    "--use-symbol-sth",
                    "--no-symbol-sth-snr-adaptive",
                    "--symbol-sth-max-sigma2-ratio",
                    "0.8",
                    "--symbol-sth-init-sigma2",
                    "0.5",
                    "--output-dir",
                    str(run_global_cap),
                    "--device",
                    "cpu",
                ],
            ):
                train.main()
            with (run_global_cap / "history.csv").open(encoding="utf-8") as handle:
                rows_g = list(csv.DictReader(handle))
            self.assertIn("sth_sigma2_qm4", rows_g[0])
            self.assertLessEqual(
                float(rows_g[0]["sth_sigma2_qm4"]),
                default_sth_max_sigma2(4, 0.8) + 1e-6,
            )

    def test_validate_constellation_snr_config_and_reservoir(self) -> None:
        """验证 validate.py 星座图按调制 SNR 配置解析、覆盖及蓄水池无偏采样逻辑。"""
        import validate

        # 1. 脚本内默认配置应为五种调制阶数均固定 20 dB。
        for qm in (2, 4, 6, 8, 10):
            self.assertEqual(validate.CONSTELLATION_SNR_BY_QM[qm], 20.0)
        self.assertEqual(validate.DEFAULT_CONSTELLATION_SNR_DB, 20.0)

        # 2. 解析默认配置、全局覆盖、按调制键局部覆盖及混合覆盖。
        default_map, default_snr = validate.parse_constellation_snr_overrides(None)
        self.assertEqual(default_snr, 20.0)
        self.assertEqual(default_map[6], 20.0)

        global_map, global_snr = validate.parse_constellation_snr_overrides(["25"])
        self.assertEqual(global_snr, 25.0)
        self.assertTrue(all(value == 25.0 for value in global_map.values()))

        per_mod_map, per_mod_default = validate.parse_constellation_snr_overrides(
            ["QPSK=15", "16-QAM=17.5", "qm6=25", "10=30"]
        )
        self.assertEqual(per_mod_default, 20.0)
        self.assertEqual(per_mod_map[2], 15.0)
        self.assertEqual(per_mod_map[4], 17.5)
        self.assertEqual(per_mod_map[6], 25.0)
        self.assertEqual(per_mod_map[8], 20.0)
        self.assertEqual(per_mod_map[10], 30.0)

        mixed_map, mixed_default = validate.parse_constellation_snr_overrides(
            ["25", "64QAM=22.5"]
        )
        self.assertEqual(mixed_default, 25.0)
        self.assertEqual(mixed_map[2], 25.0)
        self.assertEqual(mixed_map[6], 22.5)

        with self.assertRaises(ValueError):
            validate.parse_constellation_snr_overrides(["UNKNOWN=20"])
        with self.assertRaises(ValueError):
            validate.parse_constellation_snr_overrides(["QPSK=nan"])
        with self.assertRaises(ValueError):
            validate.parse_constellation_snr_overrides(["not_a_number"])

        # 3. 蓄水池采样应保持有界容量、精确全量 EVM 以及固定种子可复现性。
        torch.manual_seed(7)
        ref_a = torch.randn(1, 4, 12, 2, 2)
        neu_a = ref_a + 0.1 * torch.randn_like(ref_a)
        trad_a = ref_a + 0.25 * torch.randn_like(ref_a)
        mask_a = torch.ones(1, 4, 12, 2, dtype=torch.bool)
        mask_a[:, 1, 0::2, 0] = False

        ref_b = torch.randn(1, 4, 24, 2, 2)
        neu_b = ref_b + 0.08 * torch.randn_like(ref_b)
        trad_b = ref_b + 0.20 * torch.randn_like(ref_b)
        mask_b = torch.ones(1, 4, 24, 2, dtype=torch.bool)

        r1 = validate.ConstellationReservoir(qm=4, target_snr_db=20.0, max_points=50, seed=42)
        r2 = validate.ConstellationReservoir(qm=4, target_snr_db=20.0, max_points=50, seed=42)
        for r in (r1, r2):
            r.update(ref_a, neu_a, mask_a, trad_a, num_rbs=1, mcs_index=13)
            r.update(ref_b, neu_b, mask_b, trad_b, num_rbs=2, mcs_index=13)

        expected_seen = int(mask_a.sum().item() + mask_b.sum().item())
        self.assertEqual(r1.seen, expected_seen)
        self.assertEqual(r1.filled, 50)
        self.assertEqual(r1.samples, 2)
        self.assertEqual(r1.rb_allocations, {1, 2})
        self.assertTrue(r1.has_traditional)
        pts1 = r1.get_points()
        pts2 = r2.get_points()
        np.testing.assert_array_equal(pts1[0], pts2[0])
        np.testing.assert_array_equal(pts1[1], pts2[1])
        np.testing.assert_array_equal(pts1[2], pts2[2])

        # 验证无传统基线时自动关闭传统均衡面板。
        r_no_trad = validate.ConstellationReservoir(qm=2, target_snr_db=20.0, max_points=50)
        r_no_trad.update(ref_a, neu_a, mask_a, None, num_rbs=1, mcs_index=6)
        self.assertFalse(r_no_trad.has_traditional)
        self.assertIsNone(r_no_trad.traditional_evm)
        self.assertIsNone(r_no_trad.get_points()[2])

    def test_validate_outputs_per_modulation_constellations(self) -> None:
        """验证 validate.py 在评估输出目录中按调制方式与配置 SNR 生成星座图及总览图。"""
        import validate
        from neural_rx_pytorch.checkpoint import save_checkpoint

        png_magic = b"\x89PNG\r\n\x1a\n"

        def write_multi_mod_snr_dataset(
            path: Path, *, include_traditional: bool = True
        ) -> None:
            """创建覆盖 QPSK/16QAM/64QAM 及 10/20/25 dB 的合成 HDF5 测试集。"""
            rng = np.random.default_rng(2026)
            scenarios = [
                # 前两条分别作为 train / validation 占位，保持三份划分互不相交。
                (6, 2, 1, 0.0),
                (13, 4, 1, 5.0),
                # 后 11 条作为 test 划分，覆盖 QPSK/16QAM/64QAM 及 10/20/25 dB。
                (6, 2, 1, 10.0),
                (6, 2, 1, 20.0),
                (6, 2, 2, 20.0),
                (6, 2, 1, 25.0),
                (13, 4, 1, 10.0),
                (13, 4, 1, 20.0),
                (13, 4, 2, 20.0),
                (13, 4, 1, 25.0),
                (24, 6, 1, 10.0),
                (24, 6, 1, 20.0),
                (24, 6, 2, 25.0),
            ]
            count = len(scenarios)
            symbols, max_k = 4, 24
            rx = rng.normal(size=(count, symbols, max_k, 2, 2)).astype(np.float32)
            channel = np.zeros((count, symbols, max_k, 2, 2, 2), np.float32)
            channel[..., 0, 0, 0] = 1.0
            channel[..., 1, 1, 0] = 1.0
            tx = np.zeros((count, symbols, max_k, 2, 2), np.float32)
            trad = np.zeros((count, symbols, max_k, 2, 2), np.float32)
            bits = rng.integers(0, 2, size=(count, symbols, max_k, 2, 6)).astype(np.float32)
            dmrs = np.zeros((count, symbols, max_k, 2, 2), np.float32)
            dmrs_mask = np.zeros((count, symbols, max_k, 2), np.uint8)
            data_mask = np.zeros((count, symbols, max_k, 2), np.uint8)
            mcs_arr = np.zeros(count, np.int64)
            qm_arr = np.zeros(count, np.int64)
            rb_arr = np.zeros(count, np.int64)
            snr_arr = np.zeros(count, np.float32)

            for idx, (mcs, qm_val, rbs, snr_val) in enumerate(scenarios):
                k_len = rbs * 12
                levels = qam_pam_levels(qm_val).numpy()
                tx[idx, :, :k_len] = rng.choice(
                    levels, size=(symbols, k_len, 2, 2)
                ).astype(np.float32)
                trad[idx, :, :k_len] = tx[idx, :, :k_len] + 0.08 * rng.normal(
                    size=(symbols, k_len, 2, 2)
                ).astype(np.float32)
                dmrs_mask[idx, 1, 0:k_len:2, 0] = 1
                dmrs_mask[idx, 1, 1:k_len:2, 1] = 1
                dmrs[idx, :, :k_len, :, 0][dmrs_mask[idx, :, :k_len].astype(bool)] = 1.0
                data_mask[idx, :, :k_len] = 1 - dmrs_mask[idx, :, :k_len]
                mcs_arr[idx] = mcs
                qm_arr[idx] = qm_val
                rb_arr[idx] = rbs
                snr_arr[idx] = snr_val

            with h5py.File(path, "w") as handle:
                handle.attrs["axis_order"] = "python"
                handle.create_dataset("rx_grid", data=rx)
                handle.create_dataset("dmrs_grid", data=dmrs)
                handle.create_dataset("dmrs_mask", data=dmrs_mask)
                handle.create_dataset("ideal_channel", data=channel)
                handle.create_dataset("data_mask", data=data_mask)
                handle.create_dataset("tx_symbols", data=tx)
                handle.create_dataset("coded_bits", data=bits)
                if include_traditional:
                    handle.create_dataset("traditional_eq", data=trad)
                handle.create_dataset("mcs_index", data=mcs_arr)
                handle.create_dataset("qm", data=qm_arr)
                handle.create_dataset("code_rate", data=np.full(count, 0.5, np.float32))
                handle.create_dataset("num_rbs", data=rb_arr)
                handle.create_dataset("noise_var", data=np.full(count, 0.01, np.float32))
                handle.create_dataset("snr_db", data=snr_arr)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_path = root / "multi_mod.h5"
            no_trad_path = root / "no_trad.h5"
            write_multi_mod_snr_dataset(data_path, include_traditional=True)
            write_multi_mod_snr_dataset(no_trad_path, include_traditional=False)

            config = {
                "model": {
                    "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                    "num_rx_antennas": 2,
                    "num_layers": 2,
                    "max_bits_per_symbol": 6,
                    "hidden_channels": 8,
                    "condition_channels": 4,
                    "pilot_channels": 4,
                    "pilot_rb_subcarrier_dim": 2,
                    "pilot_rb_lstm_hidden": 4,
                    "pilot_time_lstm_hidden": 4,
                    "num_blocks": 1,
                    "time_lstm_hidden": 4,
                    "rb_subcarrier_dim": 4,
                    "rb_lstm_hidden": 8,
                    "rb_lstm_layers": 1,
                    "max_num_rbs": 275,
                    "supported_qm": [2, 4, 6],
                    "use_num_rbs_condition": False,
                    "gradient_checkpointing": False,
                    "use_symbol_head": True,
                },
                "training": {"epochs": 1, "batch_size": 4, "num_workers": 0},
                "split": {"train": 0.1, "validation": 0.1, "test": 0.8},
                "loss": {
                    "bit_weight": 1.0,
                    "symbol_weight": 0.2,
                    "channel_weight": 0.05,
                    "pilot_weight": 0.05,
                },
            }
            model = build_receiver(config["model"])
            ckpt_path = root / "best.pt"
            save_checkpoint(
                {
                    "architecture": AXIAL_RBLSTM_ARCHITECTURE,
                    "epoch": 1,
                    "model_state": model.state_dict(),
                    "config": config,
                },
                ckpt_path,
            )
            dataset = MatlabH5Dataset(data_path, max_bits_per_symbol=6)
            splits_path = root / "splits.npz"
            try:
                all_idx = np.arange(len(dataset), dtype=np.int64)
                save_splits(
                    {"train": all_idx[:1], "validation": all_idx[1:2], "test": all_idx[2:]},
                    dataset,
                    splits_path,
                )
            finally:
                dataset.close()

            # 场景 A：默认固定 20 dB 配置，输出全部 3 种调制星座图及多调制总览图。
            out_default = root / "out_default"
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(ckpt_path),
                    "--splits",
                    str(splits_path),
                    "--split",
                    "test",
                    "--output-dir",
                    str(out_default),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                ],
            ):
                validate.main()

            self.assertTrue((out_default / "metrics_by_scenario.csv").is_file())
            summary_a = json.loads((out_default / "summary.json").read_text(encoding="utf-8"))
            const_a = summary_a["constellations"]
            self.assertEqual(const_a["status"], "ok")
            self.assertEqual(const_a["overview_file"], "constellation_overview.png")
            self.assertEqual(const_a["skipped_modulations"], [])
            self.assertEqual([item["qm"] for item in const_a["modulations"]], [2, 4, 6])
            for filename in (
                "constellation_qm02_QPSK_snr20dB.png",
                "constellation_qm04_16QAM_snr20dB.png",
                "constellation_qm06_64QAM_snr20dB.png",
                "constellation_overview.png",
            ):
                file_path = out_default / filename
                self.assertTrue(file_path.is_file(), f"Missing expected figure {filename}")
                self.assertEqual(file_path.read_bytes()[:8], png_magic)
            # QPSK 与 16QAM 在 20 dB 下各有 2 个样本（1 RB + 2 RB），64QAM 有 1 个样本。
            by_qm_a = {item["qm"]: item for item in const_a["modulations"]}
            self.assertEqual(by_qm_a[2]["samples"], 2)
            self.assertEqual(by_qm_a[2]["rb_allocations"], [1, 2])
            self.assertEqual(by_qm_a[4]["samples"], 2)
            self.assertEqual(by_qm_a[6]["samples"], 1)
            self.assertIn("neural_evm", by_qm_a[2])
            self.assertIn("traditional_evm", by_qm_a[2])

            # 场景 B：直接修改脚本顶部 CONSTELLATION_SNR_BY_QM 为不同调制指定不同 SNR。
            out_script_cfg = root / "out_script_cfg"
            with patch.dict(
                validate.CONSTELLATION_SNR_BY_QM, {2: 10.0, 4: 20.0, 6: 25.0}
            ):
                with patch.object(
                    sys,
                    "argv",
                    [
                        "validate.py",
                        "--data",
                        str(data_path),
                        "--checkpoint",
                        str(ckpt_path),
                        "--splits",
                        str(splits_path),
                        "--split",
                        "test",
                        "--output-dir",
                        str(out_script_cfg),
                        "--device",
                        "cpu",
                        "--num-workers",
                        "0",
                    ],
                ):
                    validate.main()
            for filename in (
                "constellation_qm02_QPSK_snr10dB.png",
                "constellation_qm04_16QAM_snr20dB.png",
                "constellation_qm06_64QAM_snr25dB.png",
                "constellation_overview.png",
            ):
                self.assertTrue((out_script_cfg / filename).is_file())

            # 场景 C：CLI --constellation-snr 覆盖且部分调制目标 SNR 缺失时优雅跳过不报错。
            out_cli_override = root / "out_cli_override"
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(ckpt_path),
                    "--splits",
                    str(splits_path),
                    "--split",
                    "test",
                    "--output-dir",
                    str(out_cli_override),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                    "--constellation-snr",
                    "QPSK=10",
                    "16QAM=35",
                    "64QAM=25",
                    "--constellation-max-points",
                    "64",
                ],
            ):
                validate.main()
            summary_c = json.loads(
                (out_cli_override / "summary.json").read_text(encoding="utf-8")
            )
            const_c = summary_c["constellations"]
            self.assertEqual(const_c["status"], "ok")
            self.assertEqual([item["qm"] for item in const_c["modulations"]], [2, 6])
            self.assertEqual([item["qm"] for item in const_c["skipped_modulations"]], [4])
            self.assertEqual(const_c["modulations"][0]["plotted_points"], 64)
            self.assertTrue((out_cli_override / "constellation_qm02_QPSK_snr10dB.png").is_file())
            self.assertTrue((out_cli_override / "constellation_qm06_64QAM_snr25dB.png").is_file())
            self.assertFalse((out_cli_override / "constellation_qm04_16QAM_snr35dB.png").is_file())

            # 场景 D：传 --no-constellation 时禁用星座图输出。
            out_disabled = root / "out_disabled"
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(data_path),
                    "--checkpoint",
                    str(ckpt_path),
                    "--splits",
                    str(splits_path),
                    "--split",
                    "test",
                    "--output-dir",
                    str(out_disabled),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                    "--no-constellation",
                ],
            ):
                validate.main()
            summary_d = json.loads((out_disabled / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_d["constellations"]["status"], "disabled")
            self.assertEqual(list(out_disabled.glob("*.png")), [])

            # 场景 E：数据集中无 traditional_eq 且无 channel_est 时退化为 2 面板星座图。
            no_trad_ds = MatlabH5Dataset(no_trad_path, max_bits_per_symbol=6)
            no_trad_splits = root / "no_trad_splits.npz"
            try:
                all_idx = np.arange(len(no_trad_ds), dtype=np.int64)
                save_splits(
                    {"train": all_idx[:1], "validation": all_idx[1:2], "test": all_idx[2:]},
                    no_trad_ds,
                    no_trad_splits,
                )
            finally:
                no_trad_ds.close()
            out_no_trad = root / "out_no_trad"
            with patch.object(
                sys,
                "argv",
                [
                    "validate.py",
                    "--data",
                    str(no_trad_path),
                    "--checkpoint",
                    str(ckpt_path),
                    "--splits",
                    str(no_trad_splits),
                    "--split",
                    "test",
                    "--output-dir",
                    str(out_no_trad),
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                ],
            ):
                validate.main()
            summary_e = json.loads((out_no_trad / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_e["constellations"]["status"], "ok")
            for item in summary_e["constellations"]["modulations"]:
                self.assertIn("neural_evm", item)
                self.assertNotIn("traditional_evm", item)
            self.assertTrue((out_no_trad / "constellation_overview.png").is_file())


if __name__ == "__main__":
    unittest.main()
