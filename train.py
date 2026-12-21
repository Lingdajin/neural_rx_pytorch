#!/usr/bin/env python3
"""2x2 MIMO 5G NR PDSCH 神经接收机训练入口脚本。

加载 HDF5 训练数据集与配置文件，执行分层数据集划分、分桶批采样、AdamW 混合精度训练、
断点续训与早停控制，并在输出目录保存最佳/最新检查点（``best.pt``、``last.pt``）、
划分报告（``splits.npz`` / ``split_report.json``）、训练曲线（``loss.png``）及历史记录
（``history.csv``）。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

# 使用无界面 Agg 后端绘制训练曲线，避免无图形显示环境时阻塞或报错。
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from neural_rx_pytorch.checkpoint import load_checkpoint_file, save_checkpoint
from neural_rx_pytorch.config import resolve_runtime_config, save_config
from neural_rx_pytorch.data import MatlabH5Dataset, ResourceGridBatchSampler, padded_collate
from neural_rx_pytorch.engine import (
    calibrate_max_rbs_per_batch,
    run_epoch,
    verify_amp_fp32_consistency,
)
from neural_rx_pytorch.losses import ReceiverLoss
from neural_rx_pytorch.receivers import (
    LEGACY_CNN_ARCHITECTURE,
    MODEL_CLI_CHOICES,
    build_receiver,
    get_model_architecture,
    get_supported_model_keys,
    resolve_architecture,
)
from neural_rx_pytorch.splits import (
    load_splits,
    make_stratified_splits,
    save_splits,
    split_statistics,
)


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    Returns:
        包含数据路径、配置文件、模型选择开关、输出目录、续训检查点、计算设备及
        可选超参覆盖值的命名空间。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True, help="HDF5 files, glob, or directory")
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config path; defaults to the preset for --model, "
        "the resumed checkpoint config, or config/default_2x2.json",
    )
    parser.add_argument(
        "--model",
        "--architecture",
        dest="model",
        default=None,
        choices=MODEL_CLI_CHOICES,
        help="Model architecture switch: bilstm/lstm (rb_axial_bilstm_v1) or "
        "cgnn/cnn (joint_dmrs_cgnn_v1)",
    )
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "default"))
    parser.add_argument("--resume", default=None, help="Checkpoint to resume, usually last.pt")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--max-rbs-per-batch",
        type=int,
        default=None,
        help="Dynamic total RB budget per batch; pass 0 to auto-probe GPU VRAM budget",
    )
    parser.add_argument("--max-batch-size", type=int, default=None)
    parser.add_argument(
        "--auto-vram-budget",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Probe GPU VRAM before epoch 1 and clamp max_rbs_per_batch to avoid CUDA OOM",
    )
    parser.add_argument(
        "--vram-budget-fraction",
        type=float,
        default=None,
        help="Target fraction of free GPU VRAM for dynamic batching calibration (0.1..0.95]",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--prefetch-factor", type=int, default=None)
    parser.add_argument(
        "--use-symbol-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable the equalized symbol output head (rb_axial_bilstm_v1 ablation switch)",
    )
    parser.add_argument(
        "--use-symbol-sth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable training-only STH + residual layer on symbol heads to mitigate MMSE-scatterplot",
    )
    parser.add_argument(
        "--symbol-sth-residual-weight",
        type=float,
        default=None,
        help="Residual identity branch weight alpha in [0.0, 1.0) for STH symbol head (default 0.5)",
    )
    parser.add_argument(
        "--symbol-sth-init-sigma2",
        type=float,
        default=None,
        help="Optional explicit initial STH variance sigma^2 for global non-adaptive mode (default auto per Qm)",
    )
    parser.add_argument(
        "--symbol-sth-snr-adaptive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable per-sample SNR-adaptive STH variance driven by normalized_n0 = noise_var / rms^2",
    )
    parser.add_argument(
        "--symbol-sth-max-sigma2-ratio",
        type=float,
        default=None,
        help="Per-modulation STH variance upper cap ratio relative to (d_min/2)^2 (default 1.0; pass 0 to disable cap)",
    )
    parser.add_argument(
        "--symbol-sth-noise-scale",
        type=float,
        default=None,
        help="Initial learnable scale multiplier s_Qm for SNR-adaptive STH variance (default 2.0)",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    """为 Python、NumPy 及 PyTorch CPU/CUDA 设置一致的随机种子。

    Args:
        seed: 固定随机种子值。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_history(history: list[dict[str, float]], path: Path) -> None:
    """绘制训练/验证损失曲线及验证 BER/EVM 演化图并保存为 PNG。

    Args:
        history: 按 epoch 顺序排列的指标字典列表，至少包含 ``epoch``、``train_loss``、
            ``validation_loss``、``validation_ber``、``validation_ber_upper_95`` 与
            ``validation_neural_evm``。
        path: 输出图像文件路径。
    """
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    # 当某一轮验证集零误码时，用 95% 置信上界代替 0 值，避免对数坐标轴无法绘制零点。
    plotted_ber = [
        row["validation_ber"]
        if row["validation_ber"] > 0.0
        else row["validation_ber_upper_95"]
        for row in history
    ]
    axes[1].semilogy(epochs, plotted_ber, label="BER (95% upper bound if 0 errors)")
    # 关闭均衡符号输出头时历史记录不含 validation_neural_evm，仅在可用时叠加绘制 EVM 曲线。
    evm_points = [
        (int(row["epoch"]), 100.0 * row["validation_neural_evm"])
        for row in history
        if "validation_neural_evm" in row and np.isfinite(row["validation_neural_evm"])
    ]
    if evm_points:
        axes[1].plot(
            [point[0] for point in evm_points],
            [point[1] for point in evm_points],
            label="Neural EVM (%)",
        )
    axes[1].set(xlabel="Epoch", title="Validation metrics")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    """执行完整训练流程：校验数据、划分数据集、恢复状态并循环迭代至结束或早停。

    Raises:
        RuntimeError: 请求使用 CUDA 但当前 PyTorch 环境不可用时抛出。
        ValueError: 训练数据集缺少 ``ideal_channel``、划分出现空集合或续训检查点
            架构/参数不匹配时抛出。
        FileNotFoundError: 指定 ``--resume`` 但输出目录缺少原始 ``splits.npz`` 时抛出。
    """
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot see a CUDA device. Use --device cpu.")
    device = torch.device(args.device)
    if device.type == "cuda":
        # 启用 TF32 矩阵乘释放 Tensor Core 算力；cuDNN benchmark 将在确认输入形状是否动态后再决定。
        torch.set_float32_matmul_precision("high")

    # 续训时先读取检查点，以便未传 --config 时自动沿用原训练配置并在 --model 冲突时提前拦截。
    resume_checkpoint = (
        load_checkpoint_file(args.resume, device) if args.resume else None
    )
    config = resolve_runtime_config(
        args.config, model_name=args.model, checkpoint=resume_checkpoint
    )
    target_arch = resolve_architecture(config["model"])
    supported_model_keys = get_supported_model_keys(target_arch)
    if args.use_symbol_head is not None:
        if "use_symbol_head" not in supported_model_keys:
            raise ValueError(
                f"--use-symbol-head/--no-use-symbol-head is not supported by architecture {target_arch!r}."
            )
        config["model"]["use_symbol_head"] = bool(args.use_symbol_head)
    if args.use_symbol_sth is not None:
        if "use_symbol_sth" not in supported_model_keys:
            raise ValueError(
                f"--use-symbol-sth/--no-use-symbol-sth is not supported by architecture {target_arch!r}."
            )
        if args.use_symbol_sth and not bool(config["model"].get("use_symbol_head", True)):
            raise ValueError(
                "Cannot enable --use-symbol-sth when use_symbol_head is disabled."
            )
        config["model"]["use_symbol_sth"] = bool(args.use_symbol_sth)
    if args.symbol_sth_residual_weight is not None:
        if "symbol_sth_residual_weight" not in supported_model_keys:
            raise ValueError(
                f"--symbol-sth-residual-weight is not supported by architecture {target_arch!r}."
            )
        config["model"]["symbol_sth_residual_weight"] = float(
            args.symbol_sth_residual_weight
        )
    if args.symbol_sth_init_sigma2 is not None:
        if "symbol_sth_init_sigma2" not in supported_model_keys:
            raise ValueError(
                f"--symbol-sth-init-sigma2 is not supported by architecture {target_arch!r}."
            )
        config["model"]["symbol_sth_init_sigma2"] = float(args.symbol_sth_init_sigma2)
    if args.symbol_sth_snr_adaptive is not None:
        if "symbol_sth_snr_adaptive" not in supported_model_keys:
            raise ValueError(
                f"--symbol-sth-snr-adaptive is not supported by architecture {target_arch!r}."
            )
        config["model"]["symbol_sth_snr_adaptive"] = bool(args.symbol_sth_snr_adaptive)
    if args.symbol_sth_max_sigma2_ratio is not None:
        if "symbol_sth_max_sigma2_ratio" not in supported_model_keys:
            raise ValueError(
                f"--symbol-sth-max-sigma2-ratio is not supported by architecture {target_arch!r}."
            )
        ratio_val = float(args.symbol_sth_max_sigma2_ratio)
        if ratio_val < 0.0:
            raise ValueError(
                "--symbol-sth-max-sigma2-ratio must be >= 0 (0 disables per-Qm geometric cap)."
            )
        config["model"]["symbol_sth_max_sigma2_ratio"] = (
            ratio_val if ratio_val > 0.0 else None
        )
    if args.symbol_sth_noise_scale is not None:
        if "symbol_sth_noise_scale" not in supported_model_keys:
            raise ValueError(
                f"--symbol-sth-noise-scale is not supported by architecture {target_arch!r}."
            )
        config["model"]["symbol_sth_noise_scale"] = float(args.symbol_sth_noise_scale)
    training = config["training"]
    epochs = args.epochs or int(training["epochs"])
    batch_size = args.batch_size or int(training["batch_size"])
    # 解析动态 RB 预算：传入 0 或 "auto" 表示纯显存探测模式；显式仅传 --batch-size 时走固定批大小。
    dynamic_batching = False
    max_rbs_per_batch: int | None = None
    if args.max_rbs_per_batch is not None:
        if args.max_rbs_per_batch < 0:
            raise ValueError(
                "--max-rbs-per-batch must be >= 0 (0 enables pure auto VRAM probing)."
            )
        dynamic_batching = True
        max_rbs_per_batch = (
            int(args.max_rbs_per_batch) if args.max_rbs_per_batch > 0 else None
        )
    elif args.batch_size is not None:
        dynamic_batching = False
        max_rbs_per_batch = None
    else:
        raw_budget = training.get("max_rbs_per_batch")
        if raw_budget is not None:
            if isinstance(raw_budget, str) and raw_budget.strip().lower() == "auto":
                dynamic_batching = True
                max_rbs_per_batch = None
            else:
                parsed_budget = int(raw_budget)
                if parsed_budget < 0:
                    raise ValueError(
                        "training.max_rbs_per_batch must be >= 0 or 'auto'."
                    )
                dynamic_batching = True
                max_rbs_per_batch = parsed_budget if parsed_budget > 0 else None
    raw_max_bs = (
        args.max_batch_size
        if args.max_batch_size is not None
        else training.get("max_batch_size")
    )
    max_batch_size = int(raw_max_bs) if raw_max_bs is not None else None
    auto_vram_budget = (
        bool(args.auto_vram_budget)
        if args.auto_vram_budget is not None
        else bool(training.get("auto_vram_budget", True))
    )
    # 若显式请求纯自动探测模式（max_rbs_per_batch=0/'auto'），在 CUDA 上强制启用显存探测。
    if dynamic_batching and max_rbs_per_batch is None and device.type == "cuda":
        auto_vram_budget = True
    vram_budget_fraction = (
        float(args.vram_budget_fraction)
        if args.vram_budget_fraction is not None
        else float(training.get("vram_budget_fraction", 0.80))
    )
    num_workers = args.num_workers if args.num_workers is not None else int(training["num_workers"])
    raw_prefetch = (
        args.prefetch_factor
        if args.prefetch_factor is not None
        else training.get("prefetch_factor")
    )
    prefetch_factor = int(raw_prefetch) if raw_prefetch is not None else 2
    seed = int(training["seed"])
    seed_everything(seed)

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = MatlabH5Dataset(
        args.data, max_bits_per_symbol=int(config["model"]["max_bits_per_symbol"])
    )
    if not dataset.has_ideal_channel:
        dataset.close()
        raise ValueError(
            "Training requires ideal_channel in every HDF5 shard for channel supervision."
        )
    split = config["split"]
    split_path = output_dir / "splits.npz"
    if args.resume:
        # 续训必须严格沿用原始划分与指纹，防止验证集/测试集样本混入后续训练轮次。
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Resume requires the original split file: {split_path}"
            )
        splits = load_splits(split_path, dataset)
    else:
        splits = make_stratified_splits(
            dataset,
            float(split["train"]),
            float(split["validation"]),
            float(split["test"]),
            seed,
        )
    empty_splits = [name for name, indices in splits.items() if len(indices) == 0]
    if empty_splits:
        raise ValueError(
            f"Dataset is too small for non-empty splits {empty_splits}. "
            "Collect more samples per (MCS, Qm, RB, SNR) group or adjust split fractions."
        )
    if not args.resume:
        save_splits(splits, dataset, split_path)
    (output_dir / "split_report.json").write_text(
        json.dumps(split_statistics(splits, dataset), indent=2), encoding="utf-8"
    )
    print(
        f"Samples: train={len(splits['train'])}, validation={len(splits['validation'])}, "
        f"test={len(splits['test'])}"
    )
    loader_options: dict[str, object] = dict(
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        collate_fn=padded_collate,
    )
    if num_workers > 0:
        loader_options["prefetch_factor"] = prefetch_factor
    # 训练集视图跳过冗余的 channel_est 与 traditional_eq 读取以降低磁盘 IO；验证集保持完整基线对比。
    train_dataset = dataset.clone(include_baselines=False)
    train_batch_sampler = ResourceGridBatchSampler(
        train_dataset,
        splits["train"],
        batch_size,
        shuffle=True,
        seed=seed,
        max_rbs_per_batch=max_rbs_per_batch,
        max_batch_size=max_batch_size,
    )
    validation_batch_sampler = ResourceGridBatchSampler(
        dataset,
        splits["validation"],
        batch_size,
        shuffle=False,
        max_rbs_per_batch=max_rbs_per_batch,
        max_batch_size=max_batch_size,
    )

    model = build_receiver(config["model"]).to(device)
    architecture = get_model_architecture(model)
    print(f"Model: {type(model).__name__} ({architecture})")
    if device.type == "cuda":
        # 多 RB 桶或 CGNN 混调制稀疏路由下 Conv2d 形状逐批变化，关闭 cudnn.benchmark 可避免
        # 反复算子寻优带来的严重卡顿与额外临时工作区显存峰值。
        has_dynamic_shapes = len(train_batch_sampler._shape_buckets) > 1 or (
            architecture == LEGACY_CNN_ARCHITECTURE
            and len(getattr(model, "supported_qm", ())) > 1
        )
        torch.backends.cudnn.benchmark = not has_dynamic_shapes

    criterion = ReceiverLoss(**config["loss"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )
    amp_enabled = bool(training["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    start_epoch = 1
    best_loss = float("inf")
    stale_epochs = 0
    history: list[dict[str, float]] = []
    if resume_checkpoint is not None:
        checkpoint = resume_checkpoint
        if checkpoint.get("architecture") != architecture:
            raise ValueError(
                f"Resume checkpoint architecture is {checkpoint.get('architecture')!r}, "
                f"expected {architecture!r}. Use the matching --model / config.json or start a new run."
            )
        try:
            model.load_state_dict(checkpoint["model_state"])
        except RuntimeError as error:
            raise ValueError(
                "Resume checkpoint and config do not describe the same model. "
                "Use the config.json from the original run."
            ) from error
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_loss = float(checkpoint["best_validation_loss"])
        stale_epochs = int(checkpoint.get("stale_epochs", 0))
        history = list(checkpoint.get("history", []))
        print(f"Resumed {args.resume} at epoch {start_epoch}")

    if amp_enabled:
        # 启动前自检 CUDA AMP FP16 与 FP32 的逐 LSTM 及端到端输出一致性，防止 cuDNN 核异常静默污染权重。
        amp_check = verify_amp_fp32_consistency(
            model,
            device,
            max_num_rbs=train_batch_sampler.max_num_rbs,
            num_symbols=train_batch_sampler.max_symbols,
            amp_enabled=amp_enabled,
            auto_fallback=True,
        )
        if amp_check["fallback_applied"]:
            config["model"]["force_fp32_lstm"] = True
            print(
                "[WARNING] CUDA AMP FP16 vs FP32 mismatch detected "
                f"(lstm_diff={amp_check['initial_max_lstm_diff']:.5f}, "
                f"output_rel_rms={amp_check['initial_max_output_diff']:.5f}, "
                f"offending={amp_check['offending_modules']}); "
                "automatically enabled force_fp32_lstm=True "
                f"(verified lstm_diff={amp_check['max_lstm_diff']:.5f}, "
                f"output_rel_rms={amp_check['max_output_diff']:.5f})."
            )
        else:
            print(
                "CUDA AMP FP16 vs FP32 consistency check passed "
                f"(max_lstm_diff={amp_check['max_lstm_diff']:.5f}, "
                f"max_output_rel_rms={amp_check['max_output_diff']:.5f})."
            )

    if dynamic_batching and device.type == "cuda" and auto_vram_budget:
        calibration = calibrate_max_rbs_per_batch(
            model,
            criterion,
            device,
            max_num_rbs=train_batch_sampler.max_num_rbs,
            num_symbols=train_batch_sampler.max_symbols,
            configured_max_rbs=max_rbs_per_batch,
            amp_enabled=amp_enabled,
            vram_budget_fraction=vram_budget_fraction,
            has_ideal_channel=dataset.has_ideal_channel,
        )
        calibrated_budget = int(calibration["max_rbs_per_batch"])
        if max_rbs_per_batch is None or calibrated_budget != max_rbs_per_batch:
            print(
                f"Auto VRAM calibration ({calibration['free_gb']:.2f}/{calibration['total_gb']:.2f} GB free, "
                f"~{calibration['mb_per_rb']:.2f} MB/RB @ S={train_batch_sampler.max_symbols}): "
                f"configured={max_rbs_per_batch or 'auto'} -> calibrated={calibrated_budget} RBs/batch "
                f"(probed_max={calibration['probed_max_rbs']})"
            )
        else:
            print(
                f"Auto VRAM calibration ({calibration['free_gb']:.2f}/{calibration['total_gb']:.2f} GB free, "
                f"~{calibration['mb_per_rb']:.2f} MB/RB): keeping configured budget={calibrated_budget} RBs/batch "
                f"(probed_max={calibration['probed_max_rbs']})"
            )
        max_rbs_per_batch = calibrated_budget
        train_batch_sampler.update_budget(max_rbs_per_batch=max_rbs_per_batch)
        validation_batch_sampler.update_budget(max_rbs_per_batch=max_rbs_per_batch)

    if train_batch_sampler.max_rbs_per_batch is not None:
        print(
            f"Dynamic RB batching (budget={train_batch_sampler.max_rbs_per_batch} RBs/batch): "
            f"{train_batch_sampler.describe_buckets()}"
        )
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_batch_sampler, **loader_options
    )
    validation_loader = DataLoader(
        dataset, batch_sampler=validation_batch_sampler, **loader_options
    )

    save_config(config, output_dir / "config.json")

    oom_state: dict[str, int] = {}
    for epoch in range(start_epoch, epochs + 1):
        train_batch_sampler.set_epoch(epoch)
        prev_oom_events = int(oom_state.get("oom_events", 0))
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            gradient_clip_norm=float(training["gradient_clip_norm"]),
            amp_enabled=amp_enabled,
            oom_recovery=True,
            oom_state=oom_state,
        )
        # 若本轮训练期间触发了 OOM 微批次拆分，自动收紧后续轮次的动态 RB 预算，避免重复 OOM。
        if int(oom_state.get("oom_events", 0)) > prev_oom_events:
            recommended_budget = oom_state.get("recommended_max_rbs")
            if recommended_budget is not None and (
                train_batch_sampler.max_rbs_per_batch is None
                or recommended_budget < train_batch_sampler.max_rbs_per_batch
            ):
                train_batch_sampler.update_budget(max_rbs_per_batch=recommended_budget)
                validation_batch_sampler.update_budget(
                    max_rbs_per_batch=recommended_budget
                )
                print(
                    f"Adjusted dynamic RB budget after OOM recovery to {recommended_budget} RBs/batch: "
                    f"{train_batch_sampler.describe_buckets()}"
                )
        # 验证阶段保持与训练一致的深监督累加损失口径，便于直接对比曲线并选出各轮均衡最优权重。
        validation_metrics = run_epoch(
            model,
            validation_loader,
            criterion,
            device,
            amp_enabled=amp_enabled,
            return_all_iterations=bool(getattr(model, "deep_supervision", False)),
        )
        scheduler.step(validation_metrics["loss"])
        row: dict[str, float] = {"epoch": float(epoch), "lr": optimizer.param_groups[0]["lr"]}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"validation_{key}": value for key, value in validation_metrics.items()})
        # 启用均衡符号头 STH 时记录各调制阶数当前学习到的噪声缩放因子（SNR 自适应模式）或全局方差。
        sth_scales = (
            model.get_symbol_sth_noise_scale()
            if hasattr(model, "get_symbol_sth_noise_scale")
            else {}
        )
        if sth_scales:
            for order, scale_val in sorted(sth_scales.items()):
                row[f"sth_noise_scale_qm{order}"] = float(scale_val)
        elif hasattr(model, "get_symbol_sth_sigma2"):
            for order, sigma2_val in sorted(model.get_symbol_sth_sigma2().items()):
                row[f"sth_sigma2_qm{order}"] = float(sigma2_val)
        history.append(row)

        improved = validation_metrics["loss"] < best_loss
        if improved:
            best_loss = validation_metrics["loss"]
            stale_epochs = 0
        else:
            stale_epochs += 1
        state = {
            "architecture": architecture,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_validation_loss": best_loss,
            "stale_epochs": stale_epochs,
            "history": history,
            "config": config,
            "data_paths": [str(path) for path in dataset.paths],
        }
        save_checkpoint(state, output_dir / "last.pt")
        if improved:
            save_checkpoint(state, output_dir / "best.pt")

        fieldnames = list(dict.fromkeys(key for item in history for key in item))
        with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)
        plot_history(history, output_dir / "loss.png")
        evm_summary = (
            f"EVM={100*validation_metrics['neural_evm']:.2f}%"
            if "neural_evm" in validation_metrics
            else "EVM=N/A (symbol head disabled)"
        )
        print(
            f"Epoch {epoch:03d}/{epochs:03d} train={train_metrics['loss']:.6f} "
            f"val={validation_metrics['loss']:.6f} BER={validation_metrics['ber']:.3e} "
            f"({int(validation_metrics['bit_errors'])}/{int(validation_metrics['bit_count'])} bits; "
            f"95% upper={validation_metrics['ber_upper_95']:.3e}) "
            f"{evm_summary}"
        )
        if stale_epochs >= int(training["early_stop_patience"]):
            print("Early stopping: validation loss did not improve.")
            break

    train_dataset.close()
    dataset.close()
    print(f"Best checkpoint: {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
