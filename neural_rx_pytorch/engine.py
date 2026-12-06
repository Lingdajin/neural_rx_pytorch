"""训练与验证共用的单轮（Epoch）前向、反传与指标累计引擎。

定义神经接收机前向输入键顺序 ``MODEL_INPUTS``，严禁将 ``channel_est`` 或
``ideal_channel`` 传入网络前向；``channel_est`` 仅在缺少 ``traditional_eq`` 时作为
诊断性 LMMSE 基线用于指标对比。
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor, nn

from .metrics import ReceiverMetricAccumulator


# 按模型 forward 签名顺序声明前向所需张量，避免泄露任何真值或外部信道估计。
MODEL_INPUTS = (
    "rx_grid",
    "dmrs_grid",
    "dmrs_mask",
    "noise_var",
    "data_mask",
    "qm",
    "code_rate",
    "num_rbs",
)


def move_to_device(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    """将批次字典中的所有张量异步传输到目标计算设备。

    Args:
        batch: 由 ``DataLoader`` 产出的张量字典。
        device: 目标 PyTorch 设备（CPU 或 CUDA）。

    Returns:
        与输入同键、张量已位于 ``device`` 的新字典。
    """
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def run_epoch(
    model: nn.Module,
    loader: Iterable[dict[str, Tensor]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    gradient_clip_norm: float = 1.0,
    amp_enabled: bool = False,
    num_iterations: int | None = None,
    return_all_iterations: bool | None = None,
) -> dict[str, float]:
    """执行一个完整 epoch 的训练或评估，并汇总损失、BER 与 EVM 指标。

    Args:
        model: 神经接收机实例，调用时会按 ``MODEL_INPUTS`` 解包传参。
        loader: 产出批次字典的可迭代数据加载器。
        criterion: 损失模块，返回至少包含 ``"loss"`` 标量的损失字典。
        device: 前向与反传执行设备。
        optimizer: 传入优化器时进入训练模式并更新权重；为 ``None`` 时执行只读评估。
        scaler: 可选的混合精度梯度缩放器，仅在启用时参与反传与参数步进。
        gradient_clip_norm: 反向传播后全局梯度 L2 范数裁剪阈值。
        amp_enabled: 是否在 CUDA 设备上开启 float16 自动混合精度前向计算。
        num_iterations: 可选截断迭代深度；为 ``None`` 时使用模型全部迭代轮次。
        return_all_iterations: 可选开关，显式指定是否返回每轮读出列表以计算全轮累加损失；
            为 ``None`` 时沿用模型自身在训练/评估模式下的默认策略。

    Returns:
        由 ``ReceiverMetricAccumulator.compute()`` 生成的平均损失、总 BER（含 95%
        零误码上界）及神经/传统均衡 EVM 指标字典。
    """
    training = optimizer is not None
    model.train(training)
    accumulator = ReceiverMetricAccumulator()
    forward_kwargs: dict[str, Any] = {}
    if num_iterations is not None:
        forward_kwargs["num_iterations"] = num_iterations
    if return_all_iterations is not None:
        forward_kwargs["return_all_iterations"] = return_all_iterations
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch in loader:
            batch = move_to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            # 仅在 CUDA 下启用 float16 autocast，CPU 评估或训练保持全精度。
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled and device.type == "cuda",
            ):
                outputs = model(
                    *(batch[name] for name in MODEL_INPUTS), **forward_kwargs
                )
                losses = criterion(outputs, batch)
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(losses["loss"]).backward()
                    # 先反缩放梯度再做范数裁剪，确保阈值按真实梯度尺度生效。
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    losses["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                    optimizer.step()
            with torch.no_grad():
                # 优先使用数据集自带的传统接收机均衡输出；训练阶段跳过现算 LMMSE 诊断基线以减少额外开销。
                baseline = batch.get("traditional_eq")
                if not training and baseline is None and "channel_est" in batch:
                    from .model import lmmse_equalize

                    baseline = lmmse_equalize(
                        batch["rx_grid"],
                        batch["channel_est"],
                        batch["noise_var"],
                        batch["data_mask"].any(dim=-1),
                    )
                accumulator.update(losses, outputs, batch, baseline)
    return accumulator.compute()
