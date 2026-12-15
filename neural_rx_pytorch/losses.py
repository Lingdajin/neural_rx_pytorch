"""面向可变 MCS 与动态资源分配的多任务掩码损失模块。

定义 ``ReceiverLoss``，将编码比特 BCE 损失、均衡星座点归一化 MSE 损失、
可选的理想信道监督损失以及 DM-RS 导频重建一致性损失按配置权重组合；当模型返回
逐轮深监督读出列表 ``iteration_outputs`` 时，对所有迭代轮次的损失进行累加（或加权
平均），并同时输出每轮的标量总损失 ``iter_{t}_loss``。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ReceiverLoss(nn.Module):
    """联合神经接收机多任务掩码损失函数（支持逐轮深监督损失累加）。

    依据每个样本的 ``data_mask``、``dmrs_mask`` 与调制阶数 ``qm`` 精确屏蔽填充 RE
    及无效比特位，仅对有效资源单元与有效比特计算梯度；若模型输出包含
    ``iteration_outputs``，则对每一轮迭代的读出分别计算四项多任务损失并累加。
    """

    def __init__(
        self,
        bit_weight: float = 1.0,
        symbol_weight: float = 0.2,
        channel_weight: float = 0.05,
        pilot_weight: float = 0.05,
        iteration_loss_weights: Sequence[float] | None = None,
        iteration_loss_reduction: str = "sum",
    ):
        """初始化各损失分支权重及多轮深监督聚合策略。

        Args:
            bit_weight: 编码比特二元交叉熵损失权重。
            symbol_weight: 均衡符号归一化误差功率损失权重。
            channel_weight: 数据位置精细化信道相对误差损失权重；仅当批次包含
                ``ideal_channel`` 且该权重大于 0 时生效。
            pilot_weight: 导频位置接收信号重建一致性损失权重。
            iteration_loss_weights: 可选逐轮损失权重序列；为 ``None`` 时每轮权重均为
                ``1.0``（等权累加全部迭代轮次损失）。
            iteration_loss_reduction: 多轮损失聚合方式，支持 ``"sum"``（默认，累加
                所有轮次加权损失）或 ``"mean"``（按权重和归一化）。

        Raises:
            ValueError: 聚合方式非法、权重序列为空、包含负权重或总权重非正时抛出。
        """
        super().__init__()
        if iteration_loss_reduction not in ("sum", "mean"):
            raise ValueError(
                f"iteration_loss_reduction must be 'sum' or 'mean', got {iteration_loss_reduction!r}."
            )
        parsed_weights: tuple[float, ...] | None = None
        if iteration_loss_weights is not None:
            parsed_weights = tuple(float(value) for value in iteration_loss_weights)
            if not parsed_weights:
                raise ValueError("iteration_loss_weights must not be empty.")
            if any(weight < 0.0 for weight in parsed_weights):
                raise ValueError("iteration_loss_weights must be non-negative.")
            if sum(parsed_weights) <= 0.0:
                raise ValueError("iteration_loss_weights must have a positive sum.")

        self.bit_weight = bit_weight
        self.symbol_weight = symbol_weight
        self.channel_weight = channel_weight
        self.pilot_weight = pilot_weight
        self.iteration_loss_weights = parsed_weights
        self.iteration_loss_reduction = iteration_loss_reduction

    def _resolve_iteration_weights(self, num_steps: int) -> tuple[float, ...]:
        """根据实际迭代轮数解析每轮对应的损失权重。

        Args:
            num_steps: ``iteration_outputs`` 的长度。

        Returns:
            长度为 ``num_steps`` 的浮点权重元组。

        Raises:
            ValueError: 显式配置的 ``iteration_loss_weights`` 长度与 ``num_steps`` 不一致时抛出。
        """
        if self.iteration_loss_weights is None:
            return tuple(1.0 for _ in range(num_steps))
        if len(self.iteration_loss_weights) != num_steps:
            raise ValueError(
                f"iteration_loss_weights length ({len(self.iteration_loss_weights)}) "
                f"must match iteration_outputs length ({num_steps})."
            )
        return self.iteration_loss_weights

    def _compute_step_losses(
        self,
        step_outputs: dict[str, Tensor],
        batch: dict[str, Tensor],
        *,
        data_mask: Tensor,
        bit_mask: Tensor,
        bit_mask_sum: Tensor,
        reference_power_sum: Tensor | None,
        has_channel_target: bool,
        channel_mask: Tensor | None,
        channel_power_sum: Tensor | None,
        rx_complex: Tensor,
        dmrs_complex: Tensor,
        pilot_mask: Tensor,
        pilot_power_sum: Tensor,
    ) -> dict[str, Tensor]:
        """复用批级共享统计量计算单轮迭代读出的多任务掩码损失。"""
        raw_bce = F.binary_cross_entropy_with_logits(
            step_outputs["bit_logits"], batch["coded_bits"], reduction="none"
        )
        bit_loss = (raw_bce * bit_mask).sum() / bit_mask_sum

        symbol_loss = bit_loss.new_zeros(())
        if "equalized_symbols" in step_outputs:
            assert reference_power_sum is not None
            # 以真实发送符号能量归一化误差功率，避免不同星座平均功率或 RB 数量带来的尺度偏移。
            error_power = (step_outputs["equalized_symbols"] - batch["tx_symbols"]).square().sum(-1)
            symbol_loss = (error_power * data_mask).sum() / reference_power_sum

        channel_loss = bit_loss.new_zeros(())
        if has_channel_target:
            assert channel_mask is not None and channel_power_sum is not None
            channel_error = (
                step_outputs["refined_channel"] - batch["ideal_channel"]
            ).square()
            channel_loss = (channel_error * channel_mask).sum() / channel_power_sum

        # 导频一致性约束要求估计信道乘以已知 DM-RS 后能准确复原接收网格中的导频观测。
        # 在 float32 下构造复数视图，防止 AMP 开启 float16 时 view_as_complex 或 einsum 精度不足。
        channel = torch.view_as_complex(
            step_outputs["refined_channel"].float().contiguous()
        )
        reconstructed = torch.einsum("bskrl,bskl->bskr", channel, dmrs_complex)
        pilot_error = (rx_complex - reconstructed).abs().square()
        pilot_loss = (pilot_error * pilot_mask[..., None]).sum() / pilot_power_sum

        total = (
            self.bit_weight * bit_loss
            + self.symbol_weight * symbol_loss
            + self.channel_weight * channel_loss
            + self.pilot_weight * pilot_loss
        )
        return {
            "loss": total,
            "bit_loss": bit_loss,
            "symbol_loss": symbol_loss,
            "channel_loss": channel_loss,
            "pilot_loss": pilot_loss,
        }

    def forward(
        self, outputs: dict[str, Any], batch: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """计算总损失及各项拆分损失标量。

        当 ``outputs`` 包含 ``"iteration_outputs"`` 时，依次对每一轮迭代读出计算
        多任务损失并按配置累加（默认等权求和），同时返回 ``iter_{t}_loss`` 以便监控
        各截断深度的收敛曲线；否则退化为单轮读出损失计算。

        Args:
            outputs: 模型前向输出字典，需包含 ``bit_logits``（正值表示 bit 1）与
                ``refined_channel``，可选包含 ``equalized_symbols``（当关闭均衡符号输出头
                ``use_symbol_head=False`` 时自动跳过符号损失并置零）以及
                ``iteration_outputs`` 列表。
            batch: 批数据字典，需包含 ``data_mask``、``dmrs_mask``、``dmrs_grid``、
                ``rx_grid``、``qm``、``coded_bits``，以及（在输出含 ``equalized_symbols``
                时的）``tx_symbols`` 和可选的 ``ideal_channel``。

        Returns:
            包含 ``loss``、``bit_loss``、``symbol_loss``、``channel_loss`` 和
            ``pilot_loss`` 的标量张量字典；若输入含 ``iteration_outputs``，还包含
            ``iter_1_loss`` 至 ``iter_T_loss``。

        Raises:
            ValueError: ``iteration_outputs`` 为空或与配置权重长度不匹配时抛出。
        """
        # 批级掩码与参考能量在所有迭代轮次间完全相同，预先计算一次以减少重复开销。
        data_mask = batch["data_mask"].bool()
        max_bits = outputs["bit_logits"].shape[-1]
        bit_positions = torch.arange(max_bits, device=data_mask.device)
        bit_mask = data_mask[..., None] & (bit_positions < batch["qm"][:, None, None, None, None])
        bit_mask_sum = bit_mask.sum().clamp_min(1)

        iteration_outputs = outputs.get("iteration_outputs")
        has_symbol_output = (
            any("equalized_symbols" in step for step in iteration_outputs)
            if iteration_outputs is not None
            else "equalized_symbols" in outputs
        )
        reference_power_sum: Tensor | None = None
        if has_symbol_output:
            reference_power = batch["tx_symbols"].square().sum(-1)
            reference_power_sum = (reference_power * data_mask).sum().clamp_min(1e-8)

        has_channel_target = "ideal_channel" in batch and self.channel_weight > 0.0
        channel_mask: Tensor | None = None
        channel_power_sum: Tensor | None = None
        if has_channel_target:
            # data_mask 形状为 [B, S, K, L]，扩展 RX 与 IQ 维度以覆盖信道矩阵 [B, S, K, R, L, 2]。
            channel_mask = data_mask[:, :, :, None, :, None]
            channel_power = batch["ideal_channel"].square()
            channel_power_sum = (channel_power * channel_mask).sum().clamp_min(1e-8)

        rx_complex = torch.view_as_complex(batch["rx_grid"].float().contiguous())
        dmrs_complex = torch.view_as_complex(batch["dmrs_grid"].float().contiguous())
        pilot_mask = batch["dmrs_mask"].any(dim=-1)
        pilot_power_sum = (
            rx_complex.abs().square() * pilot_mask[..., None]
        ).sum().clamp_min(1e-8)

        shared_stats = dict(
            data_mask=data_mask,
            bit_mask=bit_mask,
            bit_mask_sum=bit_mask_sum,
            reference_power_sum=reference_power_sum,
            has_channel_target=has_channel_target,
            channel_mask=channel_mask,
            channel_power_sum=channel_power_sum,
            rx_complex=rx_complex,
            dmrs_complex=dmrs_complex,
            pilot_mask=pilot_mask,
            pilot_power_sum=pilot_power_sum,
        )

        if iteration_outputs is None:
            return self._compute_step_losses(outputs, batch, **shared_stats)

        if len(iteration_outputs) == 0:
            raise ValueError("iteration_outputs must not be empty.")

        weights = self._resolve_iteration_weights(len(iteration_outputs))
        scale = 1.0 / sum(weights) if self.iteration_loss_reduction == "mean" else 1.0

        total_loss: Tensor | None = None
        total_bit_loss: Tensor | None = None
        total_symbol_loss: Tensor | None = None
        total_channel_loss: Tensor | None = None
        total_pilot_loss: Tensor | None = None
        per_iteration_losses: dict[str, Tensor] = {}

        for step_index, (step_out, weight) in enumerate(
            zip(iteration_outputs, weights), start=1
        ):
            step_losses = self._compute_step_losses(step_out, batch, **shared_stats)
            per_iteration_losses[f"iter_{step_index}_loss"] = step_losses["loss"]
            factor = weight * scale
            if total_loss is None:
                total_loss = factor * step_losses["loss"]
                total_bit_loss = factor * step_losses["bit_loss"]
                total_symbol_loss = factor * step_losses["symbol_loss"]
                total_channel_loss = factor * step_losses["channel_loss"]
                total_pilot_loss = factor * step_losses["pilot_loss"]
            else:
                assert (
                    total_bit_loss is not None
                    and total_symbol_loss is not None
                    and total_channel_loss is not None
                    and total_pilot_loss is not None
                )
                total_loss = total_loss + factor * step_losses["loss"]
                total_bit_loss = total_bit_loss + factor * step_losses["bit_loss"]
                total_symbol_loss = total_symbol_loss + factor * step_losses["symbol_loss"]
                total_channel_loss = total_channel_loss + factor * step_losses["channel_loss"]
                total_pilot_loss = total_pilot_loss + factor * step_losses["pilot_loss"]

        assert (
            total_loss is not None
            and total_bit_loss is not None
            and total_symbol_loss is not None
            and total_channel_loss is not None
            and total_pilot_loss is not None
        )
        result: dict[str, Tensor] = {
            "loss": total_loss,
            "bit_loss": total_bit_loss,
            "symbol_loss": total_symbol_loss,
            "channel_loss": total_channel_loss,
            "pilot_loss": total_pilot_loss,
        }
        result.update(per_iteration_losses)
        return result

