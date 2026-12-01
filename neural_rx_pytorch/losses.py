"""面向可变 MCS 与动态资源分配的多任务掩码损失模块。

定义 ``ReceiverLoss``，将编码比特 BCE 损失、均衡星座点归一化 MSE 损失、
可选的理想信道监督损失以及 DM-RS 导频重建一致性损失按配置权重组合。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ReceiverLoss(nn.Module):
    """联合神经接收机多任务掩码损失函数。

    依据每个样本的 ``data_mask``、``dmrs_mask`` 与调制阶数 ``qm`` 精确屏蔽填充 RE
    及无效比特位，仅对有效资源单元与有效比特计算梯度。
    """

    def __init__(
        self,
        bit_weight: float = 1.0,
        symbol_weight: float = 0.2,
        channel_weight: float = 0.05,
        pilot_weight: float = 0.05,
    ):
        """初始化各损失分支权重。

        Args:
            bit_weight: 编码比特二元交叉熵损失权重。
            symbol_weight: 均衡符号归一化误差功率损失权重。
            channel_weight: 数据位置精细化信道相对误差损失权重；仅当批次包含
                ``ideal_channel`` 且该权重大于 0 时生效。
            pilot_weight: 导频位置接收信号重建一致性损失权重。
        """
        super().__init__()
        self.bit_weight = bit_weight
        self.symbol_weight = symbol_weight
        self.channel_weight = channel_weight
        self.pilot_weight = pilot_weight

    def forward(
        self, outputs: dict[str, Tensor], batch: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """计算总损失及各项拆分损失标量。

        Args:
            outputs: 模型前向输出字典，需包含 ``bit_logits``（正值表示 bit 1）、
                ``equalized_symbols`` 与 ``refined_channel``。
            batch: 批数据字典，需包含 ``data_mask``、``dmrs_mask``、``dmrs_grid``、
                ``rx_grid``、``qm``、``coded_bits``、``tx_symbols``，以及可选的
                ``ideal_channel``。

        Returns:
            包含 ``loss``、``bit_loss``、``symbol_loss``、``channel_loss`` 和
            ``pilot_loss`` 的标量张量字典。
        """
        data_mask = batch["data_mask"].bool()
        # 仅对 data_mask 为真且比特索引小于该样本调制阶数 qm 的位置计算比特损失。
        max_bits = outputs["bit_logits"].shape[-1]
        bit_positions = torch.arange(max_bits, device=data_mask.device)
        bit_mask = data_mask[..., None] & (bit_positions < batch["qm"][:, None, None, None, None])

        raw_bce = F.binary_cross_entropy_with_logits(
            outputs["bit_logits"], batch["coded_bits"], reduction="none"
        )
        bit_loss = (raw_bce * bit_mask).sum() / bit_mask.sum().clamp_min(1)

        # 以真实发送符号能量归一化误差功率，避免不同星座平均功率或 RB 数量带来的尺度偏移。
        error_power = (outputs["equalized_symbols"] - batch["tx_symbols"]).square().sum(-1)
        reference_power = batch["tx_symbols"].square().sum(-1)
        symbol_loss = (error_power * data_mask).sum() / (
            (reference_power * data_mask).sum().clamp_min(1e-8)
        )
        zero = bit_loss.new_zeros(())
        channel_loss = zero
        if "ideal_channel" in batch and self.channel_weight > 0.0:
            # data_mask 形状为 [B, S, K, L]，扩展 RX 与 IQ 维度以覆盖信道矩阵 [B, S, K, R, L, 2]。
            channel_mask = data_mask[:, :, :, None, :, None]
            channel_error = (
                outputs["refined_channel"] - batch["ideal_channel"]
            ).square()
            channel_power = batch["ideal_channel"].square()
            channel_loss = (channel_error * channel_mask).sum() / (
                (channel_power * channel_mask).sum().clamp_min(1e-8)
            )

        # 导频一致性约束要求估计信道乘以已知 DM-RS 后能准确复原接收网格中的导频观测。
        # 在 float32 下构造复数视图，防止 AMP 开启 float16 时 view_as_complex 或 einsum 精度不足。
        rx = torch.view_as_complex(batch["rx_grid"].float().contiguous())
        channel = torch.view_as_complex(
            outputs["refined_channel"].float().contiguous()
        )
        dmrs = torch.view_as_complex(batch["dmrs_grid"].float().contiguous())
        reconstructed = torch.einsum("bskrl,bskl->bskr", channel, dmrs)
        pilot_mask = batch["dmrs_mask"].any(dim=-1)
        pilot_error = (rx - reconstructed).abs().square()
        pilot_power = rx.abs().square()
        pilot_loss = (pilot_error * pilot_mask[..., None]).sum() / (
            (pilot_power * pilot_mask[..., None]).sum().clamp_min(1e-8)
        )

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

