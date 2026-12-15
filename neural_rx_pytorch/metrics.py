"""神经接收机验证与测试阶段评价指标计算与跨批次累计工具。

提供带掩码的 EVM、编码比特 BER（使用 float64 计数防止 AMP float16 溢出）
以及支持变长 RB 批次的精确分子/分母累计器，并按三倍法则计算零误码 95% 上界。
"""

from __future__ import annotations

import torch
from torch import Tensor


def masked_evm(estimate: Tensor, reference: Tensor, mask: Tensor) -> Tensor:
    """计算带掩码保护的误差矢量幅度（EVM，RMS 比值而非百分比）。

    Args:
        estimate: 均衡器输出的估计符号张量，末维为 ``[real, imag]``。
        reference: 作为真值的参考发送符号张量，形状与 ``estimate`` 一致。
        mask: 布尔或数值有效符号掩码，形状与 ``estimate[..., 0]`` 一致。

    Returns:
        标量 RMS EVM 张量，分母下限钳位至 ``1e-12`` 以防全零掩码除零。
    """
    error_power, reference_power = masked_evm_sums(estimate, reference, mask)
    return torch.sqrt(error_power / reference_power.clamp_min(1e-12))


def masked_evm_sums(
    estimate: Tensor, reference: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor]:
    """在 float64 精度下计算有效 RE 的符号误差功率和与参考功率和。

    Args:
        estimate: 估计符号张量，末维为 ``[real, imag]``。
        reference: 参考发送符号张量，末维为 ``[real, imag]``。
        mask: 有效数据 RE 掩码。

    Returns:
        二元组 ``(error_power_sum, reference_power_sum)``，均为 float64 标量张量。
    """
    mask = mask.to(torch.float64)
    error = (estimate.double() - reference.double()).square().sum(dim=-1)
    power = reference.double().square().sum(dim=-1)
    return (error * mask).sum(), (power * mask).sum()


def masked_ber(logits: Tensor, bits: Tensor, data_mask: Tensor, qm: Tensor) -> Tensor:
    """计算避免 AMP float16 溢出的编码比特误码率（BER）。

    常规 PDSCH 批次的有效比特数远超 float16 最大正整数 65,504；若直接沿用
    CUDA autocast 产出的 float16 ``logits`` 数据类型做求和，计数会溢出为
    ``inf``，从而导致 ``inf/inf``（NaN）或失真的 0 误码率。

    Args:
        logits: 模型输出的比特对数几率张量，正值表示预测为 bit 1。
        bits: 参考编码比特标签张量（0/1）。
        data_mask: 数据 RE 有效掩码，形状 ``[B, S, K, L]``。
        qm: 每个样本的调制阶数（每符号比特数），形状 ``[B]``。

    Returns:
        标量 float64 BER 张量。
    """
    error_count, bit_count = masked_ber_counts(logits, bits, data_mask, qm)
    return error_count / bit_count.clamp_min(1.0)


def masked_ber_counts(
    logits: Tensor, bits: Tensor, data_mask: Tensor, qm: Tensor
) -> tuple[Tensor, Tensor]:
    """统计有效数据位置上的错判比特总数与有效总比特数。

    Args:
        logits: 比特 logits，形状 ``[B, S, K, L, Qmax]``，正值表示 bit 1。
        bits: 参考编码比特，形状 ``[B, S, K, L, Qmax]``。
        data_mask: 数据 RE 掩码，形状 ``[B, S, K, L]``。
        qm: 每样本调制阶数，形状 ``[B]``。

    Returns:
        二元组 ``(error_count, bit_count)``，均以 float64 标量张量返回。
    """
    positions = torch.arange(logits.shape[-1], device=logits.device)
    mask = data_mask.bool()[..., None] & (positions < qm[:, None, None, None, None])
    errors = ((logits >= 0) != (bits >= 0.5)) & mask
    return errors.sum(dtype=torch.float64), mask.sum(dtype=torch.float64)


class MetricAccumulator:
    """按样本数加权的标量指标均值累计器。"""

    def __init__(self) -> None:
        """初始化各指标加权总和字典与样本计数。"""
        self.totals: dict[str, float] = {}
        self.count = 0

    def update(self, values: dict[str, float], weight: int) -> None:
        """向累计器追加一组标量指标。

        Args:
            values: 当前批次的指标名称到浮点值的映射。
            weight: 当前批次样本数，用作加权平均权重。
        """
        for name, value in values.items():
            self.totals[name] = self.totals.get(name, 0.0) + float(value) * weight
        self.count += weight

    def merge(self, other: "MetricAccumulator") -> None:
        """将另一个累计器的加权总和与样本数合并至当前实例。

        Args:
            other: 待合并的同类标量指标累计器。
        """
        for name, total in other.totals.items():
            self.totals[name] = self.totals.get(name, 0.0) + total
        self.count += other.count

    def compute(self) -> dict[str, float]:
        """计算所有已累计指标的加权平均值。

        Returns:
            指标名称到平均浮点值的字典。

        Raises:
            RuntimeError: 在尚未累计任何样本时调用将抛出异常。
        """
        if not self.count:
            raise RuntimeError("No samples were accumulated.")
        return {name: value / self.count for name, value in self.totals.items()}


class ReceiverMetricAccumulator:
    """跨变长批次精确累计损失、BER 计数及神经/传统均衡 EVM 分子分母。

    直接累计错判比特数、总比特数以及误差功率/参考功率和，避免先算单批均值
    再平均导致的变长 RB 样本加权偏差。
    """

    def __init__(self) -> None:
        """初始化损失累计器及 BER、EVM 原始统计量。"""
        self.losses = MetricAccumulator()
        self.bit_errors = 0.0
        self.bit_count = 0.0
        self.neural_error_power = 0.0
        self.neural_reference_power = 0.0
        self.traditional_error_power = 0.0
        self.traditional_reference_power = 0.0

    @property
    def count(self) -> int:
        """已累计的样本总数。"""
        return self.losses.count

    def update(
        self,
        losses: dict[str, Tensor],
        outputs: dict[str, Tensor],
        batch: dict[str, Tensor],
        traditional: Tensor | None,
    ) -> None:
        """用单个批次的损失与前向输出更新全局统计量。

        Args:
            losses: ``ReceiverLoss`` 返回的损失字典。
            outputs: 神经接收机前向输出字典。
            batch: 当前批数据字典，包含真实符号与编码比特标签。
            traditional: 可选传统均衡符号张量（来自 ``traditional_eq`` 或诊断 LMMSE）。
        """
        batch_size = int(batch["rx_grid"].shape[0])
        self.losses.update(
            {name: float(value.detach()) for name, value in losses.items()}, batch_size
        )
        errors, bits = masked_ber_counts(
            outputs["bit_logits"], batch["coded_bits"], batch["data_mask"], batch["qm"]
        )
        self.bit_errors += float(errors)
        self.bit_count += float(bits)
        # 当模型关闭均衡符号输出头（use_symbol_head=False）时跳过神经 EVM 统计。
        if "equalized_symbols" in outputs:
            neural_error, neural_reference = masked_evm_sums(
                outputs["equalized_symbols"], batch["tx_symbols"], batch["data_mask"]
            )
            self.neural_error_power += float(neural_error)
            self.neural_reference_power += float(neural_reference)
        if traditional is not None:
            traditional_error, traditional_reference = masked_evm_sums(
                traditional, batch["tx_symbols"], batch["data_mask"]
            )
            self.traditional_error_power += float(traditional_error)
            self.traditional_reference_power += float(traditional_reference)

    def merge(self, other: "ReceiverMetricAccumulator") -> None:
        """将另一个接收机指标累计器的原始统计量合并至当前实例。

        用于 OOM 微批次拆分重试时，在整批全部微批次成功后再事务性提交统计结果，
        避免中途 OOM 重试导致样本被重复计数。

        Args:
            other: 待合并的接收机指标累计器。
        """
        self.losses.merge(other.losses)
        self.bit_errors += other.bit_errors
        self.bit_count += other.bit_count
        self.neural_error_power += other.neural_error_power
        self.neural_reference_power += other.neural_reference_power
        self.traditional_error_power += other.traditional_error_power
        self.traditional_reference_power += other.traditional_reference_power

    def compute(self) -> dict[str, float]:
        """汇总所有已累计批次的最终指标。

        Returns:
            包含平均损失、``ber``、``bit_errors``、``bit_count``、``ber_upper_95``，
            以及（在启用符号输出头时）``neural_evm`` 与（在提供传统均衡参考时）
            ``traditional_evm`` 的字典。
        """
        result = self.losses.compute()
        result["ber"] = self.bit_errors / max(1.0, self.bit_count)
        result["bit_errors"] = self.bit_errors
        result["bit_count"] = self.bit_count
        # 未观测到误码时实测 BER 为 0，但并不证明真实误码率严格为零；
        # 依据三倍法则给出单侧约 95% 置信上界 3 / bit_count。
        result["ber_upper_95"] = (
            3.0 / max(1.0, self.bit_count)
            if self.bit_errors == 0.0
            else result["ber"]
        )
        if self.neural_reference_power > 0:
            result["neural_evm"] = (
                self.neural_error_power / max(1e-12, self.neural_reference_power)
            ) ** 0.5
        if self.traditional_reference_power > 0:
            result["traditional_evm"] = (
                self.traditional_error_power / self.traditional_reference_power
            ) ** 0.5
        return result
