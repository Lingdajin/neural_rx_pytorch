"""面向均衡星座输出头的软阈值（STH）与残差连接模块。

参考论文 Sotomayor et al., *MMSE-Driven Signal Constellation Scatterplot Using
Neural Networks-Based Nonlinear Equalizers* (JLT 2024)，在训练阶段于回归型均衡符号
输出头后端串联“软阈值投影（Soft-Thresholding, STH）+ 尺度保持残差连接”，将
MMSE 准则诱导的去噪与星座网格化效应（MMSE-scatterplot / 牢窗效应）交由 STH 层
承接，使前端均衡网络专注于信道均衡；在评估与推理阶段完全移除 STH 层，零额外开销
输出保留类高斯噪声分布与高软信息的均衡星座符号。

核心实现要点：
1. **3GPP TS 38.211 方形 M-QAM 可分离等价实现**：对单位平均功率方形 ``M``-QAM
   星座（``Qm ∈ {2, 4, 6, 8, 10}``，满足 ``X = A × A``），二维复符号 STH 数学上
   严格等价于对 I/Q 两路分别施加一维 PAM STH，使 1024-QAM 每符号计算与显存从
   ``O(1024)`` 降至 ``O(32)``，结果与二维式 (5) 逐元素一致。
2. **尺度保持残差连接**：训练态输出 ``r_3 = alpha * r_2 + (1 - alpha) * STH(r_2; sigma^2)``
   （默认 ``alpha = 0.5``，即 ``(r_2 + STH(r_2)) / 2``）。一方面维持论文式 (9d) 的
   残差梯度通道 ``alpha + (1 - alpha) * d(STH)/d(r_2)``，避免小 ``sigma^2`` 时阶梯
   平台区梯度消失；另一方面严格保持单位星座幅度不动点（``r_2 = x`` 时 ``r_3 = x``），
   避免原始无缩放求和导致的 0.5 倍幅度坍缩以及 QPSK/外圈符号幅度漂移。
3. **每调制阶数独立可学习方差与 AMP 安全**：各调制分支独立持有可学习标量
   ``log_sigma2``（默认按该调制半相邻间距平方 ``(d_min / 2)^2 = 3 / (2*(2^Qm - 1))``
   初始化，64-QAM 对应 ``0.0238``，与论文 ``0.025`` 吻合），且 STH 内部在 CUDA
   AMP 下强制以 ``float32`` 计算以防止半精度 ``softmax`` 溢出。
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DEFAULT_STH_RESIDUAL_WEIGHT = 0.5
DEFAULT_STH_MIN_SIGMA2 = 1e-5
DEFAULT_STH_MAX_SIGMA2 = 10.0


def validate_sth_hyperparams(
    residual_weight: float,
    init_sigma2: float | None,
) -> tuple[float, float | None]:
    """校验 STH + 残差连接超参数的合法性并返回规范化浮点值。

    Args:
        residual_weight: 残差恒等支路权重 ``alpha``，须为位于 ``[0.0, 1.0)`` 内的有限
            浮点数；设为 ``0.0`` 退化为无残差纯 STH（论文 Fig. 5a），默认 ``0.5`` 对应
            对称尺度保持残差均值 ``0.5 * (r_2 + STH(r_2))``。
        init_sigma2: 可选的统一初始方差 ``sigma^2``；为 ``None`` 时按调制阶数自动采用
            ``default_sth_sigma2(qm)``，否则须为有限正浮点数。

    Returns:
        校验并转换后的二元组 ``(residual_weight, init_sigma2)``。

    Raises:
        ValueError: 当 ``residual_weight`` 超出 ``[0.0, 1.0)`` 或 ``init_sigma2`` 非正、
            非有限时抛出。
    """
    if isinstance(residual_weight, bool):
        raise ValueError("symbol_sth_residual_weight must be a float in [0.0, 1.0).")
    weight = float(residual_weight)
    if not math.isfinite(weight) or not (0.0 <= weight < 1.0):
        raise ValueError(
            f"symbol_sth_residual_weight must be finite and in [0.0, 1.0), got {residual_weight!r}."
        )

    parsed_sigma2: float | None = None
    if init_sigma2 is not None:
        if isinstance(init_sigma2, bool):
            raise ValueError("symbol_sth_init_sigma2 must be a positive float or None.")
        parsed_sigma2 = float(init_sigma2)
        if not math.isfinite(parsed_sigma2) or parsed_sigma2 <= 0.0:
            raise ValueError(
                f"symbol_sth_init_sigma2 must be finite and positive, got {init_sigma2!r}."
            )
    return weight, parsed_sigma2


def qam_pam_levels(
    qm: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """生成 3GPP TS 38.211 单位平均功率方形 ``M``-QAM 星座的一维 PAM 电平表。

    对调制阶数 ``qm``（对应 ``M = 2^qm``，I/Q 每路含 ``L = 2^(qm/2)`` 个等距奇数电平），
    按 ``sqrt(2 * (M - 1) / 3)`` 归一化，使二维复符号满足 ``E[|x|^2] = 1``。

    Args:
        qm: 调制阶数（每符号比特数），须为正偶数（如 2、4、6、8、10）。
        device: 目标计算设备，默认 CPU。
        dtype: 目标浮点类型，默认 ``torch.float32``。

    Returns:
        升序排列的一维 PAM 电平张量，形状为 ``[2^(qm/2)]``。

    Raises:
        ValueError: 当 ``qm`` 不是大于等于 2 的偶数整数时抛出。
    """
    if isinstance(qm, bool) or not isinstance(qm, int) or qm < 2 or qm % 2 != 0:
        raise ValueError(
            f"Square M-QAM STH requires a positive even integer Qm (e.g. 2,4,6,8,10), got {qm!r}."
        )
    side = 1 << (qm // 2)
    constellation_size = 1 << qm
    # 3GPP TS 38.211 单位平均符号能量归一化因子：E[I^2 + Q^2] = 2 * (L^2 - 1) / 3 = 2 * (M - 1) / 3。
    norm = math.sqrt(2.0 * (constellation_size - 1) / 3.0)
    levels = torch.arange(-(side - 1), side, 2, dtype=torch.float64) / norm
    return levels.to(device=device, dtype=dtype)


def default_sth_sigma2(qm: int) -> float:
    """计算指定方形 ``M``-QAM 调制的物理尺度默认初始 STH 方差 ``sigma_0^2``。

    取相邻星座点半间距的平方 ``(d_min / 2)^2 = 3 / (2 * (2^qm - 1))``，使得决策边界中点
    处的初始指数项 ``(d_min / 2)^2 / sigma_0^2 = 1``，确保所有调制阶数在训练初期均位于
    平滑软阶梯区间（QPSK=0.500、16-QAM=0.100、64-QAM=0.0238≈论文 0.025、
    256-QAM=0.00588、1024-QAM=0.00147）。

    Args:
        qm: 调制阶数，须为正偶数（如 2、4、6、8、10）。

    Returns:
        标量初始复噪声方差 ``sigma_0^2``。

    Raises:
        ValueError: 当 ``qm`` 不是大于等于 2 的偶数整数时抛出。
    """
    if isinstance(qm, bool) or not isinstance(qm, int) or qm < 2 or qm % 2 != 0:
        raise ValueError(
            f"Square M-QAM STH requires a positive even integer Qm (e.g. 2,4,6,8,10), got {qm!r}."
        )
    constellation_size = 1 << qm
    return 3.0 / (2.0 * (constellation_size - 1))


class ResidualSoftThresholding(nn.Module):
    """训练期生效的软阈值投影（STH）+ 尺度保持残差连接层。

    在 ``train()`` 模式下，将输入均衡复符号 ``r_2`` 映射为
    ``r_3 = alpha * r_2 + (1 - alpha) * S_X(r_2; sigma^2)``，其中 ``S_X`` 为面向
    ``2^qm``-QAM 星座的后验均值软阈值函数，``sigma^2 = exp(log_sigma2)`` 为该调制
    分支独享的可学习正参数；在 ``eval()`` 模式下直接恒等直通返回 ``r_2``，零额外开销
    剥离去噪器并消除星座牢窗网格畸变。
    """

    pam_levels: Tensor

    def __init__(
        self,
        qm: int,
        residual_weight: float = DEFAULT_STH_RESIDUAL_WEIGHT,
        init_sigma2: float | None = None,
        min_sigma2: float = DEFAULT_STH_MIN_SIGMA2,
        max_sigma2: float = DEFAULT_STH_MAX_SIGMA2,
    ) -> None:
        """初始化面向特定调制阶数的 STH + 残差连接模块。

        Args:
            qm: 对应调制阶数（如 2、4、6、8、10）。
            residual_weight: 残差恒等支路权重 ``alpha``，取值范围 ``[0.0, 1.0)``，
                默认 ``0.5``。
            init_sigma2: 初始方差 ``sigma^2``；为 ``None`` 时自动采用
                ``default_sth_sigma2(qm)``。
            min_sigma2: 可学习方差下限钳位，防止极端收缩导致 ``softmax`` 除零或下溢。
            max_sigma2: 可学习方差上限钳位，防止方差发散导致 STH 退化为常零。

        Raises:
            ValueError: 当 ``qm``、``residual_weight``、``init_sigma2`` 或方差上下界
                参数非法时抛出。
        """
        super().__init__()
        weight, parsed_init = validate_sth_hyperparams(residual_weight, init_sigma2)
        if min_sigma2 <= 0.0 or max_sigma2 <= min_sigma2:
            raise ValueError(
                f"Require 0 < min_sigma2 < max_sigma2, got min={min_sigma2}, max={max_sigma2}."
            )
        levels = qam_pam_levels(qm, dtype=torch.float32)
        resolved_init = default_sth_sigma2(qm) if parsed_init is None else parsed_init
        clamped_init = min(max(resolved_init, float(min_sigma2)), float(max_sigma2))

        self.qm = int(qm)
        self.residual_weight = weight
        self.min_sigma2 = float(min_sigma2)
        self.max_sigma2 = float(max_sigma2)
        # PAM 电平表完全由 qm 确定，注册为 non-persistent buffer 以保持检查点精简。
        self.register_buffer("pam_levels", levels, persistent=False)
        self.log_sigma2 = nn.Parameter(
            torch.tensor(math.log(clamped_init), dtype=torch.float32)
        )

    @property
    def sigma2(self) -> Tensor:
        """返回经安全区间钳位后的当前正值 STH 方差 ``sigma^2``（float32 标量张量）。"""
        return self.log_sigma2.float().exp().clamp(
            min=self.min_sigma2, max=self.max_sigma2
        )

    def soft_threshold(self, symbols: Tensor) -> Tensor:
        """对末维为 ``[real, imag]`` 的符号张量执行精确可分离二维方形 QAM STH 投影。

        内部在 ``float32`` 下（并临时关闭 CUDA autocast）完成平方距离、``softmax`` 与
        加权求和，保证 AMP FP16 训练下小 ``sigma^2``（如 1024-QAM 的 ``1e-4``）不发生
        指数上溢或 ``NaN``。

        Args:
            symbols: 均衡复符号实值视图张量，形状为 ``[..., 2]``。

        Returns:
            经 STH 投影后的 ``float32`` 符号张量，形状与 ``symbols`` 相同。

        Raises:
            ValueError: 当 ``symbols`` 末维不为 2 时抛出。
        """
        if symbols.ndim < 1 or symbols.shape[-1] != 2:
            raise ValueError(
                f"STH input symbols must have final dimension 2 ([real, imag]), got {tuple(symbols.shape)}."
            )
        # 方形 M-QAM 满足 |r - x|^2 = (r_I - x_I)^2 + (r_Q - x_Q)^2，二维 STH 严格可分离为
        # 沿 I/Q 两路独立执行的 1D PAM STH，分母同为复噪声方差 sigma^2（对应论文式 (5)）。
        if symbols.device.type == "cuda":
            with torch.amp.autocast("cuda", enabled=False):
                r2_f32 = symbols.float()
                levels = self.pam_levels.to(device=symbols.device, dtype=torch.float32)
                sigma2 = self.sigma2.to(device=symbols.device)
                sq_dist = (r2_f32.unsqueeze(-1) - levels).square()
                weights = F.softmax(-sq_dist / sigma2, dim=-1)
                return torch.matmul(weights, levels)

        r2_f32 = symbols.float()
        levels = self.pam_levels.to(device=symbols.device, dtype=torch.float32)
        sigma2 = self.sigma2.to(device=symbols.device)
        sq_dist = (r2_f32.unsqueeze(-1) - levels).square()
        weights = F.softmax(-sq_dist / sigma2, dim=-1)
        return torch.matmul(weights, levels)

    def forward(self, symbols: Tensor) -> Tensor:
        """训练态执行 STH + 尺度保持残差连接，评估/推理态恒等直通返回 ``r_2``。

        Args:
            symbols: 均衡器输出的原始复符号估计 ``r_2``，形状为 ``[..., 2]``。

        Returns:
            评估/推理态返回原张量 ``r_2``；训练态返回
            ``alpha * r_2 + (1 - alpha) * STH(r_2; sigma^2)``，形状与数据类型均与输入一致。
        """
        if not self.training:
            return symbols

        denoised_f32 = self.soft_threshold(symbols)
        if self.residual_weight == 0.0:
            return denoised_f32.to(dtype=symbols.dtype)
        # 凸残差组合在保持单位星座幅度的同时提供恒定梯度支路，缓解小 sigma^2 梯度消失与外圈漂移。
        blended_f32 = (
            self.residual_weight * symbols.float()
            + (1.0 - self.residual_weight) * denoised_f32
        )
        return blended_f32.to(dtype=symbols.dtype)


class STHSymbolHead(nn.Module):
    """为三通道均衡符号输出头（``[I, Q, log_symbol_var]``）挂载训练期 STH + 残差层的包装器。

    支持两种通道布局：
    - ``channel_dim = -1``：通道末维布局 ``[..., 3]``（用于 ``AxialRBLSTMReceiver``）；
    - ``channel_dim = 1``：通道优先布局 ``[N, 3, S, K]``（用于 ``NeuralPDSCHReceiver``）。

    仅对前两通道的复符号 ``[I, Q]`` 在训练态施加 ``ResidualSoftThresholding``，第三通道
    ``log_symbol_var`` 原样透传；在评估/推理态直接返回基础输出头 ``head`` 的原始结果，
    实现论文所述“训练期解耦、推理期零开销剥离”。
    """

    def __init__(
        self,
        head: nn.Module,
        qm: int,
        *,
        channel_dim: int = -1,
        residual_weight: float = DEFAULT_STH_RESIDUAL_WEIGHT,
        init_sigma2: float | None = None,
    ) -> None:
        """初始化带 STH + 残差连接的均衡符号输出头。

        Args:
            head: 原始三通道均衡符号输出子模块（输出 ``[I, Q, log_symbol_var]``）。
            qm: 该路由分支对应的调制阶数（如 2、4、6、8、10）。
            channel_dim: 三通道所在的维度索引，仅支持 ``-1`` 或 ``1``。
            residual_weight: 残差支路权重 ``alpha``，取值范围 ``[0.0, 1.0)``。
            init_sigma2: 可选的初始 STH 方差；为 ``None`` 时按 ``qm`` 自动初始化。

        Raises:
            ValueError: ``channel_dim`` 非 ``-1``/``1`` 或 STH 参数非法时抛出。
        """
        super().__init__()
        if channel_dim not in (-1, 1):
            raise ValueError(
                f"STHSymbolHead channel_dim must be -1 or 1, got {channel_dim!r}."
            )
        self.head = head
        self.channel_dim = channel_dim
        self.sth = ResidualSoftThresholding(
            qm=qm,
            residual_weight=residual_weight,
            init_sigma2=init_sigma2,
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """前向计算均衡符号与对数方差，训练期仅对 I/Q 通道启用 STH + 残差连接。

        Args:
            inputs: 送入基础符号输出头的隐状态张量。

        Returns:
            三通道符号头输出张量（``[I, Q, log_symbol_var]``），形状与 ``head(inputs)`` 一致。
        """
        raw = self.head(inputs)
        if not self.training:
            return raw

        if self.channel_dim == -1:
            symbols = self.sth(raw[..., :2])
            return torch.cat((symbols, raw[..., 2:]), dim=-1)

        # 通道优先布局 [N, 3, S, K]：先将前两通道转至末维执行 STH，再恢复原布局。
        symbols = self.sth(raw[:, :2].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return torch.cat((symbols, raw[:, 2:]), dim=1)


__all__ = [
    "DEFAULT_STH_MAX_SIGMA2",
    "DEFAULT_STH_MIN_SIGMA2",
    "DEFAULT_STH_RESIDUAL_WEIGHT",
    "ResidualSoftThresholding",
    "STHSymbolHead",
    "default_sth_sigma2",
    "qam_pam_levels",
    "validate_sth_hyperparams",
]
