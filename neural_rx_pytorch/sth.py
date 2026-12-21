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
   平台区梯度消失；另一方面严格保持单位星座幅度不动点（当 ``sigma^2`` 受控时
   ``r_2 = x`` 对应 ``r_3 ≈ x``），避免无缩放求和导致的 0.5 倍幅度坍缩以及外圈漂移。
3. **SNR 自适应方差与按调制几何上限约束**：在宽动态范围多 SNR（如 ``-5..35 dB``）
   训练中，若使用跨 SNR 共享的无约束全局标量 ``sigma^2``，低 SNR 样本会把高阶 QAM
   （64/256/1024-QAM）的 ``sigma^2`` 推高至远大于相邻星座间距平方 ``d_min^2``，使
   STH 退化为向原点收缩的压缩曲线并诱发前端符号头通过求逆 ``g^{-1}`` 产生显著的
   星座整体外扩。本模块支持将逐样本有效方差设为
   ``sigma_eff^2(b) = clamp(s_Qm * normalized_n0(b), min_sigma2, max_sigma2_Qm)``，
   其中 ``normalized_n0 = noise_var / rms^2`` 对任意接收增益尺度不变，``s_Qm`` 为每
   调制独享的可学习正缩放因子（+1 标量/调制），上限 ``max_sigma2_Qm = ratio * (d_min / 2)^2``
   （默认 ``ratio = 1.0``）确保高阶 QAM 永不退化为全局收缩曲线，同时在饱和低 SNR 样本
   上自动截断对 ``s_Qm`` 的梯度以防低 SNR 拉爆高 SNR 方差。
4. **AMP 混合精度安全**：STH 内部在 CUDA AMP 下强制关闭 ``autocast`` 并以 ``float32``
   完成平方距离、``softmax`` 与加权求和，防止小 ``sigma^2`` 下的半精度指数溢出或 ``NaN``。
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DEFAULT_STH_RESIDUAL_WEIGHT = 0.5
DEFAULT_STH_MIN_SIGMA2 = 1e-5
DEFAULT_STH_MAX_SIGMA2 = 10.0
DEFAULT_STH_MAX_SIGMA2_RATIO = 1.0
DEFAULT_STH_INIT_NOISE_SCALE = 2.0
DEFAULT_STH_MIN_NOISE_SCALE = 1e-2
DEFAULT_STH_MAX_NOISE_SCALE = 20.0


def validate_sth_hyperparams(
    residual_weight: float,
    init_sigma2: float | None,
    *,
    snr_adaptive: bool = False,
    max_sigma2_ratio: float | None = None,
    noise_scale: float = DEFAULT_STH_INIT_NOISE_SCALE,
) -> tuple[float, float | None, bool, float | None, float]:
    """校验 STH + 残差连接全部超参数的合法性并返回规范化值。

    Args:
        residual_weight: 残差恒等支路权重 ``alpha``，须为位于 ``[0.0, 1.0)`` 内的有限
            浮点数；设为 ``0.0`` 退化为无残差纯 STH（论文 Fig. 5a），默认 ``0.5`` 对应
            对称尺度保持残差均值 ``0.5 * (r_2 + STH(r_2))``。
        init_sigma2: 可选的统一初始方差 ``sigma^2``（仅在 ``snr_adaptive=False`` 时生效）；
            为 ``None`` 时按调制阶数自动采用 ``default_sth_sigma2(qm)``，否则须为有限正浮点数。
        snr_adaptive: 是否启用基于逐样本归一化噪声方差 ``normalized_n0 = noise_var / rms^2``
            的 SNR 自适应 STH 方差模式。
        max_sigma2_ratio: 可选的按调制几何上限倍数 ``ratio``，将每调制 STH 方差上限设为
            ``ratio * (d_min / 2)^2``；为 ``None`` 时退回无调制几何限制的全局上限 ``10.0``，
            否则须为有限正浮点数。
        noise_scale: ``snr_adaptive=True`` 模式下每调制可学习缩放因子 ``s_Qm`` 的初始值，
            须为有限正浮点数。

    Returns:
        校验并转换后的五元组 ``(residual_weight, init_sigma2, snr_adaptive,
        max_sigma2_ratio, noise_scale)``。

    Raises:
        ValueError: 任一超参数超出合法区间、类型非法或非有限时抛出。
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

    parsed_ratio: float | None = None
    if max_sigma2_ratio is not None:
        if isinstance(max_sigma2_ratio, bool):
            raise ValueError("symbol_sth_max_sigma2_ratio must be a positive float or None.")
        parsed_ratio = float(max_sigma2_ratio)
        if not math.isfinite(parsed_ratio) or parsed_ratio <= 0.0:
            raise ValueError(
                f"symbol_sth_max_sigma2_ratio must be finite and positive, got {max_sigma2_ratio!r}."
            )

    if isinstance(noise_scale, bool):
        raise ValueError("symbol_sth_noise_scale must be a positive float.")
    parsed_scale = float(noise_scale)
    if not math.isfinite(parsed_scale) or parsed_scale <= 0.0:
        raise ValueError(
            f"symbol_sth_noise_scale must be finite and positive, got {noise_scale!r}."
        )

    return weight, parsed_sigma2, bool(snr_adaptive), parsed_ratio, parsed_scale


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
    """计算指定方形 ``M``-QAM 调制的物理尺度基准 STH 方差 ``(d_min / 2)^2``。

    取相邻星座点半间距的平方 ``(d_min / 2)^2 = 3 / (2 * (2^qm - 1))``，使得决策边界中点
    处的指数项 ``(d_min / 2)^2 / sigma_0^2 = 1``，同时确保星座最外圈点处邻点权重不超过
    ``exp(-4) ≈ 0.018``（QPSK=0.500、16-QAM=0.100、64-QAM=0.0238≈论文 0.025、
    256-QAM=0.00588、1024-QAM=0.00147）。

    Args:
        qm: 调制阶数，须为正偶数（如 2、4、6、8、10）。

    Returns:
        标量基准复噪声方差 ``(d_min / 2)^2``。

    Raises:
        ValueError: 当 ``qm`` 不是大于等于 2 的偶数整数时抛出。
    """
    if isinstance(qm, bool) or not isinstance(qm, int) or qm < 2 or qm % 2 != 0:
        raise ValueError(
            f"Square M-QAM STH requires a positive even integer Qm (e.g. 2,4,6,8,10), got {qm!r}."
        )
    constellation_size = 1 << qm
    return 3.0 / (2.0 * (constellation_size - 1))


def default_sth_max_sigma2(
    qm: int,
    max_sigma2_ratio: float | None = DEFAULT_STH_MAX_SIGMA2_RATIO,
) -> float:
    """计算指定调制阶数的 STH 方差上限 ``sigma_max^2``。

    当 ``max_sigma2_ratio`` 非空时，上限绑定到该调制星座的半最小间距平方
    ``ratio * (d_min / 2)^2 = ratio * 3 / (2 * (2^qm - 1))``，避免宽 SNR 训练时
    高阶 QAM 的 STH 退化为强力向原点收缩的压缩曲线而诱发外圈星座外扩；为 ``None`` 时
    返回无调制几何约束的全局默认上限 ``DEFAULT_STH_MAX_SIGMA2``（``10.0``）。

    Args:
        qm: 调制阶数，须为正偶数（如 2、4、6、8、10）。
        max_sigma2_ratio: 上限相对 ``(d_min / 2)^2`` 的倍率；为 ``None`` 表示不施加
            调制几何上限。

    Returns:
        标量 STH 方差上限 ``sigma_max^2``。

    Raises:
        ValueError: ``qm`` 非法或 ``max_sigma2_ratio`` 非正/非有限时抛出。
    """
    base = default_sth_sigma2(qm)
    if max_sigma2_ratio is None:
        return DEFAULT_STH_MAX_SIGMA2
    if isinstance(max_sigma2_ratio, bool):
        raise ValueError("max_sigma2_ratio must be a positive float or None.")
    ratio = float(max_sigma2_ratio)
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(
            f"max_sigma2_ratio must be finite and positive, got {max_sigma2_ratio!r}."
        )
    return ratio * base


class ResidualSoftThresholding(nn.Module):
    """训练期生效的软阈值投影（STH）+ 尺度保持残差连接层。

    在 ``train()`` 模式下，将输入均衡复符号 ``r_2`` 映射为
    ``r_3 = alpha * r_2 + (1 - alpha) * S_X(r_2; sigma_eff^2)``，支持两种方差模式：
    - **SNR 自适应 + 上限约束模式（``snr_adaptive=True``，默认预设）**：每调制分支持有
      1 个可学习正缩放因子 ``s_Qm = exp(log_noise_scale)``，结合当前样本的接收归一化噪声
      方差 ``normalized_n0 = noise_var / rms^2`` 动态计算
      ``sigma_eff^2(b) = clamp(s_Qm * normalized_n0(b), min_sigma2, max_sigma2_Qm)``，
      其中 ``max_sigma2_Qm = max_sigma2_ratio * (d_min / 2)^2`` 严格封顶以防低 SNR 拉爆
      高阶 QAM 方差导致星座外扩；
    - **全局标量模式（``snr_adaptive=False``，向后兼容旧检查点）**：每调制分支持有 1 个
      可学习全局方差 ``sigma^2 = exp(log_sigma2)`` 并受 ``[min_sigma2, max_sigma2]`` 钳位。

    在 ``eval()`` 模式下直接恒等直通返回 ``r_2``，零额外开销剥离去噪器。
    """

    pam_levels: Tensor

    def __init__(
        self,
        qm: int,
        residual_weight: float = DEFAULT_STH_RESIDUAL_WEIGHT,
        init_sigma2: float | None = None,
        min_sigma2: float = DEFAULT_STH_MIN_SIGMA2,
        max_sigma2: float | None = None,
        *,
        snr_adaptive: bool = False,
        max_sigma2_ratio: float | None = None,
        init_noise_scale: float = DEFAULT_STH_INIT_NOISE_SCALE,
        min_noise_scale: float = DEFAULT_STH_MIN_NOISE_SCALE,
        max_noise_scale: float = DEFAULT_STH_MAX_NOISE_SCALE,
    ) -> None:
        """初始化面向特定调制阶数的 STH + 残差连接模块。

        Args:
            qm: 对应调制阶数（如 2、4、6、8、10）。
            residual_weight: 残差恒等支路权重 ``alpha``，取值范围 ``[0.0, 1.0)``，
                默认 ``0.5``。
            init_sigma2: 全局模式下的可选初始方差 ``sigma^2``；为 ``None`` 时自动采用
                ``default_sth_sigma2(qm)``。
            min_sigma2: 可学习/有效方差下限钳位，防止极端收缩导致 ``softmax`` 除零或下溢。
            max_sigma2: 可选显式方差上限；为 ``None`` 时按 ``default_sth_max_sigma2(qm, max_sigma2_ratio)``
                自动解析。
            snr_adaptive: 是否启用按样本归一化噪声方差驱动的 SNR 自适应模式。
            max_sigma2_ratio: 当 ``max_sigma2`` 未显式指定时，上限相对 ``(d_min / 2)^2`` 的
                倍率；为 ``None`` 时使用全局默认上限 ``10.0``。
            init_noise_scale: ``snr_adaptive=True`` 时可学习缩放因子 ``s_Qm`` 的初始值，
                默认 ``2.0``（匹配 2x2 MIMO 归一化噪声到均衡后有效噪声的典型物理量级）。
            min_noise_scale: ``s_Qm`` 的下限钳位，默认 ``1e-2``。
            max_noise_scale: ``s_Qm`` 的上限钳位，默认 ``20.0``。

        Raises:
            ValueError: 当 ``qm``、超参数或方差/缩放上下界非法时抛出。
        """
        super().__init__()
        (
            weight,
            parsed_init,
            parsed_adaptive,
            parsed_ratio,
            parsed_scale,
        ) = validate_sth_hyperparams(
            residual_weight,
            init_sigma2,
            snr_adaptive=snr_adaptive,
            max_sigma2_ratio=max_sigma2_ratio,
            noise_scale=init_noise_scale,
        )
        levels = qam_pam_levels(qm, dtype=torch.float32)
        base_sigma2 = default_sth_sigma2(qm)
        resolved_max_sigma2 = (
            float(max_sigma2)
            if max_sigma2 is not None
            else default_sth_max_sigma2(qm, parsed_ratio)
        )
        if (
            not math.isfinite(min_sigma2)
            or not math.isfinite(resolved_max_sigma2)
            or min_sigma2 <= 0.0
            or resolved_max_sigma2 <= min_sigma2
        ):
            raise ValueError(
                f"Require 0 < min_sigma2 < max_sigma2, got min={min_sigma2}, max={resolved_max_sigma2}."
            )
        if (
            not math.isfinite(min_noise_scale)
            or not math.isfinite(max_noise_scale)
            or min_noise_scale <= 0.0
            or max_noise_scale <= min_noise_scale
        ):
            raise ValueError(
                f"Require 0 < min_noise_scale < max_noise_scale, got min={min_noise_scale}, max={max_noise_scale}."
            )

        self.qm = int(qm)
        self.residual_weight = weight
        self.snr_adaptive = parsed_adaptive
        self.max_sigma2_ratio = parsed_ratio
        self.default_base_sigma2 = float(base_sigma2)
        self.min_sigma2 = float(min_sigma2)
        self.max_sigma2 = float(resolved_max_sigma2)
        self.min_noise_scale = float(min_noise_scale)
        self.max_noise_scale = float(max_noise_scale)
        # PAM 电平表完全由 qm 确定，注册为 non-persistent buffer 以保持检查点精简。
        self.register_buffer("pam_levels", levels, persistent=False)

        if self.snr_adaptive:
            clamped_scale = min(max(parsed_scale, self.min_noise_scale), self.max_noise_scale)
            # 按模式使用不同参数名（log_noise_scale vs log_sigma2），防止检查点跨模式静默错载。
            self.log_noise_scale: nn.Parameter | None = nn.Parameter(
                torch.tensor(math.log(clamped_scale), dtype=torch.float32)
            )
            self.log_sigma2: nn.Parameter | None = None
        else:
            resolved_init = base_sigma2 if parsed_init is None else parsed_init
            clamped_init = min(max(resolved_init, self.min_sigma2), self.max_sigma2)
            self.log_sigma2 = nn.Parameter(
                torch.tensor(math.log(clamped_init), dtype=torch.float32)
            )
            self.log_noise_scale = None

    @property
    def noise_scale(self) -> Tensor | None:
        """返回 SNR 自适应模式下经钳位的当前正缩放因子 ``s_Qm``；全局模式返回 ``None``。"""
        if self.log_noise_scale is None:
            return None
        return self.log_noise_scale.float().exp().clamp(
            min=self.min_noise_scale, max=self.max_noise_scale
        )

    @property
    def sigma2(self) -> Tensor:
        """返回经安全区间钳位后的基准 STH 方差 ``sigma^2``（float32 标量张量）。

        在全局模式下返回实际使用的学习方差；在 SNR 自适应模式下返回以基准几何尺度
        ``default_base_sigma2`` 折算并钳位后的参考标量，实际前向方差请以
        ``effective_sigma2(noise_var)`` 为准。
        """
        if self.log_sigma2 is not None:
            return self.log_sigma2.float().exp().clamp(
                min=self.min_sigma2, max=self.max_sigma2
            )
        scale = self.noise_scale
        assert scale is not None
        return (scale * self.default_base_sigma2).clamp(
            min=self.min_sigma2, max=self.max_sigma2
        )

    def effective_sigma2(
        self,
        noise_var: Tensor | None = None,
        *,
        device: torch.device | None = None,
    ) -> Tensor:
        """计算本次 STH 投影实际使用的（全局标量或逐样本 SNR 自适应）有效方差张量。

        Args:
            noise_var: 可选的逐样本（形状 ``[B]``）或逐 RE 归一化噪声方差张量
                （如 ``noise_var / rms^2``）。仅在 ``snr_adaptive=True`` 且传入非 ``None``
                时生效；内部自动 ``detach()`` 避免向输入观测幅值注入多余梯度。
            device: 目标计算设备；默认跟随 ``noise_var`` 或模块参数所在设备。

        Returns:
            经过 ``[min_sigma2, max_sigma2]`` 严格钳位的 ``float32`` 方差张量。
        """
        target_device = device
        if target_device is None:
            if noise_var is not None:
                target_device = noise_var.device
            else:
                target_device = self.pam_levels.device

        if not self.snr_adaptive or noise_var is None:
            return self.sigma2.to(device=target_device)

        scale = self.noise_scale
        assert scale is not None
        scale_dev = scale.to(device=target_device)
        nv_f32 = noise_var.detach().to(device=target_device, dtype=torch.float32).clamp_min(0.0)
        # clamp(max=self.max_sigma2) 既锁定外圈几何扩张上界，又在低 SNR 饱和样本上截断
        # 对 log_noise_scale 的梯度，阻止低 SNR 样本将缩放因子无限推高。
        return (scale_dev * nv_f32).clamp(min=self.min_sigma2, max=self.max_sigma2)

    @staticmethod
    def _broadcast_sigma2(sigma2: Tensor, symbols: Tensor) -> Tensor:
        """将有效方差张量对齐至 ``sq_dist``（形状 ``[*symbols.shape, num_levels]``）的广播视图。"""
        if sigma2.ndim == 0:
            return sigma2
        if sigma2.ndim == 1:
            if sigma2.shape[0] != symbols.shape[0]:
                raise ValueError(
                    f"1D noise_var length ({sigma2.shape[0]}) must match symbols batch size ({symbols.shape[0]})."
                )
            return sigma2.reshape((symbols.shape[0],) + (1,) * symbols.ndim)
        if sigma2.shape == symbols.shape[:-1]:
            return sigma2[..., None, None]
        raise ValueError(
            f"Unsupported noise_var shape {tuple(sigma2.shape)} for symbols shape {tuple(symbols.shape)}; "
            f"expected scalar, [{symbols.shape[0]}], or {tuple(symbols.shape[:-1])}."
        )

    def soft_threshold(
        self,
        symbols: Tensor,
        noise_var: Tensor | None = None,
    ) -> Tensor:
        """对末维为 ``[real, imag]`` 的符号张量执行精确可分离二维方形 QAM STH 投影。

        内部在 ``float32`` 下（并临时关闭 CUDA autocast）完成平方距离、``softmax`` 与
        加权求和，保证 AMP FP16 训练下小 ``sigma^2``（如 1024-QAM 的 ``1e-4``）不发生
        指数上溢或 ``NaN``。

        Args:
            symbols: 均衡复符号实值视图张量，形状为 ``[..., 2]``。
            noise_var: 可选的逐样本（``[B]``）或逐符号（``symbols.shape[:-1]``）归一化
                噪声方差张量；在 ``snr_adaptive=True`` 时用于动态确定每样本 STH 方差。

        Returns:
            经 STH 投影后的 ``float32`` 符号张量，形状与 ``symbols`` 相同。

        Raises:
            ValueError: 当 ``symbols`` 末维不为 2 或 ``noise_var`` 形状不匹配时抛出。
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
                sigma2 = self._broadcast_sigma2(
                    self.effective_sigma2(noise_var, device=symbols.device), symbols
                )
                sq_dist = (r2_f32.unsqueeze(-1) - levels).square()
                weights = F.softmax(-sq_dist / sigma2, dim=-1)
                return torch.matmul(weights, levels)

        r2_f32 = symbols.float()
        levels = self.pam_levels.to(device=symbols.device, dtype=torch.float32)
        sigma2 = self._broadcast_sigma2(
            self.effective_sigma2(noise_var, device=symbols.device), symbols
        )
        sq_dist = (r2_f32.unsqueeze(-1) - levels).square()
        weights = F.softmax(-sq_dist / sigma2, dim=-1)
        return torch.matmul(weights, levels)

    def forward(
        self,
        symbols: Tensor,
        noise_var: Tensor | None = None,
    ) -> Tensor:
        """训练态执行 STH + 尺度保持残差连接，评估/推理态恒等直通返回 ``r_2``。

        Args:
            symbols: 均衡器输出的原始复符号估计 ``r_2``，形状为 ``[..., 2]``。
            noise_var: 可选的归一化噪声方差张量，在 ``snr_adaptive=True`` 时动态调整各样本
                STH 方差。

        Returns:
            评估/推理态返回原张量 ``r_2``；训练态返回
            ``alpha * r_2 + (1 - alpha) * STH(r_2; sigma_eff^2)``，形状与数据类型与输入一致。
        """
        if not self.training:
            return symbols

        denoised_f32 = self.soft_threshold(symbols, noise_var=noise_var)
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
        snr_adaptive: bool = False,
        max_sigma2_ratio: float | None = None,
        init_noise_scale: float = DEFAULT_STH_INIT_NOISE_SCALE,
    ) -> None:
        """初始化带 STH + 残差连接的均衡符号输出头。

        Args:
            head: 原始三通道均衡符号输出子模块（输出 ``[I, Q, log_symbol_var]``）。
            qm: 该路由分支对应的调制阶数（如 2、4、6、8、10）。
            channel_dim: 三通道所在的维度索引，仅支持 ``-1`` 或 ``1``。
            residual_weight: 残差支路权重 ``alpha``，取值范围 ``[0.0, 1.0)``。
            init_sigma2: 全局模式下可选的初始 STH 方差；为 ``None`` 时按 ``qm`` 自动初始化。
            snr_adaptive: 是否启用基于逐样本归一化噪声方差的 SNR 自适应模式。
            max_sigma2_ratio: 可选的按调制几何上限倍率 ``ratio``（上限 ``ratio * (d_min / 2)^2``）。
            init_noise_scale: ``snr_adaptive=True`` 模式下可学习缩放因子初值。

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
            snr_adaptive=snr_adaptive,
            max_sigma2_ratio=max_sigma2_ratio,
            init_noise_scale=init_noise_scale,
        )

    def forward(
        self,
        inputs: Tensor,
        noise_var: Tensor | None = None,
    ) -> Tensor:
        """前向计算均衡符号与对数方差，训练期仅对 I/Q 通道启用 STH + 残差连接。

        Args:
            inputs: 送入基础符号输出头的隐状态张量。
            noise_var: 可选的逐样本归一化噪声方差张量（``channel_dim=-1`` 时形状 ``[B]``，
                ``channel_dim=1`` 时形状 ``[B*L]``），仅在 ``snr_adaptive=True`` 且训练态使用。

        Returns:
            三通道符号头输出张量（``[I, Q, log_symbol_var]``），形状与 ``head(inputs)`` 一致。
        """
        raw = self.head(inputs)
        if not self.training:
            return raw

        if self.channel_dim == -1:
            symbols = self.sth(raw[..., :2], noise_var=noise_var)
            return torch.cat((symbols, raw[..., 2:]), dim=-1)

        # 通道优先布局 [N, 3, S, K]：先将前两通道转至末维执行 STH，再恢复原布局。
        symbols = self.sth(raw[:, :2].permute(0, 2, 3, 1), noise_var=noise_var).permute(
            0, 3, 1, 2
        )
        return torch.cat((symbols, raw[:, 2:]), dim=1)


__all__ = [
    "DEFAULT_STH_INIT_NOISE_SCALE",
    "DEFAULT_STH_MAX_NOISE_SCALE",
    "DEFAULT_STH_MAX_SIGMA2",
    "DEFAULT_STH_MAX_SIGMA2_RATIO",
    "DEFAULT_STH_MIN_NOISE_SCALE",
    "DEFAULT_STH_MIN_SIGMA2",
    "DEFAULT_STH_RESIDUAL_WEIGHT",
    "ResidualSoftThresholding",
    "STHSymbolHead",
    "default_sth_max_sigma2",
    "default_sth_sigma2",
    "qam_pam_levels",
    "validate_sth_hyperparams",
]
