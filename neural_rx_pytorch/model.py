"""面向 2x2 MIMO 5G NR PDSCH 的导频感知联合信道估计与信号检测模型。

包含核心神经接收机 ``NeuralPDSCHReceiver``（仅以原始接收网格 ``rx_grid``、
已知 ``dmrs_grid``/``dmrs_mask``、``noise_var`` 及调制编码参数为输入，联合输出
均衡符号、编码比特 logits 与精细化信道）及诊断性传统基线 ``lmmse_equalize``。
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .sth import (
    DEFAULT_STH_INIT_NOISE_SCALE,
    DEFAULT_STH_RESIDUAL_WEIGHT,
    STHSymbolHead,
    validate_sth_hyperparams,
)


def _as_complex(value: Tensor) -> Tensor:
    """将末维为 ``[real, imag]`` 的实数张量转换为 PyTorch 复数视图。"""
    if value.shape[-1] != 2:
        raise ValueError("Complex tensors must use a final [real, imag] dimension.")
    return torch.view_as_complex(value.contiguous())


def _as_real(value: Tensor) -> Tensor:
    """将复数张量转换为末维为 ``[real, imag]`` 的实数视图。"""
    return torch.view_as_real(value)


def lmmse_equalize(
    rx_grid: Tensor,
    channel_est: Tensor,
    noise_var: Tensor,
    valid_re_mask: Tensor | None = None,
) -> Tensor:
    """用于基线对比的逐 RE 诊断性 LMMSE 均衡器；绝不作为神经接收机输入。

    Args:
        rx_grid: 接收资源网格，形状 ``[B, S, K, R, 2]``。
        channel_est: 外部信道估计矩阵，形状 ``[B, S, K, R, L, 2]``。
        noise_var: 复噪声方差，形状 ``[B]``。
        valid_re_mask: 可选有效 RE 掩码，形状 ``[B, S, K]``，用于清零非数据位置。

    Returns:
        LMMSE 均衡后的发送符号估计张量，形状 ``[B, S, K, L, 2]``。

    Raises:
        ValueError: 当 ``rx_grid`` 与 ``channel_est`` 的时空或接收天线维度不一致时抛出。
    """
    y = _as_complex(rx_grid.float())
    h = _as_complex(channel_est.float())
    batch, symbols, subcarriers, num_rx, num_layers = h.shape
    if y.shape != (batch, symbols, subcarriers, num_rx):
        raise ValueError("rx_grid and channel_est dimensions are inconsistent.")
    h_flat = h.reshape(-1, num_rx, num_layers)
    y_flat = y.reshape(-1, num_rx, 1)
    n0 = noise_var.clamp_min(1e-8)[:, None, None].expand(
        batch, symbols, subcarriers
    ).reshape(-1)
    # 求解逐 RE 正规方程 (H^H H + N0 * I) x = H^H y，比显式矩阵求逆更稳健。
    gram = h_flat.mH @ h_flat
    eye = torch.eye(num_layers, dtype=gram.dtype, device=gram.device)
    estimate = torch.linalg.solve(
        gram + n0[:, None, None].to(gram.dtype) * eye,
        h_flat.mH @ y_flat,
    ).squeeze(-1)
    estimate = estimate.reshape(batch, symbols, subcarriers, num_layers)
    if valid_re_mask is not None:
        estimate = estimate * valid_re_mask[..., None].to(estimate.dtype)
    return _as_real(estimate)


class SeparableConv2d(nn.Module):
    """带空洞卷积的深度可分离二维卷积（Depthwise + 1x1 Pointwise）。"""

    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1):
        """初始化 3x3 深度卷积与 1x1 逐点卷积。

        Args:
            in_channels: 输入特征通道数。
            out_channels: 输出特征通道数。
            dilation: 3x3 深度卷积空洞率，同时作为同尺度填充量以保持时频尺寸不变。
        """
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            3,
            padding=dilation,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        """执行深度卷积与逐点线性投影。"""
        return self.pointwise(self.depthwise(inputs))


def _group_count(channels: int) -> int:
    """选取不超过 8 且能整除通道数的最大 GroupNorm 分组数。"""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return groups


class ConvBlock(nn.Module):
    """由两层可分离卷积、GroupNorm 与 SiLU 激活组成的基础时频特征块。"""

    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1):
        """构造两段串联的可分离卷积归一化激活块。

        Args:
            in_channels: 输入通道数。
            out_channels: 输出通道数。
            dilation: 卷积空洞率。
        """
        super().__init__()
        groups = _group_count(out_channels)
        self.layers = nn.Sequential(
            SeparableConv2d(in_channels, out_channels, dilation),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            SeparableConv2d(out_channels, out_channels, dilation),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """对输入时频特征图执行两层可分离卷积变换。"""
        return self.layers(inputs)


class PilotEncoder(nn.Module):
    """将稀疏 DM-RS 导频观测扩散并插值到整个二维时频资源网格的编码器。"""

    def __init__(self, in_channels: int, hidden_channels: int):
        """初始化多尺度空洞卷积残差导频编码器。

        Args:
            in_channels: 原始局部证据特征通道数。
            hidden_channels: 导频特征隐藏通道数。
        """
        super().__init__()
        self.input = ConvBlock(in_channels, hidden_channels)
        # 通过 1、2、4 递增空洞率覆盖符号间与子载波间的多尺度导频间隔。
        self.dilated = nn.ModuleList(
            ConvBlock(hidden_channels, hidden_channels, dilation)
            for dilation in (1, 2, 4)
        )
        self.output_norm = nn.GroupNorm(
            _group_count(hidden_channels), hidden_channels
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """提取并向周围数据 RE 传播多尺度导频信道线索。"""
        state = self.input(inputs)
        for block in self.dilated:
            state = state + block(state)
        return F.silu(self.output_norm(state))


class ReceiverIteration(nn.Module):
    """面向层间干扰消除与状态更新的迭代图/消息传递模块。"""

    def __init__(self, hidden_channels: int, evidence_channels: int, dilation: int):
        """初始化单步迭代的层间消息映射、状态更新卷积块与门控单元。

        Args:
            hidden_channels: 各空间层隐状态通道数。
            evidence_channels: 固定拼接的局部与导频证据特征通道数。
            dilation: 状态更新卷积块的空洞率。
        """
        super().__init__()
        self.message = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 1), nn.SiLU()
        )
        self.update = ConvBlock(
            hidden_channels * 2 + evidence_channels,
            hidden_channels,
            dilation,
        )
        self.gate = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 1), nn.Sigmoid()
        )

    def forward(self, state: Tensor, evidence: Tensor) -> Tensor:
        """聚合其余空间层的干扰消息并执行门控残差状态更新。

        Args:
            state: 当前各层隐状态，形状 ``[B, L, C_h, S, K]``。
            evidence: 时频证据张量，形状 ``[B, L, C_e, S, K]``。

        Returns:
            更新后的各层隐状态，形状与 ``state`` 相同。
        """
        batch, layers, channels, symbols, subcarriers = state.shape
        message = self.message(
            state.reshape(batch * layers, channels, symbols, subcarriers)
        ).reshape(batch, layers, channels, symbols, subcarriers)
        # 剔除本层自身消息后对其余空间层求均值，实现显式的层间联合检测与干扰交互。
        if layers > 1:
            message = (message.sum(dim=1, keepdim=True) - message) / (layers - 1)
        else:
            message = torch.zeros_like(message)
        update_input = torch.cat((state, message, evidence), dim=2).reshape(
            batch * layers, -1, symbols, subcarriers
        )
        delta = self.update(update_input)
        delta = self.gate(delta) * delta
        return state + delta.reshape(
            batch, layers, channels, symbols, subcarriers
        )


def _nearest_distance(mask: Tensor) -> tuple[Tensor, Tensor]:
    """计算每个 RE 到时域和频域最近导频位置的可分离归一化距离。

    Args:
        mask: 各层 DM-RS 掩码张量，形状 ``[B, S, K, L]``。

    Returns:
        二元组 ``(time_distance, frequency_distance)``，形状均为 ``[B, S, K, L]``，
        数值经轴长归一化到 ``[0, 1]``。
    """
    batch, symbols, subcarriers, layers = mask.shape

    def distance_1d(has_pilot: Tensor) -> Tensor:
        """沿第 1 维计算每个位置到最近 True 元素的归一化一维距离。"""
        length = has_pilot.shape[1]
        index = torch.arange(length, device=mask.device).view(1, length, 1)
        index = index.expand(has_pilot.shape[0], -1, has_pilot.shape[2])
        # 分别用前向 cummax 与反向 cummin 定位左右两侧最近的导频坐标。
        left = torch.cummax(
            torch.where(has_pilot, index, torch.full_like(index, -length)), dim=1
        ).values
        right = torch.flip(
            torch.cummin(
                torch.flip(
                    torch.where(has_pilot, index, torch.full_like(index, length)),
                    dims=(1,),
                ),
                dim=1,
            ).values,
            dims=(1,),
        )
        distance = torch.minimum(index - left, right - index).clamp(0, length)
        return distance.to(torch.float32) / max(1, length - 1)

    time_distance = distance_1d(mask.any(dim=2))[:, :, None, :].expand(
        batch, symbols, subcarriers, layers
    )
    frequency_distance = distance_1d(mask.any(dim=1))[:, None, :, :].expand(
        batch, symbols, subcarriers, layers
    )
    return time_distance, frequency_distance


class NeuralPDSCHReceiver(nn.Module):
    """仅依赖原始接收网格与已知 DM-RS 的 2x2 MIMO PDSCH 联合神经接收机。

    禁止接收 ``channel_est``、``ideal_channel`` 或传统均衡输出作为输入；网络内部
    通过导频匹配滤波、时频导频距离编码、多尺度导频扩散、按调制阶数路由的独立状态
    初始化及迭代层间消息传递，并由按调制阶数路由的符号头与比特头以及共享信道头
    联合输出均衡符号、编码比特 logits（正值表示 bit 1）和精细化信道。

    支持逐轮深监督读出与推理期迭代截断：训练启用 ``deep_supervision`` 时，在每一轮
    ``ReceiverIteration`` 后均接入共享读出头并输出 ``iteration_outputs`` 供损失累加；
    推理阶段可通过 ``num_iterations`` 自由截断迭代深度并仅在截断轮执行一次读出。
    """

    architecture = "joint_dmrs_cgnn_v1"

    def __init__(
        self,
        num_rx_antennas: int = 2,
        num_layers: int = 2,
        max_bits_per_symbol: int = 10,
        hidden_channels: int = 64,
        condition_channels: int = 16,
        pilot_channels: int = 32,
        num_iterations: int = 6,
        max_num_rbs: int = 275,
        supported_qm: list[int] | tuple[int, ...] = (2, 4, 6, 8, 10),
        deep_supervision: bool = True,
        use_symbol_sth: bool = False,
        symbol_sth_residual_weight: float = DEFAULT_STH_RESIDUAL_WEIGHT,
        symbol_sth_init_sigma2: float | None = None,
        symbol_sth_snr_adaptive: bool = False,
        symbol_sth_max_sigma2_ratio: float | None = None,
        symbol_sth_noise_scale: float = DEFAULT_STH_INIT_NOISE_SCALE,
    ) -> None:
        """初始化联合导频感知接收机各子模块及按调制阶数路由的初始化/输出分支。

        Args:
            num_rx_antennas: 接收天线数，当前限定为 2。
            num_layers: MIMO 空间层数，当前限定为 2。
            max_bits_per_symbol: 输出 ``bit_logits`` 的最大比特维度，须覆盖 ``supported_qm``。
            hidden_channels: 迭代隐状态通道数。
            condition_channels: 调制阶数、码率与 RB 数条件嵌入维度。
            pilot_channels: 导频编码器输出通道数。
            num_iterations: 层间迭代交互更新步数，须为正整数。
            max_num_rbs: 最大 RB 数，用于条件特征归一化（5G NR 常见上限 275）。
            supported_qm: 支持的调制阶数集合（默认支持 QPSK 至 1024-QAM）。
            deep_supervision: 训练模式下默认是否在每轮迭代后均接入共享读出层并
                返回 ``iteration_outputs`` 列表，默认开启以支持推理期自由截断深度。
            use_symbol_sth: 是否在均衡符号输出头后端挂载训练期软阈值（STH）+ 尺度保持
                残差连接层以缓解星座牢窗/网格畸变（评估与推理期自动剥离，零额外开销）。
                构造器默认 ``False`` 以兼容历史检查点，预设配置中默认开启。
            symbol_sth_residual_weight: STH 残差连接恒等支路权重 ``alpha ∈ [0.0, 1.0)``，
                默认 ``0.5``（对称尺度保持残差均值）。
            symbol_sth_init_sigma2: 可选的统一初始 STH 方差 ``sigma^2``（仅全局模式
                ``symbol_sth_snr_adaptive=False`` 时生效）；为 ``None`` 时按各调制半相邻间距
                平方 ``3 / (2 * (2^Qm - 1))`` 自动初始化。
            symbol_sth_snr_adaptive: 是否启用基于逐样本归一化噪声方差
                ``normalized_n0 = noise_var / rms^2`` 的 SNR 自适应 STH 方差模式；构造器默认
                ``False`` 以兼容历史检查点，预设配置中默认开启。
            symbol_sth_max_sigma2_ratio: 可选的按调制几何方差上限倍率 ``ratio``，将每调制
                STH 方差封顶于 ``ratio * (d_min / 2)^2`` 以防止高阶 QAM 星座外扩；构造器默认
                ``None``，预设配置默认设为 ``1.0``。
            symbol_sth_noise_scale: ``symbol_sth_snr_adaptive=True`` 模式下可学习缩放因子
                ``s_Qm`` 的初始值，默认 ``2.0``。

        Raises:
            ValueError: 当天线/层数非 2x2、``supported_qm`` 超出 ``max_bits_per_symbol``
                或 ``num_iterations`` 非正时抛出。
        """
        super().__init__()
        if num_rx_antennas != 2 or num_layers != 2:
            raise ValueError("This implementation is intentionally scoped to 2x2 MIMO.")
        if max(supported_qm) > max_bits_per_symbol:
            raise ValueError("supported_qm exceeds max_bits_per_symbol.")
        if num_iterations <= 0:
            raise ValueError("num_iterations must be positive.")
        (
            sth_res_weight,
            sth_init_sigma2,
            sth_snr_adaptive,
            sth_max_sigma2_ratio,
            sth_noise_scale,
        ) = validate_sth_hyperparams(
            symbol_sth_residual_weight,
            symbol_sth_init_sigma2,
            snr_adaptive=symbol_sth_snr_adaptive,
            max_sigma2_ratio=symbol_sth_max_sigma2_ratio,
            noise_scale=symbol_sth_noise_scale,
        )
        self.num_rx_antennas = num_rx_antennas
        self.num_layers = num_layers
        self.max_bits_per_symbol = max_bits_per_symbol
        self.max_num_rbs = max_num_rbs
        self.supported_qm = tuple(int(value) for value in supported_qm)
        self.deep_supervision = bool(deep_supervision)
        self.use_symbol_sth = bool(use_symbol_sth)
        self.symbol_sth_residual_weight = sth_res_weight
        self.symbol_sth_init_sigma2 = sth_init_sigma2
        self.symbol_sth_snr_adaptive = sth_snr_adaptive and self.use_symbol_sth
        self.symbol_sth_max_sigma2_ratio = sth_max_sigma2_ratio if self.use_symbol_sth else None
        self.symbol_sth_noise_scale = sth_noise_scale

        self.condition = nn.Sequential(
            nn.Linear(3, condition_channels),
            nn.SiLU(),
            nn.Linear(condition_channels, condition_channels),
            nn.SiLU(),
        )
        # 逐通道拼接：归一化 RX(2*R) + DM-RS(2) + DM-RS 掩码(1) + 导频匹配观测(2*R)
        # + 时/频导频距离(2) + 数据掩码(1) + 对数噪声方差(1) + 全局条件嵌入。
        raw_evidence_channels = (
            2 * num_rx_antennas
            + 2
            + 1
            + 2 * num_rx_antennas
            + 2
            + 1
            + 1
            + condition_channels
        )
        self.pilot_encoder = PilotEncoder(raw_evidence_channels, pilot_channels)
        evidence_channels = raw_evidence_channels + pilot_channels
        # 为每种支持的调制阶数分配结构相同但参数独立的状态初始化模块，前向按 qm 稀疏路由。
        self.state_inits = nn.ModuleDict(
            {
                str(order): ConvBlock(evidence_channels, hidden_channels)
                for order in self.supported_qm
            }
        )
        dilations = (1, 2, 4)
        self.iterations = nn.ModuleList(
            ReceiverIteration(
                hidden_channels,
                evidence_channels,
                dilations[index % len(dilations)],
            )
            for index in range(num_iterations)
        )
        # 符号头（启用 use_symbol_sth 时挂载训练期 STH+残差层）与比特头均按调制阶数独立建枝并稀疏路由，通道头跨调制共享。
        symbol_head_map: dict[str, nn.Module] = {}
        for order in self.supported_qm:
            base_head: nn.Module = nn.Sequential(
                ConvBlock(hidden_channels, hidden_channels),
                nn.Conv2d(hidden_channels, 3, 1),
            )
            if self.use_symbol_sth:
                base_head = STHSymbolHead(
                    base_head,
                    qm=order,
                    channel_dim=1,
                    residual_weight=self.symbol_sth_residual_weight,
                    init_sigma2=self.symbol_sth_init_sigma2,
                    snr_adaptive=self.symbol_sth_snr_adaptive,
                    max_sigma2_ratio=self.symbol_sth_max_sigma2_ratio,
                    init_noise_scale=self.symbol_sth_noise_scale,
                )
            symbol_head_map[str(order)] = base_head
        self.symbol_heads = nn.ModuleDict(symbol_head_map)
        self.bit_heads = nn.ModuleDict(
            {
                str(order): nn.Sequential(
                    ConvBlock(hidden_channels, hidden_channels),
                    nn.Conv2d(hidden_channels, order, 1),
                )
                for order in self.supported_qm
            }
        )
        self.channel_head = nn.Sequential(
            ConvBlock(hidden_channels, hidden_channels),
            nn.Conv2d(hidden_channels, 2 * num_rx_antennas, 1),
        )

    def get_symbol_sth_sigma2(self) -> dict[int, float]:
        """返回各调制阶数符号头当前 STH 基准方差 ``sigma^2`` 映射。

        Returns:
            键为调制阶数 ``Qm``、值为当前钳位后正值方差的字典；未启用 STH 时返回空字典。
        """
        if not self.use_symbol_sth:
            return {}
        return {
            int(order_key): float(head.sth.sigma2.detach().item())
            for order_key, head in self.symbol_heads.items()
            if isinstance(head, STHSymbolHead)
        }

    def get_symbol_sth_noise_scale(self) -> dict[int, float]:
        """返回 SNR 自适应模式下各调制阶数当前学习到的噪声缩放因子 ``s_Qm`` 映射。

        Returns:
            键为调制阶数 ``Qm``、值为当前钳位后正缩放因子的字典；未启用 STH 或未开启
            SNR 自适应模式时返回空字典。
        """
        if not self.use_symbol_sth or not self.symbol_sth_snr_adaptive:
            return {}
        return {
            int(order_key): float(head.sth.noise_scale.detach().item())
            for order_key, head in self.symbol_heads.items()
            if isinstance(head, STHSymbolHead) and head.sth.noise_scale is not None
        }

    @property
    def max_iterations(self) -> int:
        """返回模型包含的最大迭代深度（``ReceiverIteration`` 总轮数）。"""
        return len(self.iterations)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "NeuralPDSCHReceiver":
        """根据配置字典中的 ``model`` 字段构建 ``NeuralPDSCHReceiver`` 实例。"""
        filtered = {key: value for key, value in config.items() if key != "architecture"}
        return cls(**filtered)

    def _resolve_num_iterations(self, num_iterations: int | None) -> int:
        """解析并校验本次前向实际执行的迭代深度。

        Args:
            num_iterations: 可选截断迭代深度；为 ``None`` 时执行全部轮次。

        Returns:
            合法的迭代执行轮数，范围在 ``[1, max_iterations]``。

        Raises:
            ValueError: 当 ``num_iterations`` 非整数或超出 ``[1, max_iterations]`` 时抛出。
        """
        total = self.max_iterations
        if num_iterations is None:
            return total
        if isinstance(num_iterations, bool) or not isinstance(num_iterations, int):
            raise ValueError(
                f"num_iterations must be an integer in [1, {total}], got {num_iterations!r}."
            )
        if num_iterations < 1 or num_iterations > total:
            raise ValueError(
                f"num_iterations must be in [1, {total}], got {num_iterations}."
            )
        return num_iterations

    def _readout(
        self,
        state: Tensor,
        active_groups: list[tuple[int, Tensor]],
        inv_indices: Tensor | None,
        data_mask: Tensor,
        rms: Tensor,
        normalized_n0: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """从单轮隐状态经共享多任务读出头生成符号、比特 logits 与有效信道。

        Args:
            state: 当前轮迭代后的隐状态张量，形状 ``[B, L, C_h, S, K]``。
            active_groups: 按调制阶数分组的活跃样本索引列表。
            inv_indices: 多调制批次顺序还原索引；单调制批次为 ``None``。
            data_mask: 数据 RE 有效掩码，形状 ``[B, S, K, L]``。
            rms: 每样本接收网格 RMS 归一化因子，形状 ``[B]``。
            normalized_n0: 可选每样本归一化复噪声方差 ``noise_var / rms^2``，形状 ``[B]``，
                用于在训练态开启 SNR 自适应 STH 时动态确定每样本 STH 方差。

        Returns:
            包含 ``equalized_symbols``、``bit_logits``、``log_symbol_var`` 与
            ``refined_channel`` 的单轮输出字典。
        """
        batch, _, _, symbols, subcarriers = state.shape
        # 符号头与比特头均按样本调制阶数稀疏路由；信道头保持跨调制共享。
        symbol_output = self._route_layer_modules(
            self.symbol_heads,
            state,
            active_groups,
            inv_indices,
            normalized_n0=normalized_n0,
        )
        equalized = symbol_output[:, :, :2].permute(0, 3, 4, 1, 2)
        equalized = equalized * data_mask[..., None].to(equalized.dtype)
        log_symbol_var = symbol_output[:, :, 2].permute(0, 2, 3, 1).clamp(-10.0, 6.0)

        bit_logits = self._route_bit_heads(state, active_groups, inv_indices)
        bit_logits = bit_logits * data_mask[..., None].to(bit_logits.dtype)

        flat_state = state.reshape(batch * self.num_layers, -1, symbols, subcarriers)
        channel = self.channel_head(flat_state).reshape(
            batch,
            self.num_layers,
            self.num_rx_antennas,
            2,
            symbols,
            subcarriers,
        ).permute(0, 4, 5, 2, 1, 3)
        # 乘回输入归一化时提取的 RMS 因子，使信道估计恢复至与 rx_grid 一致的物理量纲。
        channel = channel * rms[:, None, None, None, None, None]
        return {
            "equalized_symbols": equalized,
            "bit_logits": bit_logits,
            "log_symbol_var": log_symbol_var,
            "refined_channel": channel,
        }

    def _build_qm_routing(
        self, qm: Tensor, device: torch.device
    ) -> tuple[list[tuple[int, Tensor]], Tensor | None]:
        """按批次内实际出现的调制阶数构造稀疏路由索引组与批顺序还原索引。

        Args:
            qm: 每样本调制阶数张量，形状 ``[B]``。
            device: 目标计算设备。

        Returns:
            二元组 ``(active_groups, inv_indices)``。``active_groups`` 仅包含当前
            批次中存在的 ``(order, sample_indices)``，用于跳过未命中的分支；当批次
            包含多种调制阶数时，``inv_indices`` 用于将拼接后的子批输出还原至原批顺序，
            单调制批次返回 ``None`` 以走零拷贝快路径。

        Raises:
            ValueError: 当 ``qm`` 维度非法或包含未配置的调制阶数时抛出。
        """
        if qm.ndim != 1:
            raise ValueError("qm must be a 1D tensor of shape [B].")
        qm_values = [int(value) for value in qm.detach().cpu().tolist()]
        unsupported = set(qm_values).difference(self.supported_qm)
        if unsupported:
            raise ValueError(f"Unsupported modulation orders: {sorted(unsupported)}")

        order_positions: dict[int, list[int]] = {}
        for batch_index, order in enumerate(qm_values):
            order_positions.setdefault(order, []).append(batch_index)

        active_groups = [
            (
                order,
                torch.tensor(order_positions[order], dtype=torch.long, device=device),
            )
            for order in self.supported_qm
            if order in order_positions
        ]
        if len(active_groups) <= 1:
            return active_groups, None
        all_indices = torch.cat([indices for _, indices in active_groups], dim=0)
        inv_indices = torch.argsort(all_indices)
        return active_groups, inv_indices

    def _route_layer_modules(
        self,
        modules: nn.ModuleDict,
        inputs: Tensor,
        active_groups: list[tuple[int, Tensor]],
        inv_indices: Tensor | None,
        normalized_n0: Tensor | None = None,
    ) -> Tensor:
        """按调制阶数稀疏路由作用于 ``[B, L, C, S, K]`` 的同输出通道子模块。

        仅激活当前批次实际出现的调制分支：训练时各分支只接收对应调制样本的梯度，
        推理时完全跳过未路由到的分支计算。

        Args:
            modules: 以调制阶数字符串为键的模块字典（如 ``state_inits``、``symbol_heads``）。
            inputs: 待处理张量，形状 ``[B, L, C_in, S, K]``。
            active_groups: 由 ``_build_qm_routing`` 生成的活跃 ``(order, indices)`` 列表。
            inv_indices: 多调制批次的批顺序还原索引；单调制批次为 ``None``。
            normalized_n0: 可选每样本归一化复噪声方差 ``[B]``；当目标分支为
                ``STHSymbolHead`` 时按层数展开为 ``[B_sub * L]`` 传入以驱动 SNR 自适应 STH。

        Returns:
            按原批次样本顺序排列的输出张量，形状 ``[B, L, C_out, S, K]``。
        """
        batch, layers, channels, symbols, subcarriers = inputs.shape
        if len(active_groups) == 1:
            order = active_groups[0][0]
            flat = inputs.reshape(batch * layers, channels, symbols, subcarriers)
            branch = modules[str(order)]
            if isinstance(branch, STHSymbolHead):
                flat_n0 = (
                    normalized_n0.repeat_interleave(layers)
                    if normalized_n0 is not None
                    else None
                )
                output = branch(flat, noise_var=flat_n0)
            else:
                output = branch(flat)
            return output.reshape(batch, layers, output.shape[1], symbols, subcarriers)

        chunks: list[Tensor] = []
        for order, indices in active_groups:
            sub_inputs = inputs.index_select(0, indices)
            sub_batch = int(indices.numel())
            sub_flat = sub_inputs.reshape(
                sub_batch * layers, channels, symbols, subcarriers
            )
            branch = modules[str(order)]
            if isinstance(branch, STHSymbolHead):
                sub_flat_n0 = (
                    normalized_n0.index_select(0, indices).repeat_interleave(layers)
                    if normalized_n0 is not None
                    else None
                )
                sub_output = branch(sub_flat, noise_var=sub_flat_n0)
            else:
                sub_output = branch(sub_flat)
            chunks.append(
                sub_output.reshape(
                    sub_batch, layers, sub_output.shape[1], symbols, subcarriers
                )
            )
        # 采用非原地拼接 + 逆置换还原原始批顺序，确保异构调制训练下自动求导安全。
        assert inv_indices is not None
        return torch.cat(chunks, dim=0).index_select(0, inv_indices)

    def _route_bit_heads(
        self,
        state: Tensor,
        active_groups: list[tuple[int, Tensor]],
        inv_indices: Tensor | None,
    ) -> Tensor:
        """按调制阶数稀疏路由比特头并将不同位宽输出右侧补零至 ``max_bits_per_symbol``。

        Args:
            state: 迭代后的隐状态张量，形状 ``[B, L, C_h, S, K]``。
            active_groups: 由 ``_build_qm_routing`` 生成的活跃 ``(order, indices)`` 列表。
            inv_indices: 多调制批次的批顺序还原索引；单调制批次为 ``None``。

        Returns:
            按原批次样本顺序排列的比特 logits 张量，形状 ``[B, S, K, L, max_bits_per_symbol]``。
        """
        batch, layers, channels, symbols, subcarriers = state.shape
        if len(active_groups) == 1:
            order = active_groups[0][0]
            flat = state.reshape(batch * layers, channels, symbols, subcarriers)
            logits = self.bit_heads[str(order)](flat).reshape(
                batch, layers, order, symbols, subcarriers
            ).permute(0, 3, 4, 1, 2)
            return F.pad(logits, (0, self.max_bits_per_symbol - order))

        chunks: list[Tensor] = []
        for order, indices in active_groups:
            sub_state = state.index_select(0, indices)
            sub_batch = int(indices.numel())
            sub_flat = sub_state.reshape(
                sub_batch * layers, channels, symbols, subcarriers
            )
            sub_logits = self.bit_heads[str(order)](sub_flat).reshape(
                sub_batch, layers, order, symbols, subcarriers
            ).permute(0, 3, 4, 1, 2)
            chunks.append(F.pad(sub_logits, (0, self.max_bits_per_symbol - order)))
        assert inv_indices is not None
        return torch.cat(chunks, dim=0).index_select(0, inv_indices)

    def forward(
        self,
        rx_grid: Tensor,
        dmrs_grid: Tensor,
        dmrs_mask: Tensor,
        noise_var: Tensor,
        data_mask: Tensor,
        qm: Tensor,
        code_rate: Tensor,
        num_rbs: Tensor,
        num_iterations: int | None = None,
        return_all_iterations: bool | None = None,
    ) -> dict[str, Any]:
        """执行联合信道特征提取、MIMO 均衡与软比特 LLR 预测。

        Args:
            rx_grid: 接收资源网格，形状 ``[B, S, K, 2, 2]``。
            dmrs_grid: 已知各层发送 DM-RS 网格，形状 ``[B, S, K, 2, 2]``。
            dmrs_mask: DM-RS 位置掩码，形状 ``[B, S, K, 2]``。
            noise_var: 与 ``rx_grid`` 同尺度的复噪声方差，形状 ``[B]``。
            data_mask: PDSCH 数据 RE 掩码，形状 ``[B, S, K, 2]``，不得与 ``dmrs_mask`` 重叠。
            qm: 每样本调制阶数，形状 ``[B]``。
            code_rate: 目标编码码率，形状 ``[B]``。
            num_rbs: 分配的 RB 数量，形状 ``[B]``。
            num_iterations: 可选截断迭代深度（``1..max_iterations``）；为 ``None`` 时
                执行全部迭代轮次。推理期传入较小值可跳过后续迭代模块并直接读出。
            return_all_iterations: 是否在每一轮迭代后均接入共享读出层并返回
                ``iteration_outputs`` 列表。为 ``None`` 时在训练模式且开启
                ``deep_supervision`` 时自动启用，评估/推理模式下关闭以节省读出开销。

        Returns:
            包含以下输出键的字典（顶层 4 项始终对应最后执行轮次的结果）：
                - ``equalized_symbols``: 均衡星座符号估计，形状 ``[B, S, K, 2, 2]``。
                - ``bit_logits``: 编码比特 logits（正值表示 bit 1），形状
                  ``[B, S, K, 2, max_bits_per_symbol]``，非数据位已置零。
                - ``log_symbol_var``: 符号对数方差预测，形状 ``[B, S, K, 2]``。
                - ``refined_channel``: 恢复原始幅度的信道估计，形状 ``[B, S, K, 2, 2, 2]``。
                - ``iteration_outputs``（仅在收集全轮读出时提供）: 长度为执行轮数的列表，
                  第 ``t-1`` 项为第 ``t`` 轮迭代后经共享读出层得到的四项输出字典。

        Raises:
            ValueError: 当输入维度不匹配、数据与导频掩码重叠、样本缺少 DM-RS、包含
                未配置的调制阶数或 ``num_iterations`` 越界时抛出。
        """
        steps = self._resolve_num_iterations(num_iterations)
        collect_all = (
            self.training and self.deep_supervision
            if return_all_iterations is None
            else bool(return_all_iterations)
        )
        if rx_grid.ndim != 5 or rx_grid.shape[-2:] != (self.num_rx_antennas, 2):
            raise ValueError("rx_grid must have shape [B,S,K,2,2].")
        if rx_grid.shape[0] <= 0:
            raise ValueError("rx_grid batch size must be positive.")
        if data_mask.shape[-1] != self.num_layers:
            raise ValueError("data_mask must have one plane per layer.")
        if dmrs_grid.shape[:-1] != dmrs_mask.shape or dmrs_grid.shape[-1] != 2:
            raise ValueError("dmrs_grid and dmrs_mask dimensions are inconsistent.")
        if data_mask.shape != dmrs_mask.shape:
            raise ValueError("data_mask and dmrs_mask dimensions are inconsistent.")
        if torch.any(data_mask.bool() & dmrs_mask.bool()):
            raise ValueError("data_mask and dmrs_mask must not overlap.")
        if not bool(dmrs_mask.bool().any(dim=(1, 2)).all()):
            raise ValueError("Every sample and spatial layer must contain DM-RS pilots.")
        if qm.ndim != 1 or qm.shape[0] != rx_grid.shape[0]:
            raise ValueError("qm must have shape [B].")
        active_groups, inv_indices = self._build_qm_routing(qm, rx_grid.device)

        # 仅在有效占用 RE（数据或导频）上计算接收信号 RMS，避免批内零填充拉低幅度基准。
        occupied = data_mask.any(dim=-1) | dmrs_mask.any(dim=-1)
        power = rx_grid.square().sum(dim=-1).mean(dim=-1)
        denominator = occupied.sum(dim=(1, 2)).clamp_min(1).to(rx_grid.dtype)
        rms = ((power * occupied).sum(dim=(1, 2)) / denominator).clamp_min(1e-8).sqrt()
        normalized_rx = rx_grid / rms[:, None, None, None, None]
        normalized_n0 = noise_var / rms.square()

        batch, symbols, subcarriers, _, _ = normalized_rx.shape
        rx_features = normalized_rx.permute(0, 3, 4, 1, 2).reshape(
            batch, 2 * self.num_rx_antennas, symbols, subcarriers
        )[:, None].expand(-1, self.num_layers, -1, -1, -1)
        dmrs_features = dmrs_grid.permute(0, 3, 4, 1, 2)
        dmrs_mask_features = dmrs_mask.permute(0, 3, 1, 2)[:, :, None].to(rx_grid.dtype)

        # 用共轭导频对归一化接收信号做匹配滤波（y * d^*），直接提供带相位的导频信道观测。
        rx_complex = _as_complex(normalized_rx.float())
        dmrs_complex = _as_complex(dmrs_grid.float())
        matched = rx_complex[:, :, :, :, None] * dmrs_complex.conj()[:, :, :, None, :]
        matched = matched * dmrs_mask[:, :, :, None, :].to(matched.dtype)
        matched_features = _as_real(matched).permute(0, 4, 3, 5, 1, 2).reshape(
            batch,
            self.num_layers,
            2 * self.num_rx_antennas,
            symbols,
            subcarriers,
        )
        time_distance, frequency_distance = _nearest_distance(dmrs_mask.bool())
        position_features = torch.stack(
            (time_distance, frequency_distance), dim=-1
        ).permute(0, 3, 4, 1, 2)
        data_features = data_mask.permute(0, 3, 1, 2)[:, :, None].to(rx_grid.dtype)
        log_n0 = normalized_n0.clamp_min(1e-8).log().clamp(-20.0, 10.0)
        log_n0 = log_n0[:, None, None, None, None].expand(
            -1, self.num_layers, -1, symbols, subcarriers
        )
        conditions = torch.stack(
            (
                qm.to(rx_grid.dtype) / self.max_bits_per_symbol,
                code_rate.to(rx_grid.dtype),
                num_rbs.to(rx_grid.dtype) / self.max_num_rbs,
            ),
            dim=-1,
        )
        conditions = self.condition(conditions)[:, None, :, None, None].expand(
            -1, self.num_layers, -1, symbols, subcarriers
        )
        raw_evidence = torch.cat(
            (
                rx_features,
                dmrs_features,
                dmrs_mask_features,
                matched_features,
                position_features,
                data_features,
                log_n0,
                conditions,
            ),
            dim=2,
        )
        flat_raw = raw_evidence.reshape(
            batch * self.num_layers, -1, symbols, subcarriers
        )
        pilot_features = self.pilot_encoder(flat_raw).reshape(
            batch, self.num_layers, -1, symbols, subcarriers
        )
        evidence = torch.cat((raw_evidence, pilot_features), dim=2)
        # 按样本调制阶数稀疏路由状态初始化模块，仅激活当前批次存在的调制分支。
        state = self._route_layer_modules(
            self.state_inits, evidence, active_groups, inv_indices
        )
        sth_n0 = (
            normalized_n0.detach()
            if (self.training and self.symbol_sth_snr_adaptive)
            else None
        )
        # 仅执行前 steps 轮迭代；深监督开启时每轮后接入共享读出层，推理截断时仅在末轮读出一次。
        iteration_outputs: list[dict[str, Tensor]] | None = [] if collect_all else None
        for iteration in self.iterations[:steps]:
            state = iteration(state, evidence)
            if iteration_outputs is not None:
                iteration_outputs.append(
                    self._readout(
                        state,
                        active_groups,
                        inv_indices,
                        data_mask,
                        rms,
                        normalized_n0=sth_n0,
                    )
                )

        if iteration_outputs is not None:
            final_output: dict[str, Any] = dict(iteration_outputs[-1])
            final_output["iteration_outputs"] = iteration_outputs
            return final_output
        return self._readout(
            state,
            active_groups,
            inv_indices,
            data_mask,
            rms,
            normalized_n0=sth_n0,
        )
