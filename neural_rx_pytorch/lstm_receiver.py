"""面向 2x2 MIMO 5G NR PDSCH 的混合型 RB-BiLSTM 神经接收机（路线 C）。

本模块实现 ``HybridRBLSTMReceiver``（架构标识 ``rb_bilstm_hybrid_v1``），通过
“RB 内局域卷积编码 + 时间轴 BiLSTM + 跨 RB 频域 BiLSTM 残差/FiLM 融合 + 逐 RE
2x2 MIMO 跨层消息传递”实现任意 RB 带宽自适应（支持 ``1..275`` RB）。

设计约束与物理约定：
1. 严禁输入 ``channel_est``、``ideal_channel`` 或 ``traditional_eq``，仅使用接收
   网格、已知 DM-RS、掩码、噪声方差与调制编码元信息；
2. 全程采用逐 RE ``LayerNorm``、固定尺度导频距离与 ``pack_padded_sequence``，
   确保混合 RB 批次中的零填充区域不污染有效 RE 的前向输出与反向梯度；
3. ``bit_logits`` 遵循正值表示 bit 1 的符号约定。
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .model import _as_complex, _as_real

HYBRID_RBLSTM_ARCHITECTURE = "rb_bilstm_hybrid_v1"
SUBCARRIERS_PER_RB = 12
DEFAULT_TIME_DISTANCE_SCALE = 14.0
DEFAULT_FREQ_DISTANCE_SCALE = 12.0
MAX_CUDNN_LSTM_BATCH = 32768


def _fixed_scale_pilot_distance(
    dmrs_mask: Tensor,
    active_grid_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """计算与带宽和批内补零无关的固定尺度最近导频时频距离。

    与按整网格 ``K-1`` 归一化的方案不同，本函数分别使用固定常数 14（单时隙符号数）
    和 12（单 RB 子载波数）归一化时间与频率距离，从而保证跨 RB 档位及混合补零批次
    下物理距离特征的尺度一致性。

    Args:
        dmrs_mask: 逐层 DM-RS 布尔掩码，形状为 ``[B, S, K, L]``。
        active_grid_mask: 有效时频网格布尔掩码，形状为 ``[B, S, K]``。

    Returns:
        二元组 ``(time_distance, frequency_distance)``，形状均为 ``[B, S, K, L]``，
        数值范围为 ``[0, 1]``，补零位置严格置零。
    """
    batch, symbols, subcarriers, layers = dmrs_mask.shape

    def _distance_1d(has_pilot: Tensor, scale: float) -> Tensor:
        """沿单轴计算到最近导频位置的固定尺度归一化距离。"""
        length = has_pilot.shape[1]
        index = torch.arange(length, device=dmrs_mask.device).view(1, length, 1)
        index = index.expand(has_pilot.shape[0], -1, has_pilot.shape[2])
        # 左侧无导频时置为 -length，右侧无导频时置为 2*length，避免越界干扰最近值比较。
        left = torch.cummax(
            torch.where(has_pilot, index, torch.full_like(index, -length)),
            dim=1,
        ).values
        right = torch.flip(
            torch.cummin(
                torch.flip(
                    torch.where(has_pilot, index, torch.full_like(index, 2 * length)),
                    dims=(1,),
                ),
                dim=1,
            ).values,
            dims=(1,),
        )
        distance = torch.minimum(index - left, right - index).clamp(0, length)
        return (distance.to(torch.float32) / scale).clamp(0.0, 1.0)

    masked_dmrs = dmrs_mask & active_grid_mask[..., None]
    time_distance = _distance_1d(
        masked_dmrs.any(dim=2), DEFAULT_TIME_DISTANCE_SCALE
    )[:, :, None, :].expand(batch, symbols, subcarriers, layers)
    frequency_distance = _distance_1d(
        masked_dmrs.any(dim=1), DEFAULT_FREQ_DISTANCE_SCALE
    )[:, None, :, :].expand(batch, symbols, subcarriers, layers)

    active_float = active_grid_mask[..., None].to(torch.float32)
    return time_distance * active_float, frequency_distance * active_float


def _intra_rb_position_encoding(
    subcarriers: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """生成 RB 内 12 子载波周期位置编码 ``[sin, cos]``。

    该编码对任意 ``num_rbs`` 保持平移不变，同时显式区分 Comb-2 奇偶子载波以及
    RB 左右边界子载波（索引 0 与 11）。

    Args:
        subcarriers: 当前批次的子载波总数 ``K``（须为 12 的整数倍）。
        device: 目标计算设备。
        dtype: 目标浮点数据类型。

    Returns:
        形状为 ``[1, 1, 2, 1, K]`` 的正余弦周期位置特征张量。
    """
    k_in_rb = torch.arange(subcarriers, device=device, dtype=torch.float32) % SUBCARRIERS_PER_RB
    angle = (2.0 * math.pi / SUBCARRIERS_PER_RB) * k_in_rb
    encoding = torch.stack((torch.sin(angle), torch.cos(angle)), dim=0)
    return encoding.to(dtype=dtype).view(1, 1, 2, 1, subcarriers)


class ChannelLayerNorm2d(nn.Module):
    """作用于 ``[N, C, S, K]`` 张量通道维的逐 RE LayerNorm。

    与 ``GroupNorm`` 不同，本层仅在单个 RE 的通道维 ``C`` 内计算统计量，不会跨空间维
    ``(S, K)`` 聚合信息，因此不受批次内补零长度影响。
    """

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        """初始化逐 RE 通道归一化层。

        Args:
            num_channels: 特征通道数 ``C``。
            eps: 数值稳定项。
        """
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, inputs: Tensor) -> Tensor:
        """对输入特征沿通道维执行逐 RE 归一化。

        Args:
            inputs: 形状为 ``[N, C, S, K]`` 的四维张量。

        Returns:
            归一化后的同形状张量。
        """
        return self.norm(inputs.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class MaskedSeparableConvBlock(nn.Module):
    """带严格网格掩码的深度可分离卷积基础块。

    采用两级“3x3 深度卷积 + 1x1 逐点卷积 + 逐 RE LayerNorm + SiLU”，并在每次卷积前
    与模块输出端使用 ``active_mask`` 将补零区域严格清零，确保任意补零长度下有效 RE
    的计算结果与无补零时完全一致。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int = 1,
    ) -> None:
        """初始化掩码深度可分离卷积块。

        Args:
            in_channels: 输入通道数。
            out_channels: 输出通道数。
            dilation: 3x3 深度卷积的空洞率。
        """
        super().__init__()
        self.dw1 = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.pw1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.norm1 = ChannelLayerNorm2d(out_channels)
        self.dw2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=out_channels,
            bias=False,
        )
        self.pw2 = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.norm2 = ChannelLayerNorm2d(out_channels)

    def forward(self, inputs: Tensor, active_mask: Tensor) -> Tensor:
        """执行两次掩码深度可分离卷积。

        Args:
            inputs: 形状为 ``[N, C_in, S, K]`` 的特征张量。
            active_mask: 形状为 ``[N, 1, S, K]`` 的浮点掩码（有效 RE 为 1，补零为 0）。

        Returns:
            形状为 ``[N, C_out, S, K]`` 的输出特征，补零位置严格为零。
        """
        mask = active_mask.to(dtype=inputs.dtype)
        # 在进入带空间邻域的 3x3 卷积前清零补零位，使边界行为与 Conv2d 零填充完全等价。
        hidden = self.pw1(self.dw1(inputs * mask))
        hidden = F.silu(self.norm1(hidden)) * mask
        hidden = self.pw2(self.dw2(hidden))
        hidden = F.silu(self.norm2(hidden)) * mask
        return hidden


class LocalPilotEncoder(nn.Module):
    """局域多尺度导频编码器。

    利用空洞率为 ``(1, 2)`` 的掩码卷积块将稀疏 Comb-2 DM-RS 观测快速扩散到相邻子载波
    与相邻 OFDM 符号，同时保持全分辨率 ``(S, K)`` 不丢失细粒度相位信息。
    """

    def __init__(self, in_channels: int, pilot_channels: int) -> None:
        """初始化局域导频编码器。

        Args:
            in_channels: 原始证据通道数。
            pilot_channels: 导频增强特征通道数。
        """
        super().__init__()
        self.input_block = MaskedSeparableConvBlock(in_channels, pilot_channels, dilation=1)
        self.dilated_blocks = nn.ModuleList(
            MaskedSeparableConvBlock(pilot_channels, pilot_channels, dilation=dilation)
            for dilation in (1, 2)
        )
        self.output_norm = ChannelLayerNorm2d(pilot_channels)

    def forward(self, inputs: Tensor, active_mask: Tensor) -> Tensor:
        """提取局域导频增强特征。

        Args:
            inputs: 形状为 ``[B*L, C_in, S, K]`` 的原始证据张量。
            active_mask: 形状为 ``[B*L, 1, S, K]`` 的有效 RE 掩码。

        Returns:
            形状为 ``[B*L, C_pilot, S, K]`` 的导频增强特征，补零位置严格为零。
        """
        mask = active_mask.to(dtype=inputs.dtype)
        state = self.input_block(inputs, mask)
        for block in self.dilated_blocks:
            state = state + block(state, mask)
        return F.silu(self.output_norm(state)) * mask


class TimeAxisBiLSTM(nn.Module):
    """沿 OFDM 符号时间轴的轻量双向 LSTM 残差模块。

    对每个子载波独立沿时间维 ``S`` 双向扫描（常规 5G NR 时隙步长仅为 14），在单次
    前向中跨过 ``s=2`` 与 ``s=11`` 导频间距完成多普勒相位追踪与边缘符号外推。
    """

    def __init__(self, hidden_channels: int, lstm_hidden: int) -> None:
        """初始化时间轴双向 LSTM 模块。

        Args:
            hidden_channels: 主干全分辨率通道数 ``C``。
            lstm_hidden: 单向时间 BiLSTM 隐状态维度。
        """
        super().__init__()
        self.in_norm = nn.LayerNorm(hidden_channels)
        self.in_proj = nn.Linear(hidden_channels, lstm_hidden)
        self.lstm = nn.LSTM(
            input_size=lstm_hidden,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out_proj = nn.Linear(2 * lstm_hidden, hidden_channels)
        # 采用近零初始化的通道级 LayerScale，使训练初期残差平稳介入。
        self.gamma = nn.Parameter(torch.full((hidden_channels,), 0.1))

    def _run_lstm_chunked(
        self,
        sequences: Tensor,
        lengths: Tensor | None,
        total_symbols: int,
    ) -> Tensor:
        """分块调用 cuDNN BiLSTM，避免大带宽下扁平批维超过硬件上限。

        当 ``num_rbs=273`` 且 ``batch_size=16`` 时，``B*L*K`` 可达 104,832；按
        ``MAX_CUDNN_LSTM_BATCH`` 切块执行既不改变数学结果，也可避免 cuDNN 16 位
        网格维度限制或瞬时工作区峰值暴涨。
        """
        total_seqs = sequences.shape[0]
        if total_seqs <= MAX_CUDNN_LSTM_BATCH:
            if lengths is None:
                output, _ = self.lstm(sequences)
                return output
            packed = pack_padded_sequence(
                sequences, lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            output, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=total_symbols
            )
            return output

        chunks: list[Tensor] = []
        for start in range(0, total_seqs, MAX_CUDNN_LSTM_BATCH):
            end = min(start + MAX_CUDNN_LSTM_BATCH, total_seqs)
            sub_seq = sequences[start:end]
            if lengths is None:
                sub_out, _ = self.lstm(sub_seq)
            else:
                packed = pack_padded_sequence(
                    sub_seq, lengths[start:end], batch_first=True, enforce_sorted=False
                )
                packed_out, _ = self.lstm(packed)
                sub_out, _ = pad_packed_sequence(
                    packed_out, batch_first=True, total_length=total_symbols
                )
            chunks.append(sub_out)
        return torch.cat(chunks, dim=0)

    def forward(
        self,
        state: Tensor,
        active_mask: Tensor,
        valid_sym_lengths: Tensor,
    ) -> Tensor:
        """沿时间轴执行双向序列建模并残差融合回主干状态。

        Args:
            state: 形状为 ``[B, L, C, S, K]`` 的隐状态张量。
            active_mask: 形状为 ``[B, 1, 1, S, K]`` 的有效 RE 浮点掩码。
            valid_sym_lengths: 每个样本的有效 OFDM 符号数，形状为 ``[B]``（CPU int64）。

        Returns:
            残差更新后的隐状态，形状为 ``[B, L, C, S, K]``，补零位置严格为零。
        """
        batch, layers, channels, symbols, subcarriers = state.shape
        # 重排为 [B*L*K, S, C] 以沿符号轴 S 扫描。
        tokens = state.permute(0, 1, 4, 3, 2).reshape(batch * layers * subcarriers, symbols, channels)
        projected = F.silu(self.in_proj(self.in_norm(tokens)))

        # 仅在批次包含不同符号长度时启用 pack，常规全 S=14 批次走高速连续路径。
        has_variable_symbols = bool((valid_sym_lengths < symbols).any().item())
        seq_lengths = (
            valid_sym_lengths.repeat_interleave(layers * subcarriers)
            if has_variable_symbols
            else None
        )
        lstm_out = self._run_lstm_chunked(projected, seq_lengths, symbols)
        delta = self.out_proj(lstm_out) * self.gamma
        delta = (
            delta.reshape(batch, layers, subcarriers, symbols, channels)
            .permute(0, 1, 4, 3, 2)
            .contiguous()
        )
        mask = active_mask.to(dtype=state.dtype)
        return (state + delta) * mask


class CrossRBBiLSTM(nn.Module):
    """跨 RB 频域双向 LSTM 上下文建模与无瓶颈回注模块（路线 C 核心）。

    模块将全分辨率特征按 ``K = 12 * N_RB`` 拆分为 ``N_RB`` 个 RB 单元：
    1. 对每个 RB 聚合“均值摘要 + 左边界子载波(0) + 右边界子载波(11)”构建紧凑 RB Token；
    2. 使用 ``pack_padded_sequence`` 按真实 ``num_rbs`` 送入双向 LSTM，使任意带宽
       ``N_RB`` 共享同一组频域权重且严格隔离补零 RB；
    3. 通过 FiLM 仿射调制与低秩 RB 内 12 子载波空间基底将宽带上下文与边界修正无瓶颈
       回注到全分辨率 ``(S, N_RB, 12, C)`` 主干。
    """

    def __init__(
        self,
        hidden_channels: int,
        rb_token_dim: int,
        rb_lstm_hidden: int,
        rb_lstm_layers: int = 1,
        spatial_basis_dim: int = 16,
    ) -> None:
        """初始化跨 RB 频域 BiLSTM 模块。

        Args:
            hidden_channels: 主干全分辨率通道数 ``C``。
            rb_token_dim: 每个 RB 压缩后的序列输入维度。
            rb_lstm_hidden: 单向跨 RB BiLSTM 隐状态维度。
            rb_lstm_layers: 跨 RB BiLSTM 堆叠层数（通常为 1 或 2）。
            spatial_basis_dim: RB 内 12 子载波低秩空间修正基底的中间维度。
        """
        super().__init__()
        self.hidden_channels = hidden_channels
        self.spatial_basis_dim = spatial_basis_dim
        self.token_in = nn.Sequential(
            nn.LayerNorm(3 * hidden_channels),
            nn.Linear(3 * hidden_channels, rb_token_dim),
            nn.SiLU(),
        )
        self.rb_lstm = nn.LSTM(
            input_size=rb_token_dim,
            hidden_size=rb_lstm_hidden,
            num_layers=rb_lstm_layers,
            batch_first=True,
            bidirectional=True,
        )
        out_dim = 2 * rb_lstm_hidden
        self.out_norm = nn.LayerNorm(out_dim)
        # FiLM 分支向整个 RB 广播宽带上下文，低秩基底分支为 RB 内不同子载波提供差异化边界修正。
        self.film_proj = nn.Linear(out_dim, 2 * hidden_channels)
        self.basis_proj = nn.Linear(out_dim, SUBCARRIERS_PER_RB * spatial_basis_dim)
        self.basis_to_hidden = nn.Linear(spatial_basis_dim, hidden_channels)

        # 将 FiLM 增量与残差分支缩放初始化为近零，确保训练初期不破坏局域主干特征。
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)
        self.film_scale = nn.Parameter(torch.full((hidden_channels,), 0.1))
        self.residual_scale = nn.Parameter(torch.full((hidden_channels,), 0.1))

    def forward(
        self,
        state: Tensor,
        active_mask: Tensor,
        rb_lengths_cpu: Tensor,
        valid_rb_mask: Tensor,
    ) -> Tensor:
        """按 RB 拆分并执行双向 LSTM 频域建模与全分辨率回注。

        Args:
            state: 形状为 ``[B, L, C, S, K]`` 的主干特征（``K`` 须为 12 的整数倍）。
            active_mask: 形状为 ``[B, 1, 1, S, K]`` 的有效 RE 浮点掩码。
            rb_lengths_cpu: 每个样本的真实分配 RB 数，形状为 ``[B]``（CPU int64）。
            valid_rb_mask: 有效 RB 布尔掩码，形状为 ``[B, N_RB]``。

        Returns:
            融合跨 RB 上下文后的全分辨率特征，形状为 ``[B, L, C, S, K]``，补零位置严格为零。
        """
        batch, layers, channels, symbols, subcarriers = state.shape
        max_rbs = subcarriers // SUBCARRIERS_PER_RB

        # 将全分辨率状态重排为 [B, L, S, N_RB, 12, C]，完整保留每个 RB 内的 12 个子载波。
        rb_view = state.permute(0, 1, 3, 4, 2).reshape(
            batch, layers, symbols, max_rbs, SUBCARRIERS_PER_RB, channels
        )
        rb_mean = rb_view.mean(dim=4)
        rb_left = rb_view[:, :, :, :, 0, :]
        rb_right = rb_view[:, :, :, :, SUBCARRIERS_PER_RB - 1, :]

        # 拼接均值与左右边界子载波，使跨 RB BiLSTM 能直接感知相邻 RB 的边缘导频与相位连续性。
        rb_summary = torch.cat((rb_mean, rb_left, rb_right), dim=-1)
        rb_tokens = self.token_in(rb_summary)
        rb_tokens = rb_tokens * valid_rb_mask[:, None, None, :, None].to(rb_tokens.dtype)

        flat_tokens = rb_tokens.reshape(batch * layers * symbols, max_rbs, -1)
        flat_lengths = rb_lengths_cpu.repeat_interleave(layers * symbols)

        # 使用 pack_padded_sequence 严格按真实 num_rbs 截断前向与反向递推，彻底杜绝补零 RB 泄露。
        packed = pack_padded_sequence(
            flat_tokens, flat_lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.rb_lstm(packed)
        rb_context, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=max_rbs
        )
        rb_context = self.out_norm(rb_context).reshape(batch, layers, symbols, max_rbs, -1)
        rb_context = rb_context * valid_rb_mask[:, None, None, :, None].to(rb_context.dtype)

        # 1) FiLM 仿射调制：沿 12 子载波广播宽带缩放与偏置。
        film = self.film_proj(rb_context)
        gamma, beta = film.chunk(2, dim=-1)
        gamma = torch.tanh(gamma) * self.film_scale
        beta = beta * self.film_scale
        modulated = rb_view * (1.0 + gamma.unsqueeze(4)) + beta.unsqueeze(4)

        # 2) 低秩 12 子载波空间残差：针对 RB 内不同子载波位置（尤其边缘位 0/11）注入细粒度修正。
        spatial_basis = F.silu(self.basis_proj(rb_context)).reshape(
            batch, layers, symbols, max_rbs, SUBCARRIERS_PER_RB, self.spatial_basis_dim
        )
        spatial_delta = self.basis_to_hidden(spatial_basis) * self.residual_scale

        fused = (modulated + spatial_delta).reshape(batch, layers, symbols, subcarriers, channels)
        fused = fused.permute(0, 1, 4, 2, 3).contiguous()
        return fused * active_mask.to(dtype=fused.dtype)


class InterLayerMIMOBlock(nn.Module):
    """逐 RE 的 2x2 MIMO 空间层间消息传递与门控残差更新块。

    显式交换同一 RE 上另一空间层的隐状态消息，结合原始/导频固定证据完成非线性空间干扰
    消除；所有归一化均采用逐 RE ``LayerNorm``，保证对变长补零完全免疫。
    """

    def __init__(
        self,
        hidden_channels: int,
        evidence_channels: int,
        dilation: int = 1,
    ) -> None:
        """初始化逐 RE 跨层消息传递块。

        Args:
            hidden_channels: 每层隐状态通道数。
            evidence_channels: 固定拼接证据的通道数。
            dilation: 局域卷积更新块的空洞率。
        """
        super().__init__()
        self.message = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.SiLU(),
        )
        self.update = MaskedSeparableConvBlock(
            hidden_channels * 2 + evidence_channels,
            hidden_channels,
            dilation=dilation,
        )
        self.gate = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        state: Tensor,
        evidence: Tensor,
        active_mask: Tensor,
    ) -> Tensor:
        """执行一轮跨层干扰消息聚合与门控状态更新。

        Args:
            state: 当前逐层隐状态，形状为 ``[B, L, C, S, K]``。
            evidence: 固定证据张量，形状为 ``[B, L, C_e, S, K]``。
            active_mask: 有效 RE 掩码，形状为 ``[B, 1, 1, S, K]``。

        Returns:
            更新后的逐层隐状态，形状为 ``[B, L, C, S, K]``，补零位置严格为零。
        """
        batch, layers, channels, symbols, subcarriers = state.shape
        mask_flat = active_mask.expand(batch, layers, 1, symbols, subcarriers).reshape(
            batch * layers, 1, symbols, subcarriers
        ).to(dtype=state.dtype)

        message = self.message(
            state.reshape(batch * layers, channels, symbols, subcarriers)
        ) * mask_flat
        message = message.reshape(batch, layers, channels, symbols, subcarriers)
        if layers > 1:
            message = (message.sum(dim=1, keepdim=True) - message) / (layers - 1)
        else:
            message = torch.zeros_like(message)

        update_input = torch.cat((state, message, evidence), dim=2).reshape(
            batch * layers, -1, symbols, subcarriers
        )
        delta = self.update(update_input, mask_flat)
        delta = self.gate(delta) * delta * mask_flat
        return (
            state + delta.reshape(batch, layers, channels, symbols, subcarriers)
        ) * active_mask.to(dtype=state.dtype)


class HybridRBLSTMBlock(nn.Module):
    """混合型 RB-BiLSTM 接收机核心残差块。

    每个块顺序融合三类物理互补操作：
    1. 时间轴 BiLSTM（跨 14 个 OFDM 符号追踪多普勒并桥接稀疏导频符号）；
    2. 跨 RB 频域 BiLSTM（按 RB 拆分序列建立全带宽频域相关性并无瓶颈回注）；
    3. 逐 RE 2x2 MIMO 跨层消息传递（完成空间流解耦与局部精细均衡）。
    """

    def __init__(
        self,
        hidden_channels: int,
        evidence_channels: int,
        time_lstm_hidden: int,
        rb_token_dim: int,
        rb_lstm_hidden: int,
        rb_lstm_layers: int,
        dilation: int,
        use_time_lstm: bool = True,
    ) -> None:
        """初始化混合 RB-BiLSTM 残差块。

        Args:
            hidden_channels: 全分辨率主干通道数。
            evidence_channels: 固定证据通道数。
            time_lstm_hidden: 时间轴单向 BiLSTM 隐维。
            rb_token_dim: 跨 RB 序列输入维度。
            rb_lstm_hidden: 跨 RB 单向 BiLSTM 隐维。
            rb_lstm_layers: 跨 RB BiLSTM 堆叠层数。
            dilation: 跨层更新卷积的空洞率。
            use_time_lstm: 是否在本块启用时间轴 BiLSTM。
        """
        super().__init__()
        self.time_bilstm = (
            TimeAxisBiLSTM(hidden_channels, time_lstm_hidden)
            if use_time_lstm
            else None
        )
        self.rb_bilstm = CrossRBBiLSTM(
            hidden_channels=hidden_channels,
            rb_token_dim=rb_token_dim,
            rb_lstm_hidden=rb_lstm_hidden,
            rb_lstm_layers=rb_lstm_layers,
        )
        self.inter_layer = InterLayerMIMOBlock(
            hidden_channels=hidden_channels,
            evidence_channels=evidence_channels,
            dilation=dilation,
        )

    def forward(
        self,
        state: Tensor,
        evidence: Tensor,
        active_mask: Tensor,
        valid_sym_lengths: Tensor,
        rb_lengths_cpu: Tensor,
        valid_rb_mask: Tensor,
    ) -> Tensor:
        """依次执行时间轴、跨 RB 频域与跨层 MIMO 更新。

        Args:
            state: 逐层隐状态，形状为 ``[B, L, C, S, K]``。
            evidence: 固定证据张量，形状为 ``[B, L, C_e, S, K]``。
            active_mask: 有效 RE 掩码，形状为 ``[B, 1, 1, S, K]``。
            valid_sym_lengths: 每样本有效 OFDM 符号数（CPU int64）。
            rb_lengths_cpu: 每样本真实 RB 数（CPU int64）。
            valid_rb_mask: 有效 RB 布尔掩码，形状为 ``[B, N_RB]``。

        Returns:
            更新后的逐层隐状态，形状为 ``[B, L, C, S, K]``。
        """
        if self.time_bilstm is not None:
            state = self.time_bilstm(state, active_mask, valid_sym_lengths)
        state = self.rb_bilstm(state, active_mask, rb_lengths_cpu, valid_rb_mask)
        state = self.inter_layer(state, evidence, active_mask)
        return state


class HybridRBLSTMReceiver(nn.Module):
    """基于路线 C 的 2x2 MIMO PDSCH 混合型 RB 自适应 BiLSTM 神经接收机。

    该接收机保持与 ``NeuralPDSCHReceiver`` 完全一致的 8 项前向输入与 4 项输出字典
    契约，可直接复用训练、验证、星座导出和 MATLAB 推理全链路。
    """

    architecture = HYBRID_RBLSTM_ARCHITECTURE

    def __init__(
        self,
        num_rx_antennas: int = 2,
        num_layers: int = 2,
        max_bits_per_symbol: int = 10,
        hidden_channels: int = 64,
        condition_channels: int = 16,
        pilot_channels: int = 32,
        num_blocks: int = 4,
        time_lstm_hidden: int = 32,
        rb_token_dim: int = 64,
        rb_lstm_hidden: int = 64,
        rb_lstm_layers: int = 1,
        max_num_rbs: int = 275,
        supported_qm: list[int] | tuple[int, ...] = (2, 4, 6, 8, 10),
        use_num_rbs_condition: bool = False,
        gradient_checkpointing: bool = False,
    ) -> None:
        """初始化混合型 RB-BiLSTM 神经接收机。

        Args:
            num_rx_antennas: 接收天线数，当前限定为 2。
            num_layers: 空间发送层数，当前限定为 2。
            max_bits_per_symbol: 支持的最大每符号比特数（最高 10 对应 1024-QAM）。
            hidden_channels: 全分辨率主干隐藏通道数。
            condition_channels: 调制与码率条件嵌入维度。
            pilot_channels: 局域导频编码器输出通道数。
            num_blocks: 混合 RB-BiLSTM 残差块堆叠数量。
            time_lstm_hidden: 时间轴单向 BiLSTM 隐维。
            rb_token_dim: 跨 RB 序列输入维度。
            rb_lstm_hidden: 跨 RB 单向 BiLSTM 隐维。
            rb_lstm_layers: 每块内跨 RB BiLSTM 层数。
            max_num_rbs: 最大支持 RB 数（5G NR 上限 275，仅用于条件归一化与元信息记录）。
            supported_qm: 支持的调制阶数集合，默认 ``(2, 4, 6, 8, 10)``。
            use_num_rbs_condition: 是否将 ``num_rbs / max_num_rbs`` 注入条件 MLP。
                默认关闭，以防模型过拟合训练集离散 RB 档位而削弱未见 RB 外推能力。
            gradient_checkpointing: 训练时是否对混合块启用梯度检查点以进一步压缩大带宽
                （如 273 RB）下的峰值显存。

        Raises:
            ValueError: MIMO 规模不为 2x2、调制配置越界或块数为非正整数时抛出。
        """
        super().__init__()
        if num_rx_antennas != 2 or num_layers != 2:
            raise ValueError("This implementation is intentionally scoped to 2x2 MIMO.")
        if max(supported_qm) > max_bits_per_symbol:
            raise ValueError("supported_qm exceeds max_bits_per_symbol.")
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive.")

        self.num_rx_antennas = num_rx_antennas
        self.num_layers = num_layers
        self.max_bits_per_symbol = max_bits_per_symbol
        self.max_num_rbs = max_num_rbs
        self.supported_qm = tuple(int(value) for value in supported_qm)
        self.use_num_rbs_condition = bool(use_num_rbs_condition)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        cond_in_dim = 3 if self.use_num_rbs_condition else 2
        self.condition = nn.Sequential(
            nn.Linear(cond_in_dim, condition_channels),
            nn.SiLU(),
            nn.Linear(condition_channels, condition_channels),
            nn.SiLU(),
        )

        # 逐层原始证据通道：RX(4) + DMRS(2) + DMRS掩码(1) + 共轭匹配(4)
        # + 固定尺度时频距离(2) + RB内周期位置(2) + 数据掩码(1) + log(N0)(1) + 条件嵌入。
        raw_evidence_channels = (
            2 * num_rx_antennas
            + 2
            + 1
            + 2 * num_rx_antennas
            + 2
            + 2
            + 1
            + 1
            + condition_channels
        )
        self.pilot_encoder = LocalPilotEncoder(raw_evidence_channels, pilot_channels)
        evidence_channels = raw_evidence_channels + pilot_channels
        self.state_init = MaskedSeparableConvBlock(
            evidence_channels, hidden_channels, dilation=1
        )

        dilations = (1, 2, 4)
        self.blocks = nn.ModuleList(
            HybridRBLSTMBlock(
                hidden_channels=hidden_channels,
                evidence_channels=evidence_channels,
                time_lstm_hidden=time_lstm_hidden,
                rb_token_dim=rb_token_dim,
                rb_lstm_hidden=rb_lstm_hidden,
                rb_lstm_layers=rb_lstm_layers,
                dilation=dilations[index % len(dilations)],
                use_time_lstm=True,
            )
            for index in range(num_blocks)
        )

        self.symbol_head_block = MaskedSeparableConvBlock(hidden_channels, hidden_channels)
        self.symbol_head_out = nn.Conv2d(hidden_channels, 3, kernel_size=1)

        self.channel_head_block = MaskedSeparableConvBlock(hidden_channels, hidden_channels)
        self.channel_head_out = nn.Conv2d(
            hidden_channels, 2 * num_rx_antennas, kernel_size=1
        )

        self.bit_head_blocks = nn.ModuleDict(
            {
                str(order): MaskedSeparableConvBlock(hidden_channels, hidden_channels)
                for order in self.supported_qm
            }
        )
        self.bit_head_outs = nn.ModuleDict(
            {
                str(order): nn.Conv2d(hidden_channels, order, kernel_size=1)
                for order in self.supported_qm
            }
        )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "HybridRBLSTMReceiver":
        """从模型配置字典构建接收机实例。

        Args:
            config: 模型配置字典（允许包含 ``architecture`` 字段，将自动忽略）。

        Returns:
            初始化完成的 ``HybridRBLSTMReceiver`` 实例。
        """
        filtered = {key: value for key, value in config.items() if key != "architecture"}
        return cls(**filtered)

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
    ) -> dict[str, Tensor]:
        """执行端到端联合信道特征提取、跨 RB BiLSTM 均衡与软比特 LLR 预测。

        Args:
            rx_grid: 接收频域资源网格，形状 ``[B, S, K, 2, 2]``（末维为 I/Q）。
            dmrs_grid: 已知每层发送 DM-RS，形状 ``[B, S, K, 2, 2]``。
            dmrs_mask: 每层 DM-RS 掩码，形状 ``[B, S, K, 2]``。
            noise_var: 每样本复噪声方差 ``E[|n|^2]``，形状 ``[B]``。
            data_mask: 每层有效数据 RE 掩码，形状 ``[B, S, K, 2]``。
            qm: 每样本调制阶数（每符号比特数），形状 ``[B]``。
            code_rate: 每样本目标码率，形状 ``[B]``。
            num_rbs: 每样本真实分配 RB 数，形状 ``[B]``（有效子载波为 ``12 * num_rbs``）。

        Returns:
            包含以下四个键的字典：
            - ``equalized_symbols``: 均衡后复数符号 ``[B, S, K, 2, 2]``；
            - ``bit_logits``: 软比特 logits ``[B, S, K, 2, Qmax]``（正值表示 bit 1）；
            - ``log_symbol_var``: 符号对数不确定度 ``[B, S, K, 2]``；
            - ``refined_channel``: 恢复 RMS 尺度后的有效信道估计 ``[B, S, K, 2, 2, 2]``。

        Raises:
            ValueError: 输入维度、掩码重叠、子载波非 12 倍数、RB 越界或调制阶数非法时抛出。
        """
        if rx_grid.ndim != 5 or rx_grid.shape[-2:] != (self.num_rx_antennas, 2):
            raise ValueError("rx_grid must have shape [B,S,K,2,2].")
        if data_mask.shape[-1] != self.num_layers:
            raise ValueError("data_mask must have one plane per layer.")
        if dmrs_grid.shape[:-1] != dmrs_mask.shape or dmrs_grid.shape[-1] != 2:
            raise ValueError("dmrs_grid and dmrs_mask dimensions are inconsistent.")
        if data_mask.shape != dmrs_mask.shape:
            raise ValueError("data_mask and dmrs_mask dimensions are inconsistent.")
        batch, symbols, subcarriers, _, _ = rx_grid.shape
        if subcarriers % SUBCARRIERS_PER_RB != 0:
            raise ValueError(
                f"Subcarrier dimension K={subcarriers} must be a multiple of {SUBCARRIERS_PER_RB}."
            )
        max_rbs = subcarriers // SUBCARRIERS_PER_RB
        num_rbs_long = num_rbs.to(dtype=torch.long)
        if bool((num_rbs_long <= 0).any()) or bool((num_rbs_long > max_rbs).any()):
            raise ValueError(
                f"num_rbs must be within [1, {max_rbs}], got range "
                f"[{int(num_rbs_long.min())}, {int(num_rbs_long.max())}]."
            )

        data_bool = data_mask.bool()
        dmrs_bool = dmrs_mask.bool()
        if torch.any(data_bool & dmrs_bool):
            raise ValueError("data_mask and dmrs_mask must not overlap.")
        if not bool(dmrs_bool.any(dim=(1, 2)).all()):
            raise ValueError("Every sample and spatial layer must contain DM-RS pilots.")
        unsupported = set(qm.detach().cpu().tolist()).difference(self.supported_qm)
        if unsupported:
            raise ValueError(f"Unsupported modulation orders: {sorted(unsupported)}")

        # 构造严格的有效 RB、有效子载波与有效 OFDM 符号掩码，确保补零区域完全隔离。
        valid_rb_mask = (
            torch.arange(max_rbs, device=rx_grid.device)[None, :] < num_rbs_long[:, None]
        )
        valid_sc_mask = valid_rb_mask.repeat_interleave(SUBCARRIERS_PER_RB, dim=1)
        occupied = (data_bool.any(dim=-1) | dmrs_bool.any(dim=-1)) & valid_sc_mask[:, None, :]
        valid_sym_mask = occupied.any(dim=2)
        active_grid_mask = valid_sym_mask[:, :, None] & valid_sc_mask[:, None, :]

        # pack_padded_sequence 要求长度为 CPU int64 张量。
        rb_lengths_cpu = num_rbs_long.detach().to(device="cpu", dtype=torch.int64)
        valid_sym_lengths = (
            valid_sym_mask.sum(dim=1).clamp_min(1).detach().to(device="cpu", dtype=torch.int64)
        )

        # 在 float32 精度下按有效占用 RE 执行 RMS 归一化与复数导频共轭匹配，避免 FP16 精度损失。
        rx_f32 = rx_grid.float()
        power = rx_f32.square().sum(dim=-1).mean(dim=-1)
        denominator = occupied.sum(dim=(1, 2)).clamp_min(1).to(torch.float32)
        rms = ((power * occupied).sum(dim=(1, 2)) / denominator).clamp_min(1e-8).sqrt()
        normalized_rx = rx_f32 / rms[:, None, None, None, None]
        normalized_n0 = noise_var.float() / rms.square()

        rx_complex = _as_complex(normalized_rx)
        dmrs_complex = _as_complex(dmrs_grid.float())
        matched = rx_complex[:, :, :, :, None] * dmrs_complex.conj()[:, :, :, None, :]
        matched = matched * (dmrs_bool & active_grid_mask[..., None])[:, :, :, None, :].to(
            matched.dtype
        )

        compute_dtype = rx_grid.dtype
        rx_features = (
            normalized_rx.to(compute_dtype)
            .permute(0, 3, 4, 1, 2)
            .reshape(batch, 2 * self.num_rx_antennas, symbols, subcarriers)[:, None]
            .expand(-1, self.num_layers, -1, -1, -1)
        )
        dmrs_features = dmrs_grid.to(compute_dtype).permute(0, 3, 4, 1, 2)
        dmrs_mask_features = (
            (dmrs_bool & active_grid_mask[..., None]).permute(0, 3, 1, 2)[:, :, None].to(compute_dtype)
        )
        matched_features = (
            _as_real(matched)
            .to(compute_dtype)
            .permute(0, 4, 3, 5, 1, 2)
            .reshape(batch, self.num_layers, 2 * self.num_rx_antennas, symbols, subcarriers)
        )

        time_distance, frequency_distance = _fixed_scale_pilot_distance(
            dmrs_bool, active_grid_mask
        )
        position_features = (
            torch.stack((time_distance, frequency_distance), dim=-1)
            .to(compute_dtype)
            .permute(0, 3, 4, 1, 2)
        )
        intra_rb_pos = _intra_rb_position_encoding(
            subcarriers, rx_grid.device, compute_dtype
        ).expand(batch, self.num_layers, -1, symbols, -1)
        data_features = (
            (data_bool & active_grid_mask[..., None]).permute(0, 3, 1, 2)[:, :, None].to(compute_dtype)
        )
        log_n0 = normalized_n0.clamp_min(1e-8).log().clamp(-20.0, 10.0).to(compute_dtype)
        log_n0 = log_n0[:, None, None, None, None].expand(
            -1, self.num_layers, -1, symbols, subcarriers
        )

        if self.use_num_rbs_condition:
            cond_inputs = torch.stack(
                (
                    qm.to(compute_dtype) / self.max_bits_per_symbol,
                    code_rate.to(compute_dtype),
                    num_rbs.to(compute_dtype) / self.max_num_rbs,
                ),
                dim=-1,
            )
        else:
            cond_inputs = torch.stack(
                (
                    qm.to(compute_dtype) / self.max_bits_per_symbol,
                    code_rate.to(compute_dtype),
                ),
                dim=-1,
            )
        conditions = self.condition(cond_inputs)[:, None, :, None, None].expand(
            -1, self.num_layers, -1, symbols, subcarriers
        )

        active_mask_5d = active_grid_mask[:, None, None, :, :].to(compute_dtype)
        active_mask_flat = active_mask_5d.expand(
            batch, self.num_layers, 1, symbols, subcarriers
        ).reshape(batch * self.num_layers, 1, symbols, subcarriers)

        raw_evidence = (
            torch.cat(
                (
                    rx_features,
                    dmrs_features,
                    dmrs_mask_features,
                    matched_features,
                    position_features,
                    intra_rb_pos,
                    data_features,
                    log_n0,
                    conditions,
                ),
                dim=2,
            )
            * active_mask_5d
        )

        flat_raw = raw_evidence.reshape(batch * self.num_layers, -1, symbols, subcarriers)
        pilot_features = self.pilot_encoder(flat_raw, active_mask_flat).reshape(
            batch, self.num_layers, -1, symbols, subcarriers
        )
        evidence = torch.cat((raw_evidence, pilot_features), dim=2) * active_mask_5d

        state = self.state_init(
            evidence.reshape(batch * self.num_layers, -1, symbols, subcarriers),
            active_mask_flat,
        ).reshape(batch, self.num_layers, -1, symbols, subcarriers)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training and state.requires_grad:
                # 梯度检查点以重算换显存，保证 273 RB 大带宽大批量训练也能稳定运行。
                state = grad_checkpoint(
                    block,
                    state,
                    evidence,
                    active_mask_5d,
                    valid_sym_lengths,
                    rb_lengths_cpu,
                    valid_rb_mask,
                    use_reentrant=False,
                )
            else:
                state = block(
                    state,
                    evidence,
                    active_mask_5d,
                    valid_sym_lengths,
                    rb_lengths_cpu,
                    valid_rb_mask,
                )

        flat_state = state.reshape(batch * self.num_layers, -1, symbols, subcarriers)
        valid_data_mask = (data_bool & active_grid_mask[..., None]).to(state.dtype)

        # 均衡符号与不确定度输出头。
        symbol_hidden = self.symbol_head_block(flat_state, active_mask_flat)
        symbol_output = self.symbol_head_out(symbol_hidden).reshape(
            batch, self.num_layers, 3, symbols, subcarriers
        )
        equalized = symbol_output[:, :, :2].permute(0, 3, 4, 1, 2) * valid_data_mask[..., None]
        log_symbol_var = (
            symbol_output[:, :, 2].permute(0, 2, 3, 1).clamp(-10.0, 6.0) * valid_data_mask
        )

        # 调制专属软比特头：仅对当前批次实际出现的 qm 子集执行前向，大幅节省 273 RB 显存与算力。
        bit_logits = torch.zeros(
            batch,
            symbols,
            subcarriers,
            self.num_layers,
            self.max_bits_per_symbol,
            dtype=state.dtype,
            device=state.device,
        )
        unused_touch = state.new_zeros(())
        for order in self.supported_qm:
            key = str(order)
            selected = qm == order
            if bool(selected.any()):
                sub_state = state[selected]
                sub_batch = sub_state.shape[0]
                sub_mask = active_mask_5d[selected].expand(
                    sub_batch, self.num_layers, 1, symbols, subcarriers
                ).reshape(sub_batch * self.num_layers, 1, symbols, subcarriers)
                sub_hidden = self.bit_head_blocks[key](
                    sub_state.reshape(sub_batch * self.num_layers, -1, symbols, subcarriers),
                    sub_mask,
                )
                logits = (
                    self.bit_head_outs[key](sub_hidden)
                    .reshape(sub_batch, self.num_layers, order, symbols, subcarriers)
                    .permute(0, 3, 4, 1, 2)
                )
                padded = F.pad(logits, (0, self.max_bits_per_symbol - order))
                bit_logits[selected] = padded.to(dtype=bit_logits.dtype)
            elif self.training:
                # 保留未命中调制头在计算图中的零权连接，兼容潜在的分布式多卡参数同步。
                for parameter in self.bit_head_blocks[key].parameters():
                    unused_touch = unused_touch + parameter.sum() * 0.0
                for parameter in self.bit_head_outs[key].parameters():
                    unused_touch = unused_touch + parameter.sum() * 0.0
        bit_logits = (bit_logits + unused_touch) * valid_data_mask[..., None]

        # 有效信道输出头：乘回每样本 RMS 恢复物理幅度，并对补零位置严格清零。
        channel_hidden = self.channel_head_block(flat_state, active_mask_flat)
        channel = (
            self.channel_head_out(channel_hidden)
            .reshape(batch, self.num_layers, self.num_rx_antennas, 2, symbols, subcarriers)
            .permute(0, 4, 5, 2, 1, 3)
        )
        channel = (
            channel
            * rms.to(channel.dtype)[:, None, None, None, None, None]
            * active_grid_mask[:, :, :, None, None, None].to(channel.dtype)
        )

        return {
            "equalized_symbols": equalized,
            "bit_logits": bit_logits,
            "log_symbol_var": log_symbol_var,
            "refined_channel": channel,
        }
