"""面向 2x2 MIMO 5G NR PDSCH 的三轴解耦纯 BiLSTM 神经接收机（路线 B）。

本模块实现 ``AxialRBLSTMReceiver``（架构标识 ``rb_axial_bilstm_v1``），全程不使用
2D 卷积，由稀疏导频双向传播模块（``AxialPilotPropagator``）、证据拼接、按调制阶数
稀疏路由的状态初始化模块字典（``state_inits``）、三轴纯 BiLSTM 堆叠块（时间轴 BiLSTM
+ 频域 RB 级 BiLSTM + 逐 RE 空间层轴 BiLSTM 跨层融合）以及纯 MLP 多任务输出头（按调制
阶数稀疏路由的 ``symbol_heads`` 与 ``bit_heads``，加跨调制共享的 ``channel_head``）组成，
通过将多 RB 拆分后按序列送入双向 LSTM 实现任意 RB 带宽自适应（支持 ``1..275`` RB）。

设计约束与物理约定：
1. 严禁输入 ``channel_est``、``ideal_channel`` 或 ``traditional_eq``，仅使用接收
   网格、已知 DM-RS、掩码、噪声方差与调制编码元信息；
2. 全程采用逐 RE ``LayerNorm``、固定尺度导频距离、RB 内周期位置编码与
   ``pack_padded_sequence``，确保混合 RB 批次中的补零区域不污染有效 RE 的前向输出
   与反向梯度；
3. 状态初始化、符号头与比特头均按样本 ``qm`` 稀疏路由：训练时各调制分支仅接收对应
   调制样本的梯度（未命中分支梯度保持 ``None``），推理时仅激活路由到的模块；
4. ``bit_logits`` 遵循正值表示 bit 1 的符号约定；``refined_channel`` 输出恢复 RMS
   尺度后的有效信道，用于与 ``ideal_channel`` 及导频重构损失联合监督训练。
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

AXIAL_RBLSTM_ARCHITECTURE = "rb_axial_bilstm_v1"
SUBCARRIERS_PER_RB = 12
DEFAULT_TIME_DISTANCE_SCALE = 14.0
DEFAULT_FREQ_DISTANCE_SCALE = 12.0
MAX_CUDNN_LSTM_BATCH = 131072


def _fixed_scale_pilot_distance(
    dmrs_mask: Tensor,
    active_grid_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """计算与带宽和批内补零无关的固定尺度最近导频时频距离。

    使用固定物理尺度（时间轴 14 符号、频率轴 12 子载波即 1 个 RB）归一化距离，
    避免按整网格 ``K-1`` 归一化在跨 RB（如 10 RB 与 273 RB）时引入尺度漂移。

    Args:
        dmrs_mask: 逐层 DM-RS 布尔掩码，形状为 ``[B, S, K, L]``。
        active_grid_mask: 有效时频网格布尔掩码，形状为 ``[B, S, K]``。

    Returns:
        二元组 ``(time_distance, frequency_distance)``，形状均为 ``[B, S, K, L]``，
        取值范围 ``[0, 1]``，补零位置严格置零。
    """
    batch, symbols, subcarriers, layers = dmrs_mask.shape

    def _distance_1d(has_pilot: Tensor, scale: float) -> Tensor:
        """沿单轴计算每个位置到最近导频的固定尺度归一化距离。"""
        length = has_pilot.shape[1]
        index = torch.arange(length, device=dmrs_mask.device).view(1, length, 1)
        index = index.expand(has_pilot.shape[0], -1, has_pilot.shape[2])
        # 左侧无导频时置为 -length，右侧无导频时置为 2*length，避免越界污染最近值比较。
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
    """生成 RB 内 12 子载波周期正余弦位置编码。

    该编码对任意 RB 数量保持周期平移不变，能够显式向纯 LSTM 网络提供 Comb-2
    奇偶子载波相位与 RB 边界索引信息。

    Args:
        subcarriers: 子载波总数 ``K``（须为 12 的整数倍）。
        device: 目标计算设备。
        dtype: 目标浮点数据类型。

    Returns:
        形状为 ``[1, 1, 1, K, 2]`` 的通道末维位置编码张量。
    """
    k_in_rb = torch.arange(subcarriers, device=device, dtype=torch.float32) % SUBCARRIERS_PER_RB
    angle = (2.0 * math.pi / SUBCARRIERS_PER_RB) * k_in_rb
    encoding = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
    return encoding.to(dtype=dtype).view(1, 1, 1, subcarriers, 2)


def _run_bilstm_chunked(
    lstm: nn.LSTM,
    sequences: Tensor,
    lengths: Tensor | None = None,
    total_length: int | None = None,
) -> Tensor:
    """按安全批上限分块执行 cuDNN BiLSTM，规避大带宽下 16 位批维网格限制。

    在 ``num_rbs=273`` 等大带宽场景下，沿时间轴展开的 ``B*L*K`` 或沿空间层轴展开的
    ``B*S*K`` 序列批维可超过 ``10^5``；按 ``MAX_CUDNN_LSTM_BATCH`` 分块调用可避免超出
    cuDNN 批维网格限制并平滑瞬时工作区显存峰值，且数学结果与整批调用完全等价。

    Args:
        lstm: 待执行的双向 ``nn.LSTM`` 实例（``batch_first=True``）。
        sequences: 输入序列张量，形状为 ``[N_seq, T, C]``。
        lengths: 可选变长序列真实长度（CPU ``int64``，形状 ``[N_seq]``）；为 ``None`` 时
            直接走等长连续 cuDNN 快路径。
        total_length: 启用 ``lengths`` 打包时还原的目标总时间步长 ``T``。

    Returns:
        双向 LSTM 输出张量，形状为 ``[N_seq, T, 2 * hidden_size]``。
    """
    total_seqs = sequences.shape[0]
    pad_len = sequences.shape[1] if total_length is None else total_length
    if total_seqs <= MAX_CUDNN_LSTM_BATCH:
        if lengths is None:
            output, _ = lstm(sequences)
            return output
        packed = pack_padded_sequence(
            sequences, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = lstm(packed)
        output, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=pad_len
        )
        return output

    chunks: list[Tensor] = []
    for start in range(0, total_seqs, MAX_CUDNN_LSTM_BATCH):
        end = min(start + MAX_CUDNN_LSTM_BATCH, total_seqs)
        sub_seq = sequences[start:end]
        if lengths is None:
            sub_out, _ = lstm(sub_seq)
        else:
            packed = pack_padded_sequence(
                sub_seq, lengths[start:end], batch_first=True, enforce_sorted=False
            )
            packed_out, _ = lstm(packed)
            sub_out, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=pad_len
            )
        chunks.append(sub_out)
    return torch.cat(chunks, dim=0)


class TimeAxisBiLSTM(nn.Module):
    """沿 OFDM 符号时间轴的双向 LSTM 残差模块。

    对每个子载波独立沿时间维 ``S`` 双向扫描（常规 5G NR 时隙 ``S=14``），
    将稀疏 DM-RS 符号（如 ``s=2, 11``）的信道观测传播至所有数据符号，并建模
    多普勒相位变化。
    """

    def __init__(self, hidden_channels: int, lstm_hidden: int) -> None:
        """初始化时间轴双向 LSTM 模块。

        Args:
            hidden_channels: 逐 RE 主干通道维度 ``d``。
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
        # 采用近零 LayerScale 缩放，保证多层堆叠时的训练稳定性。
        self.gamma = nn.Parameter(torch.full((hidden_channels,), 0.1))

    def forward(
        self,
        state: Tensor,
        active_mask: Tensor,
        valid_sym_lengths: Tensor | None,
    ) -> Tensor:
        """沿时间轴执行双向 LSTM 更新并残差回加至主干状态。

        Args:
            state: 通道末维隐状态，形状为 ``[B, L, S, K, d]``。
            active_mask: 有效 RE 浮点掩码，形状为 ``[B, 1, S, K, 1]``。
            valid_sym_lengths: 变符号批次下每样本有效 OFDM 符号数（CPU int64，形状 ``[B]``）；
                当批次内全部样本符号数一致时传入 ``None`` 以走无打包直通快路径。

        Returns:
            更新后的隐状态，形状为 ``[B, L, S, K, d]``，补零位置严格为零。
        """
        batch, layers, symbols, subcarriers, channels = state.shape
        tokens = state.permute(0, 1, 3, 2, 4).reshape(
            batch * layers * subcarriers, symbols, channels
        )
        projected = F.silu(self.in_proj(self.in_norm(tokens)))

        # 仅在传入变长符号张量时走 pack_padded_sequence，避免重复的 CPU-GPU 同步检查。
        seq_lengths = (
            valid_sym_lengths.repeat_interleave(layers * subcarriers)
            if valid_sym_lengths is not None
            else None
        )
        lstm_out = _run_bilstm_chunked(self.lstm, projected, seq_lengths, symbols)
        delta = self.out_proj(lstm_out) * self.gamma
        delta = delta.reshape(batch, layers, subcarriers, symbols, channels).permute(
            0, 1, 3, 2, 4
        )
        return (state + delta) * active_mask.to(dtype=state.dtype)


class FrequencyRBBiLSTM(nn.Module):
    """频域 RB 级拆分双向 LSTM 残差模块（路线 B 核心）。

    在每个 OFDM 符号内，将每个 RB 的 12 个子载波经轻量线性降维后拼接为 1 个 RB Token
    （形状 ``[B*L*S, N_RB, 12*d_rb]``），通过 ``pack_padded_sequence`` 按真实
    ``num_rbs`` 送入双向 LSTM 完成跨 RB 频域建模与 RB 内子载波联合插值，再映射回
    12 个子载波并与主干特征残差相加。
    """

    def __init__(
        self,
        hidden_channels: int,
        rb_subcarrier_dim: int,
        rb_lstm_hidden: int,
        rb_lstm_layers: int = 1,
    ) -> None:
        """初始化频域 RB 级双向 LSTM 模块。

        Args:
            hidden_channels: 逐 RE 主干通道维度 ``d``。
            rb_subcarrier_dim: RB 打包前每个子载波的投影维度 ``d_rb``。
            rb_lstm_hidden: 单向频域 RB-BiLSTM 隐状态维度。
            rb_lstm_layers: 频域 RB-BiLSTM 堆叠层数。
        """
        super().__init__()
        self.rb_subcarrier_dim = rb_subcarrier_dim
        rb_token_dim = SUBCARRIERS_PER_RB * rb_subcarrier_dim

        self.in_norm = nn.LayerNorm(hidden_channels)
        self.subcarrier_down = nn.Linear(hidden_channels, rb_subcarrier_dim)
        self.token_norm = nn.LayerNorm(rb_token_dim)
        self.rb_lstm = nn.LSTM(
            input_size=rb_token_dim,
            hidden_size=rb_lstm_hidden,
            num_layers=rb_lstm_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.out_norm = nn.LayerNorm(2 * rb_lstm_hidden)
        self.token_up = nn.Linear(2 * rb_lstm_hidden, rb_token_dim)
        self.subcarrier_up = nn.Linear(rb_subcarrier_dim, hidden_channels)
        self.gamma = nn.Parameter(torch.full((hidden_channels,), 0.1))

    def forward(
        self,
        state: Tensor,
        active_mask: Tensor,
        rb_lengths_cpu: Tensor | None,
        valid_rb_mask: Tensor,
    ) -> Tensor:
        """按 RB 拆分频域网格并执行双向 LSTM 序列建模。

        当 ``rb_lengths_cpu`` 为 ``None``（同 RB 桶批次，所有样本真实 RB 数均等于
        ``max_rbs``）时，直接调用连续 ``nn.LSTM`` 快路径，省去 ``pack_padded_sequence``
        的打包/解包与同步开销，且数学结果与打包路径完全等价。

        Args:
            state: 通道末维隐状态，形状为 ``[B, L, S, K, d]``（``K`` 须为 12 的整数倍）。
            active_mask: 有效 RE 浮点掩码，形状为 ``[B, 1, S, K, 1]``。
            rb_lengths_cpu: 混 RB 批次下每样本真实 RB 数（CPU int64，形状 ``[B]``）；
                同 RB 批次传入 ``None`` 以启用直通快路径。
            valid_rb_mask: 有效 RB 布尔掩码，形状为 ``[B, N_RB]``。

        Returns:
            融合频域 RB-BiLSTM 残差后的隐状态，形状为 ``[B, L, S, K, d]``，补零位严格为零。
        """
        batch, layers, symbols, subcarriers, channels = state.shape
        max_rbs = subcarriers // SUBCARRIERS_PER_RB

        # 逐 RE 降维并按 12 子载波拼接为 RB 级 Token：[B, L, S, N_RB, 12*d_rb]。
        compressed = F.silu(self.subcarrier_down(self.in_norm(state)))
        rb_tokens = compressed.reshape(
            batch, layers, symbols, max_rbs, SUBCARRIERS_PER_RB * self.rb_subcarrier_dim
        )
        if rb_lengths_cpu is None:
            # 同 RB 桶快路径：无补零 RB，直接连续送入 cuDNN BiLSTM 避免 pack/pad 开销。
            rb_tokens = self.token_norm(rb_tokens)
            flat_tokens = rb_tokens.reshape(batch * layers * symbols, max_rbs, -1)
            lstm_out, _ = self.rb_lstm(flat_tokens)
            lstm_out = self.out_norm(lstm_out).reshape(batch, layers, symbols, max_rbs, -1)
        else:
            rb_tokens = self.token_norm(rb_tokens) * valid_rb_mask[:, None, None, :, None].to(
                compressed.dtype
            )
            flat_tokens = rb_tokens.reshape(batch * layers * symbols, max_rbs, -1)
            flat_lengths = rb_lengths_cpu.repeat_interleave(layers * symbols)
            # 混 RB 批次使用 pack_padded_sequence 严格按真实 num_rbs 截断前向与反向状态传递。
            packed = pack_padded_sequence(
                flat_tokens, flat_lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.rb_lstm(packed)
            lstm_out, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=max_rbs
            )
            lstm_out = self.out_norm(lstm_out).reshape(batch, layers, symbols, max_rbs, -1)
            lstm_out = lstm_out * valid_rb_mask[:, None, None, :, None].to(lstm_out.dtype)

        # 将 RB 级隐状态展开回 12 子载波并投影回主干通道，与高分辨率主干残差融合。
        expanded = F.silu(self.token_up(lstm_out)).reshape(
            batch, layers, symbols, max_rbs, SUBCARRIERS_PER_RB, self.rb_subcarrier_dim
        )
        delta = self.subcarrier_up(expanded).reshape(
            batch, layers, symbols, subcarriers, channels
        )
        delta = delta * self.gamma
        return (state + delta) * active_mask.to(dtype=state.dtype)


class AxialPilotPropagator(nn.Module):
    """基于纯双向 LSTM 的稀疏导频时频传播模块（无卷积）。

    针对 5G NR 稀疏 Comb-2 DM-RS（仅位于少数导频符号的奇偶子载波）采用“先频域 RB
    双向传播、后时间轴双向传播”的二维可分离顺序：
    1. 先经逐 RE 线性投影将原始证据映射到 ``pilot_channels`` 维；
    2. 频域 RB 级 BiLSTM 在导频符号上完成 RB 内 Comb-2 奇偶子载波插值与跨 RB 平滑；
    3. 时间轴 BiLSTM 将频域稠密化后的导频表征沿 OFDM 符号轴传播至全时隙所有数据符号。
    """

    def __init__(
        self,
        in_channels: int,
        pilot_channels: int,
        rb_subcarrier_dim: int = 8,
        rb_lstm_hidden: int = 48,
        time_lstm_hidden: int = 24,
    ) -> None:
        """初始化纯 BiLSTM 稀疏导频传播模块。

        Args:
            in_channels: 原始证据通道数 ``C_raw``。
            pilot_channels: 导频传播特征输出通道数 ``C_pilot``。
            rb_subcarrier_dim: 导频频域 RB 打包前单子载波投影维度。
            rb_lstm_hidden: 导频频域 RB-BiLSTM 单向隐维。
            time_lstm_hidden: 导频时间轴 BiLSTM 单向隐维。
        """
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, pilot_channels),
            nn.LayerNorm(pilot_channels),
            nn.SiLU(),
        )
        self.freq_rb_bilstm = FrequencyRBBiLSTM(
            hidden_channels=pilot_channels,
            rb_subcarrier_dim=rb_subcarrier_dim,
            rb_lstm_hidden=rb_lstm_hidden,
            rb_lstm_layers=1,
        )
        self.time_bilstm = TimeAxisBiLSTM(
            hidden_channels=pilot_channels,
            lstm_hidden=time_lstm_hidden,
        )
        self.output_norm = nn.LayerNorm(pilot_channels)

    def forward(
        self,
        raw_evidence: Tensor,
        active_mask: Tensor,
        valid_sym_lengths: Tensor | None,
        rb_lengths_cpu: Tensor | None,
        valid_rb_mask: Tensor,
    ) -> Tensor:
        """将稀疏 DM-RS 观测沿频率轴与时间轴双向传播至整个有效资源网格。

        Args:
            raw_evidence: 原始物理证据，形状为 ``[B, L, S, K, C_raw]``。
            active_mask: 有效 RE 浮点掩码，形状为 ``[B, 1, S, K, 1]``。
            valid_sym_lengths: 每样本有效 OFDM 符号数（CPU int64），形状为 ``[B]``。
            rb_lengths_cpu: 每样本真实 RB 数（CPU int64），形状为 ``[B]``。
            valid_rb_mask: 有效 RB 布尔掩码，形状为 ``[B, N_RB]``。

        Returns:
            稀疏导频传播增强特征，形状为 ``[B, L, S, K, C_pilot]``，补零位置严格为零。
        """
        mask = active_mask.to(dtype=raw_evidence.dtype)
        pilot_state = self.in_proj(raw_evidence) * mask
        # 先在频域补全 Comb-2 奇偶子载波与跨 RB 导频，再沿时间轴传播至全部 OFDM 符号。
        pilot_state = self.freq_rb_bilstm(
            pilot_state, active_mask, rb_lengths_cpu, valid_rb_mask
        )
        pilot_state = self.time_bilstm(pilot_state, active_mask, valid_sym_lengths)
        return F.silu(self.output_norm(pilot_state)) * mask


class StateInitializer(nn.Module):
    """由增强证据初始化主干隐状态的逐 RE 映射模块（无卷积）。

    接收“原始证据 + 稀疏导频传播特征”拼接后的增强证据 ``evidence``，通过两层
    ``Linear + LayerNorm + SiLU`` 生成进入三轴 BiLSTM 堆叠块的初始状态 ``State0``。
    """

    def __init__(self, evidence_channels: int, hidden_channels: int) -> None:
        """初始化状态初始化模块。

        Args:
            evidence_channels: 拼接后增强证据通道数 ``C_raw + C_pilot``。
            hidden_channels: 主干隐状态维度 ``d``。
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(evidence_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.SiLU(),
        )

    def forward(self, evidence: Tensor, active_mask: Tensor) -> Tensor:
        """根据增强证据生成初始逐层隐状态并屏蔽补零区域。

        Args:
            evidence: 增强证据张量，形状为 ``[B, L, S, K, C_e]``。
            active_mask: 有效 RE 浮点掩码，形状为 ``[B, 1, S, K, 1]``。

        Returns:
            初始逐层隐状态 ``State0``，形状为 ``[B, L, S, K, d]``，补零位严格为零。
        """
        return self.net(evidence) * active_mask.to(dtype=evidence.dtype)


class LayerAxisBiLSTM(nn.Module):
    """沿 MIMO 空间发送层轴的逐 RE 双向 LSTM 跨层融合残差模块（无卷积）。

    在每个时频资源粒子 ``(b, s, k)`` 上独立构造长度为 ``L``（2x2 MIMO 下 ``L=2``）的
    空间层序列：先将当前层迭代隐状态 ``state`` 与固定增强物理证据 ``evidence`` 线性融合
    完成每轮数据一致性锚定，再沿层轴 ``L`` 执行双向 LSTM 扫描（前向 ``0 -> L-1`` 与反向
    ``L-1 -> 0`` 分别对应正/逆序门控串行干扰消除 Bi-SIC），最后经 ``LayerNorm``、线性
    回投影与 ``LayerScale`` 残差更新当前层隐状态。
    """

    def __init__(
        self,
        hidden_channels: int,
        evidence_channels: int,
        lstm_hidden: int,
        lstm_layers: int = 1,
    ) -> None:
        """初始化空间层轴双向 LSTM 跨层融合块。

        Args:
            hidden_channels: 逐 RE 主干隐状态通道数 ``d``。
            evidence_channels: 拼接后的固定增强证据通道数 ``C_e``。
            lstm_hidden: 空间层轴单向 BiLSTM 隐状态维度。
            lstm_layers: 空间层轴 BiLSTM 堆叠层数。
        """
        super().__init__()
        self.lstm_hidden = lstm_hidden
        self.in_norm = nn.LayerNorm(hidden_channels)
        # 拆分 state 与 evidence 两个线性分支相加，数学等价于拼接后单层 Linear，
        # 但无需在显存中分配 [B, L, S, K, d + C_e] 的大型中间拼接张量。
        self.state_proj = nn.Linear(hidden_channels, lstm_hidden)
        self.evidence_proj = nn.Linear(evidence_channels, lstm_hidden, bias=False)
        self.proj_norm = nn.LayerNorm(lstm_hidden)
        self.lstm = nn.LSTM(
            input_size=lstm_hidden,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.out_norm = nn.LayerNorm(2 * lstm_hidden)
        self.out_proj = nn.Linear(2 * lstm_hidden, hidden_channels)
        # 采用近零 LayerScale 缩放，与时间轴/频域 RB 轴 BiLSTM 保持一致的多层残差稳定性。
        self.gamma = nn.Parameter(torch.full((hidden_channels,), 0.1))

    def forward(
        self,
        state: Tensor,
        evidence: Tensor,
        active_mask: Tensor,
    ) -> Tensor:
        """在同一 RE 上沿空间层轴执行双向 LSTM 跨层干扰消除与残差更新。

        时频维 ``(S, K)`` 被折叠进独立序列批维 ``B*S*K``，不同 RE 之间在层轴 BiLSTM 内
        完全无耦合；配合输出端 ``active_mask`` 屏蔽，混合变长批次中的补零 RE 不会对有效
        RE 的前向输出或反向梯度产生任何污染。

        Args:
            state: 当前逐层隐状态，形状为 ``[B, L, S, K, d]``。
            evidence: 增强固定证据张量，形状为 ``[B, L, S, K, C_e]``。
            active_mask: 有效 RE 浮点掩码，形状为 ``[B, 1, S, K, 1]``。

        Returns:
            更新后的逐层隐状态，形状为 ``[B, L, S, K, d]``，补零位置严格为零。
        """
        batch, layers, symbols, subcarriers, channels = state.shape
        mask = active_mask.to(dtype=state.dtype)

        fused = self.state_proj(self.in_norm(state)) + self.evidence_proj(evidence)
        projected = F.silu(self.proj_norm(fused))

        layer_tokens = projected.permute(0, 2, 3, 1, 4).reshape(
            batch * symbols * subcarriers, layers, self.lstm_hidden
        )
        lstm_out = _run_bilstm_chunked(self.lstm, layer_tokens)
        delta = self.out_proj(self.out_norm(lstm_out)) * self.gamma
        delta = delta.reshape(batch, symbols, subcarriers, layers, channels).permute(
            0, 3, 1, 2, 4
        )
        return (state + delta) * mask


class AxialRBLSTMBlock(nn.Module):
    """路线 B 三轴解耦纯 BiLSTM 基础块。

    每个块顺序执行：时间轴 BiLSTM → 频域 RB 级 BiLSTM → 逐 RE 空间层轴 BiLSTM，
    沿“时间-频率-空间层”三个正交物理轴统一采用双向循环状态更新，全程不含任何 2D 卷积层。
    """

    def __init__(
        self,
        hidden_channels: int,
        evidence_channels: int,
        time_lstm_hidden: int,
        rb_subcarrier_dim: int,
        rb_lstm_hidden: int,
        rb_lstm_layers: int,
        layer_lstm_hidden: int = 48,
        layer_lstm_layers: int = 1,
    ) -> None:
        """初始化三轴解耦纯 BiLSTM 块。

        Args:
            hidden_channels: 主干通道维度 ``d``。
            evidence_channels: 拼接后的固定增强证据通道数 ``C_e``。
            time_lstm_hidden: 时间轴单向 BiLSTM 隐维。
            rb_subcarrier_dim: RB 打包前单子载波投影维度 ``d_rb``。
            rb_lstm_hidden: 频域 RB 级单向 BiLSTM 隐维。
            rb_lstm_layers: 频域 RB 级 BiLSTM 层数。
            layer_lstm_hidden: 空间层轴单向 BiLSTM 隐维。
            layer_lstm_layers: 空间层轴 BiLSTM 层数。
        """
        super().__init__()
        self.time_bilstm = TimeAxisBiLSTM(hidden_channels, time_lstm_hidden)
        self.freq_rb_bilstm = FrequencyRBBiLSTM(
            hidden_channels=hidden_channels,
            rb_subcarrier_dim=rb_subcarrier_dim,
            rb_lstm_hidden=rb_lstm_hidden,
            rb_lstm_layers=rb_lstm_layers,
        )
        self.layer_bilstm = LayerAxisBiLSTM(
            hidden_channels=hidden_channels,
            evidence_channels=evidence_channels,
            lstm_hidden=layer_lstm_hidden,
            lstm_layers=layer_lstm_layers,
        )

    def forward(
        self,
        state: Tensor,
        evidence: Tensor,
        active_mask: Tensor,
        valid_sym_lengths: Tensor | None,
        rb_lengths_cpu: Tensor | None,
        valid_rb_mask: Tensor,
    ) -> Tensor:
        """依次执行时间轴 BiLSTM、频域 RB-BiLSTM 与空间层轴 BiLSTM 跨层融合。

        Args:
            state: 逐层隐状态，形状为 ``[B, L, S, K, d]``。
            evidence: 增强固定证据，形状为 ``[B, L, S, K, C_e]``。
            active_mask: 有效 RE 浮点掩码，形状为 ``[B, 1, S, K, 1]``。
            valid_sym_lengths: 每样本有效 OFDM 符号数（CPU int64）。
            rb_lengths_cpu: 每样本真实 RB 数（CPU int64）。
            valid_rb_mask: 有效 RB 布尔掩码，形状为 ``[B, N_RB]``。

        Returns:
            更新后的逐层隐状态，形状为 ``[B, L, S, K, d]``。
        """
        state = self.time_bilstm(state, active_mask, valid_sym_lengths)
        state = self.freq_rb_bilstm(state, active_mask, rb_lengths_cpu, valid_rb_mask)
        state = self.layer_bilstm(state, evidence, active_mask)
        return state


class PointwiseHead(nn.Module):
    """纯逐 RE 两层 MLP 输出头（无卷积）。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """初始化逐 RE MLP 输出头。

        Args:
            in_channels: 输入隐藏通道维度。
            out_channels: 输出通道维度。
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, in_channels),
            nn.SiLU(),
            nn.Linear(in_channels, out_channels),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """逐 RE 执行线性映射。

        Args:
            inputs: 末维为 ``in_channels`` 的任意形状特征张量。

        Returns:
            末维为 ``out_channels`` 的输出张量。
        """
        return self.net(inputs)


class AxialRBLSTMReceiver(nn.Module):
    """基于路线 B 的 2x2 MIMO PDSCH 三轴解耦纯 BiLSTM 神经接收机。

    该接收机全程不含任何 2D 卷积层，依次由“稀疏导频双轴 BiLSTM 传播 + 增强证据拼接
    + 按调制阶数稀疏路由的独立状态初始化 (``state_inits``) + 堆叠三轴 BiLSTM 跨层迭代块
    (时间轴 + 频域 RB 轴 + 空间层轴) + 按调制阶数稀疏路由的符号头/比特头与跨调制共享信道头”
    构成，并严格兼容仓库既有的 8 项前向输入与 4 项输出字典契约（含 ``ideal_channel`` 信道标签监督）。

    支持逐轮深监督读出与推理期迭代截断：训练启用 ``deep_supervision`` 时，在每个
    ``AxialRBLSTMBlock`` 迭代块之后均接入共享读出头并输出 ``iteration_outputs`` 供损失
    累加；推理阶段可通过 ``num_iterations`` 自由截断迭代深度并仅在截断轮执行一次读出。
    """

    architecture = AXIAL_RBLSTM_ARCHITECTURE

    def __init__(
        self,
        num_rx_antennas: int = 2,
        num_layers: int = 2,
        max_bits_per_symbol: int = 10,
        hidden_channels: int = 64,
        condition_channels: int = 16,
        pilot_channels: int = 32,
        pilot_rb_subcarrier_dim: int = 8,
        pilot_rb_lstm_hidden: int = 48,
        pilot_time_lstm_hidden: int = 24,
        num_blocks: int = 3,
        time_lstm_hidden: int = 48,
        rb_subcarrier_dim: int = 16,
        rb_lstm_hidden: int = 80,
        rb_lstm_layers: int = 1,
        layer_lstm_hidden: int = 48,
        layer_lstm_layers: int = 1,
        max_num_rbs: int = 275,
        supported_qm: list[int] | tuple[int, ...] = (2, 4, 6, 8, 10),
        use_num_rbs_condition: bool = False,
        gradient_checkpointing: bool = False,
        validate_masks: bool = True,
        deep_supervision: bool = True,
    ) -> None:
        """初始化三轴解耦纯 BiLSTM 神经接收机。

        Args:
            num_rx_antennas: 接收天线数，当前限定为 2。
            num_layers: 空间发送层数，当前限定为 2。
            max_bits_per_symbol: 支持的最大每符号比特数（最高 10 对应 1024-QAM）。
            hidden_channels: 逐 RE 主干隐藏维度 ``d``。
            condition_channels: 调制与码率条件嵌入维度。
            pilot_channels: 稀疏导频传播模块输出通道数 ``C_pilot``。
            pilot_rb_subcarrier_dim: 导频传播频域 RB 打包前单子载波投影维度。
            pilot_rb_lstm_hidden: 导频传播频域 RB-BiLSTM 单向隐维。
            pilot_time_lstm_hidden: 导频传播时间轴 BiLSTM 单向隐维。
            num_blocks: 三轴 BiLSTM 块的堆叠数量（最大迭代轮次）。
            time_lstm_hidden: 主干时间轴单向 BiLSTM 隐状态维度。
            rb_subcarrier_dim: 主干 RB 打包前单子载波投影维度 ``d_rb``（RB Token 维为 ``12*d_rb``）。
            rb_lstm_hidden: 主干频域 RB 级单向 BiLSTM 隐状态维度。
            rb_lstm_layers: 每块内频域 RB-BiLSTM 层数。
            layer_lstm_hidden: 主干空间层轴单向 BiLSTM 隐状态维度。
            layer_lstm_layers: 每块内空间层轴 BiLSTM 层数。
            max_num_rbs: 最大支持 RB 数（5G NR 上限 275）。
            supported_qm: 支持的调制阶数集合，默认 ``(2, 4, 6, 8, 10)``。
            use_num_rbs_condition: 是否将 ``num_rbs / max_num_rbs`` 纳入条件 MLP。
                默认关闭，避免对离散训练 RB 档位过拟合而影响未见 RB 外推。
            gradient_checkpointing: 训练时是否对导频传播模块与三轴块启用梯度检查点以节省大带宽显存。
            validate_masks: 训练阶段是否每批执行全网格 ``data_mask``/``dmrs_mask`` 同步校验；
                评估与推理阶段始终执行校验，训练阶段关闭可消除多余的 CPU-GPU 同步停顿。
            deep_supervision: 训练模式下默认是否在每轮三轴块之后均接入共享读出层并
                返回 ``iteration_outputs`` 列表，默认开启以支持推理期自由截断深度。

        Raises:
            ValueError: MIMO 规模非 2x2、调制阶数越界或块数/导频通道数/层轴维度非正时抛出。
        """
        super().__init__()
        if num_rx_antennas != 2 or num_layers != 2:
            raise ValueError("This implementation is intentionally scoped to 2x2 MIMO.")
        if max(supported_qm) > max_bits_per_symbol:
            raise ValueError("supported_qm exceeds max_bits_per_symbol.")
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive.")
        if pilot_channels <= 0:
            raise ValueError("pilot_channels must be positive.")
        if layer_lstm_hidden <= 0 or layer_lstm_layers <= 0:
            raise ValueError("layer_lstm_hidden and layer_lstm_layers must be positive.")

        self.num_rx_antennas = num_rx_antennas
        self.num_layers = num_layers
        self.max_bits_per_symbol = max_bits_per_symbol
        self.max_num_rbs = max_num_rbs
        self.supported_qm = tuple(int(value) for value in supported_qm)
        self.use_num_rbs_condition = bool(use_num_rbs_condition)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.validate_masks = bool(validate_masks)
        self.deep_supervision = bool(deep_supervision)

        cond_in_dim = 3 if self.use_num_rbs_condition else 2
        self.condition = nn.Sequential(
            nn.Linear(cond_in_dim, condition_channels),
            nn.SiLU(),
            nn.Linear(condition_channels, condition_channels),
            nn.SiLU(),
        )

        # 逐 RE 原始证据：RX(4) + DMRS(2) + DMRS掩码(1) + 共轭匹配(4)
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
        # 稀疏导频传播 -> 增强证据拼接 -> 按调制阶数独立建枝并稀疏路由的状态初始化模块。
        self.pilot_encoder = AxialPilotPropagator(
            in_channels=raw_evidence_channels,
            pilot_channels=pilot_channels,
            rb_subcarrier_dim=pilot_rb_subcarrier_dim,
            rb_lstm_hidden=pilot_rb_lstm_hidden,
            time_lstm_hidden=pilot_time_lstm_hidden,
        )
        evidence_channels = raw_evidence_channels + pilot_channels
        self.state_inits = nn.ModuleDict(
            {
                str(order): StateInitializer(evidence_channels, hidden_channels)
                for order in self.supported_qm
            }
        )

        self.blocks = nn.ModuleList(
            AxialRBLSTMBlock(
                hidden_channels=hidden_channels,
                evidence_channels=evidence_channels,
                time_lstm_hidden=time_lstm_hidden,
                rb_subcarrier_dim=rb_subcarrier_dim,
                rb_lstm_hidden=rb_lstm_hidden,
                rb_lstm_layers=rb_lstm_layers,
                layer_lstm_hidden=layer_lstm_hidden,
                layer_lstm_layers=layer_lstm_layers,
            )
            for _ in range(num_blocks)
        )

        # 符号头与比特头均按调制阶数独立建枝并稀疏路由；信道头跨调制共享。
        self.symbol_heads = nn.ModuleDict(
            {
                str(order): PointwiseHead(hidden_channels, 3)
                for order in self.supported_qm
            }
        )
        self.bit_heads = nn.ModuleDict(
            {
                str(order): PointwiseHead(hidden_channels, order)
                for order in self.supported_qm
            }
        )
        self.channel_head = PointwiseHead(hidden_channels, 2 * num_rx_antennas)

    @property
    def max_iterations(self) -> int:
        """返回模型包含的最大迭代深度（``AxialRBLSTMBlock`` 总轮数）。"""
        return len(self.blocks)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AxialRBLSTMReceiver":
        """从模型配置字典构建三轴纯 BiLSTM 接收机。

        Args:
            config: 模型配置字典（若含 ``architecture`` 字段将自动忽略）。

        Returns:
            初始化完成的 ``AxialRBLSTMReceiver`` 实例。
        """
        filtered = {key: value for key, value in config.items() if key != "architecture"}
        return cls(**filtered)

    def _resolve_num_iterations(self, num_iterations: int | None) -> int:
        """解析并校验本次前向实际执行的三轴迭代轮数。

        Args:
            num_iterations: 可选截断迭代深度；为 ``None`` 时执行全部三轴块。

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
        valid_data_mask: Tensor,
        active_grid_mask: Tensor,
        rms: Tensor,
    ) -> dict[str, Tensor]:
        """从单轮主干隐状态经共享多任务读出头生成符号、比特 logits 与有效信道。

        Args:
            state: 当前轮三轴块输出的逐层隐状态，形状 ``[B, L, S, K, d]``。
            active_groups: 按调制阶数分组的活跃样本索引列表。
            inv_indices: 多调制批次顺序还原索引；单调制批次为 ``None``。
            valid_data_mask: 有效数据 RE 布尔掩码，形状 ``[B, S, K, L]``。
            active_grid_mask: 有效时频网格布尔掩码，形状 ``[B, S, K]``。
            rms: 每样本接收网格 RMS 归一化因子，形状 ``[B]``。

        Returns:
            包含 ``equalized_symbols``、``bit_logits``、``log_symbol_var`` 与
            ``refined_channel`` 的单轮输出字典，补零区域严格置零。
        """
        batch, _, symbols, subcarriers, _ = state.shape
        # 符号头与比特头均按样本调制阶数 qm 稀疏路由；信道头跨调制共享。
        symbol_output = self._route_symbol_heads(state, active_groups, inv_indices)
        symbol_mask = valid_data_mask.to(symbol_output.dtype)
        equalized = symbol_output[..., :2].permute(0, 2, 3, 1, 4) * symbol_mask[..., None]
        log_symbol_var = (
            symbol_output[..., 2].permute(0, 2, 3, 1).clamp(-10.0, 6.0) * symbol_mask
        )

        bit_logits = self._route_bit_heads(state, active_groups, inv_indices)
        bit_logits = bit_logits * valid_data_mask.to(bit_logits.dtype)[..., None]

        # 有效信道输出头：乘回每样本 RMS 恢复物理幅度，与 ideal_channel 对齐。
        channel = (
            self.channel_head(state)
            .reshape(batch, self.num_layers, symbols, subcarriers, self.num_rx_antennas, 2)
            .permute(0, 2, 3, 4, 1, 5)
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

    def _build_qm_routing_from_values(
        self, qm_values: list[int], device: torch.device
    ) -> tuple[list[tuple[int, Tensor]], Tensor | None]:
        """根据已在 CPU 上的调制阶数列表构造稀疏路由索引组与批顺序还原索引。

        Args:
            qm_values: 每样本调制阶数整数列表，长度为 ``B``。
            device: 目标计算设备。

        Returns:
            二元组 ``(active_groups, inv_indices)``；单调制批次 ``inv_indices`` 为 ``None``。

        Raises:
            ValueError: 当列表包含未配置的调制阶数时抛出。
        """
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

    def _build_qm_routing(
        self, qm: Tensor, device: torch.device
    ) -> tuple[list[tuple[int, Tensor]], Tensor | None]:
        """按批次内实际出现的调制阶数构造稀疏路由索引组与批顺序还原索引。

        Args:
            qm: 每样本调制阶数张量，形状 ``[B]``。
            device: 目标计算设备。

        Returns:
            二元组 ``(active_groups, inv_indices)``。``active_groups`` 仅包含当前
            批次中实际出现的 ``(order, sample_indices)``，使未命中分支在训练与推理时
            均不参与前向/反向计算；当批次包含多种调制阶数时，``inv_indices`` 用于将
            拼接后的子批结果无原地修改地还原为原批顺序，单调制批次返回 ``None``。

        Raises:
            ValueError: 当 ``qm`` 维度非法或包含不支持的调制阶数时抛出。
        """
        if qm.ndim != 1:
            raise ValueError("qm must be a 1D tensor of shape [B].")
        qm_values = [int(value) for value in qm.detach().cpu().tolist()]
        return self._build_qm_routing_from_values(qm_values, device)

    def _route_state_inits(
        self,
        evidence: Tensor,
        active_mask: Tensor,
        active_groups: list[tuple[int, Tensor]],
        inv_indices: Tensor | None,
    ) -> Tensor:
        """按样本调制阶数稀疏路由状态初始化模块，仅激活批次内存在的调制分支。

        Args:
            evidence: 增强证据张量，形状 ``[B, L, S, K, C_e]``。
            active_mask: 有效 RE 浮点掩码，形状 ``[B, 1, S, K, 1]``。
            active_groups: 由 ``_build_qm_routing`` 生成的活跃 ``(order, indices)`` 列表。
            inv_indices: 多调制批次的批顺序还原索引；单调制批次为 ``None``。

        Returns:
            按原批次顺序排列的初始隐状态 ``State0``，形状 ``[B, L, S, K, d]``。
        """
        if len(active_groups) == 1:
            order = active_groups[0][0]
            return self.state_inits[str(order)](evidence, active_mask)

        chunks: list[Tensor] = []
        for order, indices in active_groups:
            sub_evidence = evidence.index_select(0, indices)
            sub_mask = active_mask.index_select(0, indices)
            chunks.append(self.state_inits[str(order)](sub_evidence, sub_mask))
        # 采用非原地拼接 + 逆置换还原原始批顺序，确保异构调制与 AMP 下自动求导安全。
        assert inv_indices is not None
        return torch.cat(chunks, dim=0).index_select(0, inv_indices)

    def _route_symbol_heads(
        self,
        state: Tensor,
        active_groups: list[tuple[int, Tensor]],
        inv_indices: Tensor | None,
    ) -> Tensor:
        """按样本调制阶数稀疏路由符号输出头，仅激活批次内存在的调制分支。

        Args:
            state: 主干输出的逐层隐状态，形状 ``[B, L, S, K, d]``。
            active_groups: 由 ``_build_qm_routing`` 生成的活跃 ``(order, indices)`` 列表。
            inv_indices: 多调制批次的批顺序还原索引；单调制批次为 ``None``。

        Returns:
            按原批次顺序排列的符号头原始输出，形状 ``[B, L, S, K, 3]``。
        """
        if len(active_groups) == 1:
            order = active_groups[0][0]
            return self.symbol_heads[str(order)](state)

        chunks: list[Tensor] = []
        for order, indices in active_groups:
            chunks.append(
                self.symbol_heads[str(order)](state.index_select(0, indices))
            )
        assert inv_indices is not None
        return torch.cat(chunks, dim=0).index_select(0, inv_indices)

    def _route_bit_heads(
        self,
        state: Tensor,
        active_groups: list[tuple[int, Tensor]],
        inv_indices: Tensor | None,
    ) -> Tensor:
        """按样本调制阶数稀疏路由比特输出头并将不同位宽右侧补零至 ``max_bits_per_symbol``。

        Args:
            state: 主干输出的逐层隐状态，形状 ``[B, L, S, K, d]``。
            active_groups: 由 ``_build_qm_routing`` 生成的活跃 ``(order, indices)`` 列表。
            inv_indices: 多调制批次的批顺序还原索引；单调制批次为 ``None``。

        Returns:
            按原批次顺序排列的软比特 logits，形状 ``[B, S, K, L, max_bits_per_symbol]``。
        """
        if len(active_groups) == 1:
            order = active_groups[0][0]
            logits = self.bit_heads[str(order)](state).permute(0, 2, 3, 1, 4)
            return F.pad(logits, (0, self.max_bits_per_symbol - order))

        chunks: list[Tensor] = []
        for order, indices in active_groups:
            sub_logits = self.bit_heads[str(order)](
                state.index_select(0, indices)
            ).permute(0, 2, 3, 1, 4)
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
        """执行端到端三轴 BiLSTM 联合信道估计、MIMO 均衡与软比特预测。

        Args:
            rx_grid: 接收频域资源网格，形状 ``[B, S, K, 2, 2]``（末维为 I/Q）。
            dmrs_grid: 已知每层发送 DM-RS，形状 ``[B, S, K, 2, 2]``。
            dmrs_mask: 每层 DM-RS 掩码，形状 ``[B, S, K, 2]``。
            noise_var: 每样本复噪声方差 ``E[|n|^2]``，形状 ``[B]``。
            data_mask: 每层有效数据 RE 掩码，形状 ``[B, S, K, 2]``。
            qm: 每样本调制阶数，形状 ``[B]``。
            code_rate: 每样本目标码率，形状 ``[B]``。
            num_rbs: 每样本真实分配 RB 数，形状 ``[B]``（有效子载波为 ``12 * num_rbs``）。
            num_iterations: 可选截断迭代深度（``1..max_iterations``）；为 ``None`` 时
                执行全部三轴 BiLSTM 块。推理期传入较小值可跳过后续块并直接读出。
            return_all_iterations: 是否在每轮三轴块后均接入共享读出层并返回
                ``iteration_outputs`` 列表。为 ``None`` 时在训练模式且开启
                ``deep_supervision`` 时自动启用，评估/推理模式下关闭以节省读出开销。

        Returns:
            包含以下输出键的字典（顶层 4 项始终对应最后执行轮次的结果）：
            - ``equalized_symbols``: 均衡复数符号 ``[B, S, K, 2, 2]``；
            - ``bit_logits``: 软比特 logits ``[B, S, K, 2, Qmax]``（正值表示 bit 1）；
            - ``log_symbol_var``: 符号对数不确定度 ``[B, S, K, 2]``；
            - ``refined_channel``: 恢复 RMS 尺度后的有效信道估计 ``[B, S, K, 2, 2, 2]``；
            - ``iteration_outputs``（仅在收集全轮读出时提供）: 长度为执行轮数的列表，
              第 ``t-1`` 项为第 ``t`` 轮三轴块后经共享读出层得到的四项输出字典。

        Raises:
            ValueError: 输入维度、掩码重叠、子载波非 12 倍数、RB 越界、调制非法或
                ``num_iterations`` 越界时抛出。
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

        batch, symbols, subcarriers, _, _ = rx_grid.shape
        if subcarriers % SUBCARRIERS_PER_RB != 0:
            raise ValueError(
                f"Subcarrier dimension K={subcarriers} must be a multiple of {SUBCARRIERS_PER_RB}."
            )
        if qm.ndim != 1 or qm.shape[0] != batch:
            raise ValueError("qm must have shape [B].")
        max_rbs = subcarriers // SUBCARRIERS_PER_RB
        num_rbs_long = num_rbs.to(dtype=torch.long)

        data_bool = data_mask.bool()
        dmrs_bool = dmrs_mask.bool()
        # 评估/推理阶段始终校验掩码合法性；训练阶段可通过 validate_masks=False 省去全网格 GPU 同步。
        if self.validate_masks or not self.training:
            if torch.any(data_bool & dmrs_bool):
                raise ValueError("data_mask and dmrs_mask must not overlap.")
            if not bool(dmrs_bool.any(dim=(1, 2)).all()):
                raise ValueError("Every sample and spatial layer must contain DM-RS pilots.")

        # 构造严格的有效 RB、子载波与符号掩码，彻底隔离批次补零区域。
        valid_rb_mask = (
            torch.arange(max_rbs, device=rx_grid.device)[None, :] < num_rbs_long[:, None]
        )
        valid_sc_mask = valid_rb_mask.repeat_interleave(SUBCARRIERS_PER_RB, dim=1)
        occupied = (data_bool.any(dim=-1) | dmrs_bool.any(dim=-1)) & valid_sc_mask[:, None, :]
        valid_sym_mask = occupied.any(dim=2)
        active_grid_mask = valid_sym_mask[:, :, None] & valid_sc_mask[:, None, :]

        # 将 qm、num_rbs 与有效符号长度合并为单次 [3, B] GPU->CPU 传输，减少流水线同步停顿。
        meta_cpu = (
            torch.stack(
                (
                    qm.to(dtype=torch.long),
                    num_rbs_long,
                    valid_sym_mask.sum(dim=1).clamp_min(1).to(dtype=torch.long),
                ),
                dim=0,
            )
            .detach()
            .to(device="cpu", dtype=torch.int64)
        )
        qm_values = meta_cpu[0].tolist()
        rb_lengths_all = meta_cpu[1]
        sym_lengths_all = meta_cpu[2]

        min_rbs = int(rb_lengths_all.min().item())
        max_seen_rbs = int(rb_lengths_all.max().item())
        if min_rbs <= 0 or max_seen_rbs > max_rbs:
            raise ValueError(
                f"num_rbs must be within [1, {max_rbs}], got range [{min_rbs}, {max_seen_rbs}]."
            )
        active_groups, inv_indices = self._build_qm_routing_from_values(
            qm_values, rx_grid.device
        )

        # 同 RB/同符号批次传入 None 以启用无 pack 连续 cuDNN BiLSTM 快路径。
        rb_lengths_cpu = rb_lengths_all if min_rbs < max_rbs else None
        valid_sym_lengths = (
            sym_lengths_all if int(sym_lengths_all.min().item()) < symbols else None
        )

        # 在 float32 精度下完成 RMS 归一化与复数共轭匹配，避免 AMP 半精度下复数运算不兼容。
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
        # 统一采用通道末维布局 [B, L, S, K, C]，契合 LayerNorm、Linear 与 BiLSTM。
        rx_features = (
            normalized_rx.to(compute_dtype)
            .reshape(batch, symbols, subcarriers, 2 * self.num_rx_antennas)[:, None]
            .expand(-1, self.num_layers, -1, -1, -1)
        )
        dmrs_features = dmrs_grid.to(compute_dtype).permute(0, 3, 1, 2, 4)
        dmrs_mask_features = (
            (dmrs_bool & active_grid_mask[..., None])
            .permute(0, 3, 1, 2)[..., None]
            .to(compute_dtype)
        )
        matched_features = (
            _as_real(matched)
            .to(compute_dtype)
            .permute(0, 4, 1, 2, 3, 5)
            .reshape(batch, self.num_layers, symbols, subcarriers, 2 * self.num_rx_antennas)
        )

        time_distance, frequency_distance = _fixed_scale_pilot_distance(
            dmrs_bool, active_grid_mask
        )
        position_features = (
            torch.stack((time_distance, frequency_distance), dim=-1)
            .to(compute_dtype)
            .permute(0, 3, 1, 2, 4)
        )
        intra_rb_pos = _intra_rb_position_encoding(
            subcarriers, rx_grid.device, compute_dtype
        ).expand(batch, self.num_layers, symbols, -1, -1)
        data_features = (
            (data_bool & active_grid_mask[..., None])
            .permute(0, 3, 1, 2)[..., None]
            .to(compute_dtype)
        )
        log_n0 = normalized_n0.clamp_min(1e-8).log().clamp(-20.0, 10.0).to(compute_dtype)
        log_n0 = log_n0[:, None, None, None, None].expand(
            -1, self.num_layers, symbols, subcarriers, -1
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
        conditions = self.condition(cond_inputs)[:, None, None, None, :].expand(
            -1, self.num_layers, symbols, subcarriers, -1
        )

        active_mask_5d = active_grid_mask[:, None, :, :, None].to(compute_dtype)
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
                dim=-1,
            )
            * active_mask_5d
        )

        # 1) 稀疏导频双向传播：沿频域 RB 与时间轴将稀疏 DM-RS 传播至全网格。
        if self.gradient_checkpointing and self.training and raw_evidence.requires_grad:
            pilot_features = grad_checkpoint(
                self.pilot_encoder,
                raw_evidence,
                active_mask_5d,
                valid_sym_lengths,
                rb_lengths_cpu,
                valid_rb_mask,
                use_reentrant=False,
            )
        else:
            pilot_features = self.pilot_encoder(
                raw_evidence,
                active_mask_5d,
                valid_sym_lengths,
                rb_lengths_cpu,
                valid_rb_mask,
            )

        # 2) 证据拼接：将原始物理证据与稀疏导频传播特征沿通道维拼接为固定增强证据。
        evidence = torch.cat((raw_evidence, pilot_features), dim=-1) * active_mask_5d

        # 3) 状态初始化：按样本调制阶数 qm 稀疏路由对应的 StateInitializer 生成 State0。
        state = self._route_state_inits(
            evidence, active_mask_5d, active_groups, inv_indices
        )

        valid_data_mask = data_bool & active_grid_mask[..., None]
        # 仅执行前 steps 个三轴块；深监督开启时每轮后接入共享读出层，推理截断时仅在末轮读出一次。
        iteration_outputs: list[dict[str, Tensor]] | None = [] if collect_all else None
        for block in self.blocks[:steps]:
            if self.gradient_checkpointing and self.training and state.requires_grad:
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
            if iteration_outputs is not None:
                iteration_outputs.append(
                    self._readout(
                        state,
                        active_groups,
                        inv_indices,
                        valid_data_mask,
                        active_grid_mask,
                        rms,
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
            valid_data_mask,
            active_grid_mask,
            rms,
        )
