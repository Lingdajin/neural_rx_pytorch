#!/usr/bin/env python3
"""在已保存的验证集或测试集划分上评估神经接收机检查点并绘制星座图。

按全局及 ``(mcs_index, qm, num_rbs, snr_db)`` 场景分组统计损失、编码比特 BER
（含 95% 零误码置信上界）和神经/传统均衡 EVM，输出 ``metrics_by_scenario.csv``
与 ``summary.json`` 到目标输出目录；同时按调制方式（``qm``）在配置的目标 SNR
（默认固定 ``20 dB``，可在文件顶部 ``CONSTELLATION_SNR_BY_QM`` 中按调制单独配置，
亦可通过 ``--constellation-snr`` 临时覆盖）下采集有效数据 RE 符号并绘制参考/神经/
传统均衡对比星座图与多调制总览图。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

# 强制使用无界面 Agg 后端，确保在服务器或无显示环境中稳定保存 PNG 星座图。
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
from torch.utils.data import DataLoader

from neural_rx_pytorch.checkpoint import apply_model_checkpoint, load_checkpoint_file
from neural_rx_pytorch.config import resolve_runtime_config
from neural_rx_pytorch.data import MatlabH5Dataset, ResourceGridBatchSampler, padded_collate
from neural_rx_pytorch.engine import MODEL_INPUTS, move_to_device
from neural_rx_pytorch.losses import ReceiverLoss
from neural_rx_pytorch.metrics import ReceiverMetricAccumulator, masked_evm_sums
from neural_rx_pytorch.model import lmmse_equalize
from neural_rx_pytorch.receivers import (
    MODEL_CLI_CHOICES,
    build_receiver,
    get_model_architecture,
)
from neural_rx_pytorch.splits import load_splits


ROOT = Path(__file__).resolve().parent

# =============================================================================
# 星座图可视化默认配置（可直接修改下方参数以调整各调制方式绘制星座图所用的 SNR）
# =============================================================================
# 调制阶数 Qm 到调制名称的映射，用于输出文件名与图标题。
MODULATION_NAMES: dict[int, str] = {
    2: "QPSK",
    4: "16QAM",
    6: "64QAM",
    8: "256QAM",
    10: "1024QAM",
}

# 按调制阶数 Qm 配置绘制星座图时筛选的目标 SNR（单位：dB），默认全部固定为 20 dB。
CONSTELLATION_SNR_BY_QM: dict[int, float] = {
    2: 20.0,   # QPSK 目标 SNR (dB)
    4: 20.0,   # 16QAM 目标 SNR (dB)
    6: 20.0,   # 64QAM 目标 SNR (dB)
    8: 20.0,   # 256QAM 目标 SNR (dB)
    10: 20.0,  # 1024QAM 目标 SNR (dB)
}
# 当数据集中出现未在 CONSTELLATION_SNR_BY_QM 中列出的 Qm 时使用的回退目标 SNR（dB）。
DEFAULT_CONSTELLATION_SNR_DB: float = 20.0
# 判断样本 snr_db 是否命中目标 SNR 的绝对浮点容差（dB）。
CONSTELLATION_SNR_TOLERANCE_DB: float = 1e-3
# 每种调制方式星座图最多保留并绘制的数据符号点数上限（蓄水池无偏采样）。
CONSTELLATION_MAX_POINTS: int = 16000
# 蓄水池采样基础随机种子，确保不同评估运行之间抽样结果可复现。
CONSTELLATION_SAMPLE_SEED: int = 42
# 星座图保存分辨率（DPI）。
CONSTELLATION_DPI: int = 200
# 优先尝试的中文字体列表，避免 Windows/Linux 环境下图标题出现方块乱码。
_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "KaiTi",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
)
# 按调制阶数自适应调整散点尺寸、透明度与叠加参考理想点样式，避免高阶 QAM 互相糊成一片。
_CONSTELLATION_STYLE_BY_QM: dict[int, dict[str, float]] = {
    2: {"scatter_size": 3.0, "scatter_alpha": 0.38, "ref_size": 34.0, "ref_lw": 1.1},
    4: {"scatter_size": 2.4, "scatter_alpha": 0.40, "ref_size": 28.0, "ref_lw": 1.0},
    6: {"scatter_size": 1.8, "scatter_alpha": 0.44, "ref_size": 18.0, "ref_lw": 0.8},
    8: {"scatter_size": 1.1, "scatter_alpha": 0.48, "ref_size": 8.0, "ref_lw": 0.55},
    10: {"scatter_size": 0.75, "scatter_alpha": 0.52, "ref_size": 2.4, "ref_lw": 0.0},
}


def get_modulation_name(qm: int) -> str:
    """返回调制阶数 ``qm`` 对应的调制名称。

    Args:
        qm: 每符号比特数（如 ``2``、``4``、``6``、``8``、``10``）。

    Returns:
        标准调制名称（如 ``"QPSK"``、``"64QAM"``）；未收录时回退为 ``"Qm{qm}"``。
    """
    return MODULATION_NAMES.get(int(qm), f"Qm{int(qm)}")


def format_snr_value(snr_db: float) -> str:
    """将 SNR 浮点值格式化为简洁无冗余尾零的字符串，用于文件名与标题。

    Args:
        snr_db: 信噪比数值（单位：dB）。

    Returns:
        紧凑格式字符串（例如 ``20.0 -> "20"``、``17.5 -> "17.5"``）。
    """
    rounded = round(float(snr_db), 6)
    if rounded == 0.0:
        # 避免浮点负零 "-0" 出现在文件名或图标题中。
        rounded = 0.0
    if float(rounded).is_integer():
        return str(int(rounded))
    return f"{rounded:g}"


def _parse_modulation_key(token: str) -> int:
    """将命令行调制键（Qm 整数或调制名称）解析为整数 ``qm``。

    Args:
        token: 调制标识字符串，例如 ``"2"``、``"qm6"``、``"QPSK"``、``"16-QAM"``。

    Returns:
        解析后的正整数调制阶数 ``qm``。

    Raises:
        ValueError: 当字符串无法解析为合法调制阶数或已知调制名称时抛出。
    """
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("Modulation key in --constellation-snr cannot be empty.")

    normalized = cleaned.upper().replace("-", "").replace("_", "")
    alias_to_qm = {name.upper(): qm for qm, name in MODULATION_NAMES.items()}
    if normalized in alias_to_qm:
        return alias_to_qm[normalized]

    numeric_part = normalized[2:] if normalized.startswith("QM") else normalized
    if numeric_part.isdigit():
        qm = int(numeric_part)
        if qm > 0:
            return qm
    raise ValueError(
        f"Unsupported modulation key {token!r} in --constellation-snr; "
        f"expected Qm integer or one of {tuple(MODULATION_NAMES.values())}."
    )


def parse_constellation_snr_overrides(
    specs: list[str] | None,
    base_snr_by_qm: dict[int, float] | None = None,
    base_default_snr: float | None = None,
) -> tuple[dict[int, float], float]:
    """合并脚本内默认配置与命令行 ``--constellation-snr`` 覆盖项。

    支持两种形式混用：
    1. 单个数值（如 ``25``）：同时更新所有已配置调制阶数与默认回退 SNR；
    2. 键值对（如 ``QPSK=15``、``64QAM=25``、``10=30``）：单独覆盖指定调制的 SNR。

    Args:
        specs: 命令行传入的覆盖参数列表；为 ``None`` 时保持脚本默认配置不变。
        base_snr_by_qm: 基础调制到 SNR 映射；默认读取模块常量
            ``CONSTELLATION_SNR_BY_QM``。
        base_default_snr: 基础默认回退 SNR；默认读取模块常量
            ``DEFAULT_CONSTELLATION_SNR_DB``。

    Returns:
        二元组 ``(snr_by_qm, default_snr_db)``，分别为合并后的各调制目标 SNR 字典与
        未显式列出调制阶数的回退 SNR。

    Raises:
        ValueError: 当覆盖项格式非法、调制键无效或 SNR 非有限浮点数时抛出。
    """
    source_map = CONSTELLATION_SNR_BY_QM if base_snr_by_qm is None else base_snr_by_qm
    snr_by_qm: dict[int, float] = {}
    for qm, snr in source_map.items():
        snr_float = float(snr)
        if not math.isfinite(snr_float):
            raise ValueError(
                f"Configured SNR for Qm={qm} must be finite, got {snr!r}."
            )
        snr_by_qm[int(qm)] = snr_float
    default_snr = float(
        DEFAULT_CONSTELLATION_SNR_DB if base_default_snr is None else base_default_snr
    )
    if not math.isfinite(default_snr):
        raise ValueError(
            f"Default constellation SNR must be finite, got {default_snr!r}."
        )
    if not specs:
        return snr_by_qm, default_snr

    for raw_item in specs:
        item = raw_item.strip()
        if not item:
            raise ValueError("Empty entry in --constellation-snr.")
        if "=" in item:
            key_text, value_text = item.split("=", 1)
            qm = _parse_modulation_key(key_text)
            try:
                snr_value = float(value_text.strip())
            except ValueError as exc:
                raise ValueError(
                    f"Invalid SNR value {value_text!r} in --constellation-snr entry {item!r}."
                ) from exc
            if not math.isfinite(snr_value):
                raise ValueError(
                    f"SNR value must be finite in --constellation-snr entry {item!r}."
                )
            snr_by_qm[qm] = snr_value
        else:
            try:
                global_snr = float(item)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid --constellation-snr entry {item!r}; use a float (e.g. 20) "
                    "or MOD=SNR (e.g. 64QAM=25 or 6=25)."
                ) from exc
            if not math.isfinite(global_snr):
                raise ValueError(f"Global SNR must be finite, got {item!r}.")
            default_snr = global_snr
            for qm in list(snr_by_qm):
                snr_by_qm[qm] = global_snr

    return snr_by_qm, default_snr


def resolve_constellation_snr(
    qm: int,
    snr_by_qm: dict[int, float],
    default_snr_db: float,
) -> float:
    """查询调制阶数 ``qm`` 对应的星座图目标 SNR（dB）。

    Args:
        qm: 调制阶数。
        snr_by_qm: 按 ``qm`` 映射的目标 SNR 配置字典。
        default_snr_db: 当 ``qm`` 未在映射中出现时使用的回退 SNR（dB）。

    Returns:
        该调制方式对应的目标 SNR（单位：dB）。
    """
    return float(snr_by_qm.get(int(qm), default_snr_db))


def _detect_cjk_font() -> str | None:
    """检测当前系统可用中文字体名称，不可用时返回 ``None``。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in _CJK_FONT_CANDIDATES:
        if candidate in available:
            return candidate
    return None


def _to_complex_1d(tensor: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """按数据 RE 掩码提取末维为 ``[real, imag]`` 的复数符号一维数组。

    Args:
        tensor: 单样本符号张量，形状为 ``[1, S, K, L, 2]``。
        mask: 单样本有效数据 RE 布尔掩码，形状为 ``[1, S, K, L]``。

    Returns:
        形状为 ``[M]``、类型为 ``np.complex64`` 的一维复数数组。
    """
    selected = tensor[mask].detach().float().cpu().numpy()
    return (selected[:, 0] + 1j * selected[:, 1]).astype(np.complex64, copy=False)


class ConstellationReservoir:
    """面向单个调制方式的有界蓄水池采样器与全量 EVM 统计器。

    在单次评估遍历中同时完成两项工作：
    1. 以 ``float64`` 累计全部匹配样本（所有 RB、发送层与有效数据 RE）的精确 EVM
       分子与分母，确保图表标注 EVM 与全量统计口径严格一致；
    2. 采用向量化 Algorithm R 蓄水池采样，在 ``O(max_points)`` 恒定内存下对全部
       有效数据符号保持严格均匀无偏抽样，避免大测试集下保存数千万散点导致内存膨胀。
    """

    def __init__(
        self,
        qm: int,
        target_snr_db: float,
        max_points: int = CONSTELLATION_MAX_POINTS,
        seed: int = CONSTELLATION_SAMPLE_SEED,
    ) -> None:
        """初始化指定调制方式与目标 SNR 的星座图采样累计器。

        Args:
            qm: 调制阶数（每符号比特数）。
            target_snr_db: 筛选样本所对应的目标 SNR（dB）。
            max_points: 蓄水池保留的最大绘图符号点数，须为正整数。
            seed: 随机抽样种子。

        Raises:
            ValueError: 当 ``max_points < 1`` 时抛出。
        """
        if max_points < 1:
            raise ValueError(f"max_points must be >= 1, got {max_points}.")
        self.qm = int(qm)
        self.target_snr_db = float(target_snr_db)
        self.max_points = int(max_points)
        # 为每个调制阶数派生独立种子，保证各调制抽样互不干扰且可复现。
        self._rng = np.random.default_rng(int(seed) + self.qm)
        self._ref = np.empty(self.max_points, dtype=np.complex64)
        self._neu = np.empty(self.max_points, dtype=np.complex64)
        self._trad: np.ndarray | None = None
        self._has_traditional: bool | None = None
        self.filled = 0
        self.seen = 0
        self.samples = 0
        self.rb_allocations: set[int] = set()
        self.mcs_indices: set[int] = set()
        self.neural_error_power = 0.0
        self.neural_reference_power = 0.0
        self.traditional_error_power = 0.0
        self.traditional_reference_power = 0.0

    def update(
        self,
        reference: torch.Tensor,
        neural: torch.Tensor,
        data_mask: torch.Tensor,
        traditional: torch.Tensor | None,
        *,
        num_rbs: int,
        mcs_index: int,
    ) -> None:
        """向累计器追加单个命中目标 SNR 的评估样本。

        Args:
            reference: 参考发送符号张量，形状 ``[1, S, K, L, 2]``。
            neural: 神经接收机均衡符号张量，形状 ``[1, S, K, L, 2]``。
            data_mask: 数据 RE 有效掩码，形状 ``[1, S, K, L]``。
            traditional: 可选传统均衡器输出张量，形状 ``[1, S, K, L, 2]`` 或 ``None``。
            num_rbs: 当前样本的 RB 分配数。
            mcs_index: 当前样本的 MCS 索引。
        """
        bool_mask = data_mask.bool()
        if not bool(bool_mask.any()):
            return

        # 精确累计全量有效 RE 的误差与参考功率，保证图上 EVM 不受抽样波动影响。
        neu_err, neu_ref = masked_evm_sums(neural, reference, bool_mask)
        self.neural_error_power += float(neu_err)
        self.neural_reference_power += float(neu_ref)

        if self._has_traditional is None:
            self._has_traditional = traditional is not None
            if self._has_traditional:
                self._trad = np.empty(self.max_points, dtype=np.complex64)
        elif traditional is None and self._has_traditional:
            # 若同一调制下仅部分样本缺少传统基线，则禁用传统面板以避免半截错位数据。
            self._has_traditional = False
            self._trad = None

        if self._has_traditional and traditional is not None:
            trad_err, trad_ref = masked_evm_sums(traditional, reference, bool_mask)
            self.traditional_error_power += float(trad_err)
            self.traditional_reference_power += float(trad_ref)

        ref_points = _to_complex_1d(reference, bool_mask)
        neu_points = _to_complex_1d(neural, bool_mask)
        trad_points = (
            _to_complex_1d(traditional, bool_mask)
            if self._has_traditional and traditional is not None
            else None
        )
        point_count = int(ref_points.shape[0])
        if point_count == 0:
            return

        self.samples += 1
        self.rb_allocations.add(int(num_rbs))
        self.mcs_indices.add(int(mcs_index))

        offset = 0
        if self.filled < self.max_points:
            take = min(point_count, self.max_points - self.filled)
            end = self.filled + take
            self._ref[self.filled : end] = ref_points[:take]
            self._neu[self.filled : end] = neu_points[:take]
            if self._trad is not None and trad_points is not None:
                self._trad[self.filled : end] = trad_points[:take]
            self.filled = end
            self.seen += take
            offset = take

        remaining = point_count - offset
        if remaining > 0:
            # 向量化生成 Algorithm R 的槽位索引，再按到达顺序写回命中槽位，
            # 与逐元素蓄水池采样分布完全等价且大幅降低高 RB 样本的 Python 循环开销。
            highs = np.arange(self.seen + 1, self.seen + remaining + 1, dtype=np.int64)
            slots = self._rng.integers(0, highs)
            hits = np.flatnonzero(slots < self.max_points)
            if hits.size > 0:
                hit_slots = slots[hits].tolist()
                hit_sources = (hits + offset).tolist()
                for dst_slot, src_idx in zip(hit_slots, hit_sources):
                    self._ref[dst_slot] = ref_points[src_idx]
                    self._neu[dst_slot] = neu_points[src_idx]
                    if self._trad is not None and trad_points is not None:
                        self._trad[dst_slot] = trad_points[src_idx]
            self.seen += remaining

    @property
    def has_traditional(self) -> bool:
        """是否已为全部匹配样本收集到有效的传统均衡器对比符号。"""
        return bool(self._has_traditional and self._trad is not None)

    @property
    def neural_evm(self) -> float | None:
        """返回全量匹配样本的神经接收机 RMS EVM（比值，非百分比）。"""
        if self.neural_reference_power <= 0.0:
            return None
        return (self.neural_error_power / max(1e-12, self.neural_reference_power)) ** 0.5

    @property
    def traditional_evm(self) -> float | None:
        """返回全量匹配样本的传统均衡器 RMS EVM（比值，非百分比）。"""
        if not self.has_traditional or self.traditional_reference_power <= 0.0:
            return None
        return (
            self.traditional_error_power / max(1e-12, self.traditional_reference_power)
        ) ** 0.5

    def get_points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """导出当前蓄水池中已采样的参考、神经与可选传统复数星座点数组。

        Returns:
            三元组 ``(reference, neural, traditional)``，各数组长度为 ``self.filled``；
            无传统基线时第三项为 ``None``。
        """
        ref = self._ref[: self.filled]
        neu = self._neu[: self.filled]
        trad = self._trad[: self.filled] if self.has_traditional and self._trad is not None else None
        return ref, neu, trad


def _compute_constellation_bound(
    reference: np.ndarray,
    neural: np.ndarray,
    traditional: np.ndarray | None,
) -> float:
    """根据参考星座幅度与均衡散点分布计算自适应对称坐标轴范围。

    对均衡输出采用 99.5% 分位数而非最大值，避免个别极端噪声离群点过度压缩
    核心星座云区域；同时保证所有面板共享相同的方形边界。

    Args:
        reference: 参考发送复符号数组。
        neural: 神经接收机均衡复符号数组。
        traditional: 可选传统均衡器复符号数组。

    Returns:
        正浮点半轴边界 ``bound``，对应坐标轴范围 ``[-bound, bound]``。
    """
    ref_coords = np.concatenate((np.abs(reference.real), np.abs(reference.imag)))
    ref_max = float(np.max(ref_coords)) if ref_coords.size > 0 else 1.0

    eq_parts = [np.abs(neural.real), np.abs(neural.imag)]
    if traditional is not None and traditional.size > 0:
        eq_parts.extend((np.abs(traditional.real), np.abs(traditional.imag)))
    eq_coords = np.concatenate(eq_parts)
    eq_coords = eq_coords[np.isfinite(eq_coords)]
    eq_p995 = float(np.percentile(eq_coords, 99.5)) if eq_coords.size > 0 else ref_max

    raw_bound = max(
        1.35,
        ref_max * 1.28,
        min(eq_p995 * 1.08, max(ref_max * 2.1, 2.4)),
    )
    # 向上取整至 0.05 倍数，使刻度与坐标边框更工整。
    return math.ceil(raw_bound * 20.0) / 20.0


def _unique_reference_points(reference: np.ndarray) -> np.ndarray:
    """提取去重后的参考发送星座点坐标，用于在均衡面板中叠加理想点中心标记。"""
    if reference.size == 0:
        return reference
    rounded = np.round(reference.real, 4) + 1j * np.round(reference.imag, 4)
    return np.unique(rounded)


def _constellation_style(qm: int) -> dict[str, float]:
    """返回指定调制阶数的散点与参考标记视觉样式参数。"""
    if qm in _CONSTELLATION_STYLE_BY_QM:
        return _CONSTELLATION_STYLE_BY_QM[qm]
    if qm <= 4:
        return _CONSTELLATION_STYLE_BY_QM[4]
    if qm <= 6:
        return _CONSTELLATION_STYLE_BY_QM[6]
    if qm <= 8:
        return _CONSTELLATION_STYLE_BY_QM[8]
    return _CONSTELLATION_STYLE_BY_QM[10]


def _draw_constellation_panel(
    ax: plt.Axes,
    points: np.ndarray,
    *,
    title: str,
    bound: float,
    qm: int,
    is_reference: bool = False,
    ideal_overlay: np.ndarray | None = None,
) -> None:
    """在单个坐标系中绘制正方形 I/Q 星座散点面板。

    Args:
        ax: 目标 Matplotlib 坐标轴。
        points: 待绘制的一维复数星座符号数组。
        title: 子图标题文本。
        bound: 对称坐标半轴范围（``[-bound, bound]``）。
        qm: 调制阶数，用于自适应选择散点尺寸与参考点样式。
        is_reference: 为 ``True`` 时按参考发送符号高清晰度样式绘制。
        ideal_overlay: 可选去重参考星座点数组；提供时叠加在均衡点云之上作为参考。
    """
    style = _constellation_style(qm)
    if is_reference:
        unique_pts = _unique_reference_points(points)
        # 若参考点恰好对应离散理想星座网格，使用去重点可呈现无锯齿的干净参考网格。
        draw_pts = unique_pts if unique_pts.size <= max(1024, 1 << min(qm, 12)) else points
        ref_panel_size = max(style["ref_size"] * 0.75, 4.0) if qm < 10 else 2.2
        ax.scatter(
            draw_pts.real,
            draw_pts.imag,
            s=ref_panel_size,
            alpha=0.92,
            c="#1d4ed8",
            linewidths=0,
            zorder=3,
        )
    else:
        ax.scatter(
            points.real,
            points.imag,
            s=style["scatter_size"],
            alpha=style["scatter_alpha"],
            c="#1f77b4",
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        if ideal_overlay is not None and ideal_overlay.size > 0 and qm <= 8:
            ax.scatter(
                ideal_overlay.real,
                ideal_overlay.imag,
                s=style["ref_size"],
                marker="+",
                c="#d62728",
                linewidths=style["ref_lw"],
                alpha=0.80,
                zorder=4,
            )

    ax.set_xlim(-bound, bound)
    ax.set_ylim(-bound, bound)
    ax.set_box_aspect(1)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=8, pad=2)
    ax.set(xlabel="I", ylabel="Q", title=title)
    ax.grid(alpha=0.28, linestyle="--", linewidth=0.6, zorder=0)
    ax.axhline(0.0, color="#666666", lw=0.6, alpha=0.75, zorder=1)
    ax.axvline(0.0, color="#666666", lw=0.6, alpha=0.75, zorder=1)


def _format_rb_summary(rb_allocations: set[int]) -> str:
    """格式化 RB 分配集合摘要字符串。"""
    ordered = sorted(rb_allocations)
    if len(ordered) == 1:
        return str(ordered[0])
    return "[" + ", ".join(str(rb) for rb in ordered) + "]"


def _plotting_rc_params(cjk_font: str | None) -> dict[str, Any]:
    """构造星座图绘制使用的局部 Matplotlib 样式参数，避免污染全局状态。"""
    params: dict[str, Any] = {
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.unicode_minus": False,
        "figure.dpi": 150,
    }
    if cjk_font is not None:
        params["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
    return params


def save_modulation_constellation_figure(
    reservoir: ConstellationReservoir,
    output_path: Path,
    *,
    split_name: str,
    architecture: str,
    used_iterations: int,
    max_iterations: int,
    cjk_font: str | None,
) -> None:
    """为单个调制方式生成参考/神经/传统均衡对比星座图并保存为 PNG。

    Args:
        reservoir: 已完成采样的单调制星座数据累计器。
        output_path: 目标 PNG 文件保存路径。
        split_name: 评估划分名称（``"validation"`` 或 ``"test"``）。
        architecture: 评估模型架构标识。
        used_iterations: 实际执行的迭代深度。
        max_iterations: 模型最大迭代深度。
        cjk_font: 检测到的可用中文字体名；为 ``None`` 时自动切换纯英文标签。
    """
    ref, neu, trad = reservoir.get_points()
    bound = _compute_constellation_bound(ref, neu, trad)
    ideal_overlay = _unique_reference_points(ref)
    mod_name = get_modulation_name(reservoir.qm)
    snr_text = format_snr_value(reservoir.target_snr_db)
    use_zh = cjk_font is not None

    neural_evm_text = (
        f"{reservoir.neural_evm * 100.0:.2f}%"
        if reservoir.neural_evm is not None
        else "N/A"
    )
    trad_evm_text = (
        f"{reservoir.traditional_evm * 100.0:.2f}%"
        if reservoir.traditional_evm is not None
        else "N/A"
    )

    panel_specs: list[tuple[np.ndarray, str, bool]] = [
        (ref, "参考发送符号" if use_zh else "Reference Tx", True),
        (
            neu,
            (
                f"神经接收机输出\n(EVM {neural_evm_text})"
                if use_zh
                else f"Neural Receiver\n(EVM {neural_evm_text})"
            ),
            False,
        ),
    ]
    if trad is not None:
        panel_specs.append(
            (
                trad,
                (
                    f"传统均衡器输出\n(EVM {trad_evm_text})"
                    if use_zh
                    else f"Traditional Equalizer\n(EVM {trad_evm_text})"
                ),
                False,
            )
        )

    ncols = len(panel_specs)
    figsize = (4.4 * ncols, 5.35)
    show_overlay = reservoir.qm <= 8 and ideal_overlay.size > 0
    with plt.rc_context(_plotting_rc_params(cjk_font)):
        fig, axes = plt.subplots(1, ncols, figsize=figsize)
        axes_list = list(np.atleast_1d(axes))
        for ax, (points, panel_title, is_ref) in zip(axes_list, panel_specs):
            _draw_constellation_panel(
                ax,
                points,
                title=panel_title,
                bound=bound,
                qm=reservoir.qm,
                is_reference=is_ref,
                ideal_overlay=None if (is_ref or not show_overlay) else ideal_overlay,
            )

        rb_summary = _format_rb_summary(reservoir.rb_allocations)
        if use_zh:
            suptitle = f"{mod_name} (Qm={reservoir.qm}) 星座图对比 | SNR = {snr_text} dB"
            overlay_note = "（红标为参考理想星座点）" if show_overlay else ""
            footnote = (
                f"划分: {split_name} | 模型: {architecture} (iter {used_iterations}/{max_iterations}) | "
                f"样本: {reservoir.samples} | RB: {rb_summary} | "
                f"绘点: {reservoir.filled:,}/{reservoir.seen:,}{overlay_note}"
            )
        else:
            suptitle = f"{mod_name} (Qm={reservoir.qm}) Constellation | SNR = {snr_text} dB"
            overlay_note = " (red +: reference)" if show_overlay else ""
            footnote = (
                f"split={split_name} | model={architecture} (iter {used_iterations}/{max_iterations}) | "
                f"samples={reservoir.samples} | RBs={rb_summary} | "
                f"points={reservoir.filled:,}/{reservoir.seen:,}{overlay_note}"
            )
        # 为顶部总标题和底部元信息注脚显式预留留白区，防止与双行子图标题重叠。
        fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.90))
        fig.suptitle(suptitle, fontsize=12.0, y=0.965)
        fig.text(
            0.5,
            0.018,
            footnote,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#4b5563",
        )
        fig.savefig(output_path, dpi=CONSTELLATION_DPI)
        plt.close(fig)


def save_constellation_overview_figure(
    reservoirs: list[ConstellationReservoir],
    output_path: Path,
    *,
    split_name: str,
    architecture: str,
    used_iterations: int,
    max_iterations: int,
    cjk_font: str | None,
) -> None:
    """将多个调制方式的星座图汇总绘制为多行总览对比图。

    Args:
        reservoirs: 按 ``qm`` 升序排列的已采样星座累计器列表（至少 2 项）。
        output_path: 总览图 PNG 保存路径。
        split_name: 评估划分名称。
        architecture: 评估模型架构标识。
        used_iterations: 实际执行的迭代深度。
        max_iterations: 模型最大迭代深度。
        cjk_font: 可用中文字体名称或 ``None``。
    """
    use_zh = cjk_font is not None
    include_trad = all(item.has_traditional for item in reservoirs)
    nrows = len(reservoirs)
    ncols = 3 if include_trad else 2

    top_margin_in = 0.70
    fig_height = 3.95 * nrows + top_margin_in
    with plt.rc_context(_plotting_rc_params(cjk_font)):
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(4.2 * ncols, fig_height),
        )
        axes_grid = np.asarray(axes).reshape(nrows, ncols)
        for row_idx, reservoir in enumerate(reservoirs):
            ref, neu, trad = reservoir.get_points()
            bound = _compute_constellation_bound(ref, neu, trad if include_trad else None)
            ideal_overlay = _unique_reference_points(ref)
            mod_name = get_modulation_name(reservoir.qm)
            snr_text = format_snr_value(reservoir.target_snr_db)
            neu_evm = (
                f"{reservoir.neural_evm * 100.0:.2f}%"
                if reservoir.neural_evm is not None
                else "N/A"
            )
            trad_evm = (
                f"{reservoir.traditional_evm * 100.0:.2f}%"
                if reservoir.traditional_evm is not None
                else "N/A"
            )
            row_prefix = f"{mod_name} @ {snr_text} dB"

            _draw_constellation_panel(
                axes_grid[row_idx, 0],
                ref,
                title=f"{row_prefix}\n" + ("参考发送符号" if use_zh else "Reference Tx"),
                bound=bound,
                qm=reservoir.qm,
                is_reference=True,
            )
            _draw_constellation_panel(
                axes_grid[row_idx, 1],
                neu,
                title=(
                    f"{row_prefix}\n"
                    + (f"神经接收机 (EVM {neu_evm})" if use_zh else f"Neural Rx (EVM {neu_evm})")
                ),
                bound=bound,
                qm=reservoir.qm,
                is_reference=False,
                ideal_overlay=ideal_overlay,
            )
            if include_trad and trad is not None:
                _draw_constellation_panel(
                    axes_grid[row_idx, 2],
                    trad,
                    title=(
                        f"{row_prefix}\n"
                        + (
                            f"传统均衡器 (EVM {trad_evm})"
                            if use_zh
                            else f"Traditional Eq (EVM {trad_evm})"
                        )
                    ),
                    bound=bound,
                    qm=reservoir.qm,
                    is_reference=False,
                    ideal_overlay=ideal_overlay,
                )

        if use_zh:
            title = (
                f"各调制方式星座图总览 | 划分: {split_name} | "
                f"模型: {architecture} (iter {used_iterations}/{max_iterations})"
            )
        else:
            title = (
                f"Constellation Overview by Modulation | split={split_name} | "
                f"model={architecture} (iter {used_iterations}/{max_iterations})"
            )
        # 按物理高度折算顶部留白比例，确保任意调制行数下总标题均与首行子图标题分离。
        top_rect = 1.0 - (top_margin_in / fig_height)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect), h_pad=1.2)
        fig.suptitle(title, fontsize=12.5, y=1.0 - (0.28 / fig_height))
        fig.savefig(output_path, dpi=CONSTELLATION_DPI)
        plt.close(fig)


def generate_constellation_outputs(
    reservoirs: dict[int, ConstellationReservoir],
    observed_snrs_by_qm: dict[int, set[float]],
    snr_by_qm: dict[int, float],
    default_snr_db: float,
    output_dir: Path,
    *,
    enabled: bool,
    use_symbol_head: bool,
    has_snr_field: bool,
    max_points: int,
    split_name: str,
    architecture: str,
    used_iterations: int,
    max_iterations: int,
) -> dict[str, Any]:
    """根据评估阶段收集的星座样本保存各调制星座图并组装摘要信息。

    Args:
        reservoirs: 命中目标 SNR 的按 ``qm`` 分组采样累计器字典。
        observed_snrs_by_qm: 当前评估划分中各 ``qm`` 实际观测到的全部 SNR 集合。
        snr_by_qm: 本次评估生效的按调制阶数目标 SNR 映射。
        default_snr_db: 本次评估生效的回退默认目标 SNR（dB）。
        output_dir: 结果输出目录。
        enabled: 是否启用星座图绘制。
        use_symbol_head: 模型是否启用均衡符号输出头。
        has_snr_field: 数据集中是否提供 ``snr_db`` 字段。
        max_points: 每调制最大绘图点数上限。
        split_name: 评估划分名（``"validation"`` 或 ``"test"``）。
        architecture: 评估模型架构标识。
        used_iterations: 实际执行迭代深度。
        max_iterations: 模型最大迭代深度。

    Returns:
        可写入 ``summary.json`` 的星座图生成状态与文件元信息字典。
    """
    summary: dict[str, Any] = {
        "enabled": bool(enabled),
        "status": "disabled",
        "default_snr_db": float(default_snr_db),
        "snr_by_qm": {str(qm): float(snr) for qm, snr in sorted(snr_by_qm.items())},
        "max_points": int(max_points),
        "overview_file": None,
        "modulations": [],
        "skipped_modulations": [],
    }
    if not enabled:
        return summary
    if not use_symbol_head:
        summary["status"] = "skipped"
        summary["reason"] = "Model has use_symbol_head=False (no equalized_symbols output)."
        return summary
    if not has_snr_field:
        summary["status"] = "skipped"
        summary["reason"] = "Dataset does not contain snr_db metadata for SNR-filtered constellations."
        return summary

    cjk_font = _detect_cjk_font()
    rendered_reservoirs: list[ConstellationReservoir] = []

    for qm in sorted(observed_snrs_by_qm):
        target_snr = resolve_constellation_snr(qm, snr_by_qm, default_snr_db)
        mod_name = get_modulation_name(qm)
        reservoir = reservoirs.get(qm)
        if reservoir is None or reservoir.filled == 0:
            summary["skipped_modulations"].append(
                {
                    "qm": int(qm),
                    "modulation": mod_name,
                    "target_snr_db": target_snr,
                    "available_snr_db": sorted(observed_snrs_by_qm[qm]),
                    "reason": "no_matching_samples_at_target_snr",
                }
            )
            continue

        snr_tag = format_snr_value(target_snr)
        filename = f"constellation_qm{qm:02d}_{mod_name}_snr{snr_tag}dB.png"
        save_modulation_constellation_figure(
            reservoir,
            output_dir / filename,
            split_name=split_name,
            architecture=architecture,
            used_iterations=used_iterations,
            max_iterations=max_iterations,
            cjk_font=cjk_font,
        )
        rendered_reservoirs.append(reservoir)
        entry: dict[str, Any] = {
            "qm": int(qm),
            "modulation": mod_name,
            "target_snr_db": target_snr,
            "samples": int(reservoir.samples),
            "total_symbols": int(reservoir.seen),
            "plotted_points": int(reservoir.filled),
            "rb_allocations": sorted(reservoir.rb_allocations),
            "mcs_indices": sorted(reservoir.mcs_indices),
            "file": filename,
        }
        if reservoir.neural_evm is not None:
            entry["neural_evm"] = float(reservoir.neural_evm)
        if reservoir.traditional_evm is not None:
            entry["traditional_evm"] = float(reservoir.traditional_evm)
        summary["modulations"].append(entry)

    if len(rendered_reservoirs) >= 2:
        overview_name = "constellation_overview.png"
        save_constellation_overview_figure(
            rendered_reservoirs,
            output_dir / overview_name,
            split_name=split_name,
            architecture=architecture,
            used_iterations=used_iterations,
            max_iterations=max_iterations,
            cjk_font=cjk_font,
        )
        summary["overview_file"] = overview_name

    if rendered_reservoirs:
        summary["status"] = "ok"
    else:
        summary["status"] = "no_matching_samples"
        summary["reason"] = (
            "No samples matched the configured constellation target SNR; "
            "adjust CONSTELLATION_SNR_BY_QM in validate.py or pass --constellation-snr."
        )
    return summary


def parse_args() -> argparse.Namespace:
    """解析验证与测试评估命令行参数。

    Returns:
        包含数据路径、检查点、划分文件、配置、模型选择开关、目标划分名、输出目录、
        加载器参数及星座图配置覆盖项的命名空间。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config path; defaults to the config stored in --checkpoint "
        "or the preset config for --model",
    )
    parser.add_argument(
        "--model",
        "--architecture",
        dest="model",
        default=None,
        choices=MODEL_CLI_CHOICES,
        help="Model architecture switch/verification: bilstm/lstm (rb_axial_bilstm_v1) or "
        "cgnn/cnn (joint_dmrs_cgnn_v1)",
    )
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "validation"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=None,
        help="推理阶段截断迭代深度（1..max_iterations）；默认执行全部迭代轮次",
    )
    parser.add_argument(
        "--constellation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否在结果目录中输出按调制方式区分的固定 SNR 星座图（默认开启）",
    )
    parser.add_argument(
        "--constellation-snr",
        nargs="+",
        default=None,
        help="可选覆盖星座图目标 SNR（dB）：传单个数值覆盖全部调制（如 20），"
        "或传 MOD=SNR 覆盖指定调制（如 QPSK=15 64QAM=25 10=30）；"
        "省略时使用脚本顶部 CONSTELLATION_SNR_BY_QM（默认 20 dB）",
    )
    parser.add_argument(
        "--constellation-max-points",
        type=int,
        default=None,
        help=f"每种调制星座图最多绘制的数据符号点数上限（默认 {CONSTELLATION_MAX_POINTS}）",
    )
    return parser.parse_args()


def main() -> None:
    """加载模型与指定划分样本，生成全局/分场景评估表及按调制方式区分的星座图。

    Raises:
        RuntimeError: 请求使用 CUDA 但当前环境不可用时抛出。
        ValueError: 检查点架构/参数不匹配、``splits.npz`` 与数据集不一致或
            星座图参数配置非法时抛出。
    """
    args = parse_args()
    constellation_snr_by_qm, default_constellation_snr = parse_constellation_snr_overrides(
        args.constellation_snr
    )
    constellation_max_points = (
        CONSTELLATION_MAX_POINTS
        if args.constellation_max_points is None
        else int(args.constellation_max_points)
    )
    if constellation_max_points < 1:
        raise ValueError(
            f"--constellation-max-points must be >= 1, got {constellation_max_points}."
        )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu.")
    device = torch.device(args.device)
    checkpoint = load_checkpoint_file(args.checkpoint, device)
    config = resolve_runtime_config(
        args.config, model_name=args.model, checkpoint=checkpoint
    )
    dataset = MatlabH5Dataset(
        args.data, max_bits_per_symbol=int(config["model"]["max_bits_per_symbol"])
    )
    indices = load_splits(args.splits, dataset)[args.split]
    loader = DataLoader(
        dataset,
        batch_sampler=ResourceGridBatchSampler(
            dataset, indices, args.batch_size, shuffle=False
        ),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=padded_collate,
    )
    model = build_receiver(config["model"]).to(device)
    apply_model_checkpoint(checkpoint, model)
    use_symbol_head = bool(getattr(model, "use_symbol_head", True))
    max_iterations = int(getattr(model, "max_iterations", 1))
    used_iterations = (
        max_iterations if args.num_iterations is None else int(args.num_iterations)
    )
    if used_iterations < 1 or used_iterations > max_iterations:
        dataset.close()
        raise ValueError(
            f"--num-iterations must be in [1, {max_iterations}], got {used_iterations}."
        )
    criterion = ReceiverLoss(**config["loss"])

    overall = ReceiverMetricAccumulator()
    grouped: dict[tuple[int, int, int, float | None], ReceiverMetricAccumulator] = {}
    collect_constellation = bool(args.constellation and use_symbol_head)
    constellation_reservoirs: dict[int, ConstellationReservoir] = {}
    observed_snrs_by_qm: dict[int, set[float]] = {}
    has_snr_field = False

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            outputs = model(
                *(batch[name] for name in MODEL_INPUTS),
                num_iterations=used_iterations,
            )
            # 按批完成前向后逐样本拆包统计，从而按 (mcs_index, qm, num_rbs, snr_db) 精确分组。
            for sample in range(batch["rx_grid"].shape[0]):
                selection = slice(sample, sample + 1)
                sample_batch = {name: value[selection] for name, value in batch.items()}
                sample_output = {name: value[selection] for name, value in outputs.items()}
                # 优先使用数据集中记录的传统接收机均衡输出，缺失时按 channel_est 现算 LMMSE 基线。
                baseline = sample_batch.get("traditional_eq")
                if baseline is None and "channel_est" in sample_batch:
                    baseline = lmmse_equalize(
                        sample_batch["rx_grid"],
                        sample_batch["channel_est"],
                        sample_batch["noise_var"],
                        sample_batch["data_mask"].any(dim=-1),
                    )
                sample_losses = criterion(sample_output, sample_batch)
                snr_db = (
                    float(sample_batch["snr_db"][0]) if "snr_db" in sample_batch else None
                )
                mcs_index = int(sample_batch["mcs_index"][0])
                qm = int(sample_batch["qm"][0])
                num_rbs = int(sample_batch["num_rbs"][0])
                key = (mcs_index, qm, num_rbs, snr_db)
                grouped.setdefault(key, ReceiverMetricAccumulator()).update(
                    sample_losses, sample_output, sample_batch, baseline
                )
                overall.update(sample_losses, sample_output, sample_batch, baseline)

                # 仅在样本命中该调制配置的目标 SNR 时才执行 GPU->CPU 符号抽样，零额外主干开销。
                observed_snrs = observed_snrs_by_qm.setdefault(qm, set())
                if snr_db is not None and math.isfinite(snr_db):
                    has_snr_field = True
                    observed_snrs.add(snr_db)
                    if collect_constellation and "equalized_symbols" in sample_output:
                        target_snr = resolve_constellation_snr(
                            qm, constellation_snr_by_qm, default_constellation_snr
                        )
                        if abs(snr_db - target_snr) <= CONSTELLATION_SNR_TOLERANCE_DB:
                            reservoir = constellation_reservoirs.get(qm)
                            if reservoir is None:
                                reservoir = ConstellationReservoir(
                                    qm=qm,
                                    target_snr_db=target_snr,
                                    max_points=constellation_max_points,
                                    seed=CONSTELLATION_SAMPLE_SEED,
                                )
                                constellation_reservoirs[qm] = reservoir
                            reservoir.update(
                                sample_batch["tx_symbols"],
                                sample_output["equalized_symbols"],
                                sample_batch["data_mask"],
                                baseline,
                                num_rbs=num_rbs,
                                mcs_index=mcs_index,
                            )

    rows = []
    for (mcs, qm, num_rbs, snr_db), accumulator in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3] or 0.0),
    ):
        row = {
            "mcs_index": mcs,
            "qm": qm,
            "num_rbs": num_rbs,
            "snr_db": "" if snr_db is None else snr_db,
            "samples": accumulator.count,
        }
        row.update(accumulator.compute())
        rows.append(row)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics_by_scenario.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    architecture = get_model_architecture(model)
    constellation_summary = generate_constellation_outputs(
        constellation_reservoirs,
        observed_snrs_by_qm,
        constellation_snr_by_qm,
        default_constellation_snr,
        output_dir,
        enabled=bool(args.constellation),
        use_symbol_head=use_symbol_head,
        has_snr_field=has_snr_field,
        max_points=constellation_max_points,
        split_name=args.split,
        architecture=architecture,
        used_iterations=used_iterations,
        max_iterations=max_iterations,
    )
    summary = {
        "split": args.split,
        "architecture": architecture,
        "use_symbol_head": use_symbol_head,
        "use_symbol_sth": bool(getattr(model, "use_symbol_sth", False)),
        "symbol_sth_snr_adaptive": bool(getattr(model, "symbol_sth_snr_adaptive", False)),
        "symbol_sth_max_sigma2_ratio": getattr(
            model, "symbol_sth_max_sigma2_ratio", None
        ),
        "num_iterations": used_iterations,
        "max_iterations": max_iterations,
        "samples": len(indices),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "metrics": overall.compute(),
        "constellations": constellation_summary,
        "receiver_inputs": "rx_grid, dmrs_grid/mask, noise_var, masks, Qm/rate/RB; no channel_est or LMMSE",
        "evm_baseline": "traditional_eq from dataset, otherwise diagnostic LMMSE(channel_est, noise_var)",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    dataset.close()
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
