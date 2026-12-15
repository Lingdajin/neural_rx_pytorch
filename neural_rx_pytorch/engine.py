"""训练与验证共用的单轮（Epoch）前向、反传、AMP 一致性自检、显存校准与指标累计引擎。

定义神经接收机前向输入键顺序 ``MODEL_INPUTS``，严禁将 ``channel_est`` 或
``ideal_channel`` 传入网络前向；``channel_est`` 仅在缺少 ``traditional_eq`` 时作为
诊断性 LMMSE 基线用于指标对比。同时提供启动前 AMP/FP32 数值一致性自检与自动回退
函数 ``verify_amp_fp32_consistency``、GPU 显存预算校准函数
``calibrate_max_rbs_per_batch`` 以及运行期 CUDA OOM 自动微批次拆分回退机制。
"""

from __future__ import annotations

from collections.abc import Iterable
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import PackedSequence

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

# 多 RB 桶混训与混合调制稀疏路由场景下的经验分配器碎片冗余系数（实测约 1.18x）。
DEFAULT_VRAM_FRAGMENTATION_FACTOR = 1.18
# 启动期 AMP FP16 与 FP32 数值一致性自检默认容差：
# - DEFAULT_AMP_LSTM_MAX_DIFF: 逐 nn.LSTM 同输入隔离对比的最大绝对偏差上限
#   （健康 32 对齐 FP16 LSTM 实测 <= 2e-3，Blackwell cuDNN 异常可达 0.3~1.85）。
# - DEFAULT_AMP_OUTPUT_MAX_DIFF: 端到端四项输出经尺度归一化的相对 RMS 偏差上限
#   （rms(amp - fp32) / max(rms(fp32), 1.0)；健康训练态实测 ~0.002，异常可达 0.3~0.7）。
DEFAULT_AMP_LSTM_MAX_DIFF = 0.02
DEFAULT_AMP_OUTPUT_MAX_DIFF = 0.05


def move_to_device(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    """将批次字典中的所有张量异步传输到目标计算设备。

    Args:
        batch: 由 ``DataLoader`` 产出的张量字典。
        device: 目标 PyTorch 设备（CPU 或 CUDA）。

    Returns:
        与输入同键、张量已位于 ``device`` 的新字典。
    """
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def _is_cuda_oom(error: BaseException) -> bool:
    """判断异常是否为 CUDA 显存溢出（Out Of Memory）错误。"""
    if isinstance(error, torch.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _slice_batch(batch: dict[str, Tensor], start: int, end: int) -> dict[str, Tensor]:
    """沿批次首维切出 ``[start, end)`` 范围内的微批次张量字典。"""
    return {name: value[start:end] for name, value in batch.items()}


def _build_probe_batch(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    num_symbols: int,
    num_rbs: int,
    has_ideal_channel: bool,
) -> dict[str, Tensor]:
    """构造不依赖真实数据集的最小合法合成批次，用于启动前单步显存探测。"""
    subcarriers = num_rbs * 12
    max_bits = int(getattr(model, "max_bits_per_symbol", 10))
    supported_qm = tuple(int(v) for v in getattr(model, "supported_qm", (2, 4, 6, 8, 10)))
    rx_grid = torch.randn(batch_size, num_symbols, subcarriers, 2, 2, device=device)
    dmrs_grid = torch.zeros(batch_size, num_symbols, subcarriers, 2, 2, device=device)
    dmrs_mask = torch.zeros(
        batch_size, num_symbols, subcarriers, 2, dtype=torch.bool, device=device
    )
    # 模拟常规 5G NR 双符号 Comb-2 正交 DM-RS，满足每层非空且与数据掩码互斥约束。
    pilot_symbols = [2, 11] if num_symbols >= 12 else [min(1, num_symbols - 1)]
    dmrs_mask[:, pilot_symbols, 0::2, 0] = True
    dmrs_mask[:, pilot_symbols, 1::2, 1] = True
    dmrs_grid[..., 0][dmrs_mask] = 1.0
    data_mask = ~dmrs_mask

    qm_values = [supported_qm[index % len(supported_qm)] for index in range(batch_size)]
    batch: dict[str, Tensor] = {
        "rx_grid": rx_grid,
        "dmrs_grid": dmrs_grid,
        "dmrs_mask": dmrs_mask,
        "data_mask": data_mask,
        "tx_symbols": torch.randn(batch_size, num_symbols, subcarriers, 2, 2, device=device),
        "coded_bits": torch.randint(
            0, 2, (batch_size, num_symbols, subcarriers, 2, max_bits), device=device
        ).float(),
        "qm": torch.tensor(qm_values, dtype=torch.long, device=device),
        "code_rate": torch.full((batch_size,), 0.5, dtype=torch.float32, device=device),
        "num_rbs": torch.full((batch_size,), num_rbs, dtype=torch.long, device=device),
        "noise_var": torch.full((batch_size,), 0.05, dtype=torch.float32, device=device),
    }
    if has_ideal_channel:
        batch["ideal_channel"] = torch.randn(
            batch_size, num_symbols, subcarriers, 2, 2, 2, device=device
        )
    return batch


def _probe_single_step_bytes(
    model: nn.Module,
    criterion: nn.Module,
    device: torch.device,
    probe_bs: int,
    num_symbols: int,
    probe_rbs: int,
    amp_enabled: bool,
    has_ideal_channel: bool,
) -> tuple[int, int]:
    """在独立作用域内执行单步前向与反传探测，返回分配峰值增量与预留峰值增量（字节）。"""
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    baseline_alloc = torch.cuda.memory_allocated(device)
    baseline_reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)

    probe_batch = _build_probe_batch(
        model, device, probe_bs, num_symbols, probe_rbs, has_ideal_channel
    )
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            outputs = model(*(probe_batch[name] for name in MODEL_INPUTS))
            losses = criterion(outputs, probe_batch)
        losses["loss"].backward()
    torch.cuda.synchronize(device)
    peak_alloc_delta = max(1, torch.cuda.max_memory_allocated(device) - baseline_alloc)
    peak_reserved_delta = max(
        1, torch.cuda.max_memory_reserved(device) - baseline_reserved
    )
    model.zero_grad(set_to_none=True)
    del outputs, losses, probe_batch
    return peak_alloc_delta, peak_reserved_delta


def _measure_amp_fp32_diffs(
    model: nn.Module,
    probe_batch: dict[str, Tensor],
) -> tuple[float, float, list[tuple[str, float]], dict[str, float], bool]:
    """在同一合成批次上隔离核验逐 ``nn.LSTM`` FP16 内核误差与端到端输出相对 RMS 偏差。

    与简单钩取整网前后向输出不同，本函数在 AMP 前向执行到每个 ``nn.LSTM`` 时，直接取该层
    收到的完全相同的实际输入张量，关闭 ``autocast`` 并升至 ``float32`` 计算参考输出，
    从而将“``nn.LSTM`` 自身 cuDNN FP16 内核误差”与“上游已训练 ``Linear``/``Conv2d``
    的常规 FP16 舍入传播误差”彻底解耦；端到端四项输出则按 ``rms(amp - ref) / max(rms(ref), 1.0)``
    归一化衡量，避免已训练模型的高幅值 ``bit_logits``（可达 ``±90``，单次 FP16 ULP 即
    为 ``0.0625``）触发绝对阈值误报。

    Args:
        model: 处于 ``eval()`` 模式的待测神经接收机模型。
        probe_batch: 位于目标 CUDA 设备上的合法合成探测批次。

    Returns:
        五元组 ``(max_lstm_diff, max_output_diff, lstm_diffs, output_diffs, all_finite)``，
        其中 ``max_lstm_diff`` 为所有 ``nn.LSTM`` 隔离同输入对比的最大绝对偏差，
        ``max_output_diff`` 为端到端四项输出的最大尺度归一化相对 RMS 偏差。
    """
    all_finite = True
    lstm_max_by_name: dict[str, float] = {}
    in_ref_eval = False
    handles = []

    def _extract_tensor(raw: Any) -> Tensor:
        """从 dense Tensor 或 PackedSequence 中提取底层浮点张量视图。"""
        if isinstance(raw, PackedSequence):
            return raw.data.detach().float()
        return raw.detach().float()

    def _make_hook(module_name: str):
        def _hook(mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            nonlocal all_finite, in_ref_eval
            if in_ref_eval:
                return
            actual_raw = output[0] if isinstance(output, tuple) else output
            actual_t = _extract_tensor(actual_raw)

            seq_in = inputs[0]
            if isinstance(seq_in, PackedSequence):
                seq_f32: Any = PackedSequence(
                    seq_in.data.detach().float(),
                    seq_in.batch_sizes,
                    seq_in.sorted_indices,
                    seq_in.unsorted_indices,
                )
            else:
                seq_f32 = seq_in.detach().float()
            hx_f32 = None
            if len(inputs) > 1 and inputs[1] is not None:
                hx_f32 = tuple(state.detach().float() for state in inputs[1])

            # 用同一实际输入关闭 autocast 执行 FP32 参考前向，剔除上游 Linear/Conv 舍入累积。
            in_ref_eval = True
            try:
                with torch.amp.autocast("cuda", enabled=False):
                    ref_out = mod(seq_f32) if hx_f32 is None else mod(seq_f32, hx_f32)
            finally:
                in_ref_eval = False

            ref_raw = ref_out[0] if isinstance(ref_out, tuple) else ref_out
            ref_t = _extract_tensor(ref_raw)
            if not (torch.isfinite(actual_t).all() and torch.isfinite(ref_t).all()):
                all_finite = False
                diff = float("inf")
            else:
                diff = float((actual_t - ref_t).abs().max().item())
            prev = lstm_max_by_name.get(module_name, 0.0)
            if diff > prev:
                lstm_max_by_name[module_name] = diff

        return _hook

    try:
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=False):
                out_fp32 = model(*(probe_batch[name] for name in MODEL_INPUTS))
            for name, module in model.named_modules():
                if isinstance(module, nn.LSTM):
                    lstm_max_by_name[name] = 0.0
                    handles.append(module.register_forward_hook(_make_hook(name)))
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                out_amp = model(*(probe_batch[name] for name in MODEL_INPUTS))
    finally:
        for handle in handles:
            handle.remove()

    lstm_diffs = list(lstm_max_by_name.items())
    max_lstm_diff = max((diff for _, diff in lstm_diffs), default=0.0)

    max_output_diff = 0.0
    output_diffs: dict[str, float] = {}
    for key in ("equalized_symbols", "bit_logits", "log_symbol_var", "refined_channel"):
        if key not in out_fp32 or key not in out_amp:
            continue
        ref_val = out_fp32[key].detach().float()
        amp_val = out_amp[key].detach().float()
        if not (torch.isfinite(ref_val).all() and torch.isfinite(amp_val).all()):
            all_finite = False
            output_diffs[key] = float("inf")
            max_output_diff = float("inf")
            continue
        err_rms = float((amp_val - ref_val).square().mean().sqrt().item())
        ref_rms = float(ref_val.square().mean().sqrt().item())
        rel_rms = err_rms / max(ref_rms, 1.0)
        output_diffs[key] = rel_rms
        if rel_rms > max_output_diff:
            max_output_diff = rel_rms

    return max_lstm_diff, max_output_diff, lstm_diffs, output_diffs, all_finite


def verify_amp_fp32_consistency(
    model: nn.Module,
    device: torch.device,
    *,
    max_num_rbs: int = 2,
    num_symbols: int = 14,
    amp_enabled: bool = True,
    max_lstm_tol: float = DEFAULT_AMP_LSTM_MAX_DIFF,
    max_output_tol: float = DEFAULT_AMP_OUTPUT_MAX_DIFF,
    auto_fallback: bool = True,
) -> dict[str, Any]:
    """启动前校验 CUDA AMP FP16 与 FP32 前向数值一致性，必要时自动回退至 FP32 LSTM。

    构造不含真值依赖的小规模合成批次（默认 ``B=2, S=14, RB=2``，使时间/频域/层轴
    BiLSTM 的序列批维均为 8 的整数倍，精准覆盖 cuDNN FP16 Tensor Core RNN 核异常
    触发边界），在隔离随机数状态与 ``eval()`` 无梯度模式下，同时检查：
    1. 逐 ``nn.LSTM`` 同输入隔离对比的最大绝对偏差（解耦上游已训练层 FP16 舍入）；
    2. 端到端四项输出张量的尺度归一化相对 RMS 偏差（兼容断点续训高幅值 ``bit_logits``）
       及严格有限性（无 ``NaN``/``Inf``）。

    Args:
        model: 已部署至 ``device`` 的神经接收机模型实例。
        device: 目标计算设备；非 CUDA 或 ``amp_enabled=False`` 时直接跳过。
        max_num_rbs: 数据集或模型允许的最大 RB 数，用于限制合成探测带宽。
        num_symbols: 合成探测批次的 OFDM 符号数（常规 5G NR 为 14）。
        amp_enabled: 训练/推理是否启用 CUDA float16 自动混合精度。
        max_lstm_tol: 单个 ``nn.LSTM`` 子模块同输入隔离对比允许的最大绝对偏差上限。
        max_output_tol: 端到端四项输出张量允许的最大尺度归一化相对 RMS 偏差上限。
        auto_fallback: 检测到偏差超限时，若模型支持 ``set_force_fp32_lstm`` 且尚未开启，
            是否自动开启 FP32 LSTM 保护并二次复检；为 ``False`` 时直接抛出 ``RuntimeError``。

    Returns:
        包含 ``checked``、``passed``、``fallback_applied``、``max_lstm_diff``、
        ``max_output_diff``、``output_diffs`` 及 ``offending_modules`` 的诊断字典。

    Raises:
        RuntimeError: 偏差超限且未启用回退、模型不支持回退，或回退后仍无法通过校验时抛出。
    """
    if device.type != "cuda" or not amp_enabled:
        return {
            "checked": False,
            "passed": True,
            "fallback_applied": False,
            "max_lstm_diff": 0.0,
            "max_output_diff": 0.0,
            "output_diffs": {},
            "offending_modules": [],
        }

    # 选 B=2、RB=min(2, max_num_rbs)、S=max(2, num_symbols)，使各轴展开批维均为 8 的倍数。
    probe_bs = 2
    probe_rbs = max(1, min(2, int(max_num_rbs)))
    probe_syms = max(2, int(num_symbols))

    was_training = model.training
    model.eval()
    try:
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            probe_batch = _build_probe_batch(
                model,
                device,
                probe_bs,
                probe_syms,
                probe_rbs,
                has_ideal_channel=False,
            )
            max_lstm_diff, max_output_diff, lstm_diffs, output_diffs, all_finite = (
                _measure_amp_fp32_diffs(model, probe_batch)
            )
            offending = [
                (name, diff)
                for name, diff in lstm_diffs
                if (not math.isfinite(diff)) or diff > max_lstm_tol
            ]
            passed = (
                all_finite
                and max_lstm_diff <= max_lstm_tol
                and max_output_diff <= max_output_tol
            )
            if passed:
                return {
                    "checked": True,
                    "passed": True,
                    "fallback_applied": False,
                    "max_lstm_diff": max_lstm_diff,
                    "max_output_diff": max_output_diff,
                    "output_diffs": output_diffs,
                    "offending_modules": [],
                }

            initial_lstm_diff = max_lstm_diff
            initial_output_diff = max_output_diff
            offending_names = [f"{name}={diff:.4f}" for name, diff in offending]
            prev_force_fp32 = bool(getattr(model, "force_fp32_lstm", False))

            if (
                auto_fallback
                and hasattr(model, "set_force_fp32_lstm")
                and not prev_force_fp32
            ):
                model.set_force_fp32_lstm(True)
                fb_lstm_diff, fb_output_diff, fb_diffs, fb_output_diffs, fb_finite = (
                    _measure_amp_fp32_diffs(model, probe_batch)
                )
                fb_passed = (
                    fb_finite
                    and fb_lstm_diff <= max_lstm_tol
                    and fb_output_diff <= max_output_tol
                )
                if fb_passed:
                    return {
                        "checked": True,
                        "passed": True,
                        "fallback_applied": True,
                        "initial_max_lstm_diff": initial_lstm_diff,
                        "initial_max_output_diff": initial_output_diff,
                        "max_lstm_diff": fb_lstm_diff,
                        "max_output_diff": fb_output_diff,
                        "output_diffs": fb_output_diffs,
                        "offending_modules": offending_names,
                    }
                model.set_force_fp32_lstm(prev_force_fp32)
                formatted_outputs = {
                    k: round(v, 5) if math.isfinite(v) else v
                    for k, v in fb_output_diffs.items()
                }
                raise RuntimeError(
                    "CUDA AMP FP16 vs FP32 consistency check failed even after enabling "
                    f"force_fp32_lstm fallback (lstm_diff={fb_lstm_diff:.5f}, "
                    f"output_rel_rms={fb_output_diff:.5f}, output_diffs={formatted_outputs}, "
                    f"finite={fb_finite}, "
                    f"offending_lstm={[f'{n}={d:.4f}' for n, d in fb_diffs if (not math.isfinite(d)) or d > max_lstm_tol]})."
                )

            formatted_outputs = {
                k: round(v, 5) if math.isfinite(v) else v
                for k, v in output_diffs.items()
            }
            raise RuntimeError(
                "CUDA AMP FP16 vs FP32 consistency check failed: "
                f"max_lstm_diff={initial_lstm_diff:.5f} (tol={max_lstm_tol}), "
                f"max_output_rel_rms={initial_output_diff:.5f} (tol={max_output_tol}), "
                f"output_diffs={formatted_outputs}, finite={all_finite}, "
                f"offending_lstm={offending_names}. "
                "Use 32-aligned BiLSTM hidden sizes (e.g. 32/64/96) or enable force_fp32_lstm."
            )
    finally:
        model.train(was_training)


def calibrate_max_rbs_per_batch(
    model: nn.Module,
    criterion: nn.Module,
    device: torch.device,
    *,
    max_num_rbs: int,
    num_symbols: int = 14,
    configured_max_rbs: int | None = None,
    amp_enabled: bool = True,
    vram_budget_fraction: float = 0.80,
    fragmentation_factor: float = DEFAULT_VRAM_FRAGMENTATION_FACTOR,
    has_ideal_channel: bool = True,
) -> dict[str, Any]:
    """基于真实 GPU 剩余显存与单步前向/反传探测，自动校准安全的 ``max_rbs_per_batch``。

    探测过程仅在临时隔离的随机数状态下执行一次合成前向与反向传播，随后立即清空梯度，
    不更新模型权重、优化器动量或 ``GradScaler`` 状态。当配置值超过实测安全预算时自动
    向下钳位，避免不同模型架构（例如 CGNN 约 17–20 MB/RB 与 BiLSTM 约 9–10 MB/RB）
    或不同显存规格 GPU 上发生 OOM。

    Args:
        model: 已部署至 ``device`` 的神经接收机模型实例。
        criterion: 训练损失模块（含深监督配置）。
        device: 训练执行设备；非 CUDA 设备直接返回配置预算，不执行探测。
        max_num_rbs: 训练集中出现的最大 RB 数量，用于确定探测带宽。
        num_symbols: 训练集中出现的最大 OFDM 符号数（常规 5G NR 为 14）。
        configured_max_rbs: 配置文件或命令行传入的上限预算；为 ``None`` 或 ``0`` 时
            完全采用探测得到的最大安全预算。
        amp_enabled: 是否启用 CUDA float16 自动混合精度。
        vram_budget_fraction: 允许分配给训练激活与工作区的可用显存占比，须在 ``(0.1, 0.95]``。
        fragmentation_factor: 针对多 RB 桶切换与混调制路由的分配器碎片安全系数（默认 1.18）。
        has_ideal_channel: 训练是否包含 ``ideal_channel`` 辅助监督损失。

    Returns:
        包含 ``max_rbs_per_batch``、``probed_max_rbs``、``mb_per_rb``、``free_gb``、
        ``total_gb``、``probe_rbs``、``probe_batch_size`` 及 ``clamped`` 的诊断字典。

    Raises:
        ValueError: ``max_num_rbs``、``num_symbols`` 或 ``vram_budget_fraction`` 非法时抛出。
    """
    if max_num_rbs <= 0:
        raise ValueError("max_num_rbs must be positive.")
    if num_symbols <= 0:
        raise ValueError("num_symbols must be positive.")
    if not (0.1 < vram_budget_fraction <= 0.95):
        raise ValueError("vram_budget_fraction must be in (0.1, 0.95].")
    if fragmentation_factor < 1.0:
        raise ValueError("fragmentation_factor must be >= 1.0.")

    if device.type != "cuda":
        fallback = (
            int(configured_max_rbs)
            if configured_max_rbs is not None and configured_max_rbs > 0
            else int(max_num_rbs)
        )
        return {
            "max_rbs_per_batch": fallback,
            "probed_max_rbs": fallback,
            "mb_per_rb": 0.0,
            "free_gb": 0.0,
            "total_gb": 0.0,
            "probe_rbs": int(max_num_rbs),
            "probe_batch_size": 1,
            "clamped": False,
        }

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)

    # 预估尚未初始化的 AdamW 一阶/二阶动量显存与 cuDNN/运行时工作区保留空间。
    param_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    optimizer_state_bytes = 2 * param_bytes
    workspace_reserve = min(int(free_bytes * 0.05), 512 * 1024 * 1024)
    usable_bytes = max(
        1,
        int(free_bytes * vram_budget_fraction) - optimizer_state_bytes - workspace_reserve,
    )

    was_training = model.training
    model.train(True)
    probe_rbs = int(max_num_rbs)
    # 窄带数据集采用 batch_size=2 以同时覆盖混调制路由开销；宽带采用 1 保证小显存卡也能探测成功。
    probe_bs = 2 if probe_rbs <= 32 else 1
    peak_alloc_delta = 0
    peak_reserved_delta = 0

    try:
        with torch.random.fork_rng(devices=[device]):
            while True:
                oom_hit = False
                try:
                    peak_alloc_delta, peak_reserved_delta = _probe_single_step_bytes(
                        model,
                        criterion,
                        device,
                        probe_bs,
                        int(num_symbols),
                        probe_rbs,
                        amp_enabled,
                        has_ideal_channel,
                    )
                except RuntimeError as error:
                    if not _is_cuda_oom(error):
                        raise
                    oom_hit = True
                if not oom_hit:
                    break
                # 离开 except 后再清缓存，确保失败探测的局部张量引用已被释放。
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if probe_bs > 1:
                    probe_bs = 1
                elif probe_rbs > 1:
                    probe_rbs = max(1, probe_rbs // 2)
                else:
                    raise RuntimeError(
                        "CUDA OOM even at probe_rbs=1, batch_size=1; insufficient GPU memory."
                    )
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        torch.cuda.empty_cache()

    effective_peak_bytes = max(
        peak_alloc_delta * fragmentation_factor, float(peak_reserved_delta)
    )
    bytes_per_rb = max(1.0, effective_peak_bytes / float(probe_bs * probe_rbs))
    probed_max_rbs = max(1, int(usable_bytes // bytes_per_rb))

    has_configured_cap = configured_max_rbs is not None and int(configured_max_rbs) > 0
    if has_configured_cap:
        final_budget = min(int(configured_max_rbs), probed_max_rbs)
        clamped = final_budget < int(configured_max_rbs)
    else:
        final_budget = probed_max_rbs
        clamped = False

    return {
        "max_rbs_per_batch": int(final_budget),
        "probed_max_rbs": int(probed_max_rbs),
        "mb_per_rb": bytes_per_rb / (1024.0 * 1024.0),
        "free_gb": free_bytes / (1024.0 ** 3),
        "total_gb": total_bytes / (1024.0 ** 3),
        "probe_rbs": int(probe_rbs),
        "probe_batch_size": int(probe_bs),
        "clamped": bool(clamped),
    }


def _resolve_baseline(
    batch: dict[str, Tensor], training: bool
) -> Tensor | None:
    """获取用于 EVM 对比的传统均衡参考；训练阶段跳过现算 LMMSE 以降低额外开销。"""
    baseline = batch.get("traditional_eq")
    if not training and baseline is None and "channel_est" in batch:
        from .model import lmmse_equalize

        baseline = lmmse_equalize(
            batch["rx_grid"],
            batch["channel_est"],
            batch["noise_var"],
            batch["data_mask"].any(dim=-1),
        )
    return baseline


def _execute_batch_step(
    model: nn.Module,
    batch: dict[str, Tensor],
    criterion: nn.Module,
    device: torch.device,
    *,
    training: bool,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    gradient_clip_norm: float,
    amp_enabled: bool,
    forward_kwargs: dict[str, Any],
    micro_batch_size: int,
) -> ReceiverMetricAccumulator:
    """按指定微批大小执行单个批次的前向、反传、优化器步进并汇总该批指标。

    当 ``micro_batch_size < total_bs`` 时，采用样本数加权的梯度累计等价拆分原始大批次，
    每个微批次结束后立即释放 GPU 激活引用，显著降低峰值显存占用。
    """
    total_bs = int(batch["rx_grid"].shape[0])
    batch_accumulator = ReceiverMetricAccumulator()
    autocast_enabled = amp_enabled and device.type == "cuda"

    if training:
        assert optimizer is not None
        optimizer.zero_grad(set_to_none=True)

    if micro_batch_size >= total_bs:
        device_batch = move_to_device(batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=autocast_enabled,
        ):
            outputs = model(
                *(device_batch[name] for name in MODEL_INPUTS), **forward_kwargs
            )
            losses = criterion(outputs, device_batch)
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
            baseline = _resolve_baseline(device_batch, training)
            batch_accumulator.update(losses, outputs, device_batch, baseline)
        return batch_accumulator

    # 微批次梯度累计路径：逐切片搬运至设备，按子批样本占比加权反传，最后统一执行一次参数更新。
    for start in range(0, total_bs, micro_batch_size):
        end = min(start + micro_batch_size, total_bs)
        sub_batch = move_to_device(_slice_batch(batch, start, end), device)
        weight = float(end - start) / float(total_bs)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=autocast_enabled,
        ):
            sub_outputs = model(
                *(sub_batch[name] for name in MODEL_INPUTS), **forward_kwargs
            )
            sub_losses = criterion(sub_outputs, sub_batch)
        if training:
            scaled_loss = sub_losses["loss"] * weight
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
        with torch.no_grad():
            baseline = _resolve_baseline(sub_batch, training)
            batch_accumulator.update(sub_losses, sub_outputs, sub_batch, baseline)
        del sub_outputs, sub_losses, sub_batch

    if training:
        assert optimizer is not None
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
    return batch_accumulator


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
    oom_recovery: bool = True,
    oom_state: dict[str, int] | None = None,
) -> dict[str, float]:
    """执行一个完整 epoch 的训练或评估，并汇总损失、BER 与 EVM 指标。

    支持在 CUDA 显存溢出时自动清空缓存、对半拆分微批次并通过加权梯度累计重试，同时记录
    安全 RB 预算上限供本轮后续批次与下一轮采样器自动退避使用。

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
        oom_recovery: 为 True 时在遇到显存溢出后自动折半拆分为微批次重试，而非直接中断。
        oom_state: 可选可变字典，用于回传本轮触发的 ``oom_events`` 次数与建议下调后的
            ``recommended_max_rbs`` 预算上限。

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

    safe_cost_limit: int | None = None
    max_seen_symbols = 1
    if oom_state is not None:
        oom_state.setdefault("oom_events", 0)
        if "safe_cost_limit" in oom_state:
            safe_cost_limit = int(oom_state["safe_cost_limit"])

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch in loader:
            total_bs = int(batch["rx_grid"].shape[0])
            batch_symbols = max(1, int(batch["rx_grid"].shape[1]))
            batch_rbs = max(1, int(batch["rx_grid"].shape[2]) // 12)
            max_seen_symbols = max(max_seen_symbols, batch_symbols)
            per_sample_cost = batch_rbs * batch_symbols

            micro_bs = total_bs
            if safe_cost_limit is not None and total_bs * per_sample_cost > safe_cost_limit:
                micro_bs = max(1, min(total_bs, safe_cost_limit // per_sample_cost))

            while True:
                oom_hit = False
                try:
                    batch_acc = _execute_batch_step(
                        model,
                        batch,
                        criterion,
                        device,
                        training=training,
                        optimizer=optimizer,
                        scaler=scaler,
                        gradient_clip_norm=gradient_clip_norm,
                        amp_enabled=amp_enabled,
                        forward_kwargs=forward_kwargs,
                        micro_batch_size=micro_bs,
                    )
                except RuntimeError as error:
                    if not oom_recovery or not _is_cuda_oom(error) or micro_bs <= 1:
                        raise
                    oom_hit = True

                if not oom_hit:
                    accumulator.merge(batch_acc)
                    break

                # 在退出 except 块后释放梯度与缓存，确保失败批次的显存张量已被完整回收。
                if training and optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                previous_micro_bs = micro_bs
                micro_bs = max(1, micro_bs // 2)
                new_cost_limit = micro_bs * per_sample_cost
                safe_cost_limit = (
                    new_cost_limit
                    if safe_cost_limit is None
                    else min(safe_cost_limit, new_cost_limit)
                )
                recommended_max_rbs = max(1, safe_cost_limit // max_seen_symbols)
                if oom_state is not None:
                    oom_state["oom_events"] = int(oom_state.get("oom_events", 0)) + 1
                    oom_state["safe_cost_limit"] = int(safe_cost_limit)
                    oom_state["recommended_max_rbs"] = int(recommended_max_rbs)
                print(
                    f"[OOM Recovery] CUDA out of memory at rbs={batch_rbs}, S={batch_symbols}, "
                    f"micro_batch_size={previous_micro_bs} -> retrying with micro_batch_size={micro_bs} "
                    f"(safe budget ~{recommended_max_rbs} RBs/batch)."
                )

    return accumulator.compute()
