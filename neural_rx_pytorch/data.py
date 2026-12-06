"""面向 MATLAB 与 Python 导出的流式 HDF5 数据集及变长资源网格批处理工具。

提供 ``resolve_h5_paths``、``MatlabH5Dataset``、``padded_collate`` 与
``ResourceGridBatchSampler``。支持多文件分片读取、按 ``axis_order`` 属性自动
转换逻辑样本首维、按 ``num_rbs`` 裁剪有效子载波以及同 RB 分桶采样。
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import h5py
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler


# 逻辑张量秩定义（样本维在第一维），用于加载期校验 HDF5 数组维度是否符合 DATA_FORMAT.md 约定。
ARRAY_FIELDS = {
    "rx_grid": 5,
    "dmrs_grid": 5,
    "dmrs_mask": 4,
    "channel_est": 6,
    "ideal_channel": 6,
    "data_mask": 4,
    "tx_symbols": 5,
    "coded_bits": 5,
    "traditional_eq": 5,
}
METADATA_FIELDS = ("mcs_index", "qm", "code_rate", "num_rbs", "noise_var")
OPTIONAL_METADATA_FIELDS = ("snr_db",)


@dataclass(frozen=True)
class ShardInfo:
    """单个 HDF5 数据分片的只读元信息。

    Attributes:
        path: 分片文件的绝对路径。
        count: 该分片包含的样本数量。
        axis_order: 文件存储轴序标识（``"matlab"`` 或 ``"python"``）。
        num_symbols: 该分片的 OFDM 符号数 ``S``。
        max_subcarriers: 该分片存储的最大子载波数 ``K``。
    """

    path: Path
    count: int
    axis_order: str
    num_symbols: int
    max_subcarriers: int


def resolve_h5_paths(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    """将文件路径、目录或通配符模式展开为去重排序后的 HDF5 分片路径列表。

    Args:
        paths: 单个路径/通配符字符串，或由路径/通配符/目录组成的可迭代对象。

    Returns:
        按字典序去重排序后的已解析分片绝对路径列表。

    Raises:
        FileNotFoundError: 当未匹配到任何文件，或显式指定的某个文件不存在时抛出。
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    resolved: list[Path] = []
    for item in paths:
        item = Path(item)
        if item.is_dir():
            matches = sorted(item.glob("*.h5")) + sorted(item.glob("*.hdf5"))
        elif any(character in str(item) for character in "*?["):
            matches = [Path(match) for match in sorted(glob.glob(str(item)))]
        else:
            matches = [item]
        resolved.extend(match.resolve() for match in matches)
    resolved = sorted(set(resolved))
    if not resolved:
        raise FileNotFoundError(f"No HDF5 dataset shards found for {paths!r}")
    missing = [path for path in resolved if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    return resolved


def _text_attr(value: object) -> str:
    """将 HDF5 字符串/字节/单元素数组属性统一解码为 Python 字符串。"""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.size == 1:
        return _text_attr(value.reshape(-1)[0])
    return str(value)


def _logical_shape(dataset: h5py.Dataset, axis_order: str) -> tuple[int, ...]:
    """根据 ``axis_order`` 返回样本维在前的逻辑形状。"""
    return tuple(reversed(dataset.shape)) if axis_order == "matlab" else dataset.shape


class MatlabH5Dataset(Dataset[dict[str, Tensor]]):
    """支持多工作进程惰性打开 HDF5 句柄的映射式（Map-style）数据集。

    带有 ``axis_order="matlab"`` 属性的文件在物理存储上将样本维放在最后一维；
    带有 ``axis_order="python"`` 属性的文件则将样本维放在第一维。本数据集在读取时
    自动对齐为 ``DATA_FORMAT.md`` 约定的样本首维逻辑形状。
    """

    def __init__(
        self,
        paths: str | Path | Iterable[str | Path],
        max_bits_per_symbol: int = 10,
        require_targets: bool = True,
        include_baselines: bool = True,
        rdcc_nbytes: int = 4 * 1024 * 1024,
        max_open_files: int = 64,
    ) -> None:
        """扫描分片文件结构、校验物理层与形状约束并缓存标量元数据。

        Args:
            paths: HDF5 文件、目录、通配符或路径列表。
            max_bits_per_symbol: 模型支持的最大每符号比特数（默认 10，即 1024-QAM）。
            require_targets: 为 True 时要求分片必须包含 ``tx_symbols`` 与 ``coded_bits``；
                纯前向推理场景（如 ``infer.py``）可设为 False。
            include_baselines: 为 False 时跳过读取 ``channel_est`` 与 ``traditional_eq``，
                用于训练阶段降低 HDF5 磁盘 IO 与内存拷贝开销。
            rdcc_nbytes: 每个 HDF5 文件句柄的原始数据块缓存大小（字节），默认 4 MiB。
            max_open_files: 每个工作进程 LRU 缓存的最大同时打开分片句柄数，防止大分片集
                耗尽系统文件描述符或内存。

        Raises:
            ValueError: 当 ``axis_order`` 非法、张量形状不满足 2x2 MIMO 约定、可选字段
                跨分片不一致或元数据数值越界时抛出。
            KeyError: 当分片缺少必需数据集字段时抛出。
        """
        if rdcc_nbytes < 0:
            raise ValueError("rdcc_nbytes must be non-negative.")
        if max_open_files <= 0:
            raise ValueError("max_open_files must be positive.")
        self.paths = resolve_h5_paths(paths)
        self.max_bits_per_symbol = max_bits_per_symbol
        self.require_targets = require_targets
        self.include_baselines = bool(include_baselines)
        self.rdcc_nbytes = int(rdcc_nbytes)
        self.max_open_files = int(max_open_files)
        self.shards: list[ShardInfo] = []
        self._handles: OrderedDict[Path, h5py.File] = OrderedDict()
        optional_array_flags: dict[str, list[bool]] = {
            "channel_est": [],
            "ideal_channel": [],
            "traditional_eq": [],
        }
        metadata: dict[str, list[np.ndarray]] = {name: [] for name in METADATA_FIELDS}
        optional_metadata: dict[str, list[np.ndarray]] = {
            name: [] for name in OPTIONAL_METADATA_FIELDS
        }
        optional_flags: dict[str, list[bool]] = {
            name: [] for name in OPTIONAL_METADATA_FIELDS
        }

        for path in self.paths:
            with h5py.File(path, "r") as handle:
                # 历史 MATLAB 导出脚本若未显式写 axis_order，默认按 MATLAB 列优先（样本维在末）处理。
                axis_order = _text_attr(handle.attrs.get("axis_order", "matlab")).lower()
                if axis_order not in {"matlab", "python"}:
                    raise ValueError(f"{path}: axis_order must be 'matlab' or 'python'.")
                required = {
                    "rx_grid",
                    "dmrs_grid",
                    "dmrs_mask",
                    "data_mask",
                    *METADATA_FIELDS,
                }
                if require_targets:
                    required.update({"tx_symbols", "coded_bits"})
                missing = sorted(required.difference(handle.keys()))
                if missing:
                    raise KeyError(f"{path}: missing datasets {missing}")
                for name in required.intersection(ARRAY_FIELDS):
                    shape = _logical_shape(handle[name], axis_order)
                    if len(shape) != ARRAY_FIELDS[name]:
                        raise ValueError(
                            f"{path}:{name} has logical shape {shape}, expected rank "
                            f"{ARRAY_FIELDS[name]}."
                        )
                rx_shape = _logical_shape(handle["rx_grid"], axis_order)
                count, num_symbols, max_subcarriers, num_rx, iq = rx_shape
                if num_rx != 2 or iq != 2:
                    raise ValueError(f"{path}: rx_grid must describe two RX antennas and IQ=2.")
                mask_shape = _logical_shape(handle["data_mask"], axis_order)
                if mask_shape != (count, num_symbols, max_subcarriers, 2):
                    raise ValueError(f"{path}: data_mask has invalid logical shape {mask_shape}.")
                dmrs_shape = _logical_shape(handle["dmrs_grid"], axis_order)
                if dmrs_shape != (count, num_symbols, max_subcarriers, 2, 2):
                    raise ValueError(f"{path}: dmrs_grid has invalid logical shape {dmrs_shape}.")
                dmrs_mask_shape = _logical_shape(handle["dmrs_mask"], axis_order)
                if dmrs_mask_shape != (count, num_symbols, max_subcarriers, 2):
                    raise ValueError(
                        f"{path}: dmrs_mask has invalid logical shape {dmrs_mask_shape}."
                    )
                if "channel_est" in handle:
                    channel_shape = _logical_shape(handle["channel_est"], axis_order)
                    if channel_shape != (
                        count,
                        num_symbols,
                        max_subcarriers,
                        2,
                        2,
                        2,
                    ):
                        raise ValueError(
                            f"{path}: channel_est has invalid logical shape {channel_shape}."
                        )
                if "ideal_channel" in handle:
                    channel_shape = _logical_shape(handle["ideal_channel"], axis_order)
                    if channel_shape != (
                        count,
                        num_symbols,
                        max_subcarriers,
                        2,
                        2,
                        2,
                    ):
                        raise ValueError(
                            f"{path}: ideal_channel has invalid logical shape {channel_shape}."
                        )
                if "traditional_eq" in handle:
                    traditional_shape = _logical_shape(handle["traditional_eq"], axis_order)
                    if traditional_shape != (count, num_symbols, max_subcarriers, 2, 2):
                        raise ValueError(
                            f"{path}: traditional_eq has invalid logical shape "
                            f"{traditional_shape}."
                        )
                if require_targets:
                    symbol_shape = _logical_shape(handle["tx_symbols"], axis_order)
                    bit_shape = _logical_shape(handle["coded_bits"], axis_order)
                    if symbol_shape != (count, num_symbols, max_subcarriers, 2, 2):
                        raise ValueError(f"{path}: tx_symbols has invalid logical shape {symbol_shape}.")
                    if bit_shape[:4] != (count, num_symbols, max_subcarriers, 2):
                        raise ValueError(f"{path}: coded_bits has invalid logical shape {bit_shape}.")
                    if bit_shape[-1] > max_bits_per_symbol:
                        raise ValueError(
                            f"{path}: coded_bits contains {bit_shape[-1]} bits/symbol, "
                            f"model limit is {max_bits_per_symbol}."
                        )
                for name in METADATA_FIELDS:
                    values = np.asarray(handle[name][()]).reshape(-1)
                    # 允许单标量配置广播到该分片的全部样本（常见于固定参数导出文件）。
                    if len(values) == 1:
                        values = np.repeat(values, count)
                    if len(values) != count:
                        raise ValueError(f"{path}:{name} must contain one value per sample.")
                    metadata[name].append(values)
                for name in OPTIONAL_METADATA_FIELDS:
                    present = name in handle
                    optional_flags[name].append(present)
                    if present:
                        values = np.asarray(handle[name][()]).reshape(-1)
                        if len(values) == 1:
                            values = np.repeat(values, count)
                        if len(values) != count:
                            raise ValueError(f"{path}:{name} must contain one value per sample.")
                        optional_metadata[name].append(values)
                for name in optional_array_flags:
                    optional_array_flags[name].append(name in handle)
                self.shards.append(
                    ShardInfo(path, count, axis_order, num_symbols, max_subcarriers)
                )

        # 可选数组必须在所有分片中同时出现或同时缺失，否则批整理时部分样本会缺少字段。
        for name, flags in optional_array_flags.items():
            if any(flags) and not all(flags):
                raise ValueError(
                    f"{name} must be present in every shard or omitted from every shard."
                )
        self.has_channel_est = all(optional_array_flags["channel_est"])
        self.has_ideal_channel = all(optional_array_flags["ideal_channel"])
        self.has_traditional_eq = all(optional_array_flags["traditional_eq"])

        self.offsets = np.concatenate(
            ([0], np.cumsum([shard.count for shard in self.shards], dtype=np.int64))
        )
        self.metadata = {
            name: np.concatenate(parts).astype(
                np.float32 if name in {"code_rate", "noise_var"} else np.int64
            )
            for name, parts in metadata.items()
        }
        for name in OPTIONAL_METADATA_FIELDS:
            if any(optional_flags[name]) and not all(optional_flags[name]):
                raise ValueError(f"{name} must be present in every shard or omitted from every shard.")
            if all(optional_flags[name]):
                self.metadata[name] = np.concatenate(optional_metadata[name]).astype(np.float32)
        if np.any(self.metadata["qm"] > max_bits_per_symbol):
            raise ValueError("Dataset Qm exceeds max_bits_per_symbol.")
        if not np.all(np.isin(self.metadata["qm"], (2, 4, 6, 8, 10))):
            raise ValueError("Dataset Qm must be one of 2, 4, 6, 8, or 10.")
        if np.any(self.metadata["num_rbs"] <= 0):
            raise ValueError("num_rbs must be positive.")
        if np.any(~np.isfinite(self.metadata["code_rate"])) or np.any(
            (self.metadata["code_rate"] <= 0) | (self.metadata["code_rate"] > 1)
        ):
            raise ValueError("code_rate must be finite and in (0,1].")
        if np.any(~np.isfinite(self.metadata["noise_var"])) or np.any(
            self.metadata["noise_var"] <= 0
        ):
            raise ValueError("noise_var must be finite and positive.")
        if np.any(self.metadata["num_rbs"] * 12 > np.repeat(
            [shard.max_subcarriers for shard in self.shards],
            [shard.count for shard in self.shards],
        )):
            raise ValueError("num_rbs exceeds the stored subcarrier dimension.")

    def __len__(self) -> int:
        """返回所有 HDF5 分片累计的总样本数。"""
        return int(self.offsets[-1])

    def __getstate__(self):
        """在多进程 DataLoader fork/spawn 序列化前清空 HDF5 句柄，确保每个工作进程独立打开文件。"""
        state = self.__dict__.copy()
        state["_handles"] = OrderedDict()
        return state

    def clone(
        self,
        *,
        include_baselines: bool | None = None,
        rdcc_nbytes: int | None = None,
        max_open_files: int | None = None,
    ) -> "MatlabH5Dataset":
        """零开销克隆共享分片元数据的数据集视图，用于训练与验证分离读取策略。

        Args:
            include_baselines: 可选覆盖是否读取 ``channel_est`` 与 ``traditional_eq``。
            rdcc_nbytes: 可选覆盖 HDF5 块缓存大小（字节）。
            max_open_files: 可选覆盖单进程 LRU 最大句柄数。

        Returns:
            共享分片元信息与偏移表、但拥有独立空句柄缓存的新 ``MatlabH5Dataset`` 实例。
        """
        cloned = self.__class__.__new__(self.__class__)
        cloned.__dict__.update(self.__dict__)
        cloned._handles = OrderedDict()
        if include_baselines is not None:
            cloned.include_baselines = bool(include_baselines)
        if rdcc_nbytes is not None:
            cloned.rdcc_nbytes = int(rdcc_nbytes)
        if max_open_files is not None:
            cloned.max_open_files = int(max_open_files)
        return cloned

    def close(self) -> None:
        """关闭当前进程内缓存的所有 HDF5 文件句柄。"""
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def _handle(self, path: Path) -> h5py.File:
        """按分片路径通过 LRU 缓存惰性获取或打开只读 SWMR HDF5 文件句柄。"""
        handle = self._handles.get(path)
        if handle is not None:
            self._handles.move_to_end(path)
            return handle
        # 达到单进程句柄上限时淘汰最久未使用的分片，避免多 worker 场景耗尽文件描述符或内存。
        while len(self._handles) >= self.max_open_files:
            _, evicted = self._handles.popitem(last=False)
            evicted.close()
        handle = h5py.File(path, "r", swmr=True, rdcc_nbytes=self.rdcc_nbytes)
        self._handles[path] = handle
        return handle

    @staticmethod
    def _read_array(
        dataset: h5py.Dataset,
        sample_index: int,
        axis_order: str,
        num_subcarriers: int | None = None,
    ) -> np.ndarray:
        """按存储轴序直接切片读取单个样本的有效子载波，并转为逻辑维序。"""
        if axis_order == "python":
            if num_subcarriers is not None:
                return np.asarray(dataset[sample_index, :, :num_subcarriers])
            return np.asarray(dataset[sample_index])
        # MATLAB 导出的数据将逻辑 [N, S, K, ...] 反转存储为 [..., K, S, N]，
        # 直接在 HDF5 层切片 :num_subcarriers 可避免把混桶分片中的无效零填充读入内存。
        if num_subcarriers is not None:
            stored = np.asarray(dataset[..., :num_subcarriers, :, sample_index])
        else:
            stored = np.asarray(dataset[..., sample_index])
        return stored.transpose(tuple(reversed(range(stored.ndim))))

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """按全局索引读取单个样本，裁剪至有效子载波并补齐比特维度。

        Args:
            index: 全局样本索引（支持负索引）。

        Returns:
            包含网格输入张量、可选目标/基线张量、标量元数据及 ``sample_index`` 的字典。

        Raises:
            IndexError: 当索引超出 ``[0, len(self))`` 范围时抛出。
        """
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = bisect.bisect_right(self.offsets, index) - 1
        shard = self.shards[shard_index]
        local_index = int(index - self.offsets[shard_index])
        handle = self._handle(shard.path)
        num_subcarriers = int(self.metadata["num_rbs"][index]) * 12

        result: dict[str, Tensor] = {}
        names = ["rx_grid", "dmrs_grid", "dmrs_mask", "data_mask"]
        if self.require_targets:
            names.extend(("tx_symbols", "coded_bits"))
        if self.require_targets and self.has_ideal_channel:
            names.append("ideal_channel")
        if self.include_baselines:
            if self.has_channel_est:
                names.append("channel_est")
            if self.has_traditional_eq:
                names.append("traditional_eq")
        for name in names:
            value = self._read_array(
                handle[name], local_index, shard.axis_order, num_subcarriers
            )
            if name in {"data_mask", "dmrs_mask"}:
                if value.dtype != np.bool_:
                    value = value.astype(np.bool_, copy=False)
                result[name] = torch.from_numpy(np.ascontiguousarray(value))
            else:
                if value.dtype != np.float32:
                    value = value.astype(np.float32, copy=False)
                result[name] = torch.from_numpy(np.ascontiguousarray(value))

        bit_width = result.get("coded_bits", torch.empty(0)).shape[-1]
        if self.require_targets and bit_width < self.max_bits_per_symbol:
            # 将不同 Qm 的编码比特张量统一右侧补零到 max_bits_per_symbol，以便任意批次拼接。
            padding = self.max_bits_per_symbol - bit_width
            result["coded_bits"] = torch.nn.functional.pad(
                result["coded_bits"], (0, padding)
            )
        for name in METADATA_FIELDS:
            dtype = torch.float32 if name in {"code_rate", "noise_var"} else torch.long
            result[name] = torch.tensor(self.metadata[name][index], dtype=dtype)
        for name in OPTIONAL_METADATA_FIELDS:
            if name in self.metadata:
                result[name] = torch.tensor(self.metadata[name][index], dtype=torch.float32)
        result["sample_index"] = torch.tensor(index, dtype=torch.long)
        return result


def padded_collate(samples: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
    """按批内最大 OFDM 符号数与子载波数零填充并堆叠成批张量字典。

    Args:
        samples: 由 ``MatlabH5Dataset.__getitem__`` 返回的样本字典序列。

    Returns:
        已沿第 0 维堆叠的批张量字典；各网格数组在符号轴与子载波轴上对齐到批内最大值。

    Raises:
        ValueError: 当传入空样本列表时抛出。
    """
    if not samples:
        raise ValueError("Cannot collate an empty batch.")
    max_symbols = max(int(sample["rx_grid"].shape[0]) for sample in samples)
    max_subcarriers = max(int(sample["rx_grid"].shape[1]) for sample in samples)
    result: dict[str, Tensor] = {}
    array_names = set(ARRAY_FIELDS).intersection(samples[0])
    for name in array_names:
        tail = samples[0][name].shape[2:]
        dtype = samples[0][name].dtype
        padded = torch.zeros(
            (len(samples), max_symbols, max_subcarriers, *tail), dtype=dtype
        )
        for position, sample in enumerate(samples):
            value = sample[name]
            padded[position, : value.shape[0], : value.shape[1]] = value
        result[name] = padded
    for name in (*METADATA_FIELDS, *OPTIONAL_METADATA_FIELDS, "sample_index"):
        if name in samples[0]:
            result[name] = torch.stack([sample[name] for sample in samples])
    return result


class ResourceGridBatchSampler(Sampler[list[int]]):
    """按 ``(num_symbols, num_rbs)`` 分桶组批的采样器，支持固定批大小或动态 RB 预算。

    当配置 ``max_rbs_per_batch`` 时，各带宽桶按 ``max_rbs_per_batch // effective_rbs``
    自动缩放批大小，使每批的有效时频资源单元总量与显存占用大致恒定；同时支持在训练
    启动前按 GPU 显存校准预算，或在运行期发生 OOM 回退时动态下调预算。
    """

    def __init__(
        self,
        dataset: MatlabH5Dataset,
        indices: Sequence[int] | np.ndarray,
        batch_size: int,
        shuffle: bool,
        seed: int = 0,
        drop_last: bool = False,
        max_rbs_per_batch: int | None = None,
        max_batch_size: int | None = None,
    ) -> None:
        """按给定索引子集构造资源网格分桶采样器。

        Args:
            dataset: 源数据集实例，从中读取 ``num_rbs`` 元数据及分片 OFDM 符号数用于分桶。
            indices: 允许采样的样本索引列表（如训练集或验证集索引）。
            batch_size: 未启用 ``max_rbs_per_batch`` 时的固定小批次样本上限。
            shuffle: 是否在每轮内打乱桶内样本顺序及最终批顺序。
            seed: 基础随机种子，结合 ``epoch`` 保证训练可复现。
            drop_last: 为 True 时丢弃每个桶末尾不足当前桶批大小的余批。
            max_rbs_per_batch: 可选的单批总 RB 预算（按数据集最大 OFDM 符号数折算，例如
                14 符号下 ``1200`` 表示 273 RB 用 4、52 RB 用 23），为 ``None`` 时退回
                固定 ``batch_size`` 模式。
            max_batch_size: 启用动态 RB 预算时的单批样本数上限（如 ``128``），防止极小
                RB 桶批大小过大影响梯度更新频次。

        Raises:
            ValueError: 当 ``batch_size``、``max_rbs_per_batch`` 或 ``max_batch_size``
                为非正数时抛出。
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if max_rbs_per_batch is not None and max_rbs_per_batch <= 0:
            raise ValueError("max_rbs_per_batch must be positive.")
        if max_batch_size is not None and max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive.")
        self.batch_size = int(batch_size)
        self.max_rbs_per_batch = (
            int(max_rbs_per_batch) if max_rbs_per_batch is not None else None
        )
        self.max_batch_size = (
            int(max_batch_size) if max_batch_size is not None else None
        )
        self.shuffle = shuffle
        self.seed = int(seed)
        self.drop_last = drop_last
        self.epoch = 0
        self.buckets: dict[int, np.ndarray] = {}
        self._shape_buckets: dict[tuple[int, int], np.ndarray] = {}

        values = np.asarray(indices, dtype=np.int64)
        sample_rbs = dataset.metadata["num_rbs"][values]
        # 从分片元信息展开每个样本的 OFDM 符号数，用于混符号分片下按 (S, num_rbs) 精确分桶。
        all_symbols = np.repeat(
            np.asarray([shard.num_symbols for shard in dataset.shards], dtype=np.int64),
            np.asarray([shard.count for shard in dataset.shards], dtype=np.int64),
        )
        sample_symbols = all_symbols[values]
        self.max_symbols = int(sample_symbols.max()) if len(sample_symbols) else 14
        self.max_num_rbs = int(sample_rbs.max()) if len(sample_rbs) else 1
        self._distinct_symbols = tuple(sorted(int(s) for s in np.unique(sample_symbols)))

        for num_rbs in np.unique(sample_rbs):
            selected = values[sample_rbs == num_rbs]
            self.buckets[int(num_rbs)] = selected
        for num_symbols in self._distinct_symbols:
            sym_mask = sample_symbols == num_symbols
            for num_rbs in np.unique(sample_rbs[sym_mask]):
                selected = values[sym_mask & (sample_rbs == num_rbs)]
                self._shape_buckets[(int(num_symbols), int(num_rbs))] = selected

    def bucket_batch_size(
        self, num_rbs: int, num_symbols: int | None = None
    ) -> int:
        """计算指定 RB 档位（及可选 OFDM 符号数）对应的有效批大小。

        当数据集内所有分片符号数一致时，退化为 ``max_rbs_per_batch // num_rbs``；
        当存在不同符号数分片时，按 ``num_symbols / max_symbols`` 折算等效 RB 开销，
        使短时隙桶获得更大批大小而不突破显存上限。

        Args:
            num_rbs: 当前桶的 RB 分配数量。
            num_symbols: 可选当前桶的 OFDM 符号数；为 ``None`` 时按 ``max_symbols`` 计。

        Returns:
            该桶的单批样本上限（至少为 1）。
        """
        if self.max_rbs_per_batch is None:
            return self.batch_size
        rbs = max(1, int(num_rbs))
        if num_symbols is None or len(self._distinct_symbols) <= 1:
            size = max(1, self.max_rbs_per_batch // rbs)
        else:
            symbols = max(1, int(num_symbols))
            # 用整除形式 floor(budget * max_symbols / (rbs * symbols)) 避免浮点误差。
            size = max(1, (self.max_rbs_per_batch * self.max_symbols) // (rbs * symbols))
        if self.max_batch_size is not None:
            size = min(size, self.max_batch_size)
        return size

    def update_budget(
        self,
        *,
        max_rbs_per_batch: int | None = None,
        max_batch_size: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        """在轮次间动态更新采样器的 RB 预算或批大小上限。

        Args:
            max_rbs_per_batch: 新的单批总 RB 预算；传入正整数时启用或更新动态预算。
            max_batch_size: 可选新的单批最大样本数上限。
            batch_size: 可选新的固定批大小（仅在未启用动态预算时生效）。

        Raises:
            ValueError: 任一传入参数为非正数时抛出。
        """
        if max_rbs_per_batch is not None:
            if max_rbs_per_batch <= 0:
                raise ValueError("max_rbs_per_batch must be positive.")
            self.max_rbs_per_batch = int(max_rbs_per_batch)
        if max_batch_size is not None:
            if max_batch_size <= 0:
                raise ValueError("max_batch_size must be positive.")
            self.max_batch_size = int(max_batch_size)
        if batch_size is not None:
            if batch_size <= 0:
                raise ValueError("batch_size must be positive.")
            self.batch_size = int(batch_size)

    def scale_budget(self, factor: float) -> int:
        """按比例缩放当前动态 RB 预算（或固定批大小），用于 OOM 后自动退避。

        Args:
            factor: 缩放系数，须位于 ``(0, 1]``。

        Returns:
            更新后的 ``max_rbs_per_batch``（动态模式）或 ``batch_size``（固定模式）。

        Raises:
            ValueError: ``factor`` 不在 ``(0, 1]`` 范围内时抛出。
        """
        if factor <= 0.0 or factor > 1.0:
            raise ValueError("factor must be in (0, 1].")
        if self.max_rbs_per_batch is not None:
            new_budget = max(1, int(self.max_rbs_per_batch * factor))
            if factor < 1.0 and new_budget == self.max_rbs_per_batch and new_budget > 1:
                new_budget -= 1
            self.max_rbs_per_batch = new_budget
            return self.max_rbs_per_batch
        new_bs = max(1, int(self.batch_size * factor))
        if factor < 1.0 and new_bs == self.batch_size and new_bs > 1:
            new_bs -= 1
        self.batch_size = new_bs
        return self.batch_size

    def describe_buckets(self) -> dict[int, int]:
        """返回每个 RB 档位在最大符号数下的有效批大小映射，便于训练启动日志核查。"""
        return {
            num_rbs: self.bucket_batch_size(num_rbs)
            for num_rbs in sorted(self.buckets)
        }

    def set_epoch(self, epoch: int) -> None:
        """更新当前轮次编号，使各 epoch 产生确定但不同的乱序批序列。"""
        self.epoch = int(epoch)

    def __iter__(self):
        """生成每批仅包含相同 ``(num_symbols, num_rbs)`` 样本的索引列表迭代器。

        Yields:
            按当前桶批大小切分出的样本索引列表。
        """
        rng = np.random.default_rng(self.seed + self.epoch)
        batches: list[list[int]] = []
        for num_symbols, num_rbs in sorted(self._shape_buckets):
            values = self._shape_buckets[(num_symbols, num_rbs)].copy()
            if self.shuffle:
                rng.shuffle(values)
            bucket_bs = self.bucket_batch_size(num_rbs, num_symbols=num_symbols)
            stop = (
                len(values)
                if not self.drop_last
                else len(values) - len(values) % bucket_bs
            )
            for start in range(0, stop, bucket_bs):
                batch = values[start : start + bucket_bs]
                if len(batch) == bucket_bs or not self.drop_last:
                    batches.append(batch.tolist())
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        """返回单个 epoch 产出的总批次数。"""
        if self.drop_last:
            return sum(
                len(values) // self.bucket_batch_size(num_rbs, num_symbols=num_symbols)
                for (num_symbols, num_rbs), values in self._shape_buckets.items()
            )
        return sum(
            (
                len(values)
                + self.bucket_batch_size(num_rbs, num_symbols=num_symbols)
                - 1
            )
            // self.bucket_batch_size(num_rbs, num_symbols=num_symbols)
            for (num_symbols, num_rbs), values in self._shape_buckets.items()
        )
