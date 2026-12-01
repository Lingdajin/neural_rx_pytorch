"""确定性分层训练/验证/测试集划分与数据集指纹校验模块。

按 ``(mcs_index, qm, num_rbs)`` 及（在离散 SNR 扫描条件下）``snr_db`` 进行分层抽样，
将划分索引、模式版本号与数据分片 SHA-256 指纹写入 ``splits.npz``，防止断点续训
或测试评估时发生数据版本错配或样本泄漏。
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .data import MatlabH5Dataset

SPLIT_SCHEMA_VERSION = 2


def dataset_fingerprint(dataset: MatlabH5Dataset) -> str:
    """根据各 HDF5 分片的路径、样本数、文件大小和修改时间戳生成 SHA-256 指纹。

    Args:
        dataset: 已打开元数据校验的 ``MatlabH5Dataset`` 实例。

    Returns:
        十六进制 SHA-256 摘要字符串；分片顺序、数量或文件状态变化均会改变该值。
    """
    description = [
        {
            "path": str(shard.path),
            "count": shard.count,
            "size": shard.path.stat().st_size,
            "mtime_ns": shard.path.stat().st_mtime_ns,
        }
        for shard in dataset.shards
    ]
    encoded = json.dumps(description, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_stratified_splits(
    dataset: MatlabH5Dataset,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """按通信配置组合确定性地将数据集划分为训练、验证与测试索引集合。

    Args:
        dataset: 源数据集实例，需包含 ``mcs_index``、``qm``、``num_rbs`` 等元数据。
        train_fraction: 训练集比例，须非负且三者之和为 1。
        validation_fraction: 验证集比例，须非负且三者之和为 1。
        test_fraction: 测试集比例，须非负且三者之和为 1。
        seed: 控制分组内打乱与最终索引随机排列的随机数种子。

    Returns:
        包含 ``"train"``、``"validation"`` 和 ``"test"`` 三个 ``int64`` 索引数组的字典。

    Raises:
        ValueError: 当划分比例存在负数或总和不为 1，或内部完整性检查失败时抛出。
    """
    fractions = np.asarray(
        [train_fraction, validation_fraction, test_fraction], dtype=np.float64
    )
    if np.any(fractions < 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("Split fractions must be non-negative and sum to one.")
    rng = np.random.default_rng(seed)
    base_groups: dict[tuple[int, int, int], list[int]] = {}
    for index, key in enumerate(
        zip(
            dataset.metadata["mcs_index"],
            dataset.metadata["qm"],
            dataset.metadata["num_rbs"],
        )
    ):
        base_groups.setdefault(
            (int(key[0]), int(key[1]), int(key[2])), []
        ).append(index)

    # 离散 SNR 扫描点应均匀出现在各划分中；若 SNR 为连续随机采样，则单点重复数不足，
    # 因此仅在每个 SNR 子组都能填满全部非空划分时，才把 snr_db 纳入分层键。
    groups: list[list[int]] = []
    snr_values = dataset.metadata.get("snr_db")
    required_group_size = int(np.count_nonzero(fractions))
    for indices in base_groups.values():
        if snr_values is None:
            groups.append(indices)
            continue
        by_snr: dict[float, list[int]] = {}
        for index in indices:
            by_snr.setdefault(float(snr_values[index]), []).append(index)
        if len(by_snr) > 1 and min(map(len, by_snr.values())) >= required_group_size:
            groups.extend(by_snr.values())
        else:
            groups.append(indices)
    output: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for indices in groups:
        values = np.asarray(indices, dtype=np.int64)
        rng.shuffle(values)
        count = len(values)
        validation_count = int(round(count * validation_fraction))
        test_count = int(round(count * test_fraction))
        # 当小组至少有 3 个样本且对应比例为正时，保证验证/测试集至少各分得 1 条样本。
        if count >= 3 and validation_fraction > 0:
            validation_count = max(1, validation_count)
        if count >= 3 and test_fraction > 0:
            test_count = max(1, test_count)
        # 防止四舍五入与保底逻辑挤占训练集，确保至少保留 1 条训练样本。
        if validation_count + test_count >= count:
            overflow = validation_count + test_count - count + 1
            test_count = max(0, test_count - overflow)
        train_stop = count - validation_count - test_count
        validation_stop = train_stop + validation_count
        output["train"].extend(values[:train_stop])
        output["validation"].extend(values[train_stop:validation_stop])
        output["test"].extend(values[validation_stop:])
    result = {
        name: rng.permutation(np.asarray(indices, dtype=np.int64))
        for name, indices in output.items()
    }
    validate_splits(result, len(dataset))
    return result


def validate_splits(splits: dict[str, np.ndarray], dataset_length: int) -> None:
    """校验划分字典不存在缺失、重复、越界或跨集合重叠的样本索引。

    Args:
        splits: 包含 ``"train"``、``"validation"``、``"test"`` 的索引数组字典。
        dataset_length: 数据集总样本数，用于检查全覆盖与边界合法性。

    Raises:
        ValueError: 当划分键集合不正确、索引越界、存在重复重叠或未覆盖全部样本时抛出。
    """
    expected = {"train", "validation", "test"}
    if set(splits) != expected:
        raise ValueError(f"Split names must be {sorted(expected)}.")
    arrays = [np.asarray(splits[name], dtype=np.int64) for name in sorted(expected)]
    merged = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.int64)
    if np.any(merged < 0) or np.any(merged >= dataset_length):
        raise ValueError("Split file contains an out-of-range sample index.")
    if len(np.unique(merged)) != len(merged):
        raise ValueError("Train/validation/test splits overlap or contain duplicates.")
    if len(merged) != dataset_length:
        raise ValueError(
            f"Splits cover {len(merged)} of {dataset_length} dataset samples."
        )


def split_statistics(
    splits: dict[str, np.ndarray], dataset: MatlabH5Dataset
) -> dict[str, object]:
    """统计并返回可审计的各通信场景样本划分明细报告。

    Args:
        splits: 已划分好的索引字典。
        dataset: 对应的源数据集实例。

    Returns:
        包含模式版本、总样本统计、场景数量及逐 ``(mcs_index, qm, num_rbs, snr_db)``
        计数明细的字典，可直接序列化为 JSON 报告。
    """
    validate_splits(splits, len(dataset))
    snr = dataset.metadata.get("snr_db")

    def key(index: int) -> tuple[int, int, int, float | None]:
        """提取单个样本用于分组统计的场景四元组键。"""
        return (
            int(dataset.metadata["mcs_index"][index]),
            int(dataset.metadata["qm"][index]),
            int(dataset.metadata["num_rbs"][index]),
            None if snr is None else float(snr[index]),
        )

    counts = {
        name: Counter(key(int(index)) for index in indices)
        for name, indices in splits.items()
    }
    scenario_keys = sorted(
        set().union(*(counter.keys() for counter in counts.values())),
        key=lambda value: (value[0], value[1], value[2], float("-inf") if value[3] is None else value[3]),
    )
    return {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "samples": {name: int(len(indices)) for name, indices in splits.items()},
        "scenario_count": len(scenario_keys),
        "scenarios": [
            {
                "mcs_index": scenario[0],
                "qm": scenario[1],
                "num_rbs": scenario[2],
                "snr_db": scenario[3],
                **{name: counts[name][scenario] for name in ("train", "validation", "test")},
            }
            for scenario in scenario_keys
        ],
    }


def save_splits(
    splits: dict[str, np.ndarray], dataset: MatlabH5Dataset, path: str | Path
) -> None:
    """将划分索引与数据集指纹压缩保存为 ``.npz`` 文件。

    Args:
        splits: 包含 ``"train"``、``"validation"``、``"test"`` 的索引数组字典。
        dataset: 源数据集实例，用于写入长度与分片指纹。
        path: 输出 ``.npz`` 文件路径。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **splits,
        dataset_length=np.asarray([len(dataset)], dtype=np.int64),
        fingerprint=np.asarray([dataset_fingerprint(dataset)]),
        split_schema_version=np.asarray([SPLIT_SCHEMA_VERSION], dtype=np.int64),
    )


def load_splits(path: str | Path, dataset: MatlabH5Dataset) -> dict[str, np.ndarray]:
    """读取并校验已保存的数据集划分文件是否与当前数据集完全一致。

    Args:
        path: 划分文件（``splits.npz``）路径。
        dataset: 当前加载的数据集，用于核对长度与分片指纹。

    Returns:
        校验通过的 ``"train"``、``"validation"``、``"test"`` 索引字典。

    Raises:
        ValueError: 当划分文件模式版本过期、数据集总长度不一致或分片指纹不匹配时抛出。
    """
    # 禁用 pickle 以确保仅读取纯数值/字符串数组，防止加载不可信对象。
    with np.load(path, allow_pickle=False) as stored:
        version = int(stored["split_schema_version"][0]) if "split_schema_version" in stored else 1
        if version != SPLIT_SCHEMA_VERSION:
            raise ValueError(
                f"Split file uses schema {version}, but schema {SPLIT_SCHEMA_VERSION} is required. "
                "Create a new output directory (or remove splits.npz) to regenerate the "
                "MCS/Qm/RB/SNR-stratified split."
            )
        expected_length = int(stored["dataset_length"][0])
        expected_fingerprint = str(stored["fingerprint"][0])
        if expected_length != len(dataset) or expected_fingerprint != dataset_fingerprint(dataset):
            raise ValueError("Split file belongs to a different dataset version.")
        result = {
            name: np.asarray(stored[name], dtype=np.int64)
            for name in ("train", "validation", "test")
        }
        validate_splits(result, len(dataset))
        return result
