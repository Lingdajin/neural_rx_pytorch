"""2x2 MIMO 5G NR PDSCH 神经接收机 PyTorch 核心包。

集中导出配置读取、流式 HDF5 数据集、分桶批采样、变长补零整理函数以及
联合 DM-RS 神经接收机主模型，供训练、验证与推理脚本统一导入。
"""

from .config import load_config
from .data import MatlabH5Dataset, ResourceGridBatchSampler, padded_collate
from .model import NeuralPDSCHReceiver

__all__ = [
    "MatlabH5Dataset",
    "NeuralPDSCHReceiver",
    "ResourceGridBatchSampler",
    "load_config",
    "padded_collate",
]

