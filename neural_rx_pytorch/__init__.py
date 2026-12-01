"""2x2 MIMO 5G NR PDSCH 神经接收机 PyTorch 核心包。

集中导出配置读取、流式 HDF5 数据集、分桶批采样、变长补零整理函数、
默认路线 B 双轴纯 BiLSTM 接收机（``AxialRBLSTMReceiver``）、历史卷积接收机
（``NeuralPDSCHReceiver``）以及架构工厂工具，供训练、验证与推理脚本统一导入。
"""

from .config import load_config
from .data import MatlabH5Dataset, ResourceGridBatchSampler, padded_collate
from .lstm_receiver import AXIAL_RBLSTM_ARCHITECTURE, AxialRBLSTMReceiver
from .model import NeuralPDSCHReceiver
from .receivers import (
    DEFAULT_ARCHITECTURE,
    LEGACY_CNN_ARCHITECTURE,
    SUPPORTED_ARCHITECTURES,
    build_receiver,
    get_model_architecture,
    resolve_architecture,
)

__all__ = [
    "AXIAL_RBLSTM_ARCHITECTURE",
    "AxialRBLSTMReceiver",
    "DEFAULT_ARCHITECTURE",
    "LEGACY_CNN_ARCHITECTURE",
    "MatlabH5Dataset",
    "NeuralPDSCHReceiver",
    "ResourceGridBatchSampler",
    "SUPPORTED_ARCHITECTURES",
    "build_receiver",
    "get_model_architecture",
    "load_config",
    "padded_collate",
    "resolve_architecture",
]
