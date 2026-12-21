"""2x2 MIMO 5G NR PDSCH 神经接收机 PyTorch 核心包。

集中导出配置读取、流式 HDF5 数据集、分桶批采样、变长补零整理函数、
默认三轴 BiLSTM（含 V5 精准局部混合卷积）接收机（``AxialRBLSTMReceiver``）、
历史卷积接收机（``NeuralPDSCHReceiver``）以及架构工厂工具，供训练、验证与推理脚本统一导入。
"""

from .config import (
    get_preset_config_path,
    load_config,
    loads_json5,
    resolve_runtime_config,
)
from .data import MatlabH5Dataset, ResourceGridBatchSampler, padded_collate
from .engine import verify_amp_fp32_consistency
from .lstm_receiver import AXIAL_RBLSTM_ARCHITECTURE, AxialRBLSTMReceiver
from .model import NeuralPDSCHReceiver
from .receivers import (
    DEFAULT_ARCHITECTURE,
    LEGACY_CNN_ARCHITECTURE,
    MODEL_ALIASES,
    MODEL_CLI_CHOICES,
    SUPPORTED_ARCHITECTURES,
    adapt_model_config,
    build_receiver,
    default_model_config,
    get_model_architecture,
    normalize_architecture,
    resolve_architecture,
)
from .sth import (
    DEFAULT_STH_INIT_NOISE_SCALE,
    DEFAULT_STH_MAX_SIGMA2_RATIO,
    DEFAULT_STH_RESIDUAL_WEIGHT,
    ResidualSoftThresholding,
    STHSymbolHead,
    default_sth_max_sigma2,
    default_sth_sigma2,
    qam_pam_levels,
)

__all__ = [
    "AXIAL_RBLSTM_ARCHITECTURE",
    "AxialRBLSTMReceiver",
    "DEFAULT_ARCHITECTURE",
    "DEFAULT_STH_INIT_NOISE_SCALE",
    "DEFAULT_STH_MAX_SIGMA2_RATIO",
    "DEFAULT_STH_RESIDUAL_WEIGHT",
    "LEGACY_CNN_ARCHITECTURE",
    "MODEL_ALIASES",
    "MODEL_CLI_CHOICES",
    "MatlabH5Dataset",
    "NeuralPDSCHReceiver",
    "ResidualSoftThresholding",
    "ResourceGridBatchSampler",
    "STHSymbolHead",
    "SUPPORTED_ARCHITECTURES",
    "adapt_model_config",
    "build_receiver",
    "default_model_config",
    "default_sth_max_sigma2",
    "default_sth_sigma2",
    "get_model_architecture",
    "get_preset_config_path",
    "load_config",
    "loads_json5",
    "normalize_architecture",
    "padded_collate",
    "qam_pam_levels",
    "resolve_architecture",
    "resolve_runtime_config",
    "verify_amp_fp32_consistency",
]
