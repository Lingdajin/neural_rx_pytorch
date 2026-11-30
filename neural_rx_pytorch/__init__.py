"""面向 2x2 MIMO 5G NR PDSCH 的 PyTorch 神经接收机核心包。"""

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
