"""Construct the receiver described by a run configuration."""

from typing import Any

from .lstm_receiver import RBLSTMReceiver
from .model import NeuralPDSCHReceiver


def build_receiver(config: dict[str, Any]) -> RBLSTMReceiver | NeuralPDSCHReceiver:
    options = dict(config)
    # Configurations saved by the original convolutional receiver have no tag.
    architecture = options.pop("architecture", NeuralPDSCHReceiver.architecture)
    if architecture == RBLSTMReceiver.architecture:
        return RBLSTMReceiver(**options)
    if architecture == NeuralPDSCHReceiver.architecture:
        return NeuralPDSCHReceiver(**options)
    raise ValueError(f"Unknown receiver architecture: {architecture!r}")
