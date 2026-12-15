"""Full training interfaces for HyperNix SLMs."""
from . import train

FullTrainConfig = train.FullTrainConfig
FullTrainResult = train.FullTrainResult

__all__ = ["FullTrainConfig", "FullTrainResult", "train"]
