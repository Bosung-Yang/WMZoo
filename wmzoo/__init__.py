"""Load image watermarking methods by name."""

from .attacks import attack, list_attacks
from .presets import attack_preset, list_presets
from .base import Detection, WatermarkMethod
from .registry import ModelInfo, list_models, load, model_info

__all__ = ["attack", "attack_preset", "list_attacks", "list_presets",
           "Detection", "ModelInfo", "WatermarkMethod", "list_models", "load", "model_info"]
