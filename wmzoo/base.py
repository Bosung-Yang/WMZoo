"""Common interface for all watermarking methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def check_image(img):
    if (not isinstance(img, np.ndarray) or img.dtype != np.uint8
            or img.ndim != 3 or img.shape[2] != 3 or not img.size):
        raise ValueError("Expected a nonempty HxWx3 RGB uint8 NumPy array")


def _bits(msg, nbits):
    values = np.asarray(msg)
    if values.shape != (nbits,) or not np.isin(values, [0, 1]).all():
        raise ValueError(f"Expected a vector of {nbits} binary values")
    return values.astype(bool, copy=False)


@dataclass
class Detection:
    """Output of a detector on one image.

    bits  : hard decoded message (bool array) for multi-bit methods, else None
    soft  : signed per-bit evidence (>0 means bit 1), same length as bits, optional
    score : method-specific detection statistic, higher = more likely watermarked.
            For multi-bit methods, use bit_accuracy against a reference message.
    """

    bits: np.ndarray | None = None
    soft: np.ndarray | None = None
    score: float | None = None

    def bit_accuracy(self, reference: np.ndarray) -> float:
        """Fraction of correctly decoded bits against the original message."""
        if self.bits is None:
            raise ValueError("This detection has a score only")
        return float(np.mean(self.bits == _bits(reference, len(self.bits))))


class WatermarkMethod:
    """Base class.

    kind = "posthoc"   : implements embed(img, msg) -> img
    kind = "generative": implements generate(prompt, seed, msg) -> (wm_img, clean_img)
    Both implement detect(img) -> Detection.

    Images are uint8 HxWx3 RGB numpy arrays. Messages are bool arrays of length nbits
    (nbits = 0 for zero-bit schemes such as Tree-Ring and DFT Circle).
    """

    name: str = "base"
    kind: str = "posthoc"
    nbits: int = 0

    def random_message(self, seed: int | None = None) -> np.ndarray | None:
        """Sample a matching payload, or None for a zero-bit method."""
        if self.nbits == 0:
            return None
        return np.random.default_rng(seed).integers(0, 2, self.nbits, dtype=bool)

    def _message(self, msg):
        return _bits(msg, self.nbits)

    def embed(self, img: np.ndarray, msg: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def generate(self, prompt: str, seed: int, msg: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def detect(self, img: np.ndarray) -> Detection:
        raise NotImplementedError

    def info(self) -> dict:
        return {"name": self.name, "kind": self.kind, "nbits": self.nbits}


def to_tensor01(img: np.ndarray, device=None):
    import torch

    check_image(img)
    img = np.ascontiguousarray(img)
    if not img.flags.writeable:
        img = img.copy()
    t = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    return t.to(device) if device is not None else t


def to_uint8(t) -> np.ndarray:
    """(1,3,H,W) or (3,H,W) float tensor in [0,1] -> uint8 HxWx3."""
    if t.dim() == 4:
        t = t[0]
    return (t.detach().float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())
