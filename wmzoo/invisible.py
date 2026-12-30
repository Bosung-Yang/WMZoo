"""CPU adapters for invisible-watermark's image API."""

import cv2
import numpy as np
from imwatermark import WatermarkDecoder, WatermarkEncoder

from .base import Detection, WatermarkMethod, check_image

_METHODS = {"dwtdct": "dwtDct", "dwtdctsvd": "dwtDctSvd", "rivagan": "rivaGan"}


class InvisibleWatermark(WatermarkMethod):
    def __init__(self, name: str, nbits: int):
        if not isinstance(nbits, int) or isinstance(nbits, bool) or nbits < 1:
            raise ValueError("nbits must be a positive integer")
        if name == "rivagan":
            if nbits != 32:
                raise ValueError("RivaGAN requires exactly 32 bits")
            import onnxruntime  # noqa: F401 - report a missing extra at load time

            WatermarkEncoder.loadModel()
        self.name = name
        self.method = _METHODS[name]
        self.nbits = nbits

    def _bgr(self, img):
        check_image(img)
        h, w = img.shape[:2]
        if h * w < 256 * 256:
            raise ValueError("invisible-watermark requires at least 65,536 pixels")
        if self.name != "rivagan" and (h // 8) * (w // 8) < self.nbits:
            raise ValueError("Image has fewer 8x8 blocks than message bits")
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def embed(self, img: np.ndarray, msg: np.ndarray) -> np.ndarray:
        enc = WatermarkEncoder()
        enc.set_watermark("bits", self._message(msg))
        bgr = enc.encode(self._bgr(img), self.method)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def detect(self, img: np.ndarray) -> Detection:
        dec = WatermarkDecoder("bits", self.nbits)
        bits = dec.decode(self._bgr(img), self.method)
        return Detection(bits=np.asarray(bits, dtype=bool))
