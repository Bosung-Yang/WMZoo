"""ONNX and signal-domain methods with CPU inference."""

import numpy as np

from .base import Detection, WatermarkMethod, _bits, check_image
from ._resources import METHODS


def _cpu(device):
    if device is not None and str(device) != "cpu":
        raise ValueError("Select device='cpu' for this backend")


class StegaStamp(WatermarkMethod):
    """100 raw channels of the WAVES StegaStamp graph."""

    name = "stega_stamp"
    nbits = 100

    def __init__(self, files, device=None):
        _cpu(device)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(files.path("stega_stamp.onnx")),
                                            sess_options=options, providers=["CPUExecutionProvider"])

    def _run(self, image, secret, output):
        import cv2

        check_image(image)
        resized = cv2.resize(image, (400, 400))
        inputs = {"image": resized[None].astype(np.float32) / 255, "secret": secret[None].astype(np.float32)}
        values, = self.session.run([output], inputs)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite output from StegaStamp")
        return resized, values[0]

    def embed(self, img, msg):
        import cv2

        resize, encoded = self._run(img, self._message(msg), "stegastamp")
        change = np.rint(encoded.clip(0, 1) * 255) - resize
        return np.rint(img + cv2.resize(change, img.shape[1::-1])).clip(0, 255).astype(np.uint8)

    def detect(self, img):
        _, decoded = self._run(img, np.zeros(self.nbits), "decoded")
        return Detection(bits=(decoded.reshape(self.nbits) > 0.5))


class Signal(WatermarkMethod):
    """Use a caller-supplied binary key or a reproducible example key."""

    def __init__(self, files, *, device=None, key=None):
        _cpu(device)
        self.name = files.name
        self.nbits = METHODS[self.name][0]
        length = {"dct_marker": 256, "dft_circle": 200, "dwt_svm": 512}[self.name]
        if key is None:
            key = np.random.default_rng(0).integers(2, size=length)
        self.key = _bits(key, length).astype(np.int64)
        if self.key.min() == self.key.max():
            raise ValueError("The key must contain both zeros and ones")
        # DFT strength sampling in this revision uses x as the row index.
        # Use image[y, x] to avoid empty regions on non-square inputs.
        fixes = ()
        if self.name == "dft_circle":
            fixes = tuple((f"img_y[x{i} - 1:x{i} + 2, y{i} - 1:y{i} + 2]",
                           f"img_y[y{i} - 1:y{i} + 2, x{i} - 1:x{i} + 2]") for i in (1, 2))
        code = files.module(next(iter(files.files)), edits=fixes)
        if self.name == "dct_marker":
            self.engine = code.DCTMarker(code.DCTMarkerParams())
        elif self.name == "dwt_svm":
            self.engine = code.DWTSVMMarker(threshold=56)
        else:
            self.engine = code.DFTMarker()

    def _image(self, rgb):
        check_image(rgb)
        h, w = rgb.shape[:2]
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        if self.name == "dft_circle" and min(h, w) < 132:
            raise ValueError("DFT Circle needs at least 132 pixels per side")
        if self.name == "dwt_svm":
            bgr = np.pad(bgr, ((0, -h % 8), (0, -w % 8), (0, 0)), mode="edge")
        return bgr

    def embed(self, img, msg):
        bgr = self._image(img)
        if self.name == "dft_circle":
            if msg is not None:
                raise ValueError("DFT Circle accepts msg=None")
            out = self.engine.embed(bgr, self.key, alpha=600)
        elif self.name == "dct_marker":
            symbols = np.where(self._message(msg), 1, -1)
            out = self.engine.embed_wm(bgr, symbols, 2 * self.key - 1)
        else:
            out = self.engine.embed(bgr, self._message(msg).astype(np.int64), self.key)
        check_image(out)
        return np.ascontiguousarray(out[:img.shape[0], :img.shape[1], ::-1])

    def detect(self, img):
        bgr = self._image(img)
        if self.name == "dft_circle":
            score = float(self.engine.extract(bgr, self.key))
            if not np.isfinite(score):
                raise ValueError("DFT Circle correlation is undefined for this input")
            return Detection(score=score)
        if self.name == "dct_marker":
            return Detection(bits=self._message(self.engine.extract_wm(bgr, 2 * self.key - 1) > 0))
        return Detection(bits=self._message(self.engine.extract(bgr, self.key)))
