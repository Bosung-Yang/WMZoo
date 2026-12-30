"""RGB image distortions. Use attack() to manage validation and a local RNG."""

from collections.abc import Mapping
from functools import partial
from io import BytesIO

import numpy as np

from .base import check_image


def _range(name, x, low=0, high=None):
    if (isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
            or not np.isfinite(x) or x < low or (high is not None and x > high)):
        bounds = f"in [{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be finite and {bounds}")
    return x


def _integer(name, x, low, high):
    if not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(_range(name, x, low, high))


def _kernel(k):
    k = _integer("k", k, 1, 255)
    if k % 2 == 0:
        raise ValueError("k must be odd")
    return k


def _uint8(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _identity(x, rng):
    return x.copy()


def _compress(x, rng, *, format, quality=75):
    from PIL import Image

    stream = BytesIO()
    Image.fromarray(x).save(stream, format, quality=_integer("quality", quality, 1, 100))
    stream.seek(0)
    with Image.open(stream) as decoded:
        return np.array(decoded.convert("RGB"))


def _filter_blocks(channel, mask):
    """Apply a frequency mask independently to each 8x8 block, padding the right and bottom."""
    h, w = channel.shape
    data = np.pad(channel, ((0, -h % 8), (0, -w % 8)), mode="edge")
    blocks = data.reshape(data.shape[0] // 8, 8, -1, 8).transpose(0, 2, 1, 3)
    i = np.arange(8)
    basis = np.cos(np.pi / 8 * (i + .5) * i[:, None]) * .5
    basis[0] /= np.sqrt(2)
    coeff = basis @ blocks @ basis.T
    filtered = basis.T @ (coeff * mask(coeff.shape)) @ basis
    return filtered.transpose(0, 2, 1, 3).reshape(data.shape)[:h, :w]


def _dct(x, rng, *, variant, diagonals=None):
    """Image-space simulations, with final clipping and rounding to RGB bytes."""
    from PIL import Image

    if variant == "linjpeg":
        diagonals = _integer("diagonals", 8 if diagonals is None else diagonals, 0, 15)
    elif diagonals is not None:
        raise ValueError("diagonals applies only to linjpeg")

    h, w = x.shape[:2]
    ycc = np.asarray(Image.fromarray(x).convert("YCbCr"), dtype=np.float32) - 128
    i = np.arange(8)
    frequency = i[:, None] + i
    channels = []
    for index in range(3):
        channel = ycc[..., index]
        if variant == "linjpeg":
            if index:
                padded = np.pad(channel, ((0, h % 2), (0, w % 2)), mode="edge")
                channel = padded.reshape((h+1)//2, 2, (w+1)//2, 2).mean(axis=(1, 3))
            result = _filter_blocks(channel, lambda shape: frequency < diagonals)
            if index:
                result = result.repeat(2, axis=0).repeat(2, axis=1)[:h, :w]
        elif variant == "drop":
            # Frequency ramp approximating the progressive dropout used during training.
            result = _filter_blocks(channel, lambda shape: rng.random(shape) >= frequency / 14)
        else:
            side = 3 if index else 5
            result = _filter_blocks(channel, lambda shape: (i[:, None] < side) & (i < side))
        channels.append(result)
    ycc = _uint8(np.stack(channels, axis=2) + 128)
    return np.array(Image.frombytes("YCbCr", (w, h), ycc.tobytes()).convert("RGB"))


def _resize(x, rng, *, scale=.5, width_scale=None, restore=False, interpolation="bilinear"):
    from PIL import Image

    methods = {s.name.lower(): s for s in Image.Resampling}
    if interpolation not in methods:
        raise ValueError(f"interpolation must be one of {list(methods)}")
    if width_scale is None:
        width_scale = scale
    h, w = x.shape[:2]
    size = (int(w * _range("width_scale", width_scale)), int(h * _range("scale", scale)))
    if min(size) < 1:
        raise ValueError("scale must leave at least one pixel along each axis")
    image = Image.fromarray(x).resize(size, methods[interpolation])
    if restore:
        image = image.resize((w, h), methods[interpolation])
    return np.array(image)


def _rotate(x, rng, *, degrees=10, interpolation="nearest"):
    from PIL import Image

    methods = {key: Image.Resampling[key.upper()] for key in ("nearest", "bilinear", "bicubic")}
    if interpolation not in methods:
        raise ValueError(f"interpolation must be one of {list(methods)}")
    return np.array(Image.fromarray(x).rotate(_range("degrees", degrees, -360, 360), methods[interpolation]))


def _hflip(x, rng):
    return x[:, ::-1].copy()


def _perspective(x, rng, *, strength=.3):
    import cv2

    h, w = x.shape[:2]
    if min(h, w) < 2:
        raise ValueError("perspective requires at least 2x2 pixels")
    _range("strength", strength, 0, 1)
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    dst = corners + rng.random((4, 2)) * strength * (corners.mean(0) - corners)
    matrix = cv2.getPerspectiveTransform(corners, dst.astype(np.float32))
    return cv2.warpPerspective(x, matrix, (w, h))


def _affine(x, rng, *, shear=10):
    import cv2

    h, w = x.shape[:2]
    slope = np.tan(np.deg2rad(_range("shear", shear, -89, 89)))
    return cv2.warpAffine(x, np.float32([[1, slope, -slope*(h-1)/2], [0, 1, 0]]), (w, h))


def _enhance(x, rng, *, mode, factor=1.5):
    from PIL import Image, ImageEnhance

    return np.array(getattr(ImageEnhance, mode)(Image.fromarray(x)).enhance(_range("factor", factor)))


def _brightness_add(x, rng, *, delta=.2):
    return _uint8(x.astype(float) + 255 * _range("delta", delta, -1, 1))


def _hue(x, rng, *, shift=.1):
    from PIL import Image

    hsv = np.array(Image.fromarray(x).convert("HSV"))
    hsv[..., 0] = (hsv[..., 0].astype(int) + round(_range("shift", shift, -.5, .5)*255)) % 256
    return np.array(Image.frombytes("HSV", (x.shape[1], x.shape[0]), hsv.tobytes()).convert("RGB"))


def _color_jitter(x, rng, *, brightness=.1, contrast=.1, saturation=.1, hue=.02):
    limits = {"Brightness": brightness, "Contrast": contrast, "Color": saturation, "Hue": hue}
    for mode in rng.permutation(list(limits)):
        limit = _range(mode, limits[mode], 0, .5 if mode == "Hue" else None)
        if not limit:
            continue
        if mode == "Hue":
            x = _hue(x, rng, shift=rng.uniform(-limit, limit))
        else:
            x = _enhance(x, rng, mode=mode, factor=rng.uniform(max(0, 1-limit), 1+limit))
    return x.copy()


def _rgb_shift(x, rng, *, limit=.05):
    return _uint8(x + rng.uniform(-1, 1, 3) * 255 * _range("limit", limit, 0, 1))


def _grayscale(x, rng):
    from PIL import Image

    return np.array(Image.fromarray(x).convert("L").convert("RGB"))


def _posterize(x, rng, *, bits=4):
    return x & np.uint8((255 << (8 - _integer("bits", bits, 1, 8))) & 255)


def _blur(x, rng, *, sigma=None, k=None):
    import cv2

    if k is None:
        sigma = 1.0 if sigma is None else _range("sigma", sigma)
        if sigma == 0:
            return x.copy()
        k = 2 * int(np.ceil(3 * sigma)) + 1
    k = _kernel(k)
    sigma = .15 * k + .35 if sigma is None else _range("sigma", sigma)
    if sigma == 0:
        return x.copy()
    return cv2.GaussianBlur(x, (k, k), sigma)


def _pil_blur(x, rng, *, radius=4):
    from PIL import Image, ImageFilter

    return np.array(Image.fromarray(x).filter(ImageFilter.GaussianBlur(_range("radius", radius))))


def _median(x, rng, *, k=3):
    import cv2

    return cv2.medianBlur(x, _kernel(k))


def _box(x, rng, *, k=5):
    import cv2

    k = _kernel(k)
    return cv2.blur(x, (k, k))


def _motion(x, rng, *, k=7, angle=0, direction=0):
    import cv2

    k = _kernel(k)
    _range("direction", direction, -1, 1)
    center = k // 2
    kernel = np.zeros((k, k), np.float32)
    kernel[center] = np.linspace(1-direction, 1+direction, k) if k > 1 else 1
    matrix = cv2.getRotationMatrix2D((center, center), _range("angle", angle, -360, 360), 1)
    kernel = cv2.warpAffine(kernel, matrix, (k, k))
    return cv2.filter2D(x, -1, kernel / kernel.sum())


def _noise(x, rng, *, sigma=10, wrap=False):
    noise = rng.normal(0, _range("sigma", sigma), x.shape)
    if wrap:
        return x + noise.astype(np.int64).astype(np.uint8)
    return _uint8(x + noise)


def _salt_pepper(x, rng, *, p=.05, per_channel=False):
    _range("p", p, 0, 1)
    draw = rng.random(x.shape if per_channel else x.shape[:2])
    out = x.copy()
    out[draw < p / 2] = 255
    out[draw >= 1 - p / 2] = 0
    return out


def _dropout(x, rng, *, original, keep=.3):
    check_image(original)
    if x.shape != original.shape:
        raise ValueError("original must have the same shape as the input")
    mask = rng.random((*x.shape[:2], 1)) < _range("keep", keep, 0, 1)
    return np.where(mask, x, original)


def _video(x, rng, *, codec, crf=30):
    from ._codecs import transcode

    return transcode(x, codec, _integer("crf", crf, 0, 51))


def _mjpeg(x, rng, *, qscale=4):
    from ._codecs import transcode

    return transcode(x, "mjpeg", _integer("qscale", qscale, 2, 31))


def _vae(x, rng, *, backbone):
    from ._purify import reconstruct

    return reconstruct(x, rng, backbone, 0, 0, "")


def _regeneration(x, rng, *, backbone, steps=4, total_steps=50, prompt=""):
    from ._purify import reconstruct

    total_steps = _integer("total_steps", total_steps, 1, 1000)
    return reconstruct(x, rng, backbone, _integer("steps", steps, 1, total_steps), total_steps, prompt)


def _average(x, rng, *, residual, strength=1):
    if (not isinstance(residual, np.ndarray) or residual.shape != x.shape
            or residual.dtype.kind not in "if" or not np.isfinite(residual).all()):
        raise ValueError("residual must be a finite HxWx3 mean of marked minus original pixel values")
    return _uint8(x.astype(float) - _range("strength", strength) * residual.astype(float))


_ATTACKS = {
    "identity": _identity,
    "jpeg": partial(_compress, format="JPEG"), "webp": partial(_compress, format="WEBP"),
    "jpeg_mask": partial(_dct, variant="mask"), "jpeg_drop": partial(_dct, variant="drop"),
    "linjpeg": partial(_dct, variant="linjpeg"),
    "resize": _resize, "rotate": _rotate, "hflip": _hflip, "perspective": _perspective, "affine": _affine,
    "brightness": partial(_enhance, mode="Brightness"), "brightness_add": _brightness_add,
    "contrast": partial(_enhance, mode="Contrast"), "saturation": partial(_enhance, mode="Color"),
    "sharpness": partial(_enhance, mode="Sharpness"), "hue": _hue, "color_jitter": _color_jitter,
    "rgb_shift": _rgb_shift, "grayscale": _grayscale, "posterize": _posterize,
    "gaussian_blur": _blur, "pil_blur": _pil_blur, "median_blur": _median, "box_blur": _box,
    "motion_blur": _motion, "gaussian_noise": _noise, "salt_pepper": _salt_pepper, "dropout": _dropout,
    "mjpeg": _mjpeg, "h264": partial(_video, codec="libx264"),
    "h264rgb": partial(_video, codec="libx264rgb"), "h265": partial(_video, codec="libx265"),
    "vae": _vae, "regeneration": _regeneration, "average": _average,
}


def list_attacks() -> list[str]:
    """Return supported operations without importing any optional backend."""
    return list(_ATTACKS)


def attack(image: np.ndarray, distortion, *, seed=None, **params) -> np.ndarray:
    """Apply a named distortion, a dict with 'name', or a list of steps in order.

    Examples: attack(image, "jpeg", quality=50), or
    attack(image, ["hflip", {"name": "gaussian_noise", "sigma": 5}], seed=42).
    Random steps share a fresh NumPy generator. Inputs are never modified.
    """
    check_image(image)
    if params and not isinstance(distortion, str):
        raise TypeError("Put parameters inside each step when using a dict or a chain")
    steps = distortion if isinstance(distortion, (list, tuple)) else [distortion]
    rng = np.random.default_rng(seed)
    out = image
    for index, step in enumerate(steps, start=1):
        if isinstance(step, str):
            name, options = step, params
        elif isinstance(step, Mapping) and "name" in step:
            options = dict(step)
            name = options.pop("name")
        else:
            raise TypeError(f"Step {index} must be a name or a mapping with 'name'")
        if not isinstance(name, str) or name not in _ATTACKS:
            raise ValueError(f"Unknown distortion {name!r} at step {index}. See wmzoo.list_attacks()")
        fn = _ATTACKS[name]
        if isinstance(fn, partial) and (options.keys() & fn.keywords.keys()):
            raise TypeError(f"Cannot override the operation selected by {name}")
        try:
            out = fn(out, rng, **options)
        except ModuleNotFoundError as exc:
            extra = "codecs" if exc.name == "av" else "sd" if exc.name == "torch" else "attacks"
            raise ModuleNotFoundError(f"{name} requires {exc.name}. Install '.[{extra}]'") from exc
        except TypeError as exc:
            raise TypeError(f"Step {index} ({name}): {exc}") from exc
        check_image(out)
    return np.ascontiguousarray(out) if steps else image.copy()
