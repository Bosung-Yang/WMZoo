"""Independent image tests inspired by published experiments. See docs/distortions.md."""

from copy import deepcopy


def _sweep(name, key, values):
    return [{"name": name, key: v} for v in values]


def _jpeg(*qualities):
    return _sweep("jpeg", "quality", qualities)


def _trustmark(level):
    quality, span, jitter, hue, k, sigma, noise, bits, shift, sharp, motion, angle, direction = (
        (70, .1, .05, .01, 3, 1., .02, 5, .02, .5, 5, 25, .25),
        (50, .25, .1, .02, 5, 1.5, .04, 4, .05, 1., 7, 45, .5),
        (40, .5, .1, .05, 7, 2., .08, 3, .1, 2.5, 9, 90, 1.),
    )[level]
    return [
        {"name": "hflip"}, {"name": "resize", "scale": .75}, *_jpeg(quality),
        *({"name": op, "factor": f} for op in ("brightness", "contrast", "saturation")
          for f in (1-span, 1+span)),
        {"name": "color_jitter", "brightness": jitter, "contrast": jitter, "saturation": jitter, "hue": hue},
        {"name": "grayscale"}, {"name": "gaussian_blur", "k": k, "sigma": sigma},
        {"name": "gaussian_noise", "sigma": 255 * noise}, {"name": "hue", "shift": hue},
        {"name": "posterize", "bits": bits}, {"name": "rgb_shift", "limit": shift},
        {"name": "sharpness", "factor": sharp}, {"name": "median_blur", "k": 3},
        {"name": "box_blur", "k": k}, {"name": "motion_blur", "k": motion, "angle": angle, "direction": direction},
    ]


_HIDDEN = [{"name": "dropout", "keep": .3}, {"name": "gaussian_blur", "sigma": 2}, *_jpeg(50)]
_JITTER = {"name": "color_jitter", "brightness": 6, "contrast": 0, "saturation": 0, "hue": 0}
_SEAL = [
    {"name": "hflip"},
    *_sweep("rotate", "degrees", [5, 10, 30, 45, 90]),
    *_sweep("resize", "scale", [.32, .45, .55, .63, .71, .77, .84, .89, .95, 1.]),
    *_sweep("perspective", "strength", [n / 10 for n in range(1, 9)]),
    *({"name": op, "factor": f} for op in ("brightness", "contrast")
      for f in (.1, .25, .5, .75, 1., 1.25, 1.5, 1.75, 2.)),
    *_sweep("hue", "shift", [n / 10 for n in range(-5, 6)]),
    *_sweep("saturation", "factor", [.5, 1.5]),
    *_sweep("gaussian_blur", "k", [3, 5, 9, 13, 17]),
    *_sweep("median_blur", "k", [3, 5, 9, 13, 17]),
    *_jpeg(40, 50, 60, 70, 80, 90),
]
_PRESETS = {
    "quick": [*_jpeg(50), {"name": "gaussian_blur", "sigma": 2}, {"name": "gaussian_noise", "sigma": 10},
              {"name": "resize", "scale": .5, "restore": True}, {"name": "brightness", "factor": .5}],
    "rivagan": [{"name": "mjpeg"}, {"name": "resize", "scale": .5, "restore": True}],
    "hidden": [*_HIDDEN, {"name": "jpeg_mask"}, {"name": "jpeg_drop"}],
    "mbrs": [*_HIDDEN, {"name": "jpeg_mask"}, *_jpeg(10, 30, 70, 90)],
    "cin": [
        {"name": "dropout", "keep": .3}, {"name": "gaussian_blur", "k": 7},
        {"name": "resize", "scale": .5, "restore": True}, {"name": "gaussian_noise", "sigma": 25},
        {"name": "salt_pepper", "p": .1}, *_jpeg(50), {"name": "jpeg_mask"},
        *({"name": op, "factor": 2} for op in ("brightness", "contrast", "saturation")),
        {"name": "hue", "shift": .1}, {"name": "rotate", "degrees": 10}, {"name": "affine", "shear": 10},
    ],
    "trustmark": _trustmark(2), "trustmark_low": _trustmark(0), "trustmark_medium": _trustmark(1),
    "wam": [
        {"name": "hflip"}, {"name": "rotate", "degrees": 10}, {"name": "resize", "scale": .5},
        *_sweep("perspective", "strength", [.1, .5]), *_sweep("hue", "shift", [-.1, .1]),
        *({"name": op, "factor": f} for op in ("brightness", "contrast", "saturation") for f in (1.5, 2.)),
        *_sweep("median_blur", "k", [3, 7]), *_sweep("gaussian_blur", "k", [3, 17]), *_jpeg(50, 80),
    ],
    "videoseal": _SEAL,
    "pixelseal": [*_SEAL, {"name": "grayscale"}],
    "chunkyseal": [*_SEAL, *_sweep("linjpeg", "diagonals", [8, 10, 15])],
    "codecs": [{"name": "mjpeg"}, *({"name": codec, "crf": crf}
                for codec in ("h264", "h264rgb", "h265") for crf in (23, 30, 40, 50))],
    "treering": [{"name": "rotate", "degrees": 75}, *_jpeg(25), {"name": "pil_blur", "radius": 4},
                 {"name": "gaussian_noise", "sigma": 25.5, "wrap": True}, _JITTER],
    "gaussian_shading": [
        *_jpeg(25), {"name": "pil_blur", "radius": 4}, {"name": "median_blur", "k": 7},
        {"name": "gaussian_noise", "sigma": 12.75, "wrap": True},
        {"name": "salt_pepper", "p": .05, "per_channel": True},
        {"name": "resize", "scale": .25, "restore": True}, _JITTER,
    ],
    "guidance_vs": [*_jpeg(50, 80), {"name": "brightness_add", "delta": .2}, {"name": "contrast", "factor": 2},
                    {"name": "rotate", "degrees": 90}, {"name": "gaussian_blur", "k": 3},
                    {"name": "median_blur", "k": 5}],
}


def list_presets() -> list[str]:
    """Return the available sets of independent distortion tests."""
    return list(_PRESETS)


def attack_preset(name: str, *, original=None) -> list[dict]:
    """Return independent cases including identity. Pass the unmarked original for dropout."""
    if name not in _PRESETS:
        raise ValueError(f"Unknown preset {name!r}. Choose from {list_presets()}")
    cases = [{"name": "identity"}, *deepcopy(_PRESETS[name])]
    for case in cases:
        if case["name"] == "dropout":
            if original is None:
                raise ValueError(f"{name} includes dropout. Supply original= with the unmarked image")
            case["original"] = original
    return cases
