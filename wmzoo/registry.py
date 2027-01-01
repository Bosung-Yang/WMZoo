"""Catalog and lazy factories. Listing models needs only NumPy."""

from dataclasses import dataclass
from difflib import get_close_matches
from typing import Literal

from .base import WatermarkMethod
from ._resources import METHODS, Resources
from .posthoc_videoseal import BASELINES, CARD_MODELS

Kind = Literal["posthoc", "generative"]


@dataclass(frozen=True)
class ModelInfo:
    """Default settings. Use the loaded model's nbits for custom configurations."""

    name: str
    kind: Kind
    nbits: int
    backend: str
    extra: str


_CATALOG = {
    info.name: info for info in (
        ModelInfo("dwtdct", "posthoc", 48, "invisible-watermark", "dwt"),
        ModelInfo("dwtdctsvd", "posthoc", 48, "invisible-watermark", "dwt"),
        ModelInfo("rivagan", "posthoc", 32, "invisible-watermark", "riva"),
        *(ModelInfo(name, "posthoc", bits, "VideoSeal", "seal") for name, (_, bits) in CARD_MODELS.items()),
        *(ModelInfo(name, "posthoc", spec[-1], "TorchScript", "seal") for name, spec in BASELINES.items()),
        *(ModelInfo(name, "posthoc", bits, backend, extra)
          for name, (bits, backend, extra) in METHODS.items()),
        ModelInfo("treering", "generative", 0, "SD", "sd"),
        ModelInfo("gaussian_shading", "generative", 256, "SD", "sd"),
        ModelInfo("guidance_vs", "generative", 256, "SD + VideoSeal", "sd,seal"),
    )
}


def list_models(kind: Kind | None = None) -> list[str]:
    """Return model IDs without loading weights or contacting the network."""
    if kind not in (None, "posthoc", "generative"):
        raise ValueError("kind must be 'posthoc' or 'generative'")
    return [m.name for m in _CATALOG.values() if kind is None or m.kind == kind]


def model_info(name: str) -> ModelInfo:
    """Look up a model's default payload size, family and installation extras."""
    key = name.strip().lower()
    if key not in _CATALOG:
        best = get_close_matches(key, _CATALOG, n=1)
        hint = f" Did you mean {best[0]!r}?" if best else ""
        raise ValueError(f"Unknown model {name!r}.{hint} Available: {', '.join(list_models())}")
    return _CATALOG[key]


def load(name: str, *, device: str | None = None, **kwargs) -> WatermarkMethod:
    """Load one method. Accepts backend-specific keyword arguments such as
    nbits for dwtdct, scaling_w for videoseal, or model_id and steps for SD.
    """
    info = model_info(name)
    key = info.name
    try:
        if info.backend == "invisible-watermark":
            if device not in (None, "cpu"):
                raise ValueError(f"{key} runs on CPU only")
            from .invisible import InvisibleWatermark

            kwargs.setdefault("nbits", info.nbits)
            return InvisibleWatermark(key, **kwargs)

        if key in METHODS:
            files = Resources(key, kwargs.pop("cache_dir", None))
            if info.extra == "cat":
                from .posthoc_cat import PixelSealCAT
                return PixelSealCAT(files, device=device, **kwargs)
            if info.extra in ("stamp", "signal"):
                from .posthoc_cpu import Signal, StegaStamp
                cls = StegaStamp if info.extra == "stamp" else Signal
                return cls(files, device=device, **kwargs)
            if key == "dwsf":
                from .posthoc_dwsf import DWSF
                return DWSF(files, device=device, **kwargs)
            from .posthoc_neural import Neural
            return Neural(files, device=device, **kwargs)

        if info.kind == "posthoc":
            from .posthoc_videoseal import VideoSealFamily

            return VideoSealFamily(key, device=device, **kwargs)

        if key == "treering":
            from .treering import TreeRing

            return TreeRing(device=device, **kwargs)
        if key == "gaussian_shading":
            from .gaussian_shading import GaussianShading

            return GaussianShading(device=device, **kwargs)
        if key == "guidance_vs":
            from .guidance import GuidanceWM

            return GuidanceWM(device=device, **kwargs)
        raise RuntimeError(f"Missing factory for {key}")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"{key} needs {exc.name!r}. From the WMZoo checkout run "
            f"python -m pip install '.[{info.extra}]'. See README for backend setup."
        ) from exc
