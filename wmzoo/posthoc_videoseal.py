"""Image adapters for a VideoSeal source checkout and TorchScript baselines."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .base import Detection, WatermarkMethod, to_tensor01, to_uint8

TORCHSCRIPT_REPO = "tangtianzhong/img-wm-torchscript"
TORCHSCRIPT_REVISION = "845dc751783db2a03a4b14ea600b0a4a9aba89aa"

CARD_MODELS = {
    "videoseal": ("videoseal_1.0", 256),
    "pixelseal": ("pixelseal", 256),
    "chunkyseal": ("chunkyseal", 1024),
}

# name -> (encoder file, decoder file, class stem in videoseal.models.baselines, scaling_w, img_size, jnd, nbits)
BASELINES = {
    "trustmark": ("trustmark_encoder_q.pt", "trustmark_decoder_q.pt", "Trustmark", 0.95, 256, False, 100),
    "wam": ("wam_encoder.pt", "wam_decoder.pt", "WAM", 2.0, 256, True, 32),
    "hidden": ("hidden_encoder_48b.pt", "hidden_decoder_48b.pt", "Hidden", 0.2, 256, False, 48),
    "mbrs": ("mbrs_256_m256_encoder.pt", "mbrs_256_m256_decoder.pt", "MBRS", 1.0, 256, False, 256),
    "cin": ("cin_nsm_encoder.pt", "cin_nsm_decoder.pt", "CIN", 1.0, 128, False, 30),
}


def _home() -> Path:
    return Path(os.getenv("WMZOO_HOME", "~/.cache/wmzoo")).expanduser().resolve()


def _import_videoseal(repo_dir=None) -> Path:
    repo = Path(repo_dir or os.getenv("WMZOO_VIDEOSEAL_DIR") or _home() / "videoseal").expanduser().resolve()
    package = repo / "videoseal" / "__init__.py"
    if not package.is_file():
        raise FileNotFoundError(
            f"No VideoSeal checkout at {repo}. Set WMZOO_VIDEOSEAL_DIR or run "
            f"git clone https://github.com/facebookresearch/videoseal.git '{repo}'"
        )
    sys.path.insert(0, str(repo))
    try:
        import videoseal
    finally:
        sys.path.remove(str(repo))
    if Path(videoseal.__file__).resolve() != package.resolve():
        raise RuntimeError("Another VideoSeal checkout is already imported. Restart Python to switch.")
    return repo


def _load_card(name, repo, cache):
    """Resolve config and weights explicitly so loading never changes the caller's cwd."""
    from omegaconf import OmegaConf
    from torch.hub import download_url_to_file
    from videoseal.utils.cfg import setup_model

    card, _ = CARD_MODELS[name]
    config = OmegaConf.load(repo / "videoseal" / "cards" / f"{card}.yaml")
    config.args.attenuation_config = str(repo / config.args.attenuation_config)
    url = config.checkpoint_path
    filename = "_".join(url.split("/")[-2:])
    path = cache / filename
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        download_url_to_file(url, str(path))
    return setup_model(config, str(path))


def _baseline_path(filename, directory):
    path = directory / filename
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=TORCHSCRIPT_REPO, revision=TORCHSCRIPT_REVISION,
                               filename=filename, local_dir=str(directory))
    return str(path)


class VideoSealFamily(WatermarkMethod):
    kind = "posthoc"

    def __init__(self, name: str, repo_dir=None, cache_dir=None,
                 device: str | None = None, scaling_w: float | None = None):
        repo = _import_videoseal(repo_dir)
        import torch

        self.name = name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cache = Path(cache_dir or _home() / "weights").expanduser().resolve()
        if name in CARD_MODELS:
            model = _load_card(name, repo, cache)
        else:
            model = self._build_baseline(name, cache)
        model.eval().to(self.device)
        if scaling_w is not None:
            model.blender.scaling_w = scaling_w
        self.model = model
        self.nbits = int(model.get_random_msg(1).shape[-1])

    @staticmethod
    def _build_baseline(name, baseline_dir):
        from videoseal.models import baselines as B
        from videoseal.models.videoseal import Videoseal
        from videoseal.modules.jnd import JND

        enc_f, dec_f, cls, scaling_w, img_size, use_jnd, _ = BASELINES[name]
        enc_p = _baseline_path(enc_f, baseline_dir)
        dec_p = _baseline_path(dec_f, baseline_dir)
        embedder = getattr(B, f"Baseline{cls}Embedder")(str(enc_p))
        extractor = getattr(B, f"Baseline{cls}Extractor")(str(dec_p))
        attenuation = JND(in_channels=1, out_channels=3, blue=True) if use_jnd else None
        return Videoseal(embedder=embedder, detector=extractor, augmenter=None, attenuation=attenuation,
                         scaling_w=scaling_w, scaling_i=1.0, img_size=img_size, clamp=True,
                         chunk_size=1, step_size=1)

    def embed(self, img: np.ndarray, msg: np.ndarray) -> np.ndarray:
        import torch

        x = to_tensor01(img, self.device)
        m = torch.from_numpy(self._message(msg).astype(np.int64)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model.embed(x, msgs=m, is_video=False)
        return to_uint8(out["imgs_w"])

    def logits(self, x):
        """Differentiable message logits for a (B,3,H,W) [0,1] batch (used by guidance)."""
        import torch.nn.functional as F

        size = self.model.img_size
        if x.shape[-2:] != (size, size):
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        preds = self.model.detector(x)
        if preds.dim() == 4:
            preds = preds.mean(dim=(-2, -1))
        return preds[:, 1:]

    def detect(self, img: np.ndarray) -> Detection:
        import torch

        x = to_tensor01(img, self.device)
        with torch.no_grad():
            preds = self.model.detect(x, is_video=False)["preds"]
        if preds.dim() == 4:
            preds = preds.mean(dim=(-2, -1))
        soft = preds[0, 1:].float().cpu().numpy()
        return Detection(bits=soft > 0, soft=soft)
