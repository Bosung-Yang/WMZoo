"""CAT PixelSeal variants for the VideoSeal image API."""

import math

from .posthoc_videoseal import VideoSealFamily, _import_videoseal


class PixelSealCAT(VideoSealFamily):
    def __init__(self, files, device=None, repo_dir=None, scaling_w=0.2):
        import torch
        from omegaconf import OmegaConf

        if not math.isfinite(scaling_w) or scaling_w <= 0:
            raise ValueError("scaling_w must be finite and positive")
        _import_videoseal(repo_dir)
        from videoseal.augmentation.augmenter import get_dummy_augmenter
        from videoseal.models import Videoseal, build_embedder, build_extractor
        from videoseal.modules.jnd import JND

        self.name = files.name
        self.nbits = 128
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = files.state()
        enc_type, dec_type = "unet_small2_yuv_quant", "convnext_tiny"
        enc = OmegaConf.load(files.path("embedder.yaml"))[enc_type]
        dec = OmegaConf.load(files.path("extractor.yaml"))[dec_type]
        jnd = OmegaConf.load(files.path("attenuation.yaml"))["jnd_1_1"]
        self.model = Videoseal(
            embedder=build_embedder(enc_type, enc, self.nbits, 1.0),
            detector=build_extractor(dec_type, dec, 256, self.nbits),
            augmenter=get_dummy_augmenter(), attenuation=JND(**jnd),
            scaling_i=1.0, scaling_w=scaling_w, img_size=256, chunk_size=32, step_size=4,
        )
        self.model.load_state_dict(weights, strict=True)
        self.model.eval().to(self.device)
