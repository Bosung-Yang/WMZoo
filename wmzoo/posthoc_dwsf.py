"""DWSF inference with distributed 128 px patches and blind localization."""

import numpy as np
import torch

from .base import Detection, WatermarkMethod, to_tensor01, to_uint8


def _locations(height, width, seed):
    # A segmentation mask merges adjacent marked patches. Reserve a margin
    # inside each cell even when the image sides are exact multiples of 128.
    if min(height, width) < 128:
        raise ValueError("DWSF embedding needs at least 128 pixels per side")
    rows, cols = max(1, height // 160), max(1, width // 160)
    count = min(rows * cols, 20, max(2, height * width // (4 * 128**2)))
    rng = np.random.default_rng(seed)

    def interval(index, extent, cells):
        lo = index * extent // cells
        hi = (index + 1) * extent // cells - 128
        margin = min(16, (hi - lo) // 2)
        start = int(rng.integers(lo + margin, hi - margin + 1))
        return slice(start, start + 128)

    for cell in rng.choice(rows * cols, count, replace=False):
        i, j = divmod(int(cell), cols)
        yield interval(i, height, rows), interval(j, width, cols)


class DWSF(WatermarkMethod):
    name = "dwsf"
    nbits = 30

    def __init__(self, files, *, device=None, seed=0):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = seed
        blocks = {f"basic_blocks.{n}": files.module(f"networks/basic_blocks/{n}.py")
                  for n in ("ConvNet", "ExpandNet", "SENet")}
        self.encoder = files.module("networks/models/Encoder.py", imports=blocks).Encoder()
        self.decoder = files.module("networks/models/Decoder.py", imports=blocks).Decoder()
        segmentation = files.module("networks/segmentation/model.py")
        # Each model instance owns its segmentation state. Use the requested
        # device for the three CUDA-specific transfers in the upstream utility.
        self.locator = files.module("utils/seg.py", imports={"networks.segmentation.model": segmentation},
                                    edits=((".cuda()", ".to(device)"),))
        self.locator.device = self.device
        self.locator.model = segmentation.U2NETP(mode="eval")
        for stem, module in (("encoder_best", self.encoder), ("decoder_best", self.decoder),
                             ("seg", self.locator.model)):
            weights = torch.load(files.path(stem + ".pth"), map_location="cpu", weights_only=True)
            module.load_state_dict(weights["state_dict"] if stem == "seg" else weights)
            module.eval().to(self.device)

    @torch.inference_mode()
    def embed(self, img, msg):
        image = to_tensor01(img, self.device)
        payload = torch.tensor(self._message(msg), dtype=torch.float32, device=self.device)
        regions = list(_locations(*img.shape[:2], self.seed))
        patches = torch.cat([image[..., y, x] for y, x in regions]) * 2 - 1
        change = self.encoder(patches, payload.repeat(len(regions), 1)) - patches
        # DWSF's 35 dB target is per encoded patch.
        change = change.clamp(-0.2, 0.2)
        rms = change.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
        if not torch.isfinite(rms).all() or (rms == 0).any():
            raise ValueError("Invalid DWSF block")
        for (y, x), delta in zip(regions, change * (10 ** (-35 / 20) / rms)):
            image[0, :, y, x] += delta
        return to_uint8(image)

    @torch.inference_mode()
    def detect(self, img):
        image = to_tensor01(img, self.device) * 2 - 1
        patches = self.locator.obtain_wm_blocks(image)
        values = torch.cat([self.decoder(batch) for batch in patches.split(16)]).mean(dim=0)
        if values.shape != (self.nbits,) or not torch.isfinite(values).all():
            raise ValueError("Invalid DWSF message")
        return Detection(bits=(values > 0.5).cpu().numpy())
