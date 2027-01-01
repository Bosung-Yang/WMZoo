"""Image inference for independently distributed encoder/decoder pairs."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from ._resources import METHODS
from .base import Detection, WatermarkMethod, to_tensor01, to_uint8


def _pair(files):
    """Construct only the inference graph. Training data and noise layers are unused."""
    name = files.name
    if name in ("hidden30", "arwgan"):
        block = "Dense_block" if name == "arwgan" else "conv_bn_relu"
        deps = {
            "options": SimpleNamespace(HiDDenConfiguration=SimpleNamespace),
            f"model.{block}": files.module(f"model/{block}.py"),
        }
        params = SimpleNamespace(H=128, W=128, encoder_channels=64, decoder_channels=64,
                                 encoder_blocks=4, decoder_blocks=7, message_length=30)
        encoder = files.module("model/encoder.py", imports=deps).Encoder(params)
        decoder = files.module("model/decoder.py", imports=deps).Decoder(params)
        return encoder, decoder

    if name == "maskwm_d32":
        import yaml

        config = yaml.safe_load(files.path("configs/model/D_32bits.yaml").read_text())
        net = files.module("models/Mask_Model.py", imports={"Noise": SimpleNamespace(Noise=None)})
        return net.Encoder(**config["wm_enc_config"]), net.Decoder(**config["wm_dec_config"])

    if name == "pimog":
        deps = {"Noise_Layer": SimpleNamespace(Identity=None, ScreenShooting=None)}
        net = files.module("model.py", imports=deps)
        return net.U_Net_Encoder_Diffusion(), net.Decoder()

    if name == "robust_wide":
        net = files.module("model.py")
        params = dict(image_size=512, message_length=64, in_channels=3, norm_type="batch")
        with torch.device("meta"):
            return net.EncoderUnet(**params, channels=64, final_skip=True), net.DecoderResnet(**params)

    if name == "sepmark_c128":
        from torchvision import transforms

        residual = files.module("network/ResBlock.py")
        residual.print = lambda *args: None
        layers = SimpleNamespace(nn=nn, torch=torch, F=F, transforms=transforms,
                                 ConvBlock=files.module("network/ConvBlock.py").ConvBlock,
                                 ResBlock=residual.ResBlock)
        enc = files.module("network/Encoder_U.py", imports={"": layers})
        dec = files.module("network/Decoder_U.py", imports={"": layers})
        return enc.DW_Encoder(128, attention="se"), dec.DW_Decoder(128, attention="se")

    raise ValueError(f"No encoder/decoder pair for {name}")


def _fin(files):
    blocks = {f"block.{key}": files.module(f"block/{key}.py")
              for key in ("Encoder", "Decoder", "DenseNet", "Haar")}
    blocks["block.InnBlock"] = files.module("block/InnBlock.py", imports=blocks)
    blocks["models.Inn"] = files.module("models/Inn.py", imports=blocks)
    return files.module("models/encoder_decoder.py", imports=blocks).FED()


def _network(files):
    state = files.state()
    name = files.name
    if name == "fin_jpeg":
        net = _fin(files)
        params = {k: v for k, v in state["net"].items() if "tmp_var" not in k}
    else:
        encoder, decoder = _pair(files)
        net = nn.ModuleDict({"encoder": encoder, "decoder": decoder})
        params = state
        if name in ("hidden30", "arwgan"):
            params = state["enc-dec-model"]
        if name == "arwgan":
            # This training checkpoint also stores an unused projection.
            net["linear"] = nn.Linear(30, 30)
        if name == "pimog":
            params = {}
            for key, tensor in state.items():
                component, rest = key.removeprefix("module.").split(".", 1)
                params[f"{component.lower()}.{rest}"] = tensor
        if name == "sepmark_c128":
            params = {k.replace("decoder_C.", "decoder.", 1): v for k, v in state.items()}
    net.load_state_dict(params, strict=True, assign=True)
    return net.eval()


class Neural(WatermarkMethod):
    def __init__(self, files, device=None):
        self.name = files.name
        self.nbits = METHODS[self.name][0]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = _network(files).to(self.device)
        self.side = {"maskwm_d32": 256, "sepmark_c128": 256, "robust_wide": 512}.get(self.name, 128)

    def _input(self, original):
        antialias = self.name == "robust_wide"
        image = F.interpolate(original, size=(self.side, self.side), mode="bilinear",
                              align_corners=not antialias, antialias=antialias)
        return image * 2 - 1

    @torch.inference_mode()
    def embed(self, img, msg):
        payload = torch.tensor(self._message(msg), dtype=torch.float32, device=self.device)[None]
        original = to_tensor01(img, self.device)
        image = self._input(original)
        if self.name == "fin_jpeg":
            output, _ = self.net([image, payload - 0.5])
        elif self.name == "maskwm_d32":
            output = self.net.encoder(image, payload, use_jnd=True, blue=True, jnd_factor=1.3)
        elif self.name == "sepmark_c128":
            output = self.net.encoder(image, (payload * 2 - 1) * 0.1)
        else:
            output = self.net.encoder(image, payload)
        if output.shape != image.shape or not torch.isfinite(output).all():
            raise ValueError(f"Invalid image returned by {self.name}")
        if self.name in ("robust_wide", "pimog"):
            output = output.clamp(-1, 1)
        # Apply the network's change at the caller's resolution.
        mode = "bicubic" if self.name == "sepmark_c128" else "bilinear"
        delta = F.interpolate(output - image, size=img.shape[:2], mode=mode, align_corners=True)
        return to_uint8(original + 0.5 * delta)

    @torch.inference_mode()
    def detect(self, img):
        image = self._input(to_tensor01(img, self.device))
        if self.name == "fin_jpeg":
            _, values = self.net([image, image.new_zeros((1, self.nbits))], rev=True)
        else:
            values = self.net.decoder(image)
            if self.name == "maskwm_d32":
                values, _ = values
        if values.shape != (1, self.nbits) or not torch.isfinite(values).all():
            raise ValueError(f"Invalid message returned by {self.name}")
        cutoff = 0 if self.name in ("fin_jpeg", "sepmark_c128") else 0.5
        return Detection(bits=(values[0] > cutoff).cpu().numpy())
