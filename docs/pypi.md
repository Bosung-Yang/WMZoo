# WMZoo

Use one Python API to embed and detect image watermarks across 28 models and variants.
You can watermark an existing image, generate a watermarked image, and measure how distortions affect detection.

[Model catalog and setup](https://github.com/Bosung-Yang/WMZoo#catalog) · [Distortion reference](https://github.com/Bosung-Yang/WMZoo/blob/main/docs/distortions.md) · [한국어](https://github.com/Bosung-Yang/WMZoo/blob/main/README.ko.md)

## Explore the catalog

WMZoo requires Python 3.10 or newer. The base installation uses only NumPy and lists models without downloading weights.

```bash
python -m pip install wmzoo
python -m wmzoo
```

For the 14 backends that use explicit file downloads, see the [weights guide](https://github.com/Bosung-Yang/WMZoo/blob/main/docs/weights.md).

## Embed, distort and detect on CPU

Install the RivaGAN backend and image distortion tools. The dependencies include PyTorch, ONNX Runtime and the RivaGAN weights.

```bash
python -m pip install "wmzoo[riva,attacks]"
```

This example generates a test image and compares the recovered bits before and after JPEG compression.

```python
import numpy as np
import wmzoo

rgb = np.random.default_rng(42).integers(40, 210, (256, 256, 3), dtype=np.uint8)
model = wmzoo.load("rivagan")
message = model.random_message(seed=1)
marked = model.embed(rgb, message)
received = wmzoo.attack(marked, "jpeg", quality=70)

print("Clean", model.detect(marked).bit_accuracy(message))
print("JPEG", model.detect(received).bit_accuracy(message))
```

Each backend has its own dependencies. See the [setup guide](https://github.com/Bosung-Yang/WMZoo#videoseal-and-torchscript-backends) for methods requiring a separate source checkout or checkpoint. Third-party models and weights retain their original licenses.
