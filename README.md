# WMZoo

**One Python API for 14 image watermarking methods.** Embed a message in an existing image with one of 11 post-hoc methods, or watermark an image during generation with one of 3 generative methods. Both workflows use the same `detect()` call.

[한국어](README.ko.md) · [Quick start](#quick-start) · [Model catalog](#catalog) · [VideoSeal setup](#videoseal-and-torchscript-backends) · [Generation](#generation) · [Test coverage](#test-coverage)

## Quick start

With Python 3.10 or newer, run three methods on CPU. The example creates its own input image. You don't need a dataset, GPU or separate checkpoint download.

```bash
git clone https://github.com/Bosung-Yang/WMZoo.git
cd WMZoo
python -m pip install -e '.[riva]'
python examples/roundtrip.py dwtdct dwtdctsvd rivagan
```

The `riva` extra installs ONNX Runtime and `invisible-watermark`, which includes both DWT methods and the RivaGAN weights. The latter package also installs PyTorch.

### Use your own image

Change the model ID to switch methods. Each model provides a message generator that matches its payload size.

```python
import numpy as np
from PIL import Image
import wmzoo

rgb = np.asarray(Image.open("photo.jpg").convert("RGB"))
for name in ["dwtdct", "dwtdctsvd", "rivagan"]:
    model = wmzoo.load(name)
    message = model.random_message(seed=7)
    marked = model.embed(rgb, message)
    result = model.detect(marked)
    print(name, model.nbits, result.bit_accuracy(message))
```

To save the marked images and their reference messages, run the same experiment from the command line.

```bash
python examples/roundtrip.py dwtdct rivagan --image photo.jpg --save-dir outputs
```

Each method writes a PNG and a matching `.npy` file. Running it again overwrites files with the same names.

## Catalog

For discovery alone, run `python -m pip install .` from the checkout, then `python -m wmzoo`. Listing models requires only NumPy and never downloads weights.

```python
import wmzoo

print(wmzoo.list_models("generative"))
# ['treering', 'gaussian_shading', 'guidance_vs']
print(wmzoo.model_info("hidden").nbits)  # 48
```

Install the extra in the last column with `python -m pip install -e '.[EXTRA]'`. Methods marked `seal` also require the [VideoSeal source checkout](#videoseal-and-torchscript-backends). The [test coverage](#test-coverage) section lists which methods have been checked with pretrained weights.

| ID | Method | Default bits | Implementation | Extra |
|---|---|---:|---|---|
| `dwtdct` | DWT-DCT | 48 | invisible-watermark | dwt |
| `dwtdctsvd` | DWT-DCT-SVD | 48 | invisible-watermark | dwt |
| `rivagan` | RivaGAN | 32 | bundled ONNX | riva |
| `hidden` | HiDDeN | 48 | TorchScript, retrained variant | seal |
| `mbrs` | MBRS | 256 | TorchScript | seal |
| `cin` | CIN | 30 | TorchScript | seal |
| `trustmark` | TrustMark Q | 100 | TorchScript | seal |
| `wam` | Watermark Anything | 32 | TorchScript, pooled logits | seal |
| `videoseal` | VideoSeal 1.0 | 256 | VideoSeal card | seal |
| `pixelseal` | PixelSeal | 256 | VideoSeal card | seal |
| `chunkyseal` | ChunkySeal | 1024 | VideoSeal card | seal |
| `treering` | Tree-Ring | 0 | SD reimplementation | sd |
| `gaussian_shading` | Gaussian Shading | 256 | SD reimplementation, non-ChaCha | sd |
| `guidance_vs` | Guidance Watermarking | 256 | SD reimplementation, fast variant with VideoSeal | sd,seal |

## Inputs and outputs

| Input or result | Format |
|---|---|
| Image | RGB NumPy array, `uint8`, shape `(H, W, 3)`. The three CPU examples require at least 65,536 pixels. |
| Message | A vector of `model.nbits` binary values. Use the loaded model's size if you changed its defaults. |
| `result.bits` | Decoded bits. Some methods also provide signed evidence in `result.soft`. |
| `result.bit_accuracy(message)` | Fraction of bits that match the reference message, from 0 to 1. |
| `result.score` | Tree-Ring's zero-bit detection score. Higher values mean a closer match to the ring pattern. |

VideoSeal adapters process individual images. Use lossless PNGs for a first round trip. Accuracy on one image depends on its content and cannot establish a model ranking or a detection threshold.

## VideoSeal and TorchScript backends

Install the extra and put the [VideoSeal source](https://github.com/facebookresearch/videoseal) in the default location once. The checkout supplies model definitions and configuration files. Use a trusted checkout.

```bash
python -m pip install -e '.[seal]'
git clone --filter=blob:none --sparse https://github.com/facebookresearch/videoseal.git ~/.cache/wmzoo/videoseal
git -C ~/.cache/wmzoo/videoseal sparse-checkout set videoseal configs
git -C ~/.cache/wmzoo/videoseal checkout f12875a9b5e711e0c6e2dc3a22aca18231ce4a1a
python examples/roundtrip.py hidden
```

Now use `wmzoo.load("hidden", device="cpu")` or `wmzoo.load("pixelseal")`. PyTorch models default to CUDA when available, otherwise CPU. On first use, card weights come from the card URL and TorchScript models fetch only their encoder and decoder from [the pinned exports](https://huggingface.co/tangtianzhong/img-wm-torchscript/tree/845dc751783db2a03a4b14ea600b0a4a9aba89aa).

Already have the code or weights? Set `WMZOO_VIDEOSEAL_DIR` to the repository root, or pass `repo_dir=` and `cache_dir=` to `load`. Defaults are `$WMZOO_HOME/videoseal` and `$WMZOO_HOME/weights` under `~/.cache/wmzoo`. Restart Python before switching VideoSeal checkouts.

## Generation

Install with `python -m pip install -e '.[sd]'`. Guidance also needs the VideoSeal setup and both extras `.[sd,seal]`. The default backbone is `sd2-community/stable-diffusion-2-1-base`. First use may download several GB via Diffusers. To use local weights, pass `model_id="/path/to/diffusers-pipeline"`. These adapters use a custom DDIM loop without an image safety filter.

```python
import wmzoo

model = wmzoo.load("treering")  # or "gaussian_shading", "guidance_vs"
msg = model.random_message(seed=7)  # None for Tree-Ring
marked, clean = model.generate("A lighthouse at dusk", seed=42, msg=msg)
result = model.detect(marked)
print(result.score if msg is None else result.bit_accuracy(msg))
```

Keep the same model and key settings for detection. Methods with matching backbone settings share memory and a stateful scheduler. Run them sequentially. The example seeds are for experiments.

## Test coverage

| Methods | Checks performed |
|---|---|
| DWT-DCT, DWT-DCT-SVD | CPU embedding and detection |
| RivaGAN, HiDDeN | CPU embedding and detection with pretrained weights |
| VideoSeal, PixelSeal, ChunkySeal | Embedding and detection with randomly initialized networks |
| Tree-Ring, Gaussian Shading, Guidance Watermarking | Generation and detection with a tiny randomly initialized diffusion pipeline and, for Guidance, a randomly initialized VideoSeal decoder |
| TrustMark, WAM, MBRS, CIN | Loader routing only. Pretrained inference remains unverified. |

Run the first command for offline API tests. The second also exercises the three CPU examples and HiDDeN after the VideoSeal setup. The third requires the `sd` extra and creates a small local model.

```bash
python -m unittest discover -s tests -v
WMZOO_TEST_MODELS=dwtdct,dwtdctsvd,rivagan,hidden python -m unittest discover -s tests -v
WMZOO_TEST_SD=1 python -m unittest discover -s tests -v
```

## Contributing a method

1. Implement [WatermarkMethod](wmzoo/base.py) with `embed` or `generate`, plus `detect`.
2. Register the model ID, defaults and lazy loader in [registry.py](wmzoo/registry.py). Keep framework imports inside the loader or backend.
3. Document the weight source, license and installation steps. Add a [round-trip test](tests/test_api.py) and state which weights you tested.

## Credits and license

Adapted from the [MIT-licensed RobustWatermarking method adapters](https://github.com/Bosung-Yang/RobustWatermarking/tree/835eda53a8b7552baa2d90cafbbfd2d82836678d/wmbench/wmbench/methods). WMZoo contains no benchmark datasets or published scores. The [MIT license](LICENSE) covers the adapter code. Each external implementation and checkpoint retains its own terms.
