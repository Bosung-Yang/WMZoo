# WMZoo

**One Python API for 14 image watermarking methods.** Embed a message in an existing image with one of 11 post-hoc methods, or watermark an image during generation with one of 3 generative methods. Both workflows use the same `detect()` call.

[한국어](README.ko.md) · [Quick start](#quick-start) · [Distortions](docs/distortions.md) · [Model catalog](#catalog) · [Implementation sources](#implementation-sources) · [Reference results](#reference-results) · [VideoSeal setup](#videoseal-and-torchscript-backends) · [Generation](#generation) · [Test coverage](#test-coverage)

## Quick start

Install WMZoo directly from GitHub with Python 3.10+ and Git. The base package requires only NumPy. The second command lists all 14 methods without downloading weights.

```bash
python -m pip install git+https://github.com/Bosung-Yang/WMZoo.git
python -m wmzoo
```

### Run three methods on CPU

This command installs WMZoo with the dependencies for DWT-DCT, DWT-DCT-SVD, RivaGAN and the image distortions below.

```bash
python -m pip install "wmzoo[riva,attacks] @ git+https://github.com/Bosung-Yang/WMZoo.git"
```

The `riva` extra installs PyTorch, ONNX Runtime and `invisible-watermark`, which includes both DWT methods and the RivaGAN weights. The `attacks` extra adds Pillow and OpenCV.

### Use your own image

Use a local `photo.jpg` with at least 65,536 pixels. Each model generates a message that matches its payload size.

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

### Run the example scripts

After installing the extras above, clone the repository to get the `examples/` scripts. Run them from the repository root. This first example creates its own input image.

```bash
git clone https://github.com/Bosung-Yang/WMZoo.git
cd WMZoo
python examples/roundtrip.py dwtdct dwtdctsvd rivagan
```

To save the marked images and their reference messages for your own photo, run the following command.

```bash
python examples/roundtrip.py dwtdct rivagan --image photo.jpg --save-dir outputs
```

Each method writes a PNG and a matching `.npy` file. Running it again overwrites files with the same names.

## Embed → attack → detect

With the [CPU extras](#run-three-methods-on-cpu) installed, use the RGB image above to test one distortion or a sequence.

```python
model = wmzoo.load("rivagan")
msg = model.random_message(seed=7)
marked = model.embed(rgb, msg)
received = wmzoo.attack(marked, "jpeg", quality=50)
print(model.detect(received).bit_accuracy(msg))

chain = [{"name": "jpeg", "quality": 80}, {"name": "gaussian_noise", "sigma": 5}]
received = wmzoo.attack(marked, chain, seed=42)
print(model.detect(received).bit_accuracy(msg))
```

From the [cloned repository](#run-the-example-scripts), compare independent trials with `python examples/distort.py rivagan --preset quick`. Each trial starts from the same marked image. See the [distortion reference](docs/distortions.md) for all operations, paper-inspired presets, optional dependencies and simulation limits.

## Catalog

The [base install](#quick-start) also lets you explore the catalog from Python.

```python
import wmzoo

print(wmzoo.list_models("generative"))
# ['treering', 'gaussian_shading', 'guidance_vs']
print(wmzoo.model_info("hidden").nbits)  # 48
```

Replace `riva,attacks` in the [CPU install command](#run-three-methods-on-cpu) with the value in the **Extra** column for your method. Methods marked `seal` also require the [VideoSeal source checkout](#videoseal-and-torchscript-backends). The [test coverage](#test-coverage) section lists which methods have been checked with pretrained weights.

**Official** links point to the paper authors’ repositories. The Notes column identifies the implementation loaded by WMZoo. For both DWT variants, the papers give background on the techniques. See the [package documentation](https://github.com/ShieldMnt/invisible-watermark/wiki/Frequency-Methods) for the specific algorithms used here.

| ID | Method | Default bits | Backend | Extra | Notes | Paper | GitHub |
|---|---|---:|---|---|---|---|---|
| `dwtdct` | DWT-DCT | 48 | invisible-watermark | dwt | Third-party package | [Related][dwtdct-paper] | [Package][dwtdct-github] |
| `dwtdctsvd` | DWT-DCT-SVD | 48 | invisible-watermark | dwt | Third-party package | [Related][dwtdctsvd-paper] | [Package][dwtdctsvd-github] |
| `rivagan` | RivaGAN | 32 | bundled ONNX | riva | Third-party package | [arXiv][rivagan-paper] | [Official][rivagan-github] |
| `hidden` | HiDDeN | 48 | TorchScript, retrained variant | seal | Community export | [arXiv][hidden-paper] | [Official][hidden-github] |
| `mbrs` | MBRS | 256 | TorchScript | seal | Community export | [arXiv][mbrs-paper] | [Official][mbrs-github] |
| `cin` | CIN | 30 | TorchScript | seal | Community export | [arXiv][cin-paper] | [Official][cin-github] |
| `trustmark` | TrustMark Q | 100 | TorchScript | seal | Community export | [arXiv][trustmark-paper] | [Official][trustmark-github] |
| `wam` | Watermark Anything | 32 | TorchScript, pooled logits | seal | Community export | [arXiv][wam-paper] | [Official][wam-github] |
| `videoseal` | VideoSeal 1.0 | 256 | VideoSeal card | seal | Official | [arXiv][videoseal-paper] | [Official][videoseal-github] |
| `pixelseal` | PixelSeal | 256 | VideoSeal card | seal | Official | [arXiv][pixelseal-paper] | [Official][pixelseal-github] |
| `chunkyseal` | ChunkySeal | 1024 | VideoSeal card | seal | Official | [arXiv][chunkyseal-paper] | [Official][chunkyseal-github] |
| `treering` | Tree-Ring | 0 | SD reimplementation | sd | Reimplementation | [arXiv][treering-paper] | [Official][treering-github] |
| `gaussian_shading` | Gaussian Shading | 256 | SD reimplementation, non-ChaCha | sd | Reimplementation | [arXiv][gaussian_shading-paper] | [Official][gaussian_shading-github] |
| `guidance_vs` | Guidance Watermarking | 256 | SD reimplementation, fast variant with VideoSeal | sd,seal | Reimplementation | [arXiv][guidance_vs-paper] | [Official][guidance_vs-github] |

### Implementation sources

The notes describe what `wmzoo.load()` uses by default. [Test coverage](#test-coverage) is tracked separately.

- **Official** — WMZoo uses the authors’ [VideoSeal code, model cards and checkpoints](https://github.com/facebookresearch/videoseal/tree/f12875a9b5e711e0c6e2dc3a22aca18231ce4a1a) for VideoSeal, PixelSeal and ChunkySeal.
- **Community export** — WMZoo loads the [community TorchScript exports linked by VideoSeal](https://github.com/facebookresearch/videoseal/blob/f12875a9b5e711e0c6e2dc3a22aca18231ce4a1a/docs/baselines.md#from-the-community). HiDDeN uses a 48-bit replica. The label refers to the exported files. The original weights may come from a different source.
- **Third-party package** — [invisible-watermark 0.2.0](https://pypi.org/project/invisible-watermark/0.2.0/) supplies both DWT variants and the bundled RivaGAN ONNX models.
- **Reimplementation** — WMZoo adapts the [RobustWatermarking implementations](https://github.com/Bosung-Yang/RobustWatermarking/tree/835eda53a8b7552baa2d90cafbbfd2d82836678d/wmbench/wmbench/methods). Guidance uses a reimplemented sampling procedure with the official VideoSeal decoder.


## Reference results

These are published results from **RobustWatermarking**. See [WMZoo test coverage](#test-coverage) for checks performed with this package.

Bit accuracy and true positive rate (TPR) are percentages. Each detector uses a threshold calibrated for a 1% false positive rate on clean images. The two means give equal weight to the 147 conditions shared by all 11 evaluated methods, including unedited images.

- **Cut** keeps a randomly positioned region covering 50% of the area and discards the rest.
- **Mask** keeps 50% of the area in place and fills the rest with black. For PixelSeal, TPR changes from 100.0% under Cut to 14.8% under Mask.

### Post-hoc methods

The benchmark used 500 COCO val2017 images. PSNR and SSIM compare each marked image with its original. A dash (—) means the release contains no result for that method.

| Model | PSNR (dB) | SSIM | Mean bit acc. | No edit TPR | Cut TPR | Mask TPR | Mean TPR | Notes | Links |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `dwtdct` | 37.88 | 0.968 | 58.3 | 87.0 | 0.6 | 85.8 | 19.0 | Third-party package | [Related][dwtdct-paper] · [Package][dwtdct-github] |
| `dwtdctsvd` | — | — | — | — | — | — | — | Third-party package | [Related][dwtdctsvd-paper] · [Package][dwtdctsvd-github] |
| `rivagan` | — | — | — | — | — | — | — | Third-party package | [Paper][rivagan-paper] · [GitHub][rivagan-github] |
| `hidden` | 30.63 | 0.818 | 88.0 | 100.0 | 100.0 | 100.0 | 92.8 | Community export | [Paper][hidden-paper] · [GitHub][hidden-github] |
| `mbrs` | 46.11 | 0.994 | 60.6 | 100.0 | 0.6 | 100.0 | 39.0 | Community export | [Paper][mbrs-paper] · [GitHub][mbrs-github] |
| `cin` | 45.03 | 0.992 | 71.0 | 100.0 | 0.6 | 100.0 | 45.3 | Community export | [Paper][cin-paper] · [GitHub][cin-github] |
| `trustmark` | 42.45 | 0.990 | 81.6 | 100.0 | 21.4 | 100.0 | 72.4 | Community export | [Paper][trustmark-paper] · [GitHub][trustmark-github] |
| `wam` | 38.89 | 0.977 | 91.7 | 100.0 | 100.0 | 100.0 | 91.8 | Community export | [Paper][wam-paper] · [GitHub][wam-github] |
| `videoseal` | 44.99 | 0.994 | 84.2 | 100.0 | 87.8 | 88.8 | 81.3 | Official | [Paper][videoseal-paper] · [GitHub][videoseal-github] |
| `pixelseal` | 46.01 | 0.993 | 87.7 | 100.0 | 100.0 | 14.8 | 85.0 | Official | [Paper][pixelseal-paper] · [GitHub][pixelseal-github] |
| `chunkyseal` | — | — | — | — | — | — | — | Official | [Paper][chunkyseal-paper] · [GitHub][chunkyseal-github] |

### Generative methods

Detection used 500 Stable Diffusion 2.1 image pairs. PSNR and SSIM used 100 pairs generated with the same prompt and seed. They measure how much generation changed, so compare them separately from post-hoc image quality. Tree-Ring carries no bits (N/A). The benchmark used `wm_scale=500` for Guidance, while WMZoo defaults to 250.

| Model | PSNR (dB) | SSIM | Mean bit acc. | No edit TPR | Cut TPR | Mask TPR | Mean TPR | Notes | Links |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `treering` | 15.84 | 0.548 | N/A | 100.0 | 19.2 | 100.0 | 72.4 | Reimplementation | [Paper][treering-paper] · [GitHub][treering-github] |
| `gaussian_shading` | 9.74 | 0.264 | 72.5 | 100.0 | 1.0 | 100.0 | 58.7 | Reimplementation | [Paper][gaussian_shading-paper] · [GitHub][gaussian_shading-github] |
| `guidance_vs` | 22.35 | 0.657 | 73.9 | 100.0 | 4.8 | 6.4 | 68.1 | Reimplementation | [Paper][guidance_vs-paper] · [GitHub][guidance_vs-github] |

[Per-condition scores](https://github.com/Bosung-Yang/RobustWatermarking/blob/835eda53a8b7552baa2d90cafbbfd2d82836678d/data/joint_benchmark/summary.csv) · [147-condition means](https://github.com/Bosung-Yang/RobustWatermarking/blob/835eda53a8b7552baa2d90cafbbfd2d82836678d/data/joint_benchmark/table3_rows.csv) · [Image quality](https://github.com/Bosung-Yang/RobustWatermarking/blob/835eda53a8b7552baa2d90cafbbfd2d82836678d/data/baseline_and_repro/quality.csv) · [Protocol](https://github.com/Bosung-Yang/RobustWatermarking/blob/835eda53a8b7552baa2d90cafbbfd2d82836678d/data/README.md)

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
python -m pip install "wmzoo[seal] @ git+https://github.com/Bosung-Yang/WMZoo.git"
git clone --filter=blob:none --sparse https://github.com/facebookresearch/videoseal.git ~/.cache/wmzoo/videoseal
git -C ~/.cache/wmzoo/videoseal sparse-checkout set videoseal configs
git -C ~/.cache/wmzoo/videoseal checkout f12875a9b5e711e0c6e2dc3a22aca18231ce4a1a
```

Now use `wmzoo.load("hidden", device="cpu")` or `wmzoo.load("pixelseal")`. From the [cloned repository](#run-the-example-scripts), try `python examples/roundtrip.py hidden`. PyTorch models default to CUDA when available, otherwise CPU. On first use, card weights come from the card URL and TorchScript models fetch only their encoder and decoder from [the pinned exports](https://huggingface.co/tangtianzhong/img-wm-torchscript/tree/845dc751783db2a03a4b14ea600b0a4a9aba89aa).

Already have the code or weights? Set `WMZOO_VIDEOSEAL_DIR` to the repository root, or pass `repo_dir=` and `cache_dir=` to `load`. Defaults are `$WMZOO_HOME/videoseal` and `$WMZOO_HOME/weights` under `~/.cache/wmzoo`. Restart Python before switching VideoSeal checkouts.

## Generation

For Tree-Ring and Gaussian Shading, install the `sd` extra.

```bash
python -m pip install "wmzoo[sd] @ git+https://github.com/Bosung-Yang/WMZoo.git"
```

For Guidance, replace `[sd]` with `[sd,seal]` and complete the [VideoSeal setup](#videoseal-and-torchscript-backends). The default backbone is `sd2-community/stable-diffusion-2-1-base`. First use may download several GB via Diffusers. To use local weights, pass `model_id="/path/to/diffusers-pipeline"`. These adapters use a custom DDIM loop without an image safety filter.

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

From the [cloned repository](#run-the-example-scripts), run the first command for offline API tests. The second also exercises the three CPU examples and HiDDeN after the VideoSeal setup. The third requires the `sd` extra and creates a small local model.

```bash
python -m unittest discover -s tests -v
WMZOO_TEST_MODELS=dwtdct,dwtdctsvd,rivagan,hidden python -m unittest discover -s tests -v
WMZOO_TEST_SD=1 python -m unittest discover -s tests -v
```

To include distortion and codec tests, run `python -m pip install -e ".[attacks,codecs]"` and then `WMZOO_TEST_ATTACKS=1 WMZOO_TEST_CODECS=1 python -m unittest discover -s tests -v`.

## Contributing a method

1. Implement [WatermarkMethod](wmzoo/base.py) with `embed` or `generate`, plus `detect`.
2. Register the model ID, defaults and lazy loader in [registry.py](wmzoo/registry.py). Keep framework imports inside the loader or backend.
3. Document the weight source, license and installation steps. Add a [round-trip test](tests/test_api.py) and state which weights you tested.

## Credits and license

Adapted from the [MIT-licensed RobustWatermarking method adapters](https://github.com/Bosung-Yang/RobustWatermarking/tree/835eda53a8b7552baa2d90cafbbfd2d82836678d/wmbench/wmbench/methods). The reference tables summarize the same project’s released scores. Images and weights are excluded. The [MIT license](LICENSE) covers the adapter code. Each external implementation and checkpoint retains its own terms.

[dwtdct-paper]: https://thescipub.com/abstract/jcssp.2007.740.746
[dwtdct-github]: https://github.com/ShieldMnt/invisible-watermark
[dwtdctsvd-paper]: https://eudl.eu/doi/10.1109/comswa.2008.4554423
[dwtdctsvd-github]: https://github.com/ShieldMnt/invisible-watermark
[rivagan-paper]: https://arxiv.org/abs/1909.01285
[rivagan-github]: https://github.com/DAI-Lab/RivaGAN
[hidden-paper]: https://arxiv.org/abs/1807.09937
[hidden-github]: https://github.com/jirenz/HiDDeN
[mbrs-paper]: https://arxiv.org/abs/2108.08211
[mbrs-github]: https://github.com/jzyustc/MBRS
[cin-paper]: https://arxiv.org/abs/2212.12678
[cin-github]: https://github.com/rmpku/CIN
[trustmark-paper]: https://arxiv.org/abs/2311.18297
[trustmark-github]: https://github.com/adobe/trustmark
[wam-paper]: https://arxiv.org/abs/2411.07231
[wam-github]: https://github.com/facebookresearch/watermark-anything
[videoseal-paper]: https://arxiv.org/abs/2412.09492
[videoseal-github]: https://github.com/facebookresearch/videoseal
[pixelseal-paper]: https://arxiv.org/abs/2512.16874
[pixelseal-github]: https://github.com/facebookresearch/videoseal
[chunkyseal-paper]: https://arxiv.org/abs/2510.12812
[chunkyseal-github]: https://github.com/facebookresearch/videoseal
[treering-paper]: https://arxiv.org/abs/2305.20030
[treering-github]: https://github.com/YuxinWenRick/tree-ring-watermark
[gaussian_shading-paper]: https://arxiv.org/abs/2404.04956
[gaussian_shading-github]: https://github.com/bsmhmmlf/Gaussian-Shading
[guidance_vs-paper]: https://arxiv.org/abs/2509.22126
[guidance_vs-github]: https://github.com/EnoalG/Guidance-Watermarking-for-Diffusion-Models
