# Image distortion simulator

Use `wmzoo.attack(image, name, **parameters)` between embedding and detection. Images are RGB NumPy arrays of shape `(H, W, 3)` with dtype `uint8`. Every operation returns a new image. With a fixed integer seed, stochastic steps use the same draws for the same input dimensions, implementation and step order. Set a different seed for each image.

```bash
python -m pip install -e '.[riva,attacks]'
python examples/distort.py rivagan --preset quick
python examples/distort.py dwtdct --attack '{"name":"jpeg","quality":60}' --attack '{"name":"gaussian_noise","sigma":5}' --save-dir outputs
```

The CLI embeds once, prints the unedited baseline and then reports each trial's bit accuracy. Use `--image photo.jpg` to replace the synthetic test pattern. `--save-dir` writes the message and a lossless PNG per trial, replacing matching filenames. All image operations run locally. No images are sent to an external service.

## Chain versus independent trials

```python
import numpy as np
from PIL import Image
import wmzoo

rgb = np.asarray(Image.open("photo.jpg").convert("RGB"))
model = wmzoo.load("rivagan")
msg = model.random_message(seed=7)
marked = model.embed(rgb, msg)

# One sequence. The second operation receives the result of the first.
steps = [{"name": "jpeg", "quality": 60}, {"name": "gaussian_noise", "sigma": 5}]
received = wmzoo.attack(marked, steps, seed=10)
print(model.detect(received).bit_accuracy(msg))

# Each case starts again from marked. The first case is identity.
for case in wmzoo.attack_preset("quick"):
    received = wmzoo.attack(marked, case, seed=10)
    print(case, model.detect(received).bit_accuracy(msg))
```

Use `wmzoo.list_attacks()` and `wmzoo.list_presets()` to discover operations and suites. You can apply any suite to any compatible model. For generated images, pass the marked output of `model.generate` to the same function. For Tree-Ring read `model.detect(received).score`.

## Operation reference

Defaults are shown below. Parameters use pixel units unless stated otherwise. The `attacks` extra provides Pillow and OpenCV. The catalog and NumPy-only operations also work with just the base package.

| Operation | Parameters and behavior |
|---|---|
| `identity` | Copy the input unchanged |
| `jpeg`, `webp` | `quality=75` from 1 to 100. Encode and decode in memory using Pillow |
| `jpeg_mask`, `jpeg_drop` | Approximate training distortions on 8×8 DCT blocks. Mask keeps a 5×5 luma and 3×3 chroma square. Drop uses probability (row + column) / 14. Neither writes a JPEG stream |
| `linjpeg` | `diagonals=8` from 0 to 15. Subsample chroma by two, keep low-frequency DCT diagonals, reconstruct and round to RGB bytes |
| `resize` | `scale=0.5`, optional `width_scale` overrides horizontal scale. Set `restore=True` for a round trip. `interpolation="bilinear"` uses Pillow method names |
| `rotate`, `hflip` | Rotation uses `degrees=10` counterclockwise, black background, `interpolation="nearest"`. Horizontal flip takes no arguments |
| `perspective`, `affine` | Move corners inward at random with `strength=0.3` in [0, 1]. Affine applies horizontal shear of `shear=10` degrees |
| `brightness`, `contrast`, `saturation`, `sharpness` | Pillow `factor=1.5`, with 1 preserving the image |
| `brightness_add`, `hue` | `delta=0.2` adds 51 to each RGB channel. Hue uses `shift=0.1` turns in [−0.5, 0.5] |
| `color_jitter` | Random order and strengths. Default jitter amplitudes are `brightness=0.1`, `contrast=0.1`, `saturation=0.1`, `hue=0.02` |
| `rgb_shift`, `grayscale`, `posterize` | Independent channel offsets within ±`limit=0.05` of full range, grayscale replicated to RGB, or `bits=4` most significant bits per channel |
| `gaussian_blur`, `pil_blur` | OpenCV with `sigma=1` or explicit odd `k` (kernel-only sigma = 0.15k + 0.35). Pillow uses `radius=4` |
| `median_blur`, `box_blur`, `motion_blur` | Odd `k` defaults to 3, 5 and 7 respectively. Motion uses `angle=0` degrees and `direction=0` in [−1, 1] for line weighting |
| `gaussian_noise` | `sigma=10` on 0–255. Default clipping. `wrap=True` truncates noise toward zero and adds modulo 256 |
| `salt_pepper` | `p=0.05` total probability. `per_channel=True` draws independently for each channel |
| `dropout` | `original=rgb` must be the aligned, unmarked input. `keep=0.3` retains 30% of marked pixels on average, independently by pixel |
| `mjpeg`, `h264`, `h264rgb`, `h265` | Install `.[codecs]` with PyAV encoders enabled. Single-frame round trips, minimum 32×32. MJPEG uses `qscale=4` (2–31), the others use `crf=30` (0–51). Odd dimensions are temporarily extended by one pixel as needed |
| `vae`, `regeneration` | Pass `backbone=model.sd` from a loaded WMZoo SD method. VAE uses the posterior mean. Regeneration adds noise and runs the final `steps=4` of a `total_steps=50` DDIM schedule with `prompt=""`. Use native generation dimensions |
| `average` | Supply `residual`, a floating-point H×W×3 mean of paired marked minus unmarked images computed in signed pixel units. Subtracts `strength=1` times that residual |

## Presets and sources

These are simulations of selected image distortions. Values, random draws, interpolation and codecs can differ from the authors' experiments. They do not reproduce complete training schedules, multi-frame video evaluation or published scores. Neural reconstruction and residual tests require extra inputs and run only when called explicitly in Python.

| Preset | Coverage |
|---|---|
| `quick` | JPEG, blur, noise, downscale and restore, brightness. A general smoke test, suitable for the DWT methods |
| [`rivagan`](https://arxiv.org/abs/1909.01285) | Single-frame MJPEG and scaling |
| [`hidden`](https://arxiv.org/abs/1807.09937), [`mbrs`](https://arxiv.org/abs/2108.08211) | Pixel dropout, Gaussian blur, real and simulated JPEG. Pass `original=rgb` to `attack_preset` |
| [`cin`](https://arxiv.org/abs/2212.12678) | Dropout, resampling, Gaussian blur and noise, impulse noise, real and simulated JPEG, color, rotation and shear. Requires `original=rgb` |
| [`trustmark`](https://arxiv.org/abs/2311.18297), `trustmark_medium`, `trustmark_low` | High, medium and low settings. Samples individual effects at representative strengths, including color jitter, channel shifts, motion blur and posterization |
| [`wam`](https://arxiv.org/abs/2411.07231) | Flip, rotation, resize, perspective, color, filtering and JPEG |
| [`videoseal`](https://arxiv.org/abs/2412.09492), [`pixelseal`](https://arxiv.org/abs/2512.16874) | Shared sweep over rotation, flip, scaling, perspective, color, filters and JPEG. PixelSeal also includes grayscale |
| [`chunkyseal`](https://arxiv.org/abs/2510.12812) | VideoSeal sweep plus LinJPEG with 8, 10 and 15 diagonals from the paper's capacity analysis |
| `codecs` | MJPEG plus H.264, RGB H.264 and H.265 at CRF 23, 30, 40, 50. Requires the codecs extra |
| [`treering`](https://arxiv.org/abs/2305.20030) | 75° rotation, JPEG 25, Pillow blur, wrapping Gaussian noise and brightness jitter |
| [`gaussian_shading`](https://arxiv.org/abs/2404.04956) | JPEG 25, blur, median, wrapping Gaussian noise, per-channel impulses, resize and restore, brightness jitter |
| [`guidance_vs`](https://arxiv.org/abs/2509.22126) | JPEG 50/80, additive brightness, contrast, rotation, Gaussian and median filters |

To reproduce the randomized brightness setting in the Tree-Ring and Gaussian Shading code paths, these presets use amplitude 6 and sample factors in [0, 7]. The wrap option also follows the original byte arithmetic. For conventional clipped noise use `wmzoo.attack(marked, "gaussian_noise", sigma=12.75)`.

A size-changing operation can make an input unreadable. For example, the DWT methods and RivaGAN need 65,536 pixels. The example prints `unreadable` for this case. The API preserves the requested size and lets the detector report the failure.
