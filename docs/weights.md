# Model files and offline use

[Model catalog](../README.md#catalog) · [한국어](../README.ko.md#가중치-받기) · [Download manifest](../wmzoo/_files.json)

Each of these 14 IDs supports `wmzoo.load`, `embed` and `detect`. The package includes the integration code and file manifest. Downloads go directly from the upstream hosts to your computer. Review the linked source and terms before running third-party code or loading weights.

## First use

Choose the extra in the table. You can combine extras in the same install. The preview lists URLs, local paths and file sizes without making network requests.

```bash
python -m pip install "wmzoo[neural,stamp,signal] @ git+https://github.com/Bosung-Yang/WMZoo.git"
python -m wmzoo.fetch hidden30 stega_stamp dct_marker
python -m wmzoo.fetch hidden30 stega_stamp dct_marker --download
```

```python
import numpy as np
import wmzoo

image = np.random.default_rng(7).integers(20, 230, (256, 256, 3), dtype=np.uint8)
model = wmzoo.load("hidden30", device="cpu")
message = model.random_message(seed=3)
marked = model.embed(image, message)
result = model.detect(marked)
print(result.score if message is None else result.bit_accuracy(message))
```

For CAT, install the `cat` extra and set up the [VideoSeal checkout](../README.md#videoseal-and-torchscript-backends). If you already have that checkout, set `WMZOO_VIDEOSEAL_DIR` to its root. Fetch T1, T2 or both.

```bash
python -m pip install "wmzoo[cat] @ git+https://github.com/Bosung-Yang/WMZoo.git"
python -m wmzoo.fetch pixelseal_cat_t1 pixelseal_cat_t2 --download
```

## Sources and size

MB uses 1,000,000 bytes and includes the files selected by `fetch` for a single ID. Python packages and the separate VideoSeal checkout are extra. CAT configurations share three small files. StegaStamp uses the WAVES graph directly. The WIBE link describes the corresponding ONNX variant.

| Model ID | Extra | MB | Implementation reference | Weights |
|---|---|---:|---|---|
| `pixelseal_cat_t1` | `cat` | 634.749 | [CAT](https://github.com/Asatheesh6561/CAT/tree/ab632c162005fc43dd86cd6722080a2c8c8bd25d) | [CAT T1][cat1] / [T2][cat2] |
| `pixelseal_cat_t2` | `cat` | 632.582 | [CAT](https://github.com/Asatheesh6561/CAT/tree/ab632c162005fc43dd86cd6722080a2c8c8bd25d) | [CAT T1][cat1] / [T2][cat2] |
| `maskwm_d32` | `neural` | 253.765 | [MaskWM](https://github.com/hurunyi/MaskWM/tree/00864624446a57d2cf5d56dab73095ef64c6ade6) | [MaskWM weights][mask] |
| `fin_jpeg` | `neural` | 9.313 | [FIN](https://github.com/QQiuyp/FIN/tree/f77222ffe9089a5a204e0fd37bd1e33a905be1ed) | Source repository |
| `pimog` | `neural` | 5.183 | [PIMoG](https://github.com/FangHanNUS/PIMoG-An-Effective-Screen-shooting-Noise-Layer-Simulation-for-Deep-Learning-Based-Watermarking-Netw/tree/848864322b364b4becb6f07215a951465f7469d4) | Source repository |
| `hidden30` | `neural` | 5.914 | [Hidden](https://github.com/ando-khachatryan/HiDDeN/tree/556f76dd0602e4351ed4c19bd2ee87d50ef3c0de) | Source repository |
| `stega_stamp` | `stamp` | 218.974 | [WIBE](https://github.com/ispras/wibe/tree/e2e3b3c584a393eeacf002d8f6ea15d8ad7a161c/src/wibench/image/algorithms/stega_stamp) | [WAVES ONNX][waves] |
| `dwsf` | `neural` | 32.846 | [DWSF](https://github.com/bytedance/DWSF/tree/2b3a4dbf5239a43d69cb4e5d090d4c856f7b6b6a) | [WIBE files][ds] |
| `sepmark_c128` | `neural` | 576.665 | [SepMark](https://github.com/sh1newu/SepMark/tree/4bf060da5b31abc2d623b6edf8aafcdd2d2f8db1) | [WIBE files][sep] |
| `robust_wide` | `neural` | 1783.802 | [RobustWide](https://github.com/hurunyi/Robust-Wide/tree/6a2ee6c991b27f36f2980a7de5c6d7b064c9fa11) | [WIBE files][rw] |
| `arwgan` | `neural` | 26.248 | [ARWGAN](https://github.com/river-huang/ARWGAN/tree/937a224f49bc98c65138ae9807c7ce28ad387c13) | [WIBE files][ar] |
| `dct_marker` | `signal` | 0.006 | [WIBE](https://github.com/ispras/wibe/tree/e2e3b3c584a393eeacf002d8f6ea15d8ad7a161c/src/wibench/image/algorithms/dct_marker) | No trained weights |
| `dft_circle` | `signal` | 0.005 | [WIBE](https://github.com/ispras/wibe/tree/e2e3b3c584a393eeacf002d8f6ea15d8ad7a161c/src/wibench/image/algorithms/dft_circle) | No trained weights |
| `dwt_svm` | `signal` | 0.006 | [WIBE](https://github.com/ispras/wibe/tree/e2e3b3c584a393eeacf002d8f6ea15d8ad7a161c/src/wibench/image/algorithms/dwt_svm) | No trained weights |

- **CAT** uses two distinct 128-bit checkpoints. Use `scaling_w` to change the default strength of 0.2. Plain `pixelseal` has a different payload.
- **HiDDeN** uses the combined-noise checkpoint for `hidden30`. The existing `hidden` ID uses a 48-bit TorchScript export.
- **DWSF** uses the upstream networks and two-pass locator. WMZoo selects disjoint 128-pixel patches with a configurable `seed` and uses the requested device for the upstream CUDA transfers. Both sides of the cover must be at least 128 pixels. The detector needs no patch coordinates.
- **SepMark** reads decoder C. **StegaStamp** returns 100 raw bits before error correction. StegaStamp and the three signal methods run on CPU.
- **DCT CAISS**, **DFT Circle** and **DWT-SVM** accept a `key` of 256, 200 and 512 binary entries respectively. Provide both zeros and ones. The default key is public and intended for examples. Keep the same key for embedding and detection. WMZoo corrects the row and column order of the DFT strength calculation for rectangular images. DFT Circle needs at least 132 pixels per side and returns a correlation score for `msg=None`. DWT-SVM fits a classifier on the received image.

## Cache and verification

The cache is `$WMZOO_HOME/weights`, normally `~/.cache/wmzoo/weights`. To choose a different folder use the same path for both calls.

```bash
python -m wmzoo.fetch dwsf --download --cache-dir ./weights
python -c "import wmzoo; print(wmzoo.load('dwsf', cache_dir='./weights').info())"
```

The downloader verifies existing files, skips valid ones and leaves mismatched files untouched. It checks the size of every file. Python source is checked against its pinned SHA-256 before execution. CAT and SepMark check the inference tensors separately from training state. CAT also checks the full checkpoint hash on download. Other files use whole-file SHA-256. For an offline machine, copy the prepared cache with its subdirectories and install the same dependencies. Include the VideoSeal checkout for CAT.

If you have trouble downloading the weights, please [open an issue](https://github.com/Bosung-Yang/WMZoo/issues/new). We’ll help you locate an official source or provide the weights directly if the license permits. Include the model ID and error, and remove any tokens, private paths or signed links.

## Terms

WMZoo’s [MIT license](../LICENSE) covers its own code. Upstream code and checkpoints retain their respective terms. See the linked projects and model cards, including [DWSF’s noncommercial terms](https://github.com/bytedance/DWSF/blob/2b3a4dbf5239a43d69cb4e5d090d4c856f7b6b6a/LICENSE), [PIMoG’s GPL](https://github.com/FangHanNUS/PIMoG-An-Effective-Screen-shooting-Noise-Layer-Simulation-for-Deep-Learning-Based-Watermarking-Netw/blob/848864322b364b4becb6f07215a951465f7469d4/LICENSE) and the [WIBE license](https://github.com/ispras/wibe/blob/e2e3b3c584a393eeacf002d8f6ea15d8ad7a161c/LICENSE). Check permission for each file before redistribution.

[cat1]: https://huggingface.co/asatheesh/CAT-Pixelseal-Single-Step
[cat2]: https://huggingface.co/asatheesh/CAT-Pixelseal-Compositional
[mask]: https://huggingface.co/Runyi-Hu/MaskWM
[waves]: https://github.com/umd-huang-lab/WAVES/tree/main/decoders
[ds]: https://nextcloud.ispras.ru/index.php/s/F39nKXowAEpZyMy
[rw]: https://nextcloud.ispras.ru/index.php/s/6PWaxBTBJTA688x
[ar]: https://nextcloud.ispras.ru/index.php/s/4THrnJDdjF6xGMc
[sep]: https://nextcloud.ispras.ru/index.php/s/KGwxqaX97QtKP2c
