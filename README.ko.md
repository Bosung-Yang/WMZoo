# WMZoo

**이미지 워터마킹 28개 모델과 설정을 하나의 Python API로 사용합니다.** 기존 이미지에 삽입하는 25개와 이미지 생성 중에 삽입하는 3개를 지원합니다. 모두 `detect()`로 판독합니다.

[English](README.md) · [가중치 받기](#가중치-받기) · [왜곡 시뮬레이션](docs/distortions.md) · [모델별 비트 수와 설치 옵션](#모델-선택하기) · [구현 출처](#구현-출처) · [모델별 결과](#모델별-결과) · [검증 범위](README.md#test-coverage)

## GitHub에서 바로 설치하기

Python 3.10 이상과 Git이 필요합니다. 기본 패키지는 NumPy만 설치합니다. 두 번째 명령으로 가중치를 내려받지 않고 28개 모델의 목록을 확인할 수 있습니다.

```bash
python -m pip install git+https://github.com/Bosung-Yang/WMZoo.git
python -m wmzoo
```

## 가중치 받기

설치 옵션이 `neural`, `cat`, `stamp`, `signal`인 14개 설정에는 `wmzoo.fetch`를 사용합니다. DWSF 예제에서 두 번째 명령은 파일별 출처와 크기를 출력합니다. 세 번째 명령은 각 배포처에서 필요한 파일을 받아 무결성을 검사합니다.

```bash
python -m pip install "wmzoo[neural] @ git+https://github.com/Bosung-Yang/WMZoo.git"
python -m wmzoo.fetch dwsf
python -m wmzoo.fetch dwsf --download
python -c "import wmzoo; print(wmzoo.load('dwsf', device='cpu').info())"
```

캐시 기본값은 `~/.cache/wmzoo/weights`입니다. 이 14개 설정은 파일을 준비한 뒤 오프라인에서 불러올 수 있습니다. 신뢰할 수 있는 출처인지 확인하세요. 외부 Python 코드가 실행되는 모델도 있습니다. CAT은 [VideoSeal 설치](README.md#videoseal-and-torchscript-backends)가 필요합니다. [모델별 파일과 설정](docs/weights.md)에서 출처, 캐시 변경 방법과 라이선스 안내를 확인하세요.

가중치를 받는 데 문제가 있으면 [이슈를 등록해 주세요](https://github.com/Bosung-Yang/WMZoo/issues/new). 공식 배포처를 찾도록 돕고, 라이선스가 허용하는 경우 가중치를 직접 제공하겠습니다.

## CPU에서 세 가지 방식 실행하기

다음 명령으로 WMZoo와 함께 DWT-DCT, DWT-DCT-SVD, RivaGAN 및 아래 왜곡 예제에 필요한 패키지를 설치하세요.

```bash
python -m pip install "wmzoo[riva,attacks] @ git+https://github.com/Bosung-Yang/WMZoo.git"
```

`riva` 옵션은 PyTorch, ONNX Runtime과 `invisible-watermark`를 설치합니다. 이 패키지에 두 가지 DWT 방식과 RivaGAN 가중치가 들어 있습니다. `attacks` 옵션은 Pillow와 OpenCV를 설치합니다.

## 내 사진에 워터마크 넣기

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

- 이미지는 RGB 순서의 `uint8` NumPy 배열입니다. 위 세 방식은 픽셀이 65,536개 이상인 이미지를 받습니다.
- 직접 메시지를 지정하려면 길이가 `model.nbits`인 0과 1의 배열을 넣으세요.
- `result.bits`는 복원한 메시지입니다. `result.bit_accuracy(message)`는 원래 메시지와 일치하는 비트의 비율입니다. 사진 한 장의 복원율로 모델 순위나 워터마크 존재 여부를 판단할 수는 없습니다.

### 예제 스크립트 실행하기

위 옵션을 설치한 뒤 `examples/`의 스크립트를 사용하려면 저장소를 복제하세요. 첫 예제는 입력 이미지를 직접 만듭니다.

```bash
git clone https://github.com/Bosung-Yang/WMZoo.git
cd WMZoo
python examples/roundtrip.py dwtdct dwtdctsvd rivagan
```

내 사진으로 결과를 저장하려면 저장소 루트에서 아래 명령을 실행하세요. 모델마다 PNG 이미지와 원래 메시지가 담긴 `.npy` 파일을 만듭니다. 같은 이름의 파일은 덮어씁니다.

```bash
python examples/roundtrip.py dwtdct rivagan --image photo.jpg --save-dir outputs
```

## 삽입 → 왜곡 → 검출

[CPU 예제의 설치 옵션](#cpu에서-세-가지-방식-실행하기)을 사용했다면 위에서 읽은 RGB 이미지로 바로 실행할 수 있습니다.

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

리스트를 전달하면 앞 단계의 출력에 다음 왜곡을 적용합니다. 각각의 왜곡을 따로 비교하려면 아래처럼 같은 워터마크 이미지에서 매번 시작하세요.

```python
for case in wmzoo.attack_preset("quick"):
    received = wmzoo.attack(marked, case, seed=42)
    print(case, model.detect(received).bit_accuracy(msg))
```

[저장소를 복제했다면](#예제-스크립트-실행하기) `python examples/distort.py rivagan --preset quick`으로도 실행할 수 있습니다. `wmzoo.list_attacks()`와 `wmzoo.list_presets()`로 목록을 확인하세요. [왜곡별 파라미터와 논문 출처](docs/distortions.md)에 연산별 단위와 근사 방식, 추가 설치 옵션을 정리했습니다. 프리셋은 논문에서 선택한 왜곡을 시뮬레이션하며 전체 실험과 수치가 일치한다고 보장하지 않습니다.

## 모델 선택하기

[CPU 예제 설치 명령](#cpu에서-세-가지-방식-실행하기)의 `riva,attacks`를 표의 **설치 옵션** 값으로 바꾸면 원하는 모델의 의존성을 설치할 수 있습니다.

**공식** 링크는 논문 저자의 저장소로 연결됩니다. WMZoo가 사용하는 구현은 비고에서 확인하세요. DWT 두 방식은 특정 논문과 코드의 일치 여부를 확인하기 어려워 관련 논문과 실제 사용한 [패키지의 구현 설명](https://github.com/ShieldMnt/invisible-watermark/wiki/Frequency-Methods)을 함께 안내합니다.

| 모델 ID | 방식 | 기본 비트 수 | 설치 옵션 | 비고 | 논문 | GitHub |
|---|---|---:|---|---|---|---|
| `dwtdct` | DWT-DCT | 48 | `dwt` | 외부 패키지 | [관련 논문][dwtdct-paper] | [패키지][dwtdct-github] |
| `dwtdctsvd` | DWT-DCT-SVD | 48 | `dwt` | 외부 패키지 | [관련 논문][dwtdctsvd-paper] | [패키지][dwtdctsvd-github] |
| `rivagan` | RivaGAN | 32 | `riva` | 외부 패키지 | [arXiv][rivagan-paper] | [공식][rivagan-github] |
| `hidden` | HiDDeN | 48 | `seal` | 커뮤니티 변환본 | [arXiv][hidden-paper] | [공식][hidden-github] |
| `mbrs` | MBRS | 256 | `seal` | 커뮤니티 변환본 | [arXiv][mbrs-paper] | [공식][mbrs-github] |
| `cin` | CIN | 30 | `seal` | 커뮤니티 변환본 | [arXiv][cin-paper] | [공식][cin-github] |
| `trustmark` | TrustMark Q | 100 | `seal` | 커뮤니티 변환본 | [arXiv][trustmark-paper] | [공식][trustmark-github] |
| `wam` | Watermark Anything | 32 | `seal` | 커뮤니티 변환본 | [arXiv][wam-paper] | [공식][wam-github] |
| `videoseal` | VideoSeal 1.0 | 256 | `seal` | 공식 구현 | [arXiv][videoseal-paper] | [공식][videoseal-github] |
| `pixelseal` | PixelSeal | 256 | `seal` | 공식 구현 | [arXiv][pixelseal-paper] | [공식][pixelseal-github] |
| `chunkyseal` | ChunkySeal | 1024 | `seal` | 공식 구현 | [arXiv][chunkyseal-paper] | [공식][chunkyseal-github] |
| `pixelseal_cat_t1` | CAT PixelSeal T=1 | 128 | `cat` | 단일 단계 | [논문](https://arxiv.org/abs/2605.16720) | [구현](https://github.com/Asatheesh6561/CAT/tree/ab632c162005fc43dd86cd6722080a2c8c8bd25d) |
| `pixelseal_cat_t2` | CAT PixelSeal T=2 | 128 | `cat` | 복합 단계 | [논문](https://arxiv.org/abs/2605.16720) | [구현](https://github.com/Asatheesh6561/CAT/tree/ab632c162005fc43dd86cd6722080a2c8c8bd25d) |
| `maskwm_d32` | MaskWM D | 32 | `neural` | 전역 메시지 | [논문](https://arxiv.org/abs/2504.12739) | [구현](https://github.com/hurunyi/MaskWM/tree/00864624446a57d2cf5d56dab73095ef64c6ade6) |
| `fin_jpeg` | FIN JPEG | 64 | `neural` | JPEG 체크포인트 | [논문](https://doi.org/10.1609/aaai.v37i4.25633) | [구현](https://github.com/QQiuyp/FIN/tree/f77222ffe9089a5a204e0fd37bd1e33a905be1ed) |
| `pimog` | PIMoG ScreenShooting | 30 | `neural` | ScreenShooting | [논문](https://doi.org/10.1145/3503161.3548049) | [구현](https://github.com/FangHanNUS/PIMoG-An-Effective-Screen-shooting-Noise-Layer-Simulation-for-Deep-Learning-Based-Watermarking-Netw/tree/848864322b364b4becb6f07215a951465f7469d4) |
| `hidden30` | HiDDeN 30 | 30 | `neural` | 복합 잡음 학습본 | [논문](https://arxiv.org/abs/1807.09937) | [구현](https://github.com/ando-khachatryan/HiDDeN/tree/556f76dd0602e4351ed4c19bd2ee87d50ef3c0de) |
| `stega_stamp` | StegaStamp ONNX | 100 | `stamp` | 원시 비트, CPU | [논문](https://arxiv.org/abs/1904.05343) | [구현](https://github.com/umd-huang-lab/WAVES) |
| `dwsf` | DWSF | 30 | `neural` | 블록 위치 자체 검출 | [논문](https://arxiv.org/abs/2310.14532) | [구현](https://github.com/bytedance/DWSF/tree/2b3a4dbf5239a43d69cb4e5d090d4c856f7b6b6a) |
| `sepmark_c128` | SepMark C | 128 | `neural` | 디코더 C | [논문](https://arxiv.org/abs/2305.06321) | [구현](https://github.com/sh1newu/SepMark/tree/4bf060da5b31abc2d623b6edf8aafcdd2d2f8db1) |
| `robust_wide` | Robust-Wide | 64 | `neural` | 64비트 체크포인트 | [논문](https://arxiv.org/abs/2402.12688) | [구현](https://github.com/hurunyi/Robust-Wide/tree/6a2ee6c991b27f36f2980a7de5c6d7b064c9fa11) |
| `arwgan` | ARWGAN | 30 | `neural` | 30비트 체크포인트 | [논문](https://doi.org/10.1109/TIM.2023.3285981) | [구현](https://github.com/river-huang/ARWGAN/tree/937a224f49bc98c65138ae9807c7ce28ad387c13) |
| `dct_marker` | DCT CAISS | 100 | `signal` | 256비트 키 | [논문](https://link.springer.com/article/10.1007/s11042-013-1544-3) | [구현](https://github.com/ispras/wibe/tree/e2e3b3c584a393eeacf002d8f6ea15d8ad7a161c/src/wibench/image/algorithms/dct_marker) |
| `dft_circle` | DFT Circle | 0 | `signal` | 점수 전용 | [논문](https://doi.org/10.1117/1.3609010) | [구현](https://github.com/ispras/wibe/tree/e2e3b3c584a393eeacf002d8f6ea15d8ad7a161c/src/wibench/image/algorithms/dft_circle) |
| `dwt_svm` | DWT-SVM | 512 | `signal` | 512비트 키 | [논문](https://doi.org/10.1007/s00521-018-3647-2) | [구현](https://github.com/ispras/wibe/tree/e2e3b3c584a393eeacf002d8f6ea15d8ad7a161c/src/wibench/image/algorithms/dwt_svm) |
| `treering` | Tree-Ring | 0 | `sd` | 재구현 | [arXiv][treering-paper] | [공식][treering-github] |
| `gaussian_shading` | Gaussian Shading | 256 | `sd` | 재구현 | [arXiv][gaussian_shading-paper] | [공식][gaussian_shading-github] |
| `guidance_vs` | Guidance Watermarking | 256 | `sd,seal` | 재구현 | [arXiv][guidance_vs-paper] | [공식][guidance_vs-github] |

`seal` 옵션을 사용하는 모델은 [VideoSeal 소스 설정](README.md#videoseal-and-torchscript-backends)이 한 번 필요합니다. 설정한 뒤에는 `wmzoo.load("hidden")`처럼 이름으로 불러옵니다. 첫 실행 시 필요한 가중치를 받습니다. VideoSeal도 이 패키지에서는 이미지 한 장씩 처리합니다.

### 구현 출처

비고는 `wmzoo.load()`가 기본으로 사용하는 코드와 모델 파일의 출처를 나타냅니다. [실행 검증 범위](README.md#test-coverage)는 별도로 표시합니다.

- **공식 구현** — VideoSeal, PixelSeal, ChunkySeal은 [저자들이 공개한 코드와 모델 카드, 체크포인트](https://github.com/facebookresearch/videoseal/tree/f12875a9b5e711e0c6e2dc3a22aca18231ce4a1a)를 사용합니다.
- **커뮤니티 변환본** — [VideoSeal 문서에서 안내하는 커뮤니티 배포본](https://github.com/facebookresearch/videoseal/blob/f12875a9b5e711e0c6e2dc3a22aca18231ce4a1a/docs/baselines.md#from-the-community)을 TorchScript 형식으로 불러옵니다. HiDDeN은 48비트로 재학습한 버전입니다. 이 분류는 배포 파일의 출처를 가리키며 원본 가중치의 학습 주체와는 별개입니다.
- **외부 패키지** — [invisible-watermark 0.2.0](https://pypi.org/project/invisible-watermark/0.2.0/)의 DWT 구현 두 가지와 패키지에 포함된 RivaGAN ONNX 모델을 사용합니다.
- **재구현** — [RobustWatermarking의 재구현 코드](https://github.com/Bosung-Yang/RobustWatermarking/tree/835eda53a8b7552baa2d90cafbbfd2d82836678d/wmbench/wmbench/methods)를 사용합니다. Guidance는 생성 과정을 재구현하고 검출기에는 공식 VideoSeal 모델을 사용합니다.


## 모델별 결과

**RobustWatermarking**에서 공개한 실험 결과입니다. 이 패키지에서 직접 확인한 범위는 [WMZoo 테스트 내역](README.md#test-coverage)에 따로 정리했습니다.

비트 정확도와 검출률(TPR)의 단위는 %입니다. 각 방식의 검출 임계값은 워터마크가 없는 원본 이미지에서 오탐률 1%를 목표로 정했습니다. 평균은 11개 방식이 모두 평가된 147개 조건에 같은 가중치를 주어 계산했으며, 무편집 조건도 포함합니다.

- **잘라내기**는 무작위 위치에서 전체 면적의 50%를 남기고 나머지를 잘라냅니다.
- **검은 마스크**는 면적의 50%를 원래 위치에 두고 나머지를 검게 채웁니다. PixelSeal의 검출률은 잘라내기에서 100.0%, 검은 마스크에서 14.8%였습니다.

### 기존 이미지에 삽입하는 방식

COCO val2017 이미지 500장을 사용했습니다. PSNR과 SSIM은 워터마크를 넣은 이미지와 원본을 비교한 값입니다. 대시(—)는 공개 실험에 결과가 없는 경우입니다.

| 모델 | PSNR (dB) | SSIM | 평균 비트 정확도 | 무편집 TPR | 잘라내기 TPR | 검은 마스크 TPR | 평균 TPR | 비고 | 링크 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `dwtdct` | 37.88 | 0.968 | 58.3 | 87.0 | 0.6 | 85.8 | 19.0 | 외부 패키지 | [관련 논문][dwtdct-paper] · [패키지][dwtdct-github] |
| `dwtdctsvd` | — | — | — | — | — | — | — | 외부 패키지 | [관련 논문][dwtdctsvd-paper] · [패키지][dwtdctsvd-github] |
| `rivagan` | — | — | — | — | — | — | — | 외부 패키지 | [논문][rivagan-paper] · [공식 GitHub][rivagan-github] |
| `hidden` | 30.63 | 0.818 | 88.0 | 100.0 | 100.0 | 100.0 | 92.8 | 커뮤니티 변환본 | [논문][hidden-paper] · [공식 GitHub][hidden-github] |
| `mbrs` | 46.11 | 0.994 | 60.6 | 100.0 | 0.6 | 100.0 | 39.0 | 커뮤니티 변환본 | [논문][mbrs-paper] · [공식 GitHub][mbrs-github] |
| `cin` | 45.03 | 0.992 | 71.0 | 100.0 | 0.6 | 100.0 | 45.3 | 커뮤니티 변환본 | [논문][cin-paper] · [공식 GitHub][cin-github] |
| `trustmark` | 42.45 | 0.990 | 81.6 | 100.0 | 21.4 | 100.0 | 72.4 | 커뮤니티 변환본 | [논문][trustmark-paper] · [공식 GitHub][trustmark-github] |
| `wam` | 38.89 | 0.977 | 91.7 | 100.0 | 100.0 | 100.0 | 91.8 | 커뮤니티 변환본 | [논문][wam-paper] · [공식 GitHub][wam-github] |
| `videoseal` | 44.99 | 0.994 | 84.2 | 100.0 | 87.8 | 88.8 | 81.3 | 공식 구현 | [논문][videoseal-paper] · [공식 GitHub][videoseal-github] |
| `pixelseal` | 46.01 | 0.993 | 87.7 | 100.0 | 100.0 | 14.8 | 85.0 | 공식 구현 | [논문][pixelseal-paper] · [공식 GitHub][pixelseal-github] |
| `chunkyseal` | — | — | — | — | — | — | — | 공식 구현 | [논문][chunkyseal-paper] · [공식 GitHub][chunkyseal-github] |

### 생성 중 삽입하는 방식

검출에는 Stable Diffusion 2.1 이미지 500쌍을 사용했습니다. PSNR과 SSIM은 프롬프트와 시드가 같은 100쌍에서 계산했습니다. 생성 결과 자체가 얼마나 바뀌었는지 나타내므로 위 표의 화질 수치와 분리해 해석하세요. Tree-Ring은 메시지가 없어 비트 정확도가 적용되지 않습니다(N/A). Guidance의 `wm_scale`은 공개 실험에서 500, WMZoo 기본값은 250입니다.

| 모델 | PSNR (dB) | SSIM | 평균 비트 정확도 | 무편집 TPR | 잘라내기 TPR | 검은 마스크 TPR | 평균 TPR | 비고 | 링크 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `treering` | 15.84 | 0.548 | N/A | 100.0 | 19.2 | 100.0 | 72.4 | 재구현 | [논문][treering-paper] · [공식 GitHub][treering-github] |
| `gaussian_shading` | 9.74 | 0.264 | 72.5 | 100.0 | 1.0 | 100.0 | 58.7 | 재구현 | [논문][gaussian_shading-paper] · [공식 GitHub][gaussian_shading-github] |
| `guidance_vs` | 22.35 | 0.657 | 73.9 | 100.0 | 4.8 | 6.4 | 68.1 | 재구현 | [논문][guidance_vs-paper] · [공식 GitHub][guidance_vs-github] |

[조건별 검출률](https://github.com/Bosung-Yang/RobustWatermarking/blob/835eda53a8b7552baa2d90cafbbfd2d82836678d/data/joint_benchmark/summary.csv) · [공통 147개 조건 평균](https://github.com/Bosung-Yang/RobustWatermarking/blob/835eda53a8b7552baa2d90cafbbfd2d82836678d/data/joint_benchmark/table3_rows.csv) · [화질](https://github.com/Bosung-Yang/RobustWatermarking/blob/835eda53a8b7552baa2d90cafbbfd2d82836678d/data/baseline_and_repro/quality.csv) · [평가 방법](https://github.com/Bosung-Yang/RobustWatermarking/blob/835eda53a8b7552baa2d90cafbbfd2d82836678d/data/README.md)

## 생성형 모델 사용하기

Tree-Ring과 Gaussian Shading은 `sd` 옵션으로 설치하세요.

```bash
python -m pip install "wmzoo[sd] @ git+https://github.com/Bosung-Yang/WMZoo.git"
```

Guidance는 `[sd]`를 `[sd,seal]`로 바꿔 설치한 뒤 [VideoSeal 설정](README.md#videoseal-and-torchscript-backends)을 마쳐야 합니다. 기본 Stable Diffusion 모델은 처음 실행할 때 수 GB를 내려받을 수 있습니다. 로컬 모델이 있다면 `load`에 `model_id="/path/to/diffusers-pipeline"`을 지정하세요.

```python
import wmzoo

model = wmzoo.load("treering")
message = model.random_message(seed=7)
marked, clean = model.generate("A lighthouse at dusk", seed=42, msg=message)
result = model.detect(marked)
print(result.score if message is None else result.bit_accuracy(message))
```

`generate`는 워터마크를 넣은 이미지와 비교용 이미지를 반환합니다. Tree-Ring은 메시지가 없는 방식이라 `message`가 `None`이고, `result.score`가 높을수록 기준 패턴과 가깝습니다.

## 검증 범위와 라이선스

DWT-DCT, DWT-DCT-SVD, RivaGAN, HiDDeN은 CPU에서 실제 삽입과 검출을 확인했습니다. 또한 `wmzoo.fetch` 대상 14개는 CPU에서 실제 추론 파일 또는 키를 사용해 삽입과 검출을 확인했습니다. CAT과 SepMark는 추론에 쓰이는 텐서를 검증했습니다. [모델별 테스트 내역](README.md#test-coverage)을 참고하세요.

WMZoo 어댑터에는 [MIT 라이선스](LICENSE)가 적용됩니다. 외부 구현과 가중치에는 각각의 이용 조건이 적용됩니다.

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
